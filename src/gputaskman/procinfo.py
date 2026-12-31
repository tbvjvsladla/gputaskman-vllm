"""Per-process introspection: which GPU runtimes are loaded, which model files are mapped."""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import glob
import os
import re
import stat
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from enum import StrEnum

import psutil

from .gguf import is_gguf, read_gguf
from .grace import NumaScan
from .stores import hf_weight_name, store_name

# (tag, library patterns: Windows DLLs, Linux shared objects with the version suffix removed, and macOS
# dylibs, see _lib_name). Order = display priority (most specific first).
RUNTIMES: list[tuple[str, tuple[str, ...]]] = [
    ("llama.cpp", ("llama.dll", "libllama*.dll", "llama-*.dll", "llm_engine*", "libllama*.so", "libllama*.dylib")),
    ("whisper.cpp", ("whisper*.dll", "libwhisper*.so", "libwhisper*.dylib")),
    ("ggml", ("ggml*.dll", "libggml*.so", "libggml*.dylib")),
    ("PyTorch", ("torch_cuda*.dll", "torch_cpu.dll", "libtorch_cuda*.so", "libtorch_cpu.so", "libtorch_cpu.dylib")),
    ("MLX", ("libmlx*.dylib",)),
    ("TensorRT", ("nvinfer*.dll", "libnvinfer*.so")),
    ("ONNX RT", ("onnxruntime*.dll", "libonnxruntime*.so", "libonnxruntime*.dylib")),
    ("DirectML", ("directml.dll",)),
    ("HIP", ("amdhip64.dll", "amdhip64_*.dll", "libamdhip64.so")),
    ("cuDNN", ("cudnn*.dll", "libcudnn*.so")),
    ("CUDA", ("nvcuda.dll", "nvcuda64.dll", "cudart64_*.dll", "cublas64_*.dll",
              "libcuda.so", "libcudart.so", "libcublas.so")),
    ("Metal", ("agxmetal*",)),  # the Apple GPU's Metal driver bundle, mapped by every Metal process
    ("Vulkan", ("vulkan-1.dll", "libvulkan.so", "libmoltenvk.dylib")),
    ("D3D12", ("d3d12core.dll", "libd3d12core.so")),
    ("OpenGL", ("opengl32.dll", "libgl.so", "libglx*.so", "libegl*.so")),
    ("D3D11", ("d3d11.dll",)),
    ("NVENC", ("nvencodeapi64.dll", "libnvidia-encode.so")),
    ("NVDEC", ("nvcuvid.dll", "nvcuvid64.dll", "libnvcuvid.so")),
]
_SO = re.compile(r"^(.+\.so)(?:\.[0-9][0-9a-z.]*)?$")
AI_RUNTIMES = {"llama.cpp", "whisper.cpp", "ggml", "PyTorch", "MLX", "TensorRT", "ONNX RT", "DirectML", "cuDNN"}
_RUNTIME_RX = [(tag, re.compile("|".join(fnmatch.translate(p) for p in pats))) for tag, pats in RUNTIMES]
MODEL_EXTS = {".gguf", ".ggml", ".safetensors", ".onnx", ".pt", ".pth", ".bin", ".engine", ".plan", ".tflite", ".ckpt"}
AMBIGUOUS_EXTS = {".bin", ".pt", ".pth", ".ckpt"}  # also used for caches/tiles, so require size or a model store
SECRET_FLAGS = ("--api-key", "--api-key-file")


def is_secret_flag(flag: str) -> bool:
    """True for secret-bearing CLI flags, including vLLM's underscore spelling."""
    return flag in SECRET_FLAGS or (flag.startswith("--") and flag.replace("_", "-") in SECRET_FLAGS)
PATH_ARG_TOKENS = 256
PATH_ARG_CANDIDATES = 16
_NOT_MODELS = {".dll", ".exe", ".sys", ".mui", ".ttf", ".ttc", ".otf", ".dat", ".db", ".nls", ".pak", ".mun"}
BROWSERS = {"msedge.exe", "chrome.exe", "firefox.exe", "msedgewebview2.exe", "brave.exe", "opera.exe", "arc.exe", "vivaldi.exe",
            "chrome", "chromium", "chromium-browser", "firefox", "firefox-bin", "brave", "msedge", "opera", "vivaldi-bin",
            # macOS: browsers draw through a GPU helper process
            "google chrome helper (gpu)", "microsoft edge helper (gpu)", "brave browser helper (gpu)",
            "arc helper (gpu)", "chromium helper (gpu)", "com.apple.webkit.gpu", "safari", "firefox gpu helper"}
# Linux display servers / compositors: they own the desktop back buffers, like dwm.exe on Windows.
COMPOSITORS = {"dwm.exe", "xorg", "xwayland", "gnome-shell", "kwin_wayland", "kwin_x11", "sway", "hyprland",
               "mutter", "weston", "wayfire", "labwc", "niri", "cosmic-comp", "picom", "compiz", "windowserver"}
# Paths in /proc/<pid>/maps that are not regular files: never stat or open them.
_SPECIAL_PREFIXES = ("[", "/dev/", "/proc/", "/sys/", "/memfd:", "/SYSV", "anon_inode:")
# macOS: other apps' sandbox containers are privacy-protected, and open() on them blocks waiting for a consent
# prompt (seen with mediaanalysisd's caches over SSH). System files are never models: skip both unopened.
_MAC_SKIP_PREFIXES = ("/System/", "/usr/lib/", "/usr/share/", "/private/var/db/", "/Library/Apple/")
_MAC_SKIP_PARTS = ("/Library/Containers/", "/Library/Group Containers/")


def _skip_path(path: str) -> bool:
    if path.startswith(_SPECIAL_PREFIXES) or path.endswith(" (deleted)"):
        return True
    return sys.platform == "darwin" and (path.startswith(_MAC_SKIP_PREFIXES) or any(p in path for p in _MAC_SKIP_PARTS))
LLM_NAMES = ("llama-", "llama.", "ollama", "lm studio", "lmstudio", "llmster", "koboldcpp", "jan", "gpt4all", "llamafile")
# GGUF file kind -> process kind, in display priority order
MODEL_KINDS = {"LLM": "LLM", "decision model": "decision", "embedding model": "embedding",
               "reranker": "embedding", "speech model": "speech"}
AI_KINDS = {"LLM", "decision", "decision?", "embedding", "speech", "diffusion", "AI", "AI+video"}
_DECISION_NAME = re.compile(r"(?<![a-z0-9])(?:openjev|laya|julia-1|lev|kev)(?![a-z0-9])", re.I)
_VLLM_WORKER = re.compile(
    r"VLLM::(?:EngineCore|Worker(?:_TP[0-9]+)?|StageEngineCoreProc_stage[0-9]+_replica[0-9]+(?:_DP[0-9]+)?)")
_VLLM_PP_WORKER = re.compile(r"VLLM::Worker_PP[0-9]+(?:_TP[0-9]+)?")
VLLM_PIPELINE_NOTE = "vLLM pipeline worker. API discovery skipped because the title does not identify a server."
MiB = 1 << 20
INSTALLED_TTL = 300.0
_SKIP_DIRS = {"ebwebview", "cache", "code cache", "gpucache", "node_modules", "logs", "crashpad", "locales", "__pycache__"}
_installed: dict[str, tuple[float, list[MappedModel]]] = {}


@dataclass
class MappedModel:
    path: str
    size: int
    resident: int | None  # bytes of the file in this process's RAM working set; None when unobserved
    gguf: bool
    sources: list[str] = field(default_factory=lambda: ["mapped"])  # mapped | cmdline | api | path-arg | installed
    store_name: str | None = None  # e.g. "qwen3:14b" from an Ollama manifest
    kind: str = ""  # GGUF kind: LLM, decision model, embedding model, ...
    kind_hint: str = ""  # name-based suggestion only; never changes loading evidence or GGUF math

    @property
    def kind_label(self) -> str:
        return f"likely {self.kind_hint} (name)" if self.kind_hint else self.kind

    def add_source(self, source: str) -> None:
        if source not in self.sources:
            self.sources.append(source)

    @property
    def has_model_evidence(self) -> bool:
        return any(s in ("api", "mapped", "cmdline") for s in self.sources)

    @property
    def evidence(self) -> str:
        s = set(self.sources)
        how = "+".join(x for x in ("api", "mapped", "cmdline") if x in s)
        if len(s & {"api", "mapped", "cmdline"}) >= 2 and s & {"api", "mapped"}:
            return f"confirmed ({how})"
        if not how and "path-arg" in s:
            return "path-arg (not proven loaded)"
        if not how and "installed" in s:
            return "installed, not proven loaded"
        return {"mapped": "in use (mapped)", "cmdline": "launch arg", "api": "reported (api)"}.get(how, how)


class VllmRole(StrEnum):
    """Process signatures, not evidence of model residency or listener ownership."""

    NONE = ""
    SERVER = "server"
    WORKER = "worker"
    PIPELINE_WORKER = "pipeline-worker"

    @property
    def is_worker(self) -> bool:
        return self in (VllmRole.WORKER, VllmRole.PIPELINE_WORKER)

    @property
    def allows_discovery(self) -> bool:
        return self in (VllmRole.SERVER, VllmRole.WORKER)


def _is_diffusion_cmdline(cmd: list[str]) -> bool:
    return any(arg == "--diffusion-model" or arg.startswith("--diffusion-model=") for arg in cmd)


@dataclass
class ProcDetail:
    pid: int
    name: str = "?"
    exe: str = ""
    cmdline: list[str] = field(default_factory=list)
    create_time: float = 0.0
    runtimes: list[str] = field(default_factory=list)
    models: list[MappedModel] = field(default_factory=list)
    candidates: list[MappedModel] = field(default_factory=list)  # installed with the app, not proven loaded
    ports: list[int] = field(default_factory=list)
    mlx_arg: str = ""  # mlx_lm/mlx_vlm --model with no mapped file: a launch argument, not a size or residency
    torch_arg: str = ""  # PyTorch model argument with no mapped file: a launch argument, not a size or residency
    parents: list[int] | None = None  # parent PIDs, looked up once (each lookup enumerates all processes)
    access_denied: bool = False
    maps_time: float = 0.0  # when memory maps were last scanned
    scan_mem: float = 0.0  # process GPU memory (dedicated + shared) at that scan
    numa_scan: NumaScan | None = None  # shared across GPUs for this PID and start time

    @property
    def is_ai(self) -> bool:
        return self.has_model_evidence or any(r in AI_RUNTIMES for r in self.runtimes)

    @property
    def has_model_evidence(self) -> bool:
        return any(m.has_model_evidence for m in self.models)

    @property
    def is_diffusion(self) -> bool:
        return _is_diffusion_cmdline(self.cmdline) and not self.vllm_role.is_worker

    def launch_labels(self) -> list[str]:
        labels = []
        for value in (self.mlx_arg, self.torch_arg):
            if value and value not in labels:
                labels.append(value)
        return labels

    @property
    def foundry_local(self) -> bool:
        return self.name.lower() in ("foundrylocald.exe", "foundrylocald")

    @property
    def vllm_pipeline_worker(self) -> bool:
        return self.vllm_role is VllmRole.PIPELINE_WORKER

    @property
    def vllm_role(self) -> VllmRole:
        """Worker titles take precedence over an inherited server command line."""
        cmd = self.cmdline
        if _VLLM_PP_WORKER.fullmatch(self.name) or (cmd and _VLLM_PP_WORKER.fullmatch(cmd[0])):
            return VllmRole.PIPELINE_WORKER
        if _VLLM_WORKER.fullmatch(self.name) or (cmd and _VLLM_WORKER.fullmatch(cmd[0])):
            return VllmRole.WORKER
        if not cmd:
            return VllmRole.NONE
        names = [arg.replace("\\", "/").rsplit("/", 1)[-1].lower() for arg in cmd[:2]]
        if len(cmd) >= 2 and names[0] in ("vllm", "vllm.exe") and cmd[1] == "serve":
            return VllmRole.SERVER
        if re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?(?:\.exe)?", names[0]):
            if len(cmd) >= 3 and names[1] in ("vllm", "vllm.exe") and cmd[2] == "serve":
                return VllmRole.SERVER
            args = cmd[1:]
            while args and args[0] in ("-u", "-B", "-E", "-s", "-S", "-I", "-O", "-OO"):
                args = args[1:]
            if args[:2] == ["-m", "vllm.entrypoints.openai.api_server"]:
                return VllmRole.SERVER
        return VllmRole.NONE

    @property
    def vllm_ambiguous(self) -> bool:
        # Distributed/data-parallel layouts need an ownership graph, not just two ancestors.
        # Explicit single-node values are allowed. A --config path belongs to another process and is
        # never opened, so any layout it could hide stays ambiguous. Aliases: vllm/engine/arg_utils.py.
        single = {"--data-parallel-size": "1", "-dp": "1", "--api-server-count": "1", "--nnodes": "1",
                  "-n": "1", "--distributed-executor-backend": "mp", "--pipeline-parallel-size": "1",
                  "-pp": "1"}
        watched = ("--config", "--headless", "--node-rank", *(f for f in single if f.startswith("--")))
        cmd = self.cmdline
        for i, arg in enumerate(cmd):
            flag, separator, value = arg.partition("=")
            if flag.startswith("--"):
                flag = flag.replace("_", "-")  # vLLM's parser accepts --data_parallel_size
                if len(flag) > 2 and any(name != flag and name.startswith(flag) for name in watched):
                    return True  # argparse accepts unambiguous prefixes such as --api-server
            if (flag in ("--config", "--headless", "--node-rank")
                    or (flag.startswith("--data-parallel") and flag != "--data-parallel-size")
                    or (flag.startswith("-dp") and flag != "-dp")
                    or (flag.startswith("-pp") and flag != "-pp")
                    or (flag.startswith("-n") and flag != "-n")
                    or flag.startswith("-r")):
                return True
            if flag in single:
                if not separator:
                    value = cmd[i + 1] if i + 1 < len(cmd) else ""
                if value != single[flag]:
                    return True
        return False


def vllm_launch_info(cmd: list[str]) -> dict[str, str | int | list[str] | None]:
    """Safely extract non-secret vLLM launch arguments (--port, --model, --served-model-name, --log-file).

    Never reads files or returns API key values.
    """
    info: dict[str, str | int | list[str] | None] = {
        "port": None,
        "model": None,
        "served_model_names": [],
        "log_file": None,
    }
    if not cmd:
        return info

    names = [arg.replace("\\", "/").rsplit("/", 1)[-1] for arg in cmd[:2]]
    args: list[str] = []
    allow_positional_model = False
    allow_short_model = False

    if len(cmd) >= 2 and names[0] in ("vllm", "vllm.exe") and cmd[1] == "serve":
        args = cmd[2:]
        allow_positional_model = True
        allow_short_model = True
    elif names and re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?(?:\.exe)?", names[0]):
        if len(cmd) >= 3 and names[1] in ("vllm", "vllm.exe") and cmd[2] == "serve":
            args = cmd[3:]
            allow_positional_model = True
            allow_short_model = True
        else:
            rest = cmd[1:]
            while rest and rest[0] in ("-u", "-B", "-E", "-s", "-S", "-I", "-O", "-OO"):
                rest = rest[1:]
            if rest[:2] == ["-m", "vllm.entrypoints.openai.api_server"]:
                args = rest[2:]
                allow_short_model = True
            else:
                args = cmd[1:]
    else:
        args = cmd[1:]

    if allow_positional_model and args and not args[0].startswith("-"):
        info["model"] = args[0]

    served: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        flag, sep, value = arg.partition("=")
        norm_flag = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm_flag in SECRET_FLAGS:
            i += 1 if sep else 2
            continue
        if norm_flag in ("--port", "-p"):
            raw = value if sep else (args[i + 1] if i + 1 < len(args) else None)
            if raw is not None:
                try:
                    port = int(raw)
                except ValueError:
                    port = None
                if port is not None and 1 <= port <= 65535:
                    info["port"] = port
            i += 1 if sep else 2
            continue
        if norm_flag == "--model" or (allow_short_model and norm_flag == "-m"):
            raw = value if sep else (args[i + 1] if i + 1 < len(args) else None)
            if raw and not raw.startswith("-"):
                info["model"] = raw
            i += 1 if sep else 2
            continue
        if norm_flag == "--served-model-name":
            if sep:
                if value.strip():
                    served.append(value.strip())
                i += 1
            else:
                j = i + 1
                while j < len(args) and not args[j].startswith("-"):
                    if args[j].strip():
                        served.append(args[j].strip())
                    j += 1
                i = j
            continue
        if norm_flag == "--log-file":
            raw = value if sep else (args[i + 1] if i + 1 < len(args) else None)
            if raw and not raw.startswith("-"):
                info["log_file"] = raw
            i += 1 if sep else 2
            continue
        i += 1

    info["served_model_names"] = served
    return info


def _lib_name(base: str) -> str | None:
    """Lower-cased library file name with any Linux version suffix removed ('libcudart.so.12.4' ->
    'libcudart.so'), or None when this is not a library."""
    ext = os.path.splitext(base)[1]
    if ext in (".dll", ".node", ".dylib") or base.startswith("agxmetal"):
        return base
    m = _SO.match(base)
    return m[1] if m else None


def _match_runtimes(dll_names: set[str]) -> list[str]:
    return [tag for tag, rx in _RUNTIME_RX if any(rx.match(d) for d in dll_names)]


def file_key(path: str) -> tuple[int, int] | str:
    """Identity of the file itself, so one model reached by two spellings (extended-length prefix, link,
    case) is one model. Falls back to the normalized path when the file can't be read or has no file id."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return os.path.normcase(os.path.abspath(path))
    return (st.st_dev, st.st_ino) if st.st_ino else os.path.normcase(os.path.abspath(path))


def _model_flags(cmd: list[str]) -> set[str]:
    flags = {"-m", "--model", "--mmproj", "-md", "--model-draft", "--lora"}
    if _is_diffusion_cmdline(cmd):
        flags.update(("--diffusion-model", "--vae", "--llm"))
    return flags


def _process_cwd(pid: int | None) -> str:
    """The target process's working directory, or "" when it is unknown or not absolute."""
    if pid is None:
        return ""
    try:
        cwd = psutil.Process(pid).cwd()
    except (psutil.Error, OSError):
        return ""
    return cwd if cwd and os.path.isabs(cwd) else ""


def target_path(pid: int | None, path: str) -> str | None:
    """A path another process gave or reported, made absolute against that process's cwd.
    None when it is relative and the cwd is unknown: the monitor's own cwd is never a fallback."""
    if os.path.isabs(path):
        return path
    cwd = _process_cwd(pid)
    joined = os.path.join(cwd, path) if cwd else ""
    return joined if os.path.isabs(joined) else None


_PY = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.I)
_MLX_WEIGHT = re.compile(r"^model(?:-\d{1,5}-of-\d{1,5})?\.safetensors$", re.I)
_TORCH_WEIGHT = re.compile(
    r"^(?:model\.safetensors|pytorch_model\.(?:safetensors|bin)|"
    r"(?:model|pytorch_model)-\d{1,5}-of-\d{1,5}\.(?:safetensors|bin))$",
    re.I)
_TORCH_MODULES = ("torch.distributed.run", "torch.distributed.launch", "accelerate.commands.launch")
_TORCH_FLAGS = ("--model", "--model_name_or_path", "--model-name-or-path",
                "--pretrained_model_name_or_path", "--pretrained-model-name-or-path")
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,96}/[A-Za-z0-9][A-Za-z0-9._-]{0,96}$")


def _mlx_tool(name: str) -> bool:
    base = os.path.basename(name).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base in ("mlx_lm", "mlx_vlm") or base.startswith(("mlx_lm.", "mlx_vlm."))


def _python_payload(cmd: list[str]) -> list[str]:
    """Arguments after a python interpreter and its flags. Empty when cmd is not python."""
    if not cmd or not _PY.fullmatch(os.path.basename(cmd[0])):
        return []
    args, i = cmd[1:], 0
    while i < len(args):
        arg = args[i]
        if arg in ("-u", "-B", "-E", "-s", "-S", "-I", "-O", "-OO"):
            i += 1
            continue
        if arg.startswith("-X") or arg.startswith("-W"):
            i += 2 if arg in ("-X", "-W") and i + 1 < len(args) else 1
            continue
        break
    return args[i:]


def _mlx_command(cmd: list[str]) -> bool:
    if not cmd:
        return False
    if _mlx_tool(cmd[0]):
        return True
    payload = _python_payload(cmd)
    if len(payload) >= 2 and payload[0] == "-m":
        return _mlx_tool(payload[1])
    return bool(payload) and _mlx_tool(payload[0])


def _mlx_model_arg(cmd: list[str]) -> str:
    """The last --model value of an mlx_lm/mlx_vlm command. python -m is the module, not the model."""
    if not _mlx_command(cmd):
        return ""
    found = ""
    for i, token in enumerate(cmd):
        key, sep, value = token.partition("=")
        if key != "--model":
            continue
        val = value if sep else (cmd[i + 1] if i + 1 < len(cmd) else "")
        if val and not val.startswith("-") and "\0" not in val and "://" not in val:
            found = val
    return found


def _repo_id(value: str) -> bool:
    return os.path.splitext(value)[1].lower() not in MODEL_EXTS and bool(_REPO_ID.fullmatch(value))


def _launch_label(arg: str, directory: str | None) -> str:
    if _repo_id(arg):
        return arg
    if directory:
        return os.path.basename(os.path.normpath(directory)) or arg
    return os.path.basename(os.path.normpath(arg)) or arg


def _resolved_model_arg(arg: str, pid: int | None) -> tuple[str | None, bool]:
    """(absolute path or None, whether the cwd was readable or the argument is absolute).
    A relative repo id whose cwd cannot be read is not ruled out."""
    if os.path.isabs(arg):
        return arg, True
    cwd = _process_cwd(pid)
    if not cwd:
        return None, False
    joined = os.path.join(cwd, arg)
    return (joined if os.path.isabs(joined) else None), True


def _checked_local(path: str) -> tuple[str | None, str | None, bool]:
    """(directory or None, file or None, ruled out). A permission error is not absence."""
    try:
        mode = os.stat(path).st_mode
    except FileNotFoundError:
        return None, None, True
    except OSError as exc:
        return (None, None, True) if exc.errno == errno.ENOTDIR else (None, None, False)
    if stat.S_ISDIR(mode):
        return path, None, True
    if stat.S_ISREG(mode):
        return None, path, True
    return None, None, True


def _direct_child(path: str, directory: str) -> bool:
    """The file sits in the model directory itself. A parent folder of many models does not name them."""
    try:
        # realpath: macOS reports /private/var for a mapping made through /var.
        return os.path.realpath(os.path.dirname(path)) == os.path.realpath(directory)
    except (OSError, ValueError):
        return False


def _torch_tool(name: str) -> bool:
    base = os.path.basename(name).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base in ("torchrun", "accelerate")


def _torch_command(cmd: list[str]) -> bool:
    if not cmd:
        return False
    if _torch_tool(cmd[0]):
        return True
    payload = _python_payload(cmd)
    if len(payload) >= 2 and payload[0] == "-m":
        return payload[1] in _TORCH_MODULES
    return bool(payload) and _torch_tool(payload[0])


def _torch_handles(cmd: list[str], runtime: bool) -> bool:
    """PyTorch or its launcher owns the model flags. An mlx command keeps its own --model."""
    return not _mlx_command(cmd) and (runtime or _torch_command(cmd))


def _could_be_model_path(arg: str, pid: int | None) -> bool:
    """A --model value that is a real path, or a path this process could not check."""
    local, known = _resolved_model_arg(arg, pid)
    if not known or not local:
        return False
    directory, named, ruled_out = _checked_local(local)
    return not ruled_out or directory is not None or named is not None


def _torch_model_arg(cmd: list[str], pid: int | None, runtime: bool) -> str:
    """Last PyTorch model path or repo id. A bare --model word is an architecture name and is ignored."""
    if not runtime and not _torch_command(cmd):
        return ""
    found = ""
    for i, token in enumerate(cmd):
        key, sep, value = token.partition("=")
        if key not in _TORCH_FLAGS:
            continue
        val = value if sep else (cmd[i + 1] if i + 1 < len(cmd) else "")
        if not val or val.startswith("-") or "\0" in val or "://" in val:
            continue
        if key == "--model" and not _repo_id(val) and not _could_be_model_path(val, pid):
            continue
        found = val
    return found


def _apply_weight_name(models: dict, arg: str, pid: int | None, runtime: bool, weight_re: re.Pattern) -> str:
    """Name mapped weights. An unmatched model argument is a launch argument, with no byte size."""
    if not runtime and not arg:
        return ""
    local, ruled_out = _resolved_model_arg(arg, pid) if arg else (None, True)
    directory = named = None
    if local:
        directory, named, checked = _checked_local(local)
        ruled_out = ruled_out and checked
    named_key = file_key(named) if named else None
    named_model = models.get(named_key)
    matched = named_model is not None and named_model.has_model_evidence
    if named_model is not None and "mapped" in named_model.sources:
        named_model.add_source("cmdline")  # the flag names this mapped file, whatever its filename is
    for model in models.values():
        safetensors = model.path.lower().endswith(".safetensors")
        weight = bool(weight_re.match(os.path.basename(model.path)))
        if not safetensors and not weight and not model.store_name:
            continue
        if "mapped" not in model.sources and "cmdline" not in model.sources:
            continue  # a path-arg stays informational and keeps whatever name it already has
        inside = directory is not None and _direct_child(model.path, directory)
        same_file = named_key is not None and file_key(model.path) == named_key
        # A repo id matches a cache name only when the local path was checked and is neither a folder nor a file.
        hit = bool(arg) and ((ruled_out and directory is None and named is None and model.store_name == arg)
                             or inside or same_file)
        if hit and "mapped" in model.sources:
            model.add_source("cmdline")
        if hit:
            matched = True
        if model.store_name or not (hit or ((runtime or arg) and weight)):
            continue
        parent = os.path.basename(os.path.dirname(model.path))
        if directory and inside:
            model.store_name = _launch_label(arg, directory)
        elif weight and parent not in ("", ".", os.sep):
            model.store_name = parent
    return "" if matched or not arg else _launch_label(arg, directory)


def _apply_mlx(models: dict, cmd: list[str], pid: int | None, runtime: bool) -> str:
    return _apply_weight_name(models, _mlx_model_arg(cmd), pid, runtime, _MLX_WEIGHT)


def _apply_torch(models: dict, cmd: list[str], pid: int | None, runtime: bool) -> str:
    arg = _torch_model_arg(cmd, pid, runtime) if _torch_handles(cmd, runtime) else ""
    return _apply_weight_name(models, arg, pid, runtime, _TORCH_WEIGHT)


def _models_from_cmdline(cmd: list[str], pid: int | None = None, skip: set[str] | None = None) -> list[str]:
    """Model paths given to known model flags. A relative path is resolved against the target's cwd
    (looked up once, only when needed), never the monitor's; it is skipped when that cwd is unknown."""
    paths = []
    flags = _model_flags(cmd)
    if skip:
        flags.difference_update(skip)
    cwd, cwd_checked = "", False
    for i, arg in enumerate(cmd):
        val = None
        key, sep, value = arg.partition("=")
        if key in flags:
            val = value if sep else (cmd[i + 1] if i + 1 < len(cmd) else None)
        if not val:
            continue
        if not os.path.isabs(val):
            if not cwd_checked:
                cwd, cwd_checked = _process_cwd(pid), True
            if not cwd:
                continue
            val = os.path.join(cwd, val)
            if not os.path.isabs(val):
                continue  # e.g. a Windows drive-relative path on another drive
        if os.path.isfile(val):
            paths.append(os.path.abspath(val))
    return paths


def _is_model_file(ext: str, size: int, gg: bool, store: str | None) -> bool:
    if gg:
        return True
    if ext not in MODEL_EXTS:
        return False
    if ext in AMBIGUOUS_EXTS:
        return size >= 64 * MiB or store is not None
    return size >= 4 * MiB


def _models_from_path_args(d: ProcDetail, held: tuple[str, ...] = ()) -> list[MappedModel]:
    """Bounded file hints, not model selection: no model contents beyond GGUF magic."""
    cmd = d.cmdline[1:PATH_ARG_TOKENS + 1]
    flags = _model_flags(cmd).union(held)
    found: list[MappedModel] = []
    seen: set[str] = set()
    cwd, cwd_checked = "", False
    skip_next, hide_secret, positional = False, False, False
    for arg in cmd:
        if hide_secret:
            hide_secret = False
            continue
        key, sep, value = arg.partition("=")
        if is_secret_flag(key):
            hide_secret, skip_next = not sep, False
            continue
        if skip_next:
            skip_next = False
            continue
        if not positional and arg == "--":
            positional = True
            continue
        if not positional and key in flags:
            skip_next = not sep
            continue
        if not positional and arg.startswith("-"):
            if not sep:
                continue
            path = value
        else:
            path = arg
        ext = os.path.splitext(path)[1].lower()
        if ext not in MODEL_EXTS or "\0" in path or "://" in path or _skip_path(path):
            continue
        spelling = os.path.normcase(path)
        if spelling in seen:
            continue
        if len(seen) >= PATH_ARG_CANDIDATES:
            break
        seen.add(spelling)
        if not os.path.isabs(path):
            if not cwd_checked:
                cwd, cwd_checked = _process_cwd(d.pid), True
            if not cwd:
                continue
            path = os.path.join(cwd, path)
            if not os.path.isabs(path):
                continue  # e.g. a Windows drive-relative path on another drive
        # Check normalized exclusions without rewriting symlink/.. traversal before stat/open.
        if _skip_path(path) or _skip_path(os.path.normpath(path)):
            continue
        try:
            info = os.stat(path)
            if not stat.S_ISREG(info.st_mode):
                continue
            gg = ext == ".gguf" and is_gguf(path)
            if ext == ".gguf" and not gg:
                continue
            store = store_name(path)
            if _is_model_file(ext, info.st_size, gg, store):
                found.append(MappedModel(path, info.st_size, None, gg, ["path-arg"], store))
        except (OSError, ValueError):
            continue
    return found


def make_model(path: str, size: int, resident: int | None, gg: bool, source: str,
               store: str | None = None) -> MappedModel:
    g = read_gguf(path) if gg else None
    kind = g.kind if g is not None and not g.error else ""
    store = store if store is not None else store_name(path)
    hint = _name_kind_hint(path, store) if kind in ("", "model", "LLM") else ""
    return MappedModel(path, size, resident, gg, [source], store, kind, hint)


def _name_kind_hint(path: str, store: str | None) -> str:
    names = [os.path.basename(path), os.path.basename(os.path.dirname(path))]
    # Match the model name, not a publisher, user directory, or Ollama tag.
    names += [name.rsplit("/", 1)[-1].split(":", 1)[0] for name in (store or "").split(", ")]
    return "decision model" if any(_DECISION_NAME.search(name) for name in names) else ""


def _walk(root: str, depth: int, out: list[tuple[str, int]], budget: list[int]) -> None:
    try:
        it = os.scandir(root)
    except OSError:
        return
    with it:
        for e in it:
            budget[0] -= 1
            if budget[0] < 0:
                return
            try:
                if e.is_dir(follow_symlinks=False):
                    if depth > 0 and e.name.lower() not in _SKIP_DIRS:
                        _walk(e.path, depth - 1, out, budget)
                    continue
                ext = os.path.splitext(e.name)[1].lower()
                if ext in MODEL_EXTS:
                    size = e.stat().st_size
                    if _is_model_file(ext, size, False, None):
                        out.append((e.path, size))
            except OSError:
                continue


_LINUX_SYSTEM_DIRS = ("/usr/bin/", "/usr/sbin/", "/bin/", "/sbin/", "/usr/lib", "/lib", "/usr/libexec/", "/snap/")


def _is_system_path(exe: str) -> bool:
    if sys.platform == "win32":
        return exe.startswith(os.path.normcase(os.environ.get("SystemRoot", r"C:\Windows")))
    # /usr/bin/python3 is shared by every Python app: walking /usr/bin finds nothing about the process.
    return exe.startswith(_LINUX_SYSTEM_DIRS) or (sys.platform == "darwin" and exe.startswith("/System/"))


def _data_dirs() -> list[str]:
    if sys.platform == "win32":
        return [d for d in (os.environ.get("APPDATA"), os.environ.get("LOCALAPPDATA")) if d]
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        return [os.path.join(home, "Library", "Application Support")]
    return [os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"),
            os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")]


def installed_models(exe: str, now: float | None = None) -> list[MappedModel]:
    """Model files in an app's install and data folders. Fallback for runtimes that read a model into RAM and
    close the file (ONNX Runtime, whisper.cpp), which leaves no OS evidence of which model is loaded.
    Bounded walk (depth 4, 3000 entries) cached per exe for 5 minutes."""
    if not exe:
        return []
    now = now or time.time()
    key = os.path.normcase(exe)
    hit = _installed.get(key)
    if hit and now - hit[0] < INSTALLED_TTL:
        return hit[1]
    stem = os.path.splitext(os.path.basename(key))[0].lower()  # normcase only lowercases on Windows
    roots = []
    if not _is_system_path(key):
        roots.append(os.path.dirname(exe))
    if len(stem) >= 4:
        for base in _data_dirs():
            try:
                roots += [e.path for e in os.scandir(base) if stem in e.name.lower() and e.is_dir()]
            except OSError:
                pass
    files: list[tuple[str, int]] = []
    budget = [3000]
    for root in {os.path.normcase(r): r for r in roots}.values():
        _walk(root, 4, files, budget)
    by_dir: dict[str, list[tuple[str, int]]] = {}
    for path, size in files:
        by_dir.setdefault(os.path.dirname(path), []).append((path, size))
    found = []
    for folder, group in by_dir.items():
        if len(group) == 1:  # one file: name it by the file
            path, size = group[0]
            found.append(make_model(path, size, None, path.lower().endswith(".gguf") and is_gguf(path), "installed"))
        else:  # several files (encoder + decoder, shards): name it by the folder
            found.append(make_model(folder, sum(s for _, s in group), None, False, "installed", store_name(group[0][0])))
    found = sorted(found, key=lambda m: -m.size)[:6]
    _installed[key] = (now, found)
    return found


def _create_time(pid: int) -> float:
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return 0.0


def socket_host(cmdline: list[str]) -> str | None:
    """The Unix socket llama-server was told to listen on: a --host value ending in .sock."""
    host = None
    for i, arg in enumerate(cmdline):
        if arg.startswith("--host="):
            host = arg[len("--host="):]
        elif arg == "--host" and i + 1 < len(cmdline):
            host = cmdline[i + 1]
    return host if host and host.endswith(".sock") else None


def unix_sockets(pid: int, wanted: str | None = None) -> list[str]:
    """Addresses of the Unix sockets a process has open, by llama-server's rule that their names end in .sock,
    optionally only the one at `wanted`. Read from the process's own /proc entries, since it can be in a
    container. Linux only."""
    if sys.platform != "linux":
        return []
    try:
        with open(f"/proc/{pid}/net/unix", encoding="utf-8", errors="replace") as f:
            named = re.findall(r" (\d+) (/[^\x00-\x1f\x7f-\x9f]*\.sock)$", f.read(), re.MULTILINE)
    except OSError:
        return []
    if wanted is not None:
        named = [(inode, path) for inode, path in named if path == wanted]
    held = set()
    for fd in glob.glob(f"/proc/{pid}/fd/*") if named else ():
        with contextlib.suppress(OSError):  # closed meanwhile
            held.add(os.readlink(fd))
    paths = {path for inode, path in named if f"socket:[{inode}]" in held}
    return ["unix://" + urllib.parse.quote(f"/proc/{pid}/root{path}", safe="") for path in sorted(paths)]


class ProcInspector:
    """Caches per-process details. Memory-map scans are the only costly step (1-50 ms each), so they run
    for new processes, when a process's GPU memory changes noticeably, and on a slow backstop."""

    SCAN_MIN_GAP = 5.0  # never rescan one process more often than this
    SCAN_BACKSTOP = 120.0  # rescan even without a memory change
    SCAN_DELTA = 64 * MiB  # or 10% of the process's GPU memory, whichever is larger
    PORTS_INTERVAL = 5.0

    def __init__(self) -> None:
        self._cache: dict[int, ProcDetail] = {}
        self._ports: dict[int, list[int]] = {}
        self._ports_time = 0.0
        self._sockets: dict[tuple[int, float, str], tuple[float, list[str]]] = {}

    def _refresh_ports(self) -> None:
        if time.time() - self._ports_time < self.PORTS_INTERVAL:
            return
        ports: dict[int, set[int]] = {}
        try:
            for c in psutil.net_connections(kind="tcp"):
                if c.status == psutil.CONN_LISTEN and c.pid and c.laddr:
                    ports.setdefault(c.pid, set()).add(c.laddr.port)
        except (psutil.AccessDenied, OSError):
            pass
        self._ports = {pid: sorted(p) for pid, p in ports.items()}
        self._ports_time = time.time()

    def get(self, pid: int) -> ProcDetail:
        """Cheap details: name, exe, command line, listening ports. Built once per process: psutil.Process()
        enumerates every process for protected PIDs (System, csrss, dwm), ~40 ms each. Accessible processes
        are re-checked for PID reuse each call (~0.1 ms); protected ones leave through prune()."""
        self._refresh_ports()
        d = self._cache.get(pid)
        if d is not None and d.create_time and _create_time(pid) != d.create_time:
            d = None  # PID reused (e.g. while the TUI was paused)
        if d is None:
            d = self._cache[pid] = self._new(pid)
        d.ports = self._ports.get(pid, [])
        return d

    def ports(self, pid: int) -> list[int]:
        self._refresh_ports()
        return self._ports.get(pid, [])

    def unix_sockets(self, pid: int, create_time: float, host: str) -> list[str]:
        """The socket named by --host, if this process holds it. The fd walk is rechecked at most every
        PORTS_INTERVAL, like ports."""
        key = (pid, create_time, host)
        found = self._sockets.get(key)
        if found is None or time.time() - found[0] >= self.PORTS_INTERVAL:
            found = self._sockets[key] = (time.time(), unix_sockets(pid, host))
        return found[1]

    def exclusive_ports(self, pid: int) -> list[int]:
        """Only probe ports with one known listener; localhost may route shared ports to another PID."""
        self._refresh_ports()
        others = {port for other, ports in self._ports.items() if other != pid for port in ports}
        return [port for port in self._ports.get(pid, []) if port not in others]

    @staticmethod
    def _new(pid: int) -> ProcDetail:
        d = ProcDetail(pid=pid)
        if pid == 0:
            d.name = "System Idle"
            return d
        try:
            p = psutil.Process(pid)
        except (psutil.Error, OSError):
            d.access_denied = True
            return d
        try:
            d.name = p.name()
        except (psutil.Error, OSError):
            pass
        for attr, getter in (("exe", p.exe), ("cmdline", p.cmdline), ("create_time", p.create_time)):
            try:
                setattr(d, attr, getter())
            except psutil.NoSuchProcess:
                d.access_denied = True
                return d
            except (psutil.Error, OSError):
                d.access_denied = True
        return d

    def needs_scan(self, d: ProcDetail, mem: float, now: float | None = None) -> bool:
        if d.access_denied or d.pid == 0:
            return False
        if not d.maps_time:
            return True
        age = (now or time.time()) - d.maps_time
        if age < self.SCAN_MIN_GAP:
            return False
        return age > self.SCAN_BACKSTOP or abs(mem - d.scan_mem) > max(self.SCAN_DELTA, 0.1 * d.scan_mem)

    def scan(self, d: ProcDetail, mem: float = 0.0) -> None:
        """Memory maps -> loaded DLLs (runtimes) and mapped model files. Never uses open_files(): ~1-2 s/process."""
        d.maps_time, d.scan_mem = time.time(), mem
        try:
            maps = _memory_maps(d.pid)
        except (psutil.Error, OSError):
            d.access_denied = True
            return
        dlls: set[str] = set()
        models: dict[tuple[int, int] | str, MappedModel] = {}
        for m in maps:
            path = m.path
            base = os.path.basename(path).lower()
            lib = _lib_name(base)
            if lib and base.startswith("agxmetal"):
                dlls.add(lib)  # the Metal driver lives under /System: record it before skipping system paths
                continue
            if _skip_path(path):
                continue
            ext = os.path.splitext(base)[1]
            if lib:
                dlls.add(lib)
                continue
            if ext in _NOT_MODELS:
                continue
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            weight_name = hf_weight_name(path)
            if weight_name and size >= 4 * MiB:
                models[file_key(path)] = make_model(path, size, m.rss, False, "mapped", weight_name)
                continue
            gg = is_gguf(path) if (ext in (".gguf", "") or size > 64 * MiB) else False
            if not (gg or ext in MODEL_EXTS):
                continue
            store = store_name(path)
            if _is_model_file(ext, size, gg, store):
                models[file_key(path)] = make_model(path, size, m.rss, gg, "mapped", store)
        d.runtimes = _match_runtimes(dlls)
        # A worker can inherit the server's model arguments. Only its own mappings corroborate files.
        cmd = [] if d.vllm_role.is_worker else d.cmdline
        torch_owns = _torch_handles(cmd, "PyTorch" in d.runtimes)
        for path in _models_from_cmdline(cmd, d.pid, set(_TORCH_FLAGS) if torch_owns else None):
            key = file_key(path)
            if key in models:
                models[key].add_source("cmdline")
            else:
                try:
                    size = os.path.getsize(path)  # isfile can succeed, then the file can go away
                except OSError:
                    continue
                models[key] = make_model(path, size, None, is_gguf(path), "cmdline")
        hints = _models_from_path_args(d, _TORCH_FLAGS if torch_owns else ()) if cmd else []
        for model in hints:
            key = file_key(model.path)
            if key in models:
                models[key].add_source("path-arg")
            else:
                models[key] = model
        d.mlx_arg = _apply_mlx(models, cmd, d.pid, "MLX" in d.runtimes)
        d.torch_arg = _apply_torch(models, cmd, d.pid, "PyTorch" in d.runtimes)
        d.models = sorted(models.values(), key=lambda m: (not m.has_model_evidence, -m.size))
        ai = any(r in AI_RUNTIMES for r in d.runtimes)
        d.candidates = installed_models(d.exe) if ai and not d.has_model_evidence else []

    def prune(self, live_pids: set[int]) -> None:
        for pid in list(self._cache):
            if pid not in live_pids:
                del self._cache[pid]
        self._sockets = {key: found for key, found in self._sockets.items() if key[0] in live_pids}


def _memory_maps(pid: int) -> list:
    if sys.platform == "darwin":  # psutil has no memory_maps() on macOS
        from .macos import memory_maps
        return memory_maps(pid)
    return psutil.Process(pid).memory_maps(grouped=True)


def classify(d: ProcDetail, engines: dict[str, float]) -> str:
    n = d.name.lower()
    if d.pid == 4 and sys.platform == "win32":  # "System"; PID 4 is an ordinary process on Linux
        return "kernel"
    if n in COMPOSITORS:
        return "compositor"
    if n in ("csrss.exe", "winlogon.exe", "lsass.exe", "svchost.exe"):
        return "system"
    if d.is_diffusion:
        return "diffusion"
    kinds = {MODEL_KINDS[m.kind] for m in d.models
             if m.has_model_evidence and m.kind in MODEL_KINDS and not m.kind_hint}
    for k in ("LLM", "decision", "embedding", "speech"):
        if k in kinds:
            return k
    if any(m.has_model_evidence and m.kind_hint == "decision model" for m in d.models):
        return "decision?"
    if d.vllm_role is not VllmRole.NONE or "llama.cpp" in d.runtimes or n.startswith(LLM_NAMES):
        return "LLM"
    if d.foundry_local:
        return "AI"
    video = engines.get("decode", 0) + engines.get("encode", 0) + engines.get("video", 0) > 1
    if d.is_ai:
        return "AI+video" if video else "AI"
    if n in BROWSERS:
        return "browser"
    if video or "NVENC" in d.runtimes:
        return "video"
    if "CUDA" in d.runtimes or "HIP" in d.runtimes:
        return "compute"
    if ("D3D12" in d.runtimes or "Vulkan" in d.runtimes) and engines.get("3d", 0) > 10:
        return "3D/game"
    if "Metal" in d.runtimes and engines.get("gpu", 0) > 10 and n not in COMPOSITORS:
        return "3D/game"  # macOS: Metal reports one GPU time, no 3D/compute split
    return "app"
