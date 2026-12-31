"""GGUF header reader: what model is this file, and what will it cost in VRAM?

Only the header and tensor table are read (a few MB at most), never the weights.
Tensor byte sizes come from the tensor offset table, so new quant types don't need a lookup table.
A model split across files (gguf-split) is read part by part and summed into one model.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9

FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.")
# llama.cpp's split file names (llama_split_path): <prefix>-00001-of-00003.gguf
_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
# Longest string kept from a header. Keys and tensor names are far shorter, so a longer one is corruption;
# a longer value (an embedded tokenizer.json, say) is skipped, never read into memory.
_MAX_STRING = 1 << 20
_MAX_ARRAY_DEPTH = 8


def _pos_int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


@dataclass
class GgufInfo:
    path: str
    file_size: int
    version: int
    metadata: dict = field(default_factory=dict)
    n_params: int = 0
    tensor_bytes: int = 0
    layer_bytes: dict[int, int] = field(default_factory=dict)  # blk index -> bytes
    token_embd_bytes: int = 0
    # per_layer_token_embd (Gemma 3n, Qwen4): an input table like token_embd, so llama.cpp keeps it on the CPU
    ple_bytes: int = 0
    output_bytes: int = 0  # output.weight (or tied token_embd copy) + output_norm
    other_bytes: int = 0
    error: str | None = None
    split_parts: list[str] = field(default_factory=list)  # merged split model: the part files read, first part first
    # merged split model: files at a part's path whose split.no or split.count say they are not that part
    split_mismatched: list[str] = field(default_factory=list)
    split_unreadable: list[str] = field(default_factory=list)  # merged split model: part files whose header failed
    split_first_missing: bool = False  # merged split model: part 1 (which carries model metadata) was not read
    # (name, elements, bytes) per tensor, so the parts of a split model can be tallied as one
    tensors: list[tuple[str, int, int]] = field(default_factory=list, repr=False, compare=False)

    def meta(self, key: str, default=None):
        arch = self.metadata.get("general.architecture", "")
        if not isinstance(arch, str):
            return default
        return self.metadata.get(f"{arch}.{key}", default)

    @property
    def arch(self) -> str:
        arch = self.metadata.get("general.architecture")
        return arch if isinstance(arch, str) else "?"

    @property
    def kind(self) -> str:
        """What the file is, from header keys only (most specific first)."""
        t = self.metadata.get("general.type", "model")
        if self.tensor_bytes and self.ple_bytes == self.tensor_bytes and (not self.split_part or self.split_complete):
            return "per-layer embeddings"  # an external PLE table that llama.cpp loads beside the model
        if self.arch == "clip" or t == "mmproj":
            return "vision projector"
        if t == "adapter":
            return "LoRA adapter"
        if self.decision_type:
            return "decision model"
        pooling = self.meta("pooling_type")
        if pooling is not None:
            return "reranker" if pooling == 4 else "embedding model"  # 4 = LLAMA_POOLING_TYPE_RANK
        if any(k.startswith("stt.") for k in self.metadata):
            return "speech model"
        if self.n_layers and self.ctx_train and self.causal:
            return "LLM"
        return "model"

    @property
    def decision_type(self) -> str | None:
        return self.meta("decision.type")

    @property
    def causal(self) -> bool:
        return self.meta("attention.causal", True) is not False

    @property
    def name(self) -> str:
        name = self.metadata.get("general.name")
        return name if isinstance(name, str) and name else os.path.basename(self.path)

    @property
    def quant(self) -> str:
        ft = self.metadata.get("general.file_type")
        if isinstance(ft, int) and not isinstance(ft, bool):
            return FILE_TYPES.get(ft, f"type{ft}")
        return "?"

    @property
    def n_layers(self) -> int:
        return _pos_int(self.meta("block_count")) or 0

    @property
    def ctx_train(self) -> int | None:
        return self.meta("context_length")

    @property
    def sliding_window(self) -> int | None:
        return self.meta("attention.sliding_window")

    @property
    def recurrent_layers(self) -> list[bool] | None:
        """Which layers of a hybrid model are recurrent (linear attention or state space), as llama.cpp reads it:
        attention.recurrent_layers, one flag a layer or one flag for every layer, else all but every
        full_attention_interval-th layer. None when the header has neither; a runtime default for its architecture
        is not guessed."""
        n = self.n_layers
        flags = self.meta("attention.recurrent_layers")
        if isinstance(flags, int) and not isinstance(flags, bool) and flags >= 0 and n > 0:
            return [bool(flags)] * n  # llama.cpp repeats a uint32 scalar across every layer
        if (isinstance(flags, list) and len(flags) == n > 0
                and all(isinstance(f, int) for f in flags)):  # bool, uint32 or int32, as llama.cpp loads it
            return [bool(f) for f in flags]
        every = self.meta("full_attention_interval")
        if isinstance(every, int) and not isinstance(every, bool) and every > 0 and n > 0:
            return [(i + 1) % every != 0 for i in range(n)]
        return None

    @property
    def split_count(self) -> int:
        """Number of files a gguf-split model is in (split.count), 0 when the file is not split."""
        count = self.metadata.get("split.count")
        return count if isinstance(count, int) and not isinstance(count, bool) else 0

    @property
    def split_part(self) -> bool:
        """One part of a model split across several files (gguf-split), or the whole model merged from them."""
        return self.split_count > 1

    @property
    def split_complete(self) -> bool:
        """The whole model merged from every part of its split."""
        return self.split_part and len(self.split_parts) == self.split_count

    @property
    def params_label(self) -> str:
        n = self.n_params
        if round(n / 1e6) >= 1000:  # 999.6M rounds to 1000M, so it is shown as 1.0B
            return f"{n / 1e9:.1f}B"
        if n >= 1e6:
            return f"{n / 1e6:.0f}M"
        return str(n)

    def gpu_weight_bytes(self, n_gpu_layers: int | None = None) -> int:
        """Bytes llama.cpp would place on the GPU. Input tables (token_embd, per_layer_token_embd) stay on the CPU."""
        L = self.n_layers or (max(self.layer_bytes) + 1 if self.layer_bytes else 0)
        ngl = L + 1 if n_gpu_layers is None or n_gpu_layers < 0 else n_gpu_layers
        first_gpu = max(L - ngl, 0)
        total = sum(b for i, b in self.layer_bytes.items() if i >= first_gpu)
        if ngl > L:
            total += self.output_bytes
        if not self.layer_bytes and (not self.split_part or self.split_complete):
            # non-transformer (e.g. CLIP/whisper): everything goes up. One part alone, or some parts, can't say that.
            total = self.tensor_bytes - self.ple_bytes
        return total

    def kv_bytes_per_token(self, type_bytes: float = 2.0, v_type_bytes: float | None = None) -> int | None:
        """Per-token KV cache cost (K+V of each layer that keeps one) at the given element size (f16 = 2).
        A recurrent layer keeps a fixed-size state per sequence instead, so it adds nothing here."""
        L = self.n_layers
        n_head = self.meta("attention.head_count")
        n_kv = self.meta("attention.head_count_kv", n_head)
        n_embd = _pos_int(self.meta("embedding_length"))
        if not L or n_kv is None:
            return None
        for counts in (n_head, n_kv):
            if isinstance(counts, list) and (len(counts) != L or any(type(h) is not int or h < 0 for h in counts)):
                return None
        if isinstance(n_head, list):
            n_head = max(n_head)
        else:
            n_head = _pos_int(n_head)
        head_dim = (n_embd // n_head) if (n_embd and n_head) else None
        k_len = _pos_int(self.meta("attention.key_length", head_dim))
        v_len = _pos_int(self.meta("attention.value_length", head_dim))
        if not k_len or not v_len:
            return None
        if isinstance(n_kv, list):
            per_layer = n_kv
        elif isinstance(n_kv, int) and not isinstance(n_kv, bool) and n_kv >= 0:
            per_layer = [n_kv] * L
        else:
            return None
        recurrent = self.recurrent_layers or [False] * L
        v_bytes = type_bytes if v_type_bytes is None else v_type_bytes
        return int(sum(h * (k_len * type_bytes + v_len * v_bytes) for h, r in zip(per_layer, recurrent) if not r))


class _Reader:
    def __init__(self, f, version: int, file_size: int | None = None):
        self.f = f
        self.v = version
        self.file_size = file_size

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def length(self) -> int:
        return self.unpack("<Q" if self.v >= 2 else "<I")

    def read(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError("truncated GGUF header")
        return data

    def skip(self, n: int) -> None:
        if self.file_size is not None and self.f.tell() + n > self.file_size:
            raise EOFError("truncated GGUF header")
        self.f.seek(n, 1)

    def string(self) -> str:
        """A key or tensor name."""
        n = self.length()
        if n > _MAX_STRING:
            raise ValueError(f"GGUF string length {n} is not plausible")
        return self.read(n).decode("utf-8", "replace")

    def skip_string(self) -> None:
        self.skip(self.length())

    def value(self, vtype: int, depth: int = 0):
        if vtype in _SCALARS:
            return self.unpack(_SCALARS[vtype])
        if vtype == _STRING:
            n = self.length()
            if n > _MAX_STRING:
                self.skip(n)
                return f"<string[{n} bytes]>"
            return self.read(n).decode("utf-8", "replace")
        if vtype == _ARRAY:
            if depth >= _MAX_ARRAY_DEPTH:
                raise ValueError("GGUF array nesting too deep")
            etype = self.unpack("<I")
            n = self.length()
            if etype in _SCALARS:
                size = struct.calcsize(_SCALARS[etype])
                if n <= 4096:
                    raw = self.read(size * n)
                    return list(struct.unpack("<" + _SCALARS[etype][1] * n, raw))
                self.skip(size * n)
                return f"<array[{n}]>"
            if etype == _STRING:
                for _ in range(n):
                    self.skip_string()
                return f"<string[{n}]>"
            for _ in range(n):
                self.value(etype, depth + 1)
            return f"<array[{n}]>"
        raise ValueError(f"unknown GGUF value type {vtype}")


def is_gguf(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


@lru_cache(maxsize=64)
def _read_cached(path: str, size: int, mtime: float) -> GgufInfo:
    info = GgufInfo(path=path, file_size=size, version=0)
    try:
        with open(path, "rb", buffering=1 << 20) as f:
            if f.read(4) != b"GGUF":
                info.error = "not a GGUF file"
                return info
            info.version = struct.unpack("<I", f.read(4))[0]
            r = _Reader(f, info.version, size)
            n_tensors = r.length()
            n_kv = r.length()
            for _ in range(n_kv):
                key = r.string()
                info.metadata[key] = r.value(r.unpack("<I"))
            tensors = []
            for _ in range(n_tensors):
                name = r.string()
                n_dims = r.unpack("<I")
                dims = [r.length() for _ in range(n_dims)]
                r.unpack("<I")  # ggml type
                offset = r.unpack("<Q")
                n = 1
                for d in dims:
                    n *= d
                tensors.append((offset, name, n))
            raw_align = info.metadata.get("general.alignment", 32)
            align = _pos_int(raw_align)
            if align is None:
                raise ValueError(f"invalid general.alignment: {raw_align!r:.40}")
            data_start = (f.tell() + align - 1) // align * align
    except Exception as e:  # noqa: BLE001 - show the problem in the UI rather than crash
        info.error = f"{type(e).__name__}: {e}"
        return info
    for key in ("split.no", "split.count"):  # gguf-split writes them as u16; anything else is not a split part
        value = info.metadata.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFF):
            info.error = f"invalid {key}: {value!r:.40}"
            return info

    data_size = max(size - data_start, 0)
    tensors.sort()
    for i, (offset, name, n) in enumerate(tensors):
        clamped_offset = min(offset, data_size)
        raw_end = tensors[i + 1][0] if i + 1 < len(tensors) else data_size
        end = min(raw_end, data_size)
        info.tensors.append((name, n, max(end - clamped_offset, 0)))
    _tally(info, info.tensors, complete=not info.split_part)
    return info


def _tally(info: GgufInfo, tensors: list[tuple[str, int, int]], *, complete: bool = True) -> None:
    """Sort tensor bytes into what llama.cpp puts on the GPU (layers, output) and what stays on the CPU."""
    names = set()
    for name, n, nbytes in tensors:
        info.n_params += n
        info.tensor_bytes += nbytes
        names.add(name)
        m = _BLK_RE.match(name)
        if m:
            idx = int(m[1])
            info.layer_bytes[idx] = info.layer_bytes.get(idx, 0) + nbytes
        elif name.startswith("token_embd."):
            info.token_embd_bytes += nbytes
        elif name.startswith("per_layer_token_embd."):
            info.ple_bytes += nbytes
        elif name.startswith("output"):
            info.output_bytes += nbytes
        else:
            info.other_bytes += nbytes
    if complete and "output.weight" not in names and info.layer_bytes:
        info.output_bytes += info.token_embd_bytes  # tied embeddings: llama.cpp puts a copy on the GPU


def read_gguf(path: str) -> GgufInfo | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _read_cached(path, st.st_size, st.st_mtime)


def split_paths(path: str, count: int) -> list[str] | None:
    """Every part of a split model, derived from any one part's name the way llama.cpp does it; None if the
    name doesn't follow llama.cpp's pattern for `count` parts (llama.cpp then can't find the other parts either)."""
    folder, base = os.path.split(path)
    m = _SPLIT_RE.match(base)
    if not m or int(m[3]) != count or not 1 <= int(m[2]) <= count:
        return None
    return [os.path.join(folder, f"{m[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def split_key(part: GgufInfo) -> str | None:
    """The first part's path of the split model `part` belongs to, from its name alone (no other file is read).
    None unless `part` is a split part whose name and split.no agree, as llama.cpp requires."""
    paths = split_paths(part.path, part.split_count) if part.split_part and not part.error else None
    if paths is None:
        return None
    number = int(_SPLIT_RE.match(os.path.basename(part.path))[2])
    return paths[0] if part.metadata.get("split.no") == number - 1 else None


def merge_split(part: GgufInfo) -> GgufInfo:
    """The whole model a split part belongs to: part 1's metadata (gguf-split writes it there only) and the
    tensors of every part found, so one model is counted once and its tied output is judged across parts.

    llama.cpp loads every part from part 1's name, so a part with model evidence means its siblings are
    loaded too. Parts missing on disk are left out, and so is a file at a part's path whose split.no or
    split.count say it is not that part; split_parts and split_mismatched say which. The result is cached
    until a part's size or modification time changes.
    """
    if split_key(part) is None:
        return part
    stats = []
    for path in split_paths(part.path, part.split_count) or []:
        try:
            st = os.stat(path)
        except OSError:
            stats.append((path, None, None))
        else:
            stats.append((path, st.st_size, st.st_mtime))
    return _merge_cached(tuple(stats)) or part


@lru_cache(maxsize=16)
def _merge_cached(parts: tuple[tuple[str, int | None, float | None], ...]) -> GgufInfo | None:
    found, mismatched, unreadable = [], [], []
    first = None
    for number, (path, size, mtime) in enumerate(parts):
        info = _read_cached(path, size, mtime) if size is not None else None
        if info is None:
            continue
        if info.error:
            unreadable.append(path)
            continue
        if info.metadata.get("split.no") != number or info.split_count != len(parts):
            mismatched.append(path)
            continue
        if number == 0:
            first = info
        found.append(info)
    if not found:
        return None
    metadata = dict(first.metadata) if first is not None else {"split.count": len(parts)}
    model = GgufInfo(path=first.path if first is not None else found[0].path,
                     file_size=sum(i.file_size for i in found),
                     version=first.version if first is not None else found[0].version,
                     metadata=metadata, split_parts=[i.path for i in found],
                     split_mismatched=mismatched, split_unreadable=unreadable,
                     split_first_missing=first is None)
    _tally(model, [t for i in found for t in i.tensors], complete=model.split_complete)
    return model
