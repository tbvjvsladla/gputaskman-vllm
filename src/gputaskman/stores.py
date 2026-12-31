"""Friendly model names from where a file lives on disk (Ollama, Hugging Face cache, LM Studio).

Pure path work plus small cached manifest reads: no runtime is contacted and no model is loaded.
"""

from __future__ import annotations

import json
import os
import re
import time

_OLLAMA_BLOB = re.compile(r"^(.*)[\\/]blobs[\\/]sha256-([0-9a-f]{64})$", re.I)
_HF_REPO = re.compile(r"[\\/]models--([^\\/]+?)--([^\\/]+)[\\/]snapshots[\\/]", re.I)
_HF_BLOB = re.compile(r"^(.*)[/\\]models--([^/\\]+?)--([^/\\]+)[/\\]blobs[/\\]([^/\\]+)$", re.I)
_HF_WEIGHT = re.compile(
    r"^(?:model\.safetensors|pytorch_model\.(?:safetensors|bin)|"
    r"(?:model|pytorch_model)-\d{1,5}-of-\d{1,5}\.(?:safetensors|bin))$",
    re.I)
_HF_BLOB_BUDGET = 400
_TTL = 60.0
_ollama_cache: dict[str, tuple[float, dict[str, list[str]]]] = {}
_hf_blob_cache: dict[str, tuple[float, dict[str, str]]] = {}
_lms_cache: tuple[float, list[str]] | None = None


def _layer_digests(manifest: object) -> list[str]:
    """Digests an Ollama manifest lists. A null or malformed 'layers' (Go marshals a nil slice as null) lists none."""
    layers = manifest.get("layers") if isinstance(manifest, dict) else None
    digests = []
    for layer in layers if isinstance(layers, list) else ():
        digest = layer.get("digest") if isinstance(layer, dict) else None
        digest = digest.removeprefix("sha256:").lower() if isinstance(digest, str) else ""
        if digest:
            digests.append(digest)
    return digests


def ollama_names(models_root: str) -> dict[str, list[str]]:
    """{sha256 hex: ["qwen3:14b", ...]} from <root>/manifests/<registry>/<namespace>/<model>/<tag>."""
    now = time.time()
    hit = _ollama_cache.get(models_root)
    if hit and now - hit[0] < _TTL:
        return hit[1]
    names: dict[str, list[str]] = {}
    base = os.path.join(models_root, "manifests")
    for dirpath, _, files in os.walk(base):
        parts = os.path.relpath(dirpath, base).split(os.sep)
        if len(parts) != 3:
            continue
        registry, namespace, model = parts
        prefix = "" if registry == "registry.ollama.ai" else f"{registry}/"
        prefix += "" if namespace == "library" else f"{namespace}/"
        for tag in files:
            try:
                with open(os.path.join(dirpath, tag), encoding="utf-8") as f:
                    manifest = json.load(f)
            except (OSError, ValueError):
                continue
            for digest in _layer_digests(manifest):
                names.setdefault(digest, []).append(f"{prefix}{model}:{tag}")
    _ollama_cache[models_root] = (now, names)
    return names


def lmstudio_dirs() -> list[str]:
    global _lms_cache
    now = time.time()
    if _lms_cache and now - _lms_cache[0] < _TTL:
        return _lms_cache[1]
    home = os.path.expanduser("~")
    dirs = [os.path.join(home, ".lmstudio", "models"), os.path.join(home, ".cache", "lm-studio", "models")]
    for settings in (os.path.join(home, ".lmstudio", "settings.json"),
                     os.path.join(home, ".cache", "lm-studio", "settings.json")):
        try:
            with open(settings, encoding="utf-8") as f:
                folder = json.load(f).get("downloadsFolder")
            if isinstance(folder, str) and folder.strip():
                dirs.insert(0, folder)
        except (OSError, ValueError, AttributeError):
            pass
    dirs = list(dict.fromkeys(os.path.normcase(os.path.abspath(d)) for d in dirs))
    _lms_cache = (now, dirs)
    return dirs


def hf_weight_name(path: str) -> str | None:
    """'org/repo' when a snapshot symlink names this blob model.safetensors. The blob is not opened."""
    m = _HF_BLOB.match(path)
    if not m:
        return None
    repo_dir = os.path.join(m[1] or os.sep, f"models--{m[2]}--{m[3]}")
    return _hf_weight_blobs(repo_dir, f"{m[2]}/{m[3]}").get(m[4])


def _hf_weight_blobs(repo_dir: str, name: str) -> dict[str, str]:
    now = time.time()
    key = os.path.normcase(os.path.abspath(repo_dir))
    hit = _hf_blob_cache.get(key)
    if hit and now - hit[0] < _TTL:
        return hit[1]
    found: dict[str, str] = {}
    blobs = os.path.normcase(os.path.realpath(os.path.join(repo_dir, "blobs")))
    budget = _HF_BLOB_BUDGET
    try:
        commits = os.scandir(os.path.join(repo_dir, "snapshots"))
    except OSError:
        _hf_blob_cache[key] = (now, found)
        return found
    try:
        with commits:
            for commit in commits:
                if budget < 0:
                    break
                budget -= 1
                try:
                    if not commit.is_dir(follow_symlinks=False):
                        continue
                    entries = os.scandir(commit.path)
                except OSError:
                    continue
                with entries:
                    for entry in entries:
                        if budget < 0:
                            break
                        budget -= 1
                        if not _HF_WEIGHT.match(entry.name):
                            continue
                        try:
                            link = os.readlink(entry.path)
                            resolved = os.path.realpath(os.path.join(commit.path, link))
                            if os.path.normcase(os.path.dirname(resolved)) != blobs:
                                continue
                            target = os.path.basename(resolved)
                        except OSError:
                            continue
                        if target:
                            found.setdefault(target, name)
    except OSError:
        pass
    _hf_blob_cache[key] = (now, found)
    return found


def store_name(path: str, lmstudio: list[str] | None = None) -> str | None:
    """'qwen3:14b' (Ollama), 'org/repo' (Hugging Face cache) or 'publisher/repo' (LM Studio)."""
    m = _OLLAMA_BLOB.match(path)
    if m:
        names = ollama_names(m[1] or os.sep).get(m[2].lower())
        return ", ".join(sorted(set(names))) if names else None
    m = _HF_REPO.search(path)
    if m:
        return f"{m[1]}/{m[2]}"
    full = os.path.normcase(os.path.abspath(path))
    roots = [os.path.normcase(os.path.abspath(r)) for r in lmstudio] if lmstudio is not None else lmstudio_dirs()
    for root in roots:
        prefix = root if root.endswith(os.sep) else root + os.sep
        if full.startswith(prefix):
            parts = os.path.relpath(full, root).split(os.sep)
            if len(parts) >= 3:
                # normcase lowercases on Windows; recover the original casing from the input path.
                orig = os.path.abspath(path).split(os.sep)[-len(parts):]
                return f"{orig[0]}/{orig[1]}"
    return None
