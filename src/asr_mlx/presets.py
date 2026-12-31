"""Model registry, best-of-breed presets, and zero-dependency multi-source (HF / ModelScope / hf-mirror) resolver."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .mlx_model import QUANT_MODES


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    family: str  # "cohere" | "qwen3_asr"
    default_quant: str
    description: str
    sharded: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelPreset:
    name: str
    model: str
    repo_id: str
    family: str
    description: str
    cache_limit_mb: int = 512
    init_kv_cache_len: int = 80
    default_max_new_tokens: int = 256
    quant_mode: str = "bf16"
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceProbeResult:
    source: str
    ok: bool
    eff_mbps: float
    body_mbps: float
    ttfb_ms: float
    error: str | None = None


MODELS: dict[str, ModelSpec] = {
    "cohere-2.0": ModelSpec(
        name="cohere-2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        family="cohere",
        default_quant="q8-q6",
        description="Cohere Transcribe 2.0 (2.1B FastConformer + GQA Decoder)",
        sharded=False,
        aliases=("2.0", "cohere-transcribe-2.0", "full", "2b", "large"),
    ),
    "cohere-nano": ModelSpec(
        name="cohere-nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        family="cohere",
        default_quant="bf16",
        description="Cohere Transcribe 2.0 Nano (456M FastConformer + GQA Decoder)",
        sharded=False,
        aliases=("nano", "2.0-nano", "cohere-2.0-nano", "cohere-transcribe-2.0-nano"),
    ),
    "qwen3-asr-1.7b": ModelSpec(
        name="qwen3-asr-1.7b",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        family="qwen3_asr",
        default_quant="q8-q5",
        description="Qwen3-ASR-1.7B (24L Audio Tower + 28L Qwen3 Decoder)",
        sharded=True,
        aliases=("qwen3-1.7b", "qwen-1.7b", "1.7b", "qwen/qwen3-asr-1.7b"),
    ),
    "qwen3-asr-0.6b": ModelSpec(
        name="qwen3-asr-0.6b",
        repo_id="Qwen/Qwen3-ASR-0.6B",
        family="qwen3_asr",
        default_quant="q8-q5",
        description="Qwen3-ASR-0.6B (18L Audio Tower + 28L Qwen3 Decoder)",
        sharded=False,
        aliases=("qwen3-0.6b", "qwen-0.6b", "0.6b", "qwen/qwen3-asr-0.6b"),
    ),
}

# Up to 2 Pareto-optimal presets per model
PRESETS: dict[str, ModelPreset] = {
    "2.0": ModelPreset(
        name="2.0",
        model="cohere-2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        family="cohere",
        description="Cohere 2.0 (2.1B Q8-Q6 sweet spot: EN 3.31%, ZH 5.95%, 70x RTFx, 2.23 GB)",
        quant_mode="q8-q6",
        aliases=("cohere-2.0", "cohere-transcribe-2.0", "full", "2b", "large", "2.0-q8-q6"),
    ),
    "2.0-q4": ModelPreset(
        name="2.0-q4",
        model="cohere-2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        family="cohere",
        description="Cohere 2.0 (2.1B Q4 compact/fast: 84x RTFx, 1.28 GB)",
        quant_mode="q4",
        aliases=("cohere-2.0-q4", "full-q4", "2b-q4"),
    ),
    "nano": ModelPreset(
        name="nano",
        model="cohere-nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        family="cohere",
        description="Cohere 2.0 Nano (456M BF16 lossless: 111x RTFx, 0.89 GB)",
        quant_mode="bf16",
        aliases=("cohere-nano", "2.0-nano", "cohere-transcribe-2.0-nano", "nano-bf16"),
    ),
    "nano-q8": ModelPreset(
        name="nano-q8",
        model="cohere-nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        family="cohere",
        description="Cohere 2.0 Nano (456M Q8 ultra-fast: 163x RTFx, 0.51 GB)",
        quant_mode="q8",
        aliases=("cohere-nano-q8", "2.0-nano-q8"),
    ),
    "qwen3-asr-1.7b": ModelPreset(
        name="qwen3-asr-1.7b",
        model="qwen3-asr-1.7b",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        family="qwen3_asr",
        description="Qwen3-ASR-1.7B (Q8-Q5 sweet spot: ZH 5.86%, EN 3.57%, 24x RTFx, 2.14 GB)",
        init_kv_cache_len=256,
        quant_mode="q8-q5",
        aliases=("qwen3-1.7b", "qwen3-asr-1.7b-q8-q5"),
    ),
    "qwen3-asr-1.7b-q8": ModelPreset(
        name="qwen3-asr-1.7b-q8",
        model="qwen3-asr-1.7b",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        family="qwen3_asr",
        description="Qwen3-ASR-1.7B (Q8 max accuracy: EN 3.31%, ZH 5.95%, 17x RTFx, 2.79 GB)",
        init_kv_cache_len=256,
        quant_mode="q8",
        aliases=("qwen3-1.7b-q8",),
    ),
    "qwen3-asr-0.6b": ModelPreset(
        name="qwen3-asr-0.6b",
        model="qwen3-asr-0.6b",
        repo_id="Qwen/Qwen3-ASR-0.6B",
        family="qwen3_asr",
        description="Qwen3-ASR-0.6B (Q8-Q5 sweet spot: EN 4.33%, ZH 6.35%, 53x RTFx, 0.92 GB)",
        init_kv_cache_len=256,
        quant_mode="q8-q5",
        aliases=("qwen3-0.6b", "qwen3-asr-0.6b-q8-q5"),
    ),
    "qwen3-asr-0.6b-bf16": ModelPreset(
        name="qwen3-asr-0.6b-bf16",
        model="qwen3-asr-0.6b",
        repo_id="Qwen/Qwen3-ASR-0.6B",
        family="qwen3_asr",
        description="Qwen3-ASR-0.6B (BF16 exact lossless: EN 4.81%, ZH 6.63%, 28x RTFx, 1.88 GB)",
        init_kv_cache_len=256,
        quant_mode="bf16",
        aliases=("qwen3-0.6b-bf16",),
    ),
}

_COHERE_CORE_FILES = ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors")
_ALIGNMENT_TOKENIZER_REL = "alignment_tokenizer/tokenizer.json"
_COHERE_ALL_DOWNLOAD_FILES = (*_COHERE_CORE_FILES, _ALIGNMENT_TOKENIZER_REL)

_QWEN_META_FILES = (
    "config.json",
    "preprocessor_config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
)

DOWNLOAD_SOURCES: tuple[str, ...] = ("huggingface", "modelscope", "hf-mirror")
VALID_SOURCE_MODES: tuple[str, ...] = ("auto", *DOWNLOAD_SOURCES)

_USER_AGENT = "asr-mlx/0.2"
_PROBE_BYTES = 512 * 1024  # 512 KB range sample for realistic throughput probing
_PROBE_TIMEOUT_S = 5.0
_PROBE_CACHE: dict[str, list[SourceProbeResult]] = {}

_MODEL_ALIAS_MAP: dict[str, str] = {}
for _mk, _ms in MODELS.items():
    _MODEL_ALIAS_MAP[_mk.lower()] = _mk
    for _ma in _ms.aliases:
        _MODEL_ALIAS_MAP[_ma.lower()] = _mk

_PRESET_ALIAS_MAP: dict[str, str] = {}
for _pk, _ps in PRESETS.items():
    _PRESET_ALIAS_MAP[_pk.lower()] = _pk
    for _pa in _ps.aliases:
        _PRESET_ALIAS_MAP[_pa.lower()] = _pk


def get_model_spec(name: str) -> ModelSpec:
    key = _MODEL_ALIAS_MAP.get(name.strip().lower())
    if key is None:
        valid = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model {name!r}. Valid models: {valid}")
    return MODELS[key]


def make_preset_for_model(model_name: str, quant_mode: str | None = None) -> ModelPreset:
    spec = get_model_spec(model_name)
    eff_q = quant_mode if quant_mode is not None else spec.default_quant
    if eff_q not in QUANT_MODES:
        valid = ", ".join(QUANT_MODES.keys())
        raise ValueError(f"Unknown quant_mode {eff_q!r}. Valid modes: {valid}")
    # Return canonical preset if (model, quant) matches one
    for preset in PRESETS.values():
        if preset.model == spec.name and preset.quant_mode == eff_q:
            return preset
    return ModelPreset(
        name=f"{spec.name}-{eff_q}",
        model=spec.name,
        repo_id=spec.repo_id,
        family=spec.family,
        description=f"{spec.description} [{eff_q}]",
        init_kv_cache_len=256 if spec.family == "qwen3_asr" else 80,
        quant_mode=eff_q,
    )


def get_preset(name: str) -> ModelPreset:
    low = name.strip().lower()
    key = _PRESET_ALIAS_MAP.get(low)
    if key is not None:
        return PRESETS[key]

    # Dynamic `<model>-<quant>` resolution (e.g. `2.0-bf16`, `qwen3-asr-1.7b-q8`)
    for q in sorted(QUANT_MODES.keys(), key=len, reverse=True):
        suffix = f"-{q}"
        if low.endswith(suffix):
            base = low[: -len(suffix)]
            if base in _MODEL_ALIAS_MAP:
                return make_preset_for_model(_MODEL_ALIAS_MAP[base], q)

    valid = ", ".join(PRESETS.keys())
    raise ValueError(f"Unknown model preset {name!r}. Valid presets: {valid}")


def detect_model_family(directory: Path) -> str:
    cfg_path = directory / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("model_type") == "qwen3_asr" or "thinker_config" in cfg:
            return "qwen3_asr"
    return "cohere"


def _has_weights_files(directory: Path) -> bool:
    if (directory / "model.safetensors").exists():
        return True
    idx_path = directory / "model.safetensors.index.json"
    if idx_path.exists():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shards = set(idx.get("weight_map", {}).values())
            return bool(shards) and all((directory / s).exists() for s in shards)
        except Exception:
            return False
    return False


def _has_core_files(directory: Path, family: str | None = None) -> bool:
    if not directory.is_dir() or not (directory / "config.json").exists():
        return False
    fam = family or detect_model_family(directory)
    if fam == "qwen3_asr":
        return (
            (directory / "vocab.json").exists()
            and (directory / "tokenizer_config.json").exists()
            and _has_weights_files(directory)
        )
    return all((directory / f).exists() for f in _COHERE_CORE_FILES)


def build_download_url(source: str, repo_id: str, filename: str) -> str:
    """Build direct file download URL for a given source key or custom endpoint URL."""
    if source == "huggingface":
        return f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    if source == "modelscope":
        return f"https://modelscope.cn/models/{repo_id}/resolve/master/{filename}"
    if source == "hf-mirror":
        return f"https://hf-mirror.com/{repo_id}/resolve/main/{filename}"
    if source.startswith("http://") or source.startswith("https://"):
        base = source.rstrip("/")
        return f"{base}/{repo_id}/resolve/main/{filename}"
    valid = ", ".join(VALID_SOURCE_MODES)
    raise ValueError(f"Unknown download source {source!r}. Valid choices: {valid} or an https:// URL.")


def _request_headers(source: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    if source != "modelscope":
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
    if extra:
        headers.update(extra)
    return headers


def _probe_one_source(
    source: str,
    repo_id: str,
    probe_file: str,
    probe_bytes: int,
    timeout_s: float,
) -> SourceProbeResult:
    url = build_download_url(source, repo_id, probe_file)
    headers = _request_headers(source, {"Range": f"bytes=0-{probe_bytes - 1}"})
    req = urllib.request.Request(url, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            t_hdr = time.perf_counter()
            read_total = 0
            while read_total < probe_bytes:
                chunk = resp.read(min(65536, probe_bytes - read_total))
                if not chunk:
                    break
                read_total += len(chunk)
            t_end = time.perf_counter()
        if read_total <= 0:
            return SourceProbeResult(source=source, ok=False, eff_mbps=0.0, body_mbps=0.0, ttfb_ms=0.0, error="empty")
        mb = read_total / (1024.0 * 1024.0)
        total_s = max(t_end - t0, 1e-6)
        body_s = max(t_end - t_hdr, 1e-6)
        return SourceProbeResult(
            source=source,
            ok=True,
            eff_mbps=mb / total_s,
            body_mbps=mb / body_s,
            ttfb_ms=(t_hdr - t0) * 1e3,
        )
    except Exception as exc:
        return SourceProbeResult(
            source=source,
            ok=False,
            eff_mbps=0.0,
            body_mbps=0.0,
            ttfb_ms=(time.perf_counter() - t0) * 1e3,
            error=str(exc),
        )


def probe_download_sources(
    repo_id: str,
    *,
    sources: tuple[str, ...] = DOWNLOAD_SOURCES,
    probe_file: str = "model.safetensors",
    probe_bytes: int = _PROBE_BYTES,
    timeout_s: float = _PROBE_TIMEOUT_S,
) -> list[SourceProbeResult]:
    """Concurrently probe candidate download mirrors using a Range read and rank by effective speed."""
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futs = [
            pool.submit(_probe_one_source, src, repo_id, probe_file, probe_bytes, timeout_s)
            for src in sources
        ]
        results = [f.result() for f in futs]

    results.sort(key=lambda r: (r.ok, r.eff_mbps, r.body_mbps), reverse=True)
    return results


def _select_ordered_sources(
    repo_id: str,
    source: str | None,
    probe_file: str = "model.safetensors",
    progress=None,
) -> list[str]:
    eff = (source or os.environ.get("ASR_MLX_DOWNLOAD_SOURCE") or os.environ.get("COHERE_DOWNLOAD_SOURCE") or "auto").strip()
    low = eff.lower()

    if low != "auto":
        if low in DOWNLOAD_SOURCES:
            rest = [s for s in DOWNLOAD_SOURCES if s != low]
            return [low, *rest]
        if eff.startswith("http://") or eff.startswith("https://"):
            return [eff, *DOWNLOAD_SOURCES]
        valid = ", ".join(VALID_SOURCE_MODES)
        raise ValueError(f"Unknown download source {eff!r}. Valid choices: {valid} or an https:// URL.")

    custom_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if custom_endpoint and custom_endpoint != "https://huggingface.co":
        return [custom_endpoint, *DOWNLOAD_SOURCES]

    cached = _PROBE_CACHE.get(repo_id)
    if cached is None:
        if progress is not None:
            progress.on_probe_start(repo_id)
        cached = probe_download_sources(repo_id, probe_file=probe_file)
        _PROBE_CACHE[repo_id] = cached
        parts = [
            f"{r.source}={r.eff_mbps:.1f}MB/s"
            if r.ok
            else f"{r.source}=n/a"
            for r in cached
        ]
        ok_sources = [r.source for r in cached if r.ok]
        chosen = ok_sources[0] if ok_sources else "huggingface"
        if progress is not None:
            progress.on_probe_done(chosen, parts)
        else:
            print(
                f"[download] Speed probe: {', '.join(parts)} -> using {chosen}",
                file=sys.stderr,
                flush=True,
            )

    ordered = [r.source for r in cached if r.ok]
    return ordered if ordered else list(DOWNLOAD_SOURCES)


def _download_single_file(source: str, repo_id: str, rel_path: str, out_path: Path, progress=None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.part"
    existing_bytes = tmp_path.stat().st_size if tmp_path.exists() else 0

    url = build_download_url(source, repo_id, rel_path)
    extra_headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else None
    req = urllib.request.Request(url, headers=_request_headers(source, extra_headers))

    if progress is None:
        print(f"[download] {source}: {repo_id}/{rel_path} ...", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        status = getattr(resp, "status", 200)
        resumed = existing_bytes > 0 and status == 206
        mode = "ab" if resumed else "wb"
        downloaded = existing_bytes if resumed else 0
        base_bytes = existing_bytes if resumed else 0
        content_len = resp.headers.get("Content-Length")
        total_bytes = (
            (existing_bytes + int(content_len))
            if (content_len and resumed)
            else (int(content_len) if content_len else 0)
        )
        if progress is not None:
            progress.on_download_start(source, rel_path, total_bytes)

        last_log = t0
        chunk_sz = 1024 * 1024 if progress is not None else 4 * 1024 * 1024
        with open(tmp_path, mode) as fp:
            while True:
                chunk = resp.read(chunk_sz)
                if not chunk:
                    break
                fp.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if progress is not None:
                    if (now - last_log) >= 0.08:
                        speed = (downloaded - base_bytes) / 1048576.0 / max(now - t0, 1e-6)
                        progress.on_download_progress(rel_path, downloaded, total_bytes, speed)
                        last_log = now
                elif total_bytes >= 16 * 1024 * 1024 and (now - last_log) >= 2.0:
                    pct = 100.0 * downloaded / total_bytes
                    speed = (downloaded - base_bytes) / 1048576.0 / max(now - t0, 1e-6)
                    print(
                        f"[download]   {rel_path}: {downloaded / 1048576:.1f}/{total_bytes / 1048576:.1f} MB ({pct:.0f}%, {speed:.1f} MB/s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_log = now

    tmp_path.replace(out_path)
    if progress is not None and downloaded >= 1024 * 1024:
        progress.on_download_done(source, rel_path, downloaded, time.perf_counter() - t0)


def _download_files_with_fallback(
    repo_id: str,
    dest_dir: Path,
    files: tuple[str, ...],
    *,
    source: str | None = None,
    probe_file: str = "model.safetensors",
    progress=None,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in files if not (dest_dir / f).exists()]
    if not missing:
        return dest_dir

    ordered_sources = _select_ordered_sources(repo_id, source, probe_file=probe_file, progress=progress)
    for rel_path in missing:
        out_path = dest_dir / rel_path
        last_err: Exception | None = None
        for src in ordered_sources:
            try:
                _download_single_file(src, repo_id, rel_path, out_path, progress=progress)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if progress is not None:
                    progress.on_download_warn(src, rel_path, str(exc))
                else:
                    print(
                        f"[download] {src} failed for {rel_path} ({exc}); trying fallback source...",
                        file=sys.stderr,
                        flush=True,
                    )
        if last_err is not None:
            raise RuntimeError(
                f"Failed to download {repo_id}/{rel_path} from all sources ({', '.join(ordered_sources)}): {last_err}"
            ) from last_err
    return dest_dir


def ensure_alignment_tokenizer_file(
    model_root: Path,
    preset: ModelPreset | None,
    *,
    source: str | None = None,
    progress=None,
) -> Path:
    """Return path to `alignment_tokenizer/tokenizer.json`, downloading it on demand if missing."""
    local_in_root = model_root / _ALIGNMENT_TOKENIZER_REL
    if local_in_root.exists():
        return local_in_root

    if preset is None:
        raise FileNotFoundError(f"Missing {_ALIGNMENT_TOKENIZER_REL} in local model directory: {model_root}")

    repo_slug = preset.repo_id.replace("/", "--")
    for cache_root in ("asr-mlx", "cohere-asr"):
        cand = Path.home() / ".cache" / cache_root / "models" / repo_slug / _ALIGNMENT_TOKENIZER_REL
        if cand.exists():
            return cand

    fallback_dir = Path.home() / ".cache" / "asr-mlx" / "models" / repo_slug
    fallback_file = fallback_dir / _ALIGNMENT_TOKENIZER_REL

    _download_files_with_fallback(
        preset.repo_id,
        fallback_dir,
        (_ALIGNMENT_TOKENIZER_REL,),
        source=source,
        progress=progress,
    )
    return fallback_file


def resolve_model_dir(
    preset_or_path: str | ModelPreset,
    *,
    source: str | None = None,
    progress=None,
) -> tuple[Path, ModelPreset | None]:
    """Resolve a preset name, ModelPreset, or local directory path to a local snapshot directory."""
    if isinstance(preset_or_path, ModelPreset):
        preset = preset_or_path
    else:
        p = Path(preset_or_path).expanduser()
        if _has_core_files(p):
            return p, None
        preset = get_preset(preset_or_path)

    fam = preset.family
    # 1. Fast offline lookup in local Hugging Face hub cache
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{preset.repo_id.replace('/', '--')}"
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if _has_core_files(snap, fam):
            return snap, preset
    snaps_dir = hub_dir / "snapshots"
    if snaps_dir.exists():
        for snap in sorted(snaps_dir.iterdir(), reverse=True):
            if _has_core_files(snap, fam):
                return snap, preset

    # 2. Check local ModelScope cache if present
    ms_dir = Path.home() / ".cache" / "modelscope" / "hub" / "models" / preset.repo_id
    if _has_core_files(ms_dir, fam):
        return ms_dir, preset

    # 3. Check standalone cache directories (~/.cache/asr-mlx/models/<repo>, legacy ~/.cache/cohere-asr/models/<repo>)
    repo_slug = preset.repo_id.replace("/", "--")
    local_dir = Path.home() / ".cache" / "asr-mlx" / "models" / repo_slug
    if _has_core_files(local_dir, fam):
        return local_dir, preset
    legacy_dir = Path.home() / ".cache" / "cohere-asr" / "models" / repo_slug
    if _has_core_files(legacy_dir, fam):
        return legacy_dir, preset

    # 4. Download using built-in zero-dependency downloader with parallel speed probing & mirror fallback
    if fam == "qwen3_asr":
        spec = MODELS.get(preset.model)
        if spec is not None and spec.sharded:
            probe_f = "model-00001-of-00002.safetensors"
            _download_files_with_fallback(
                preset.repo_id,
                local_dir,
                (*_QWEN_META_FILES, "model.safetensors.index.json"),
                source=source,
                probe_file=probe_f,
                progress=progress,
            )
            idx = json.loads((local_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            shards = tuple(sorted(set(idx["weight_map"].values())))
            _download_files_with_fallback(
                preset.repo_id,
                local_dir,
                shards,
                source=source,
                probe_file=shards[0],
                progress=progress,
            )
        else:
            _download_files_with_fallback(
                preset.repo_id,
                local_dir,
                (*_QWEN_META_FILES, "model.safetensors"),
                source=source,
                probe_file="model.safetensors",
                progress=progress,
            )
    else:
        _download_files_with_fallback(
            preset.repo_id,
            local_dir,
            _COHERE_ALL_DOWNLOAD_FILES,
            source=source,
            probe_file="model.safetensors",
            progress=progress,
        )
    return local_dir, preset
