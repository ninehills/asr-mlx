"""Model presets and zero-dependency multi-source (HF / ModelScope / hf-mirror) snapshot resolver."""

from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPreset:
    name: str
    repo_id: str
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


PRESETS: dict[str, ModelPreset] = {
    "nano": ModelPreset(
        name="nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        description="Cohere Transcribe 2.0 Nano (456M BF16: lossless default)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="bf16",
        aliases=("2.0-nano", "cohere-transcribe-2.0-nano", "nano-bf16"),
    ),
    "nano-q8": ModelPreset(
        name="nano-q8",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        description="Cohere Transcribe 2.0 Nano (456M Q8 quantized)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="q8",
        aliases=("2.0-nano-q8",),
    ),
    "2.0": ModelPreset(
        name="2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B Q8-Q6 sweet-spot default: lossless EN/ZH quality, ~91x RTFx, 2.2 GB)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="q8-q6",
        aliases=("full", "2b", "large", "cohere-transcribe-2.0", "2.0-q8-q6"),
    ),
    "2.0-bf16": ModelPreset(
        name="2.0-bf16",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B BF16: exact lossless)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="bf16",
        aliases=("full-bf16", "2b-bf16"),
    ),
    "2.0-q8": ModelPreset(
        name="2.0-q8",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B Q8: near-lossless, ~82x RTFx)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="q8",
        aliases=("full-q8", "2b-q8"),
    ),
    "2.0-q8-q4": ModelPreset(
        name="2.0-q8-q4",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B Q8-Q4: fastest decoder, ~101x RTFx, 2.2 GB)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="q8-q4",
        aliases=("full-q8-q4", "2b-q8-q4"),
    ),
    "2.0-q4": ModelPreset(
        name="2.0-q4",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B Q4: ultra-compact 1.28 GB RAM, ~100x RTFx)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="q4",
        aliases=("full-q4", "2b-q4"),
    ),
}

_CORE_FILES = ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors")
_ALIGNMENT_TOKENIZER_REL = "alignment_tokenizer/tokenizer.json"
_ALL_DOWNLOAD_FILES = (*_CORE_FILES, _ALIGNMENT_TOKENIZER_REL)

DOWNLOAD_SOURCES: tuple[str, ...] = ("huggingface", "modelscope", "hf-mirror")
VALID_SOURCE_MODES: tuple[str, ...] = ("auto", *DOWNLOAD_SOURCES)

_USER_AGENT = "cohere-asr-mlx/0.2"
_PROBE_BYTES = 512 * 1024  # 512 KB range sample for realistic throughput probing
_PROBE_TIMEOUT_S = 5.0
_PROBE_CACHE: dict[str, list[SourceProbeResult]] = {}

_ALIAS_MAP: dict[str, str] = {}
for _k, _p in PRESETS.items():
    _ALIAS_MAP[_k.lower()] = _k
    for _a in _p.aliases:
        _ALIAS_MAP[_a.lower()] = _k


def get_preset(name: str) -> ModelPreset:
    key = _ALIAS_MAP.get(name.strip().lower())
    if key is None:
        valid = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown model preset {name!r}. Valid presets: {valid}")
    return PRESETS[key]


def _has_core_files(directory: Path) -> bool:
    return directory.is_dir() and all((directory / f).exists() for f in _CORE_FILES)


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


def _select_ordered_sources(repo_id: str, source: str | None) -> list[str]:
    eff = (source or os.environ.get("COHERE_DOWNLOAD_SOURCE") or "auto").strip()
    low = eff.lower()

    if low != "auto":
        if low in DOWNLOAD_SOURCES:
            rest = [s for s in DOWNLOAD_SOURCES if s != low]
            return [low, *rest]
        if eff.startswith("http://") or eff.startswith("https://"):
            return [eff, *DOWNLOAD_SOURCES]
        valid = ", ".join(VALID_SOURCE_MODES)
        raise ValueError(f"Unknown download source {eff!r}. Valid choices: {valid} or an https:// URL.")

    # Respect explicit custom HF_ENDPOINT if set by the user
    custom_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if custom_endpoint and custom_endpoint != "https://huggingface.co":
        return [custom_endpoint, *DOWNLOAD_SOURCES]

    cached = _PROBE_CACHE.get(repo_id)
    if cached is None:
        cached = probe_download_sources(repo_id)
        _PROBE_CACHE[repo_id] = cached
        parts = [
            f"{r.source}={r.eff_mbps:.2f}MB/s ({r.ttfb_ms:.0f}ms)"
            if r.ok
            else f"{r.source}=unavailable"
            for r in cached
        ]
        ok_sources = [r.source for r in cached if r.ok]
        chosen = ok_sources[0] if ok_sources else "huggingface"
        print(
            f"[download] Speed probe: {', '.join(parts)} -> using {chosen}",
            file=sys.stderr,
            flush=True,
        )

    ordered = [r.source for r in cached if r.ok]
    return ordered if ordered else list(DOWNLOAD_SOURCES)


def _download_single_file(source: str, repo_id: str, rel_path: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.part"
    existing_bytes = tmp_path.stat().st_size if tmp_path.exists() else 0

    url = build_download_url(source, repo_id, rel_path)
    extra_headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else None
    req = urllib.request.Request(url, headers=_request_headers(source, extra_headers))

    print(f"[download] {source}: {repo_id}/{rel_path} ...", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        status = getattr(resp, "status", 200)
        resumed = existing_bytes > 0 and status == 206
        mode = "ab" if resumed else "wb"
        downloaded = existing_bytes if resumed else 0
        content_len = resp.headers.get("Content-Length")
        total_bytes = (existing_bytes + int(content_len)) if (content_len and resumed) else (int(content_len) if content_len else 0)

        last_log = t0
        with open(tmp_path, mode) as fp:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if total_bytes >= 16 * 1024 * 1024 and (now - last_log) >= 2.0:
                    pct = 100.0 * downloaded / total_bytes
                    speed = (downloaded - (existing_bytes if resumed else 0)) / (1024.0 * 1024.0) / max(now - t0, 1e-6)
                    print(
                        f"[download]   {rel_path}: {downloaded / 1048576:.1f}/{total_bytes / 1048576:.1f} MB ({pct:.0f}%, {speed:.1f} MB/s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_log = now

    tmp_path.replace(out_path)


def _download_files_with_fallback(
    repo_id: str,
    dest_dir: Path,
    files: tuple[str, ...],
    *,
    source: str | None = None,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in files if not (dest_dir / f).exists()]
    if not missing:
        return dest_dir

    ordered_sources = _select_ordered_sources(repo_id, source)
    for rel_path in missing:
        out_path = dest_dir / rel_path
        last_err: Exception | None = None
        for src in ordered_sources:
            try:
                _download_single_file(src, repo_id, rel_path, out_path)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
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
) -> Path:
    """Return path to `alignment_tokenizer/tokenizer.json`, downloading it on demand if missing."""
    local_in_root = model_root / _ALIGNMENT_TOKENIZER_REL
    if local_in_root.exists():
        return local_in_root

    if preset is None:
        raise FileNotFoundError(f"Missing {_ALIGNMENT_TOKENIZER_REL} in local model directory: {model_root}")

    fallback_dir = Path.home() / ".cache" / "cohere-asr" / "models" / preset.repo_id.replace("/", "--")
    fallback_file = fallback_dir / _ALIGNMENT_TOKENIZER_REL
    if fallback_file.exists():
        return fallback_file

    _download_files_with_fallback(
        preset.repo_id,
        fallback_dir,
        (_ALIGNMENT_TOKENIZER_REL,),
        source=source,
    )
    return fallback_file


def resolve_model_dir(
    preset_or_path: str | ModelPreset,
    *,
    source: str | None = None,
) -> tuple[Path, ModelPreset | None]:
    """Resolve a preset name, ModelPreset, or local directory path to a local snapshot directory."""
    if isinstance(preset_or_path, ModelPreset):
        preset = preset_or_path
    else:
        p = Path(preset_or_path).expanduser()
        if _has_core_files(p):
            return p, None
        preset = get_preset(preset_or_path)

    # 1. Fast offline lookup in local Hugging Face hub cache
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{preset.repo_id.replace('/', '--')}"
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if _has_core_files(snap):
            return snap, preset
    snaps_dir = hub_dir / "snapshots"
    if snaps_dir.exists():
        for snap in sorted(snaps_dir.iterdir(), reverse=True):
            if _has_core_files(snap):
                return snap, preset

    # 2. Check standalone cache directory (~/.cache/cohere-asr/models/<repo>)
    local_dir = Path.home() / ".cache" / "cohere-asr" / "models" / preset.repo_id.replace("/", "--")
    if _has_core_files(local_dir):
        return local_dir, preset

    # 3. Download using built-in zero-dependency downloader with parallel speed probing & mirror fallback
    _download_files_with_fallback(preset.repo_id, local_dir, _ALL_DOWNLOAD_FILES, source=source)
    return local_dir, preset
