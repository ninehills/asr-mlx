"""Unified single-command CLI for Cohere Transcribe 2.0 & Qwen3-ASR on Apple Silicon (MLX)."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .alignment import SubtitleSegment, format_srt, format_vtt
from .engine import CohereTranscribeEngine
from .mlx_model import QUANT_MODES
from .presets import MODELS, PRESETS


def _serialize_segments(segments: list[SubtitleSegment]) -> list[dict]:
    return [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cohere-asr",
        description="Unified Apple MLX ASR engine for Cohere Transcribe 2.0 (nano & 2.0) and Qwen3-ASR (0.6B & 1.7B).",
    )
    p.add_argument(
        "audio",
        nargs="*",
        help="One or more audio file paths (wav/flac/mp3/m4a; resampled to 16kHz mono automatically).",
    )
    p.add_argument(
        "--preset",
        default=None,
        help="Curated (model, quant) preset (default: 2.0; see --list).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Model name (cohere-2.0, cohere-nano, qwen3-asr-1.7b, qwen3-asr-0.6b) or local directory path.",
    )
    p.add_argument(
        "--quant",
        choices=list(QUANT_MODES.keys()),
        default=None,
        help="Weight quantization mode: bf16, q8, q8-q6, q6, q8-q4, or q4 (default: preset/model default).",
    )
    p.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. en, zh, ja, fr...) or 'auto' / omitted for automatic detection.",
    )
    p.add_argument(
        "--format",
        choices=["text", "json", "srt", "vtt"],
        default=None,
        dest="output_format",
        help="Output format: 'text' (default), 'json' (with sentence subtitle timestamps), 'srt', or 'vtt'.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Shorthand for --format json (outputs JSON lines with sentence-level subtitle timestamps).",
    )
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens per chunk.")
    p.add_argument("--stats", action="store_true", help="Print latency and RTFx stats to stderr.")
    p.add_argument("--list", action="store_true", dest="list_models", help="List available models and presets and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print("Models (--model):")
        for name, spec in MODELS.items():
            print(f"  {name:16s} -> {spec.repo_id:38s} [default quant: {spec.default_quant}] | {spec.description}")
        print("\nBest Presets (--preset = model + quant):")
        for name, preset in PRESETS.items():
            print(f"  {name:20s} -> model={preset.model:15s} quant={preset.quant_mode:5s} | {preset.description}")
        return 0

    if not args.audio:
        parser.print_help(sys.stderr)
        return 2

    if args.preset is not None and args.model is not None:
        parser.error("--preset and --model are mutually exclusive; use --preset or --model [--quant].")

    fmt = args.output_format
    if args.as_json:
        if fmt is not None and fmt != "json":
            parser.error("--json cannot be combined with a different --format")
        fmt = "json"
    if fmt is None:
        fmt = "text"

    want_timestamps = fmt in ("json", "srt", "vtt")
    lang = None if (args.language is None or args.language.lower() == "auto") else args.language

    t_load = time.perf_counter()
    if args.model is not None:
        engine = CohereTranscribeEngine(model=args.model, quant_mode=args.quant)
    else:
        engine = CohereTranscribeEngine(preset=args.preset or "2.0", quant_mode=args.quant)
    load_s = time.perf_counter() - t_load

    total_audio_s = 0.0
    total_wall_s = 0.0
    total_chunks = 0
    max_chunks = 1

    for idx, path in enumerate(args.audio):
        res, dur_s = engine.transcribe_file(
            path,
            language=lang,
            max_new_tokens=args.max_new_tokens,
            measure_stages=args.stats or fmt == "json",
            return_timestamps=want_timestamps,
        )
        total_audio_s += dur_s
        total_wall_s += res.total_ms / 1e3
        total_chunks += res.num_chunks
        if res.num_chunks > max_chunks:
            max_chunks = res.num_chunks
        rtfx = dur_s / max(1e-9, res.total_ms / 1e3)

        if fmt == "json":
            row: dict = {
                "file": path,
                "preset": engine.preset_name,
                "quant": engine.quant_mode,
                "language": lang or "auto",
                "duration_s": round(dur_s, 3),
                "total_ms": round(res.total_ms, 2),
                "prep_ms": round(res.prep_ms, 2),
                "enc_ms": round(res.enc_ms, 2),
                "dec_ms": round(res.dec_ms, 2),
                "align_ms": round(res.align_ms, 2),
                "tokens": res.num_generated_tokens,
                "rtfx": round(rtfx, 2),
                "text": res.text,
                "segments": _serialize_segments(res.segments or []),
            }
            if res.num_chunks > 1:
                row["chunks"] = res.num_chunks
            print(json.dumps(row, ensure_ascii=False), flush=True)
        elif fmt == "srt":
            if len(args.audio) > 1 and idx > 0:
                print("", flush=True)
            print(format_srt(res.segments or []), flush=True)
        elif fmt == "vtt":
            if len(args.audio) > 1 and idx > 0:
                print("", flush=True)
            print(format_vtt(res.segments or []), flush=True)
        else:
            if len(args.audio) > 1:
                print(f"[{path}] {res.text}", flush=True)
            else:
                print(res.text, flush=True)

    if args.stats and fmt != "json":
        agg_rtfx = total_audio_s / max(1e-9, total_wall_s)
        chunks_str = f" chunks={total_chunks}" if max_chunks > 1 else ""
        print(
            f"[preset={engine.preset_name} quant={engine.quant_mode} load={load_s:.2f}s audio={total_audio_s:.2f}s "
            f"wall={total_wall_s:.3f}s rtfx={agg_rtfx:.1f}x{chunks_str}]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
