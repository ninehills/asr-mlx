"""Unified single-command CLI for Cohere Transcribe 2.0 (nano & 2.0) on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .alignment import SubtitleSegment, format_srt, format_timestamped_text, format_vtt
from .engine import CohereTranscribeEngine
from .mlx_model import QUANT_MODES
from .presets import PRESETS, VALID_SOURCE_MODES


def _serialize_segments(segments: list[SubtitleSegment], include_words: bool) -> list[dict]:
    out: list[dict] = []
    for seg in segments:
        item: dict = {"start": seg.start, "end": seg.end, "text": seg.text}
        if include_words and seg.words is not None:
            item["words"] = [{"word": w.word, "start": w.start, "end": w.end} for w in seg.words]
        out.append(item)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cohere-asr",
        description="Unified Apple MLX ASR engine for Cohere Transcribe 2.0 (nano & 2.0).",
    )
    p.add_argument(
        "audio",
        nargs="*",
        help="One or more audio file paths (wav/flac/mp3/m4a; resampled to 16kHz mono automatically).",
    )
    p.add_argument(
        "--preset",
        default="nano",
        help="Model preset (e.g. 'nano', 'nano-q8', '2.0', '2.0-bf16', '2.0-q8', '2.0-q8-q4', '2.0-q4') or local path (default: nano).",
    )
    p.add_argument(
        "--quant",
        choices=list(QUANT_MODES.keys()),
        default=None,
        help="Weight quantization mode: bf16, q8, q8-q6, q8-q4, or q4 (default: preset default).",
    )
    p.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. en, zh, ja, fr...) or 'auto' / omitted for automatic detection.",
    )
    p.add_argument(
        "--mode",
        choices=["verbatim", "clean"],
        default="verbatim",
        help="Transcript style: 'verbatim' (keeps disfluencies) or 'clean' (default: verbatim).",
    )
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens per chunk.")
    p.add_argument(
        "--format",
        choices=["text", "json", "srt", "vtt"],
        default=None,
        dest="output_format",
        help="Output format: 'text' (default), 'json' (includes sentence timestamps by default), 'srt', or 'vtt'.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Shorthand for --format json (emits structured JSON lines with sentence-level subtitle segments by default).",
    )
    p.add_argument(
        "--timestamps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable sentence-level subtitle timestamps (default: on for json/srt/vtt, off for text).",
    )
    p.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Also include 10ms word-level timestamps inside each JSON segment (implies --timestamps).",
    )
    p.add_argument(
        "--max-segment-chars",
        type=int,
        default=None,
        help="Max characters per subtitle segment before soft splitting (default: 28 for CJK, 84 for Latin).",
    )
    p.add_argument(
        "--max-segment-s",
        type=float,
        default=8.0,
        help="Max duration in seconds per subtitle segment before soft splitting (default: 8.0).",
    )
    p.add_argument(
        "--source",
        choices=list(VALID_SOURCE_MODES),
        default="auto",
        help="Model download source: 'auto' (parallel speed probe across HF / ModelScope / hf-mirror), 'huggingface', 'modelscope', or 'hf-mirror'.",
    )
    p.add_argument("--stats", action="store_true", help="Print latency and RTFx stats to stderr.")
    p.add_argument("--list-presets", action="store_true", help="List available model presets and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, preset in PRESETS.items():
            aliases = f" (aliases: {', '.join(preset.aliases)})" if preset.aliases else ""
            print(f"{name:10s} -> {preset.repo_id} [{preset.quant_mode}] | {preset.description}{aliases}")
        return 0

    if not args.audio:
        parser.print_help(sys.stderr)
        return 2

    fmt = args.output_format
    if args.as_json:
        if fmt is not None and fmt != "json":
            parser.error("--json cannot be combined with a different --format")
        fmt = "json"
    if fmt is None:
        fmt = "text"

    if fmt in ("srt", "vtt"):
        if args.timestamps is False:
            parser.error(f"--format {fmt} requires timestamps and cannot be combined with --no-timestamps")
        want_timestamps = True
    elif fmt == "json":
        want_timestamps = True if args.timestamps is None else bool(args.timestamps)
    else:
        want_timestamps = bool(args.timestamps)

    if args.word_timestamps:
        want_timestamps = True

    lang = None if (args.language is None or args.language.lower() == "auto") else args.language

    t_load = time.perf_counter()
    engine = CohereTranscribeEngine(
        preset=args.preset,
        quant_mode=args.quant,
        download_source=args.source,
    )
    load_s = time.perf_counter() - t_load

    total_audio_s = 0.0
    total_wall_s = 0.0
    total_chunks = 0
    max_chunks = 1

    for idx, path in enumerate(args.audio):
        res, dur_s = engine.transcribe_file(
            path,
            language=lang,
            transcript_mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            measure_stages=args.stats or fmt == "json",
            return_timestamps=want_timestamps,
            word_timestamps=args.word_timestamps,
            max_segment_chars=args.max_segment_chars,
            max_segment_s=args.max_segment_s,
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
                "mode": args.mode,
                "duration_s": round(dur_s, 3),
                "total_ms": round(res.total_ms, 2),
                "prep_ms": round(res.prep_ms, 2),
                "enc_ms": round(res.enc_ms, 2),
                "dec_ms": round(res.dec_ms, 2),
                "tokens": res.num_generated_tokens,
                "rtfx": round(rtfx, 2),
                "text": res.text,
            }
            if want_timestamps and res.segments is not None:
                row["align_ms"] = round(res.align_ms, 2)
                row["segments"] = _serialize_segments(res.segments, include_words=args.word_timestamps)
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
            if want_timestamps and res.segments is not None:
                rendered = format_timestamped_text(res.segments)
                if len(args.audio) > 1:
                    print(f"=== {path} ===\n{rendered}", flush=True)
                else:
                    print(rendered, flush=True)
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
