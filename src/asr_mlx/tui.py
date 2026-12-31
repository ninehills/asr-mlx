"""Zero-dependency terminal progress UI on stderr for asr-mlx."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
import unicodedata
from typing import TextIO

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _truncate_display(text: str, max_cols: int) -> str:
    if max_cols <= 0:
        return ""
    if _display_width(text) <= max_cols:
        return text
    if max_cols == 1:
        return "…"
    out: list[str] = []
    used = 0
    limit = max_cols - 1
    for ch in text:
        w = 0 if unicodedata.combining(ch) else (2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    out.append("…")
    return "".join(out)


def _pad_display(text: str, target_cols: int) -> str:
    trimmed = _truncate_display(text, target_cols)
    pad = max(0, target_cols - _display_width(trimmed))
    return trimmed + (" " * pad)


def format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    total_s = int(round(sec))
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_audio_len(seconds: float) -> str:
    if seconds >= 60.0:
        return f"{format_duration(seconds)} ({seconds:.1f}s)"
    return f"{seconds:.1f}s"


def format_bytes(num_bytes: float) -> str:
    val = float(max(0.0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.2f} {unit}" if unit == "GB" else (f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B")
        val /= 1024.0
    return f"{val:.2f} GB"


class ProgressUI:
    """Clean, zero-dependency ANSI progress TUI rendered strictly to stderr."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream: TextIO = stream if stream is not None else sys.stderr
        self.is_tty: bool = bool(getattr(self.stream, "isatty", lambda: False)())
        no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM", "") == "dumb"
        self.use_color: bool = self.is_tty and not no_color

        self._lock = threading.Lock()
        self._live_active = False
        self._live_label = ""
        self._live_detail = ""
        self._live_ratio: float | None = None
        self._live_start_t = 0.0
        self._spin_idx = 0
        self._last_render_t = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

        # Aggregate session stats
        self._load_s = 0.0
        self._active_gb = 0.0
        self._total_files = 0
        self._total_audio_s = 0.0
        self._total_infer_s = 0.0
        self._total_prep_s = 0.0
        self._total_enc_s = 0.0
        self._total_dec_s = 0.0
        self._total_align_s = 0.0
        self._total_tokens = 0
        self._total_chunks = 0
        self._total_segments = 0

    def _s(self, text: str, code: str) -> str:
        if not self.use_color:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def _cols(self) -> int:
        try:
            cols = shutil.get_terminal_size((88, 24)).columns
        except OSError:
            cols = 88
        return max(56, min(cols, 110))

    def _start_spinner_thread(self) -> None:
        if not self.is_tty or self._thread is not None:
            return
        self._stop_event.clear()
        self._stream_write("\x1b[?25l")
        t = threading.Thread(target=self._spin_loop, name="asr-mlx-tui", daemon=True)
        self._thread = t
        t.start()

    def _spin_loop(self) -> None:
        while not self._stop_event.wait(0.08):
            with self._lock:
                if self._live_active:
                    self._spin_idx = (self._spin_idx + 1) % len(_SPINNER_FRAMES)
                    self._render_live_locked()

    def _stream_write(self, data: str) -> None:
        try:
            self.stream.write(data)
            self.stream.flush()
        except OSError:
            pass

    def _clear_live_locked(self) -> None:
        if self.is_tty and self._live_active:
            self._stream_write("\r\x1b[2K")
        self._live_active = False

    def _render_bar(self, ratio: float, width: int) -> str:
        r = max(0.0, min(1.0, ratio))
        filled_exact = r * width
        full = int(filled_exact)
        rem = filled_exact - full
        if full >= width:
            bar_filled = "━" * width
            bar_rest = ""
        elif rem >= 0.5:
            bar_filled = ("━" * full) + "╸"
            bar_rest = "─" * (width - full - 1)
        else:
            bar_filled = "━" * full
            bar_rest = "─" * (width - full)
        return self._s(bar_filled, "36") + self._s(bar_rest, "90")

    def _render_live_locked(self) -> None:
        if not self.is_tty:
            return
        cols = self._cols()
        spinner = self._s(_SPINNER_FRAMES[self._spin_idx], "1;36")
        label = self._s(f"{self._live_label:<8s}", "1;37")
        elapsed = time.perf_counter() - self._live_start_t
        el_txt = self._s(f"{elapsed:4.1f}s", "90")

        prefix_plain_w = 2 + 1 + 1 + 8 + 1  # "  ⠋ label    "
        suffix_plain_w = 2 + 5  # "  12.3s"
        avail = max(20, cols - prefix_plain_w - suffix_plain_w)

        if self._live_ratio is not None:
            bar_w = min(16, max(10, avail // 4))
            pct_str = f"{self._live_ratio * 100.0:5.1f}%"
            detail_budget = max(0, avail - bar_w - 1 - len(pct_str) - 2)
            detail = _truncate_display(self._live_detail, detail_budget) if detail_budget > 4 else ""
            bar = self._render_bar(self._live_ratio, bar_w)
            pct = self._s(pct_str, "1;36")
            mid = f"{bar} {pct}" + (f"  {self._s(detail, '37')}" if detail else "")
        else:
            detail = _truncate_display(self._live_detail, avail)
            mid = self._s(detail, "37")

        line = f"\r\x1b[2K  {spinner} {label} {mid}  {el_txt}"
        self._stream_write(line)
        self._last_render_t = time.perf_counter()

    def _set_live(self, label: str, detail: str, *, ratio: float | None = None, reset_timer: bool = False) -> None:
        now = time.perf_counter()
        with self._lock:
            was_active = self._live_active
            self._live_active = True
            self._live_label = label
            self._live_detail = detail
            self._live_ratio = ratio
            if reset_timer or not was_active:
                self._live_start_t = now
            if self.is_tty and (reset_timer or not was_active or (now - self._last_render_t) >= 0.05):
                self._render_live_locked()

    def _finish_live(self, label: str, detail: str, *, ok: bool = True) -> None:
        with self._lock:
            self._clear_live_locked()
            if self.is_tty:
                icon = self._s("✓", "1;32") if ok else self._s("!", "1;33")
                lbl = self._s(f"{label:<8s}", "32" if ok else "33")
                max_det = max(20, self._cols() - 14)
                det = _truncate_display(detail, max_det)
                self._stream_write(f"  {icon} {lbl} {self._s(det, '37')}\n")
            else:
                tag = "ok" if ok else "warn"
                self._stream_write(f"  [{tag}] {label:<8s} {detail}\n")

    def start_session(self, target_desc: str, quant_hint: str | None, files: list[str], output_fmt: str) -> None:
        self._start_spinner_thread()
        n_files = len(files)
        first_name = os.path.basename(files[0]) if files else ""
        input_desc = first_name if n_files == 1 else f"{n_files} files ({first_name} …)"
        meta_parts = [target_desc]
        if quant_hint:
            meta_parts.append(quant_hint)
        meta_parts.append(f"format={output_fmt}")
        meta_str = " · ".join(meta_parts)

        with self._lock:
            if self.is_tty:
                box_w = min(self._cols(), 86)
                inner_w = box_w - 2
                title = " asr-mlx "
                rule_len = max(2, inner_w - len(title) - 1)
                top = self._s("╭─", "90") + self._s(title, "1;36") + self._s("─" * rule_len + "╮", "90")
                bot = self._s("╰" + ("─" * inner_w) + "╯", "90")
                row1_body = _pad_display(meta_str, inner_w - 11)
                row2_body = _pad_display(input_desc, inner_w - 11)
                r1 = (
                    self._s("│", "90")
                    + "  "
                    + self._s("model ", "90")
                    + "  "
                    + self._s(row1_body, "1;37")
                    + " "
                    + self._s("│", "90")
                )
                r2 = (
                    self._s("│", "90")
                    + "  "
                    + self._s("input ", "90")
                    + "  "
                    + self._s(row2_body, "37")
                    + " "
                    + self._s("│", "90")
                )
                self._stream_write(f"{top}\n{r1}\n{r2}\n{bot}\n")
            else:
                self._stream_write(f"[asr-mlx] {meta_str} | {input_desc}\n")

    # ---- Download & mirror probing ----
    def on_probe_start(self, repo_id: str) -> None:
        self._set_live("mirror", f"probing fastest mirror for {repo_id}…", ratio=None, reset_timer=True)

    def on_probe_done(self, chosen: str, summary_parts: list[str]) -> None:
        detail = f"{chosen}  ({', '.join(summary_parts)})"
        self._finish_live("mirror", detail, ok=True)

    def on_download_start(self, source: str, rel_path: str, total_bytes: int) -> None:
        size_txt = format_bytes(total_bytes) if total_bytes > 0 else "…"
        self._set_live("download", f"{rel_path} · {size_txt} ({source})", ratio=0.0 if total_bytes > 0 else None, reset_timer=True)

    def on_download_progress(self, rel_path: str, downloaded: int, total_bytes: int, speed_mbps: float) -> None:
        if total_bytes > 0:
            ratio = min(1.0, downloaded / total_bytes)
            rem_s = max(0.0, (total_bytes - downloaded) / max(speed_mbps * 1048576.0, 1.0))
            detail = f"{rel_path} · {format_bytes(downloaded)}/{format_bytes(total_bytes)} · {speed_mbps:.1f} MB/s · ETA {format_duration(rem_s)}"
            self._set_live("download", detail, ratio=ratio, reset_timer=False)
        else:
            detail = f"{rel_path} · {format_bytes(downloaded)} · {speed_mbps:.1f} MB/s"
            self._set_live("download", detail, ratio=None, reset_timer=False)

    def on_download_done(self, source: str, rel_path: str, total_bytes: int, elapsed_s: float) -> None:
        speed = (total_bytes / 1048576.0) / max(elapsed_s, 1e-6)
        detail = f"{rel_path} · {format_bytes(total_bytes)} in {elapsed_s:.1f}s ({speed:.1f} MB/s via {source})"
        self._finish_live("download", detail, ok=True)

    def on_download_warn(self, source: str, rel_path: str, error: str) -> None:
        self._finish_live("download", f"{source} failed on {rel_path} ({error}); falling back…", ok=False)

    # ---- Model loading ----
    def on_load_start(self, label: str) -> None:
        self._set_live("model", f"loading {label}…", ratio=None, reset_timer=True)

    def on_quantize_start(self, quant_mode: str) -> None:
        self._set_live("model", f"first-time quantizing weights ({quant_mode}) & caching…", ratio=None, reset_timer=False)

    def on_load_done(self, preset_name: str, quant_mode: str, load_s: float, active_gb: float) -> None:
        self._load_s = load_s
        self._active_gb = active_gb
        detail = f"{preset_name} [{quant_mode}] ready · {load_s:.2f}s · {active_gb:.2f} GB RAM"
        self._finish_live("model", detail, ok=True)

    # ---- Per-file audio decode & inference ----
    def on_file_start(self, idx: int, total_files: int, path: str) -> None:
        name = os.path.basename(path)
        tag = f"[{idx + 1}/{total_files}] " if total_files > 1 else ""
        self._set_live("audio", f"{tag}decoding {name}…", ratio=None, reset_timer=True)

    def on_audio_decoded(self, path: str, duration_s: float, n_chunks: int, n_batches: int) -> None:
        name = os.path.basename(path)
        dur_txt = _format_audio_len(duration_s)
        if n_chunks > 1:
            detail = f"{name} · {dur_txt} · {n_chunks} chunks · {n_batches} batch{'es' if n_batches > 1 else ''}"
        else:
            detail = f"{name} · {dur_txt}"
        self._finish_live("audio", detail, ok=True)

    def on_infer_stage(self, detail: str, ratio: float | None = None, *, reset_timer: bool = False) -> None:
        self._set_live("infer", detail, ratio=ratio, reset_timer=reset_timer)

    def on_file_done(
        self,
        duration_s: float,
        wall_s: float,
        tokens: int,
        n_chunks: int,
        n_segments: int | None,
        *,
        prep_ms: float = 0.0,
        enc_ms: float = 0.0,
        dec_ms: float = 0.0,
        align_ms: float = 0.0,
    ) -> None:
        self._total_files += 1
        self._total_audio_s += duration_s
        self._total_infer_s += wall_s
        self._total_prep_s += prep_ms / 1e3
        self._total_enc_s += enc_ms / 1e3
        self._total_dec_s += dec_ms / 1e3
        self._total_align_s += align_ms / 1e3
        self._total_tokens += tokens
        self._total_chunks += n_chunks
        if n_segments is not None:
            self._total_segments += n_segments

        rtfx = duration_s / max(wall_s, 1e-9)
        dec_s = dec_ms / 1e3
        tok_s = tokens / max(dec_s if dec_s > 0 else wall_s, 1e-9)
        parts = [
            f"{format_duration(duration_s)} in {wall_s:.2f}s",
            f"{rtfx:.1f}x RTFx",
            f"{tokens} tok ({tok_s:.0f} tok/s)",
        ]
        if n_chunks > 1:
            parts.append(f"{n_chunks} chunks")
        if n_segments is not None and n_segments > 0:
            parts.append(f"{n_segments} segs")
        self._finish_live("infer", " · ".join(parts), ok=True)

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
            self._thread = None

        with self._lock:
            self._clear_live_locked()
            if self._total_files > 0:
                agg_rtfx = self._total_audio_s / max(self._total_infer_s, 1e-9)
                dec_tok_s = self._total_tokens / max(
                    self._total_dec_s if self._total_dec_s > 0 else self._total_infer_s, 1e-9
                )
                e2e_tok_s = self._total_tokens / max(self._total_infer_s, 1e-9)

                perf_line = (
                    f"{agg_rtfx:.1f}x RTFx · {dec_tok_s:.0f} tok/s decode ({e2e_tok_s:.0f} tok/s e2e) · "
                    f"{self._total_tokens} tok"
                )
                stage_parts = [f"load {self._load_s:.2f}s"]
                if self._total_prep_s > 0 or self._total_enc_s > 0 or self._total_dec_s > 0:
                    stage_parts.append(f"prep {self._total_prep_s:.2f}s")
                    stage_parts.append(f"enc {self._total_enc_s:.2f}s")
                    stage_parts.append(f"dec {self._total_dec_s:.2f}s")
                else:
                    stage_parts.append(f"infer {self._total_infer_s:.2f}s")
                if self._total_align_s > 0:
                    stage_parts.append(f"align {self._total_align_s:.2f}s")
                if self._active_gb > 0:
                    stage_parts.append(f"mem {self._active_gb:.2f} GB")
                stage_line = " · ".join(stage_parts)

                meta_parts = [
                    f"{self._total_files} file{'s' if self._total_files > 1 else ''}",
                    f"audio {_format_audio_len(self._total_audio_s)}",
                    f"wall {self._total_infer_s:.2f}s",
                ]
                if self._total_chunks > self._total_files:
                    meta_parts.append(f"{self._total_chunks} chunks")
                if self._total_segments > 0:
                    meta_parts.append(f"{self._total_segments} segments")
                meta_line = " · ".join(meta_parts)

                if self.is_tty:
                    box_w = min(self._cols(), 86)
                    inner_w = box_w - 2
                    title = " summary "
                    rule_len = max(2, inner_w - len(title) - 1)
                    top = self._s("╭─", "90") + self._s(title, "1;32") + self._s("─" * rule_len + "╮", "90")
                    bot = self._s("╰" + ("─" * inner_w) + "╯", "90")
                    val_w = inner_w - 11
                    r1 = (
                        self._s("│", "90")
                        + "  "
                        + self._s("speed ", "90")
                        + "  "
                        + self._s(_pad_display(perf_line, val_w), "1;36")
                        + " "
                        + self._s("│", "90")
                    )
                    r2 = (
                        self._s("│", "90")
                        + "  "
                        + self._s("stages", "90")
                        + "  "
                        + self._s(_pad_display(stage_line, val_w), "37")
                        + " "
                        + self._s("│", "90")
                    )
                    r3 = (
                        self._s("│", "90")
                        + "  "
                        + self._s("total ", "90")
                        + "  "
                        + self._s(_pad_display(meta_line, val_w), "37")
                        + " "
                        + self._s("│", "90")
                    )
                    self._stream_write(f"{top}\n{r1}\n{r2}\n{r3}\n{bot}\n")
                else:
                    self._stream_write(f"  [summary] {perf_line} | {stage_line} | {meta_line}\n")
            if self.is_tty:
                self._stream_write("\x1b[?25h")

    def __enter__(self) -> "ProgressUI":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish()
