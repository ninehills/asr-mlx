"""Pure-NumPy CTC forced alignment, 10ms word-boundary DP refinement, and subtitle sentence segmentation."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import numpy as np

from .tokenizer import AlignmentTokenizer

_NO_SPACE_LANGS = {"zh", "ja"}
_CLOSING_TRAILERS = frozenset("\"')]}”’）】》」』›»")
_HARD_SENT_END = frozenset("。！？!?")
_SOFT_CLAUSE_END = frozenset("，；：、,;:—–")
_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
        "u.n.",
        "inc.",
        "ltd.",
        "co.",
        "corp.",
        "no.",
        "vol.",
        "fig.",
        "al.",
    }
)


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass
class SubtitleSegment:
    start: float
    end: float
    text: str
    words: list[WordTimestamp] | None = None


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def is_cjk_script(text: str) -> bool:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return bool(letters) and (2 * sum(is_cjk_char(ch) for ch in letters) > len(letters))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _log_sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    return -np.logaddexp(0.0, -x)


def ctc_forced_align(
    log_probs: np.ndarray,
    labels: list[int],
    blank_id: int,
) -> list[tuple[int, int]] | None:
    """Pure-NumPy Viterbi CTC forced alignment returning (start_frame, end_frame) per label.

    End frame is exclusive, matching `torchaudio.functional.forced_align` + `merge_tokens`.
    """
    n_frames = int(log_probs.shape[0])
    n_labels = len(labels)
    if n_labels == 0:
        return []
    repeats = sum(1 for a, b in zip(labels, labels[1:]) if a == b)
    if n_frames < n_labels + repeats:
        return None

    n_states = 2 * n_labels + 1
    ext = np.full(n_states, blank_id, dtype=np.int32)
    ext[1::2] = labels

    emit = np.asarray(log_probs[:, ext], dtype=np.float64)
    can_skip = np.zeros(n_states, dtype=bool)
    for s in range(2, n_states):
        if ext[s] != blank_id and ext[s] != ext[s - 2]:
            can_skip[s] = True

    neg_inf = -1e30
    prev = np.full(n_states, neg_inf, dtype=np.float64)
    prev[0] = emit[0, 0]
    prev[1] = emit[0, 1]

    backptr = np.zeros((n_frames, n_states), dtype=np.int8)
    skip_idx = np.flatnonzero(can_skip)

    for t in range(1, n_frames):
        curr = prev.copy()
        bp = np.zeros(n_states, dtype=np.int8)

        # Transition from s - 1
        cand1 = prev[:-1]
        better1 = cand1 > curr[1:]
        curr[1:] = np.where(better1, cand1, curr[1:])
        bp[1:] = np.where(better1, 1, bp[1:])

        # Transition from s - 2 (allowed only on distinct non-blank labels)
        if skip_idx.size > 0:
            cand2 = prev[skip_idx - 2]
            better2 = cand2 > curr[skip_idx]
            curr[skip_idx] = np.where(better2, cand2, curr[skip_idx])
            bp[skip_idx] = np.where(better2, 2, bp[skip_idx])

        prev = curr + emit[t]
        backptr[t] = bp

    end_state = n_states - 1 if prev[n_states - 1] >= prev[n_states - 2] else n_states - 2
    if prev[end_state] <= neg_inf * 0.5:
        return None

    path = np.empty(n_frames, dtype=np.int32)
    s = end_state
    for t in range(n_frames - 1, -1, -1):
        path[t] = s
        s -= int(backptr[t, s])

    spans: list[tuple[int, int]] = [(-1, -1)] * n_labels
    for t in range(n_frames):
        st = int(path[t])
        if st & 1:
            lbl_idx = st >> 1
            cur_s, _ = spans[lbl_idx]
            if cur_s < 0:
                spans[lbl_idx] = (t, t + 1)
            else:
                spans[lbl_idx] = (cur_s, t + 1)

    if any(s_f < 0 for s_f, _ in spans):
        return None
    return spans


def place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """Dynamic program refining CTC word anchors to 10ms spectrogram frames via boundary head scores."""
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start: int = 0
    previous_values: np.ndarray | None = None
    previous_best: np.ndarray | None = None
    previous_best_index: np.ndarray | None = None
    backpointers: list[tuple[int, np.ndarray] | None] = []

    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[low : high + 1] - penalty * np.abs(
            positions - anchor
        )
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, previous_start + len(previous_values) - 1) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)  # type: ignore[index]
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((previous_start, np.where(reachable, previous_best_index[latest], 0)))  # type: ignore[index]
        if float(values.max()) < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    position = previous_start + int(np.argmax(previous_values))  # type: ignore[arg-type]
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        bp = backpointers[boundary]
        assert bp is not None
        start_idx, idx_arr = bp
        position = start_idx + int(idx_arr[position - window_start])
        window_start = start_idx
        path.append(position)
    path.reverse()
    return [(path[2 * w], path[2 * w + 1]) for w in range(len(anchors))]


@dataclass
class _AlignedUnit:
    text: str
    start: float
    end: float
    no_space: bool


def _is_latin_or_digit_piece(piece: str) -> bool:
    if not piece or any(ch.isspace() for ch in piece):
        return False
    has_alnum = False
    for ch in piece:
        if is_cjk_char(ch):
            return False
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "N")):
            has_alnum = True
        elif ch not in ("'", "-", ".", "_"):
            return False
    return has_alnum


def _coalesce_cjk_mixed_pieces(pieces: list[str]) -> list[str]:
    """In CJK mode, merge consecutive non-space Latin/digit subword pieces (e.g. 'W'+'ork' -> 'Work')."""
    merged: list[str] = []
    for p in pieces:
        if not p:
            continue
        if merged and not p[0].isspace() and _is_latin_or_digit_piece(merged[-1]) and _is_latin_or_digit_piece(p):
            merged[-1] = merged[-1] + p
        else:
            merged.append(p)
    return merged


def _build_units_for_chunk(
    text: str,
    pieces: list[str] | None,
    no_space: bool,
    align_tokenizer: AlignmentTokenizer,
) -> list[tuple[str, list[int]]]:
    """Split chunk text into ordered surface units and attach punctuation-only tokens to neighbors."""
    raw_tokens: list[str]
    if no_space and pieces:
        raw_tokens = _coalesce_cjk_mixed_pieces([p for p in pieces if p])
    elif no_space:
        raw_tokens = _coalesce_cjk_mixed_pieces(list(text.strip()))
    else:
        raw_tokens = [w for w in text.strip().split() if w]

    if not raw_tokens:
        return []

    units: list[tuple[str, list[int]]] = []
    leading_punct = ""
    for tok in raw_tokens:
        labels = align_tokenizer.encode_word(tok)
        if not labels:
            if units:
                prev_text, prev_labels = units[-1]
                sep = "" if no_space or tok[0] in _CLOSING_TRAILERS or tok[0] in _HARD_SENT_END or tok[0] in _SOFT_CLAUSE_END or tok[0] == "." else " "
                units[-1] = (prev_text + sep + tok, prev_labels)
            else:
                leading_punct += tok
        else:
            surf = (leading_punct + tok) if leading_punct else tok
            leading_punct = ""
            units.append((surf, labels))

    if leading_punct and units:
        prev_text, prev_labels = units[-1]
        units[-1] = (prev_text + leading_punct, prev_labels)
    return units


def align_chunk_words(
    *,
    text: str,
    pieces: list[str] | None,
    language: str | None,
    word_timestamp_logits: np.ndarray,
    word_boundary_logits: np.ndarray | None,
    valid_mel_frames: int,
    align_tokenizer: AlignmentTokenizer,
    chunk_offset_s: float,
    chunk_duration_s: float,
    subsampling_factor: int = 8,
    hop_duration_s: float = 0.01,
    boundary_window_frames: int = 48,
    boundary_penalty: float = 0.05,
    boundary_min_duration_frames: int = 6,
) -> tuple[list[_AlignedUnit], bool]:
    """Align a single decoded audio chunk to 10ms word-level timestamps.

    Returns (aligned_units, no_space). Falls back cleanly to a single chunk-span unit if CTC alignment fails.
    """
    clean_text = text.strip()
    no_space = (language in _NO_SPACE_LANGS) or (language is None and is_cjk_script(clean_text))
    if not clean_text:
        return [], no_space

    units = _build_units_for_chunk(clean_text, pieces, no_space, align_tokenizer)
    labels = [lbl for _, unit_labels in units for lbl in unit_labels]
    if not labels:
        return [
            _AlignedUnit(
                text=clean_text,
                start=chunk_offset_s,
                end=chunk_offset_s + chunk_duration_s,
                no_space=no_space,
            )
        ], no_space

    num_enc_frames = int(word_timestamp_logits.shape[0])
    repeats = sum(1 for a, b in zip(labels, labels[1:]) if a == b)
    split = next((parts for parts in (1, 2) if num_enc_frames * parts >= len(labels) + repeats), None)
    if split is None:
        return [
            _AlignedUnit(
                text=clean_text,
                start=chunk_offset_s,
                end=chunk_offset_s + chunk_duration_s,
                no_space=no_space,
            )
        ], no_space

    log_probs = _log_softmax(word_timestamp_logits)
    if split > 1:
        log_probs = np.repeat(log_probs, split, axis=0)

    label_spans_enc = ctc_forced_align(log_probs, labels, blank_id=align_tokenizer.blank_id)
    if label_spans_enc is None:
        return [
            _AlignedUnit(
                text=clean_text,
                start=chunk_offset_s,
                end=chunk_offset_s + chunk_duration_s,
                no_space=no_space,
            )
        ], no_space

    step = subsampling_factor // split
    label_spans = [(s * step, e * step) for s, e in label_spans_enc]

    word_spans: list[tuple[str, int, int]] = []
    cursor = 0
    for surf, unit_labels in units:
        n_l = len(unit_labels)
        w_start = label_spans[cursor][0]
        w_end = label_spans[cursor + n_l - 1][1]
        cursor += n_l
        word_spans.append((surf, w_start, w_end))

    max_end_s = chunk_offset_s + min(chunk_duration_s, valid_mel_frames * hop_duration_s)
    timed_pairs: list[tuple[float, float]] | None = None

    if word_boundary_logits is not None and valid_mel_frames > 0:
        wb = word_boundary_logits[:valid_mel_frames]
        scores = _log_sigmoid(wb)
        scores = np.concatenate([scores, scores[-1:]], axis=0)
        refined = place_word_boundaries(
            scores[:, 0],
            scores[:, 1],
            [(float(s), float(e)) for _, s, e in word_spans],
            window=float(boundary_window_frames),
            penalty=float(boundary_penalty),
            min_duration=int(boundary_min_duration_frames),
        )
        if refined is not None:
            timed_pairs = [
                (
                    chunk_offset_s + s_f * hop_duration_s,
                    min(chunk_offset_s + e_f * hop_duration_s, max_end_s),
                )
                for s_f, e_f in refined
            ]

    if timed_pairs is None:
        timed_pairs = [
            (
                chunk_offset_s + s_f * hop_duration_s,
                min(chunk_offset_s + min(e_f, valid_mel_frames) * hop_duration_s, max_end_s),
            )
            for _, s_f, e_f in word_spans
        ]

    out: list[_AlignedUnit] = []
    for (surf, _, _), (st, ed) in zip(word_spans, timed_pairs):
        ed = max(st, ed)
        out.append(_AlignedUnit(text=surf, start=st, end=ed, no_space=no_space))
    return out, no_space


def _strip_closing_trailers(token: str) -> str:
    i = len(token)
    while i > 0 and token[i - 1] in _CLOSING_TRAILERS:
        i -= 1
    return token[:i]


def _is_hard_sentence_end(token: str) -> bool:
    core = _strip_closing_trailers(token.strip())
    if not core:
        return False
    if core.endswith("...") or core.endswith("……"):
        return True
    last = core[-1]
    if last in _HARD_SENT_END:
        return True
    if last == ".":
        low = core.lower()
        if low in _ABBREVIATIONS:
            return False
        # Single-letter initial like "A." or "J."
        if len(core) == 2 and core[0].isalpha():
            return False
        # Dotted acronym like "U.S." / "Ph.D."
        if core.count(".") >= 2 and len(core) <= 6:
            return False
        return True
    return False


def _is_soft_clause_end(token: str) -> bool:
    core = _strip_closing_trailers(token.strip())
    if not core:
        return False
    return core[-1] in _SOFT_CLAUSE_END


def _join_units_text(units: list[_AlignedUnit], no_space: bool) -> str:
    if not units:
        return ""
    if no_space:
        return "".join(u.text for u in units).strip()
    return " ".join(u.text for u in units).strip()


def _split_long_sentence(
    units: list[_AlignedUnit],
    no_space: bool,
    max_chars: int,
    max_segment_s: float,
) -> list[list[_AlignedUnit]]:
    """Recursively split an overly long sentence at clause punctuation or longest internal pause."""
    if len(units) <= 1:
        return [units]

    full_text = _join_units_text(units, no_space)
    dur_s = units[-1].end - units[0].start
    if len(full_text) <= max_chars and dur_s <= max_segment_s:
        return [units]

    n = len(units)
    # Keep at least ~20% on each side (minimum 1 unit) to avoid tiny orphan fragments
    min_side = max(1, min(n // 2, 2 if no_space else 3))
    if n <= 2 * min_side:
        min_side = 1

    # Compute cumulative char lengths for balance scoring
    cum_chars: list[int] = [0] * (n + 1)
    sep_len = 0 if no_space else 1
    for i, u in enumerate(units):
        cum_chars[i + 1] = cum_chars[i] + len(u.text) + (sep_len if i > 0 else 0)
    total_chars = max(1, cum_chars[n])
    half_chars = 0.5 * total_chars

    best_idx = -1
    best_score = -1e18
    for split_after in range(min_side - 1, n - min_side):
        gap = max(0.0, units[split_after + 1].start - units[split_after].end)
        is_soft = _is_soft_clause_end(units[split_after].text)
        balance = 1.0 - abs(cum_chars[split_after + 1] - half_chars) / half_chars

        score = balance * 1.5
        if is_soft:
            score += 4.0
        if gap >= 0.35:
            score += 3.5 + min(gap, 1.0) * 2.0
        elif gap >= 0.18:
            score += 1.5 + gap * 2.0

        # Penalize splits that leave one half still way too short (< 25% of target)
        left_len = cum_chars[split_after + 1]
        right_len = total_chars - left_len
        if min(left_len, right_len) < max(4, max_chars * 0.2):
            score -= 2.5

        if score > best_score:
            best_score = score
            best_idx = split_after + 1

    if best_idx <= 0 or best_idx >= n:
        best_idx = n // 2

    left = units[:best_idx]
    right = units[best_idx:]
    return _split_long_sentence(left, no_space, max_chars, max_segment_s) + _split_long_sentence(
        right, no_space, max_chars, max_segment_s
    )


def segment_words_into_subtitles(
    units: list[_AlignedUnit],
    *,
    no_space: bool,
    include_words: bool,
    max_segment_chars: int | None,
    max_segment_s: float,
    pause_split_s: float,
) -> list[SubtitleSegment]:
    """Group aligned word units into natural sentence-level subtitle segments."""
    if not units:
        return []

    eff_max_chars = max_segment_chars if max_segment_chars is not None else (28 if no_space else 84)

    # Pass 1: Split on hard sentence punctuation and long inter-word pauses
    sentences: list[list[_AlignedUnit]] = []
    cur: list[_AlignedUnit] = []
    for i, u in enumerate(units):
        if cur:
            gap = u.start - cur[-1].end
            if gap >= pause_split_s:
                sentences.append(cur)
                cur = []
        cur.append(u)
        if _is_hard_sentence_end(u.text):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)

    # Pass 2: Split any overly long sentence into readable subtitle lines
    refined: list[list[_AlignedUnit]] = []
    for sent in sentences:
        refined.extend(_split_long_sentence(sent, no_space, eff_max_chars, max_segment_s))

    # Pass 3: Emit rounded, monotonic SubtitleSegments
    segments: list[SubtitleSegment] = []
    prev_end = 0.0
    for grp in refined:
        text = _join_units_text(grp, no_space)
        if not text:
            continue
        start = round(max(prev_end, grp[0].start), 2)
        end = round(max(start, grp[-1].end), 2)
        prev_end = end
        words_out: list[WordTimestamp] | None = None
        if include_words:
            words_out = [
                WordTimestamp(
                    word=u.text.strip(),
                    start=round(u.start, 2),
                    end=round(max(u.start, u.end), 2),
                )
                for u in grp
                if u.text.strip()
            ]
        segments.append(SubtitleSegment(start=start, end=end, text=text, words=words_out))

    return segments


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _fmt_short_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100.0)))
    h = cs_total // 360_000
    m = (cs_total % 360_000) // 6_000
    s = (cs_total % 6_000) // 100
    cs = cs_total % 100
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{cs:02d}"
    return f"{m:02d}:{s:02d}.{cs:02d}"


def format_srt(segments: list[SubtitleSegment]) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(segments, 1):
        blocks.append(f"{idx}\n{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(seg.end)}\n{seg.text}")
    return "\n\n".join(blocks)


def format_vtt(segments: list[SubtitleSegment]) -> str:
    blocks = ["WEBVTT"]
    for seg in segments:
        blocks.append(f"{_fmt_vtt_time(seg.start)} --> {_fmt_vtt_time(seg.end)}\n{seg.text}")
    return "\n\n".join(blocks)


def format_timestamped_text(segments: list[SubtitleSegment]) -> str:
    return "\n".join(f"[{_fmt_short_time(seg.start)} -> {_fmt_short_time(seg.end)}] {seg.text}" for seg in segments)
