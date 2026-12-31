"""Zero-dependency pure-Python Qwen2/Qwen3 byte-level BPE tokenizer and ASR output parser."""

from __future__ import annotations

import json
import re
from pathlib import Path

LANGUAGE_CODE_TO_NAME: dict[str, str] = {
    "ar": "Arabic",
    "yue": "Cantonese",
    "zh": "Chinese",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "fil": "Filipino",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "el": "Greek",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "fa": "Persian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "es": "Spanish",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
}

_NAME_LOOKUP: dict[str, str] = {v.lower(): v for v in LANGUAGE_CODE_TO_NAME.values()}


def normalize_qwen_language(language: str | None) -> str | None:
    if language is None:
        return None
    s = language.strip()
    if not s or s.lower() == "auto":
        return None
    low = s.lower()
    if low in LANGUAGE_CODE_TO_NAME:
        return LANGUAGE_CODE_TO_NAME[low]
    if low in _NAME_LOOKUP:
        return _NAME_LOOKUP[low]
    raise ValueError(
        f"Unsupported Qwen3-ASR language {language!r}. "
        f"Supported codes: {', '.join(sorted(LANGUAGE_CODE_TO_NAME.keys()))}"
    )


def _bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 byte-to-unicode mapping used by Qwen2/Qwen3 BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]+|\s+")


class Qwen3ASRTokenizer:
    """Minimal zero-dependency Qwen2/Qwen3 byte-level BPE tokenizer reading vocab.json + merges.txt."""

    def __init__(self, model_dir: str | Path) -> None:
        root = Path(model_dir)
        vocab: dict[str, int] = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        tok_cfg = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))

        self._tok2id: dict[str, int] = {k: int(v) for k, v in vocab.items()}
        self._special_ids: set[int] = set()
        self._special_tokens: dict[str, int] = {}

        for tid_str, entry in tok_cfg.get("added_tokens_decoder", {}).items():
            tid = int(tid_str)
            content = entry["content"]
            self._tok2id[content] = tid
            self._special_tokens[content] = tid
            if entry.get("special", False):
                self._special_ids.add(tid)

        max_id = max(self._tok2id.values(), default=-1)
        id2tok = [""] * (max_id + 1)
        for tok, tid in self._tok2id.items():
            id2tok[tid] = tok
        self._id2tok = id2tok

        # Load BPE merges lazily only if encode_text is called (common prompt phrases are tiny)
        self._merges_path = root / "merges.txt"
        self._merge_rank: dict[tuple[str, str], int] | None = None
        self._bpe_cache: dict[str, list[int]] = {}

        # Standard special IDs for Qwen3-ASR
        self.im_start_id = self._tok2id["<|im_start|>"]
        self.im_end_id = self._tok2id["<|im_end|>"]
        self.endoftext_id = self._tok2id["<|endoftext|>"]
        self.audio_start_id = self._tok2id["<|audio_start|>"]
        self.audio_end_id = self._tok2id["<|audio_end|>"]
        self.audio_pad_id = self._tok2id["<|audio_pad|>"]
        self.asr_text_id = self._tok2id["<asr_text>"]

        # Precompute fixed ChatML text pieces using exact token IDs
        self._prefix_ids = [
            self.im_start_id,
            *self.encode_plain("system\n"),
            self.im_end_id,
            *self.encode_plain("\n"),
            self.im_start_id,
            *self.encode_plain("user\n"),
            self.audio_start_id,
        ]
        self._suffix_base_ids = [
            self.audio_end_id,
            self.im_end_id,
            *self.encode_plain("\n"),
            self.im_start_id,
            *self.encode_plain("assistant\n"),
        ]
        self._lang_suffix_cache: dict[str | None, list[int]] = {None: list(self._suffix_base_ids)}

    def _ensure_merges(self) -> dict[tuple[str, str], int]:
        if self._merge_rank is None:
            ranks: dict[tuple[str, str], int] = {}
            rank = 0
            with open(self._merges_path, encoding="utf-8") as fp:
                for line in fp:
                    line = line.rstrip("\n")
                    if not line or line.startswith("#"):
                        continue
                    a, b = line.split(" ", 1)
                    ranks[(a, b)] = rank
                    rank += 1
            self._merge_rank = ranks
        return self._merge_rank

    def _bpe_encode_piece(self, piece: str) -> list[int]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        encoded = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
        tok2id = self._tok2id
        if encoded in tok2id:
            ids = [tok2id[encoded]]
            self._bpe_cache[piece] = ids
            return ids

        merge_rank = self._ensure_merges()
        symbols = list(encoded)
        while len(symbols) > 1:
            best_rank = 1_000_000_000
            best_pair: tuple[str, str] | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = merge_rank.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            next_syms: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                    next_syms.append(merged)
                    i += 2
                else:
                    next_syms.append(symbols[i])
                    i += 1
            symbols = next_syms

        ids = [tok2id[s] for s in symbols]
        self._bpe_cache[piece] = ids
        return ids

    def encode_plain(self, text: str) -> list[int]:
        """Encode short ASCII/ChatML strings (system/user/assistant/language headers) with exact Qwen2 BPE."""
        if not text:
            return []
        ids: list[int] = []
        # GPT-2/Qwen2 splits space-prefixed words like " Chinese" together
        tokens = re.findall(r" ?[A-Za-z0-9]+|\n+| +|[^\sA-Za-z0-9]+", text)
        for tok in tokens:
            ids.extend(self._bpe_encode_piece(tok))
        return ids

    def get_prompt_parts(self, language: str | None) -> tuple[list[int], list[int]]:
        """Return `(prefix_ids, suffix_ids)` flanking the `T_aud` audio embeddings."""
        lang_name = normalize_qwen_language(language)
        suffix = self._lang_suffix_cache.get(lang_name)
        if suffix is None:
            suffix = [*self._suffix_base_ids, *self.encode_plain(f"language {lang_name}"), self.asr_text_id]
            self._lang_suffix_cache[lang_name] = suffix
        return self._prefix_ids, suffix

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special = self._special_ids
        id2tok = self._id2tok
        n_vocab = len(id2tok)
        raw_bytes = bytearray()
        parts: list[str] = []

        for tid in token_ids:
            if tid < 0 or tid >= n_vocab:
                continue
            if tid in special:
                if skip_special_tokens:
                    continue
                if raw_bytes:
                    parts.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                parts.append(id2tok[tid])
                continue
            tok = id2tok[tid]
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    raw_bytes.append(b)
                else:
                    if raw_bytes:
                        parts.append(raw_bytes.decode("utf-8", errors="replace"))
                        raw_bytes.clear()
                    parts.append(ch)

        if raw_bytes:
            parts.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(parts)


def detect_and_fix_repetitions(text: str, threshold: int = 20) -> str:
    """Official Qwen3-ASR repetition guard removing runaway repeated chars or short patterns."""
    # Single-char repeats
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = 1
        while i + c < n and text[i + c] == text[i]:
            c += 1
        out.append(text[i] if c > threshold else text[i : i + c])
        i += c
    s = "".join(out)

    # Pattern repeats
    def _fix_patterns(cur: str) -> str:
        ln = len(cur)
        min_rep = threshold * 2
        if ln < min_rep:
            return cur
        idx = 0
        res: list[str] = []
        while idx <= ln - min_rep:
            found = False
            for k in range(1, 21):
                if idx + k * threshold > ln:
                    break
                pat = cur[idx : idx + k]
                ok = True
                for r in range(1, threshold):
                    if cur[idx + r * k : idx + (r + 1) * k] != pat:
                        ok = False
                        break
                if ok:
                    end = idx + threshold * k
                    while end + k <= ln and cur[end : end + k] == pat:
                        end += k
                    res.append(pat)
                    res.append(_fix_patterns(cur[end:]))
                    idx = ln
                    found = True
                    break
            if found:
                break
            res.append(cur[idx])
            idx += 1
        if idx < ln:
            res.append(cur[idx:])
        return "".join(res)

    return _fix_patterns(s)


def parse_qwen3_asr_output(raw_text: str) -> tuple[str | None, str]:
    """Parse `language <Lang><asr_text>transcript` into `(detected_language, clean_text)`."""
    if not raw_text or not raw_text.strip():
        return None, ""
    text = raw_text.strip()
    if "assistant\n" in text:
        text = text.split("assistant\n", 1)[-1]
    text = detect_and_fix_repetitions(text)

    marker = "<asr_text>"
    if marker not in text:
        return None, text.strip()

    prefix, transcript = text.split(marker, 1)
    prefix = prefix.strip()
    if prefix.lower() == "language none":
        return None, transcript.strip()

    language: str | None = None
    for line in prefix.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("language "):
            val = line[len("language ") :].strip()
            language = val or None
        else:
            language = line
        break
    return language, transcript.strip()
