"""Zero-dependency pure-Python SentencePiece/BPE tokenizer & alignment encoder for Cohere Transcribe 2.0."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_WS_CTRL_RE = re.compile(r"[\s\x1c-\x1f]+")


def _is_digit_cat(ch: str) -> bool:
    return unicodedata.category(ch) in ("Nd", "No")


def _normalize_for_alignment(text: str) -> str:
    """Replicate Cohere alignment_tokenizer normalizer in pure Python (NFKC + casefold + punct strip)."""
    s = unicodedata.normalize("NFKC", text).casefold()
    s = _WS_CTRL_RE.sub(" ", s)
    n = len(s)
    if n == 0:
        return ""

    out: list[str] = []
    for i, ch in enumerate(s):
        if ch == "\u066b":
            if i > 0 and i + 1 < n and _is_digit_cat(s[i - 1]) and _is_digit_cat(s[i + 1]):
                out.append(".")
            continue
        if ch == ".":
            if i > 0 and i + 1 < n and _is_digit_cat(s[i - 1]) and _is_digit_cat(s[i + 1]):
                out.append(".")
            continue
        cat0 = unicodedata.category(ch)[0]
        if cat0 in ("C", "P", "S"):
            continue
        out.append(ch)

    cleaned = unicodedata.normalize("NFKC", "".join(out)).strip()
    if not cleaned:
        return ""
    return "\u2581" + cleaned.replace(" ", "\u2581")


class AlignmentTokenizer:
    """Pure-Python BPE encoder reading HuggingFace `alignment_tokenizer/tokenizer.json`."""

    def __init__(self, tokenizer_json: str | Path, word_start_token: str = "\u2581") -> None:
        data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        model = data["model"]
        vocab = model["vocab"]
        if isinstance(vocab, dict):
            self._tok2id: dict[str, int] = {k: int(v) for k, v in vocab.items()}
        else:
            self._tok2id = {item[0]: idx for idx, item in enumerate(vocab)}

        for entry in data.get("added_tokens", ()):
            self._tok2id[entry["content"]] = int(entry["id"])

        merges_raw = model.get("merges", ())
        self._merge_rank: dict[tuple[str, str], int] = {}
        for rank, item in enumerate(merges_raw):
            if isinstance(item, str):
                a, b = item.split(" ", 1)
            else:
                a, b = item[0], item[1]
            self._merge_rank[(a, b)] = rank

        self._unk_id: int = int(self._tok2id.get(model.get("unk_token", "<unk>"), 0))
        self._byte_fallback: bool = bool(model.get("byte_fallback", True))
        self.word_start_token: str = word_start_token
        self.blank_id: int = int(self._tok2id[word_start_token])
        self._byte_tokens: tuple[str, ...] = tuple(f"<0x{b:02X}>" for b in range(256))
        self._cache: dict[str, list[int]] = {}

    def encode_word(self, word: str) -> list[int]:
        """Encode a single word/piece into non-blank CTC alignment label IDs."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        norm = _normalize_for_alignment(word)
        if not norm:
            self._cache[word] = []
            return []

        tok2id = self._tok2id
        symbols: list[str] = []
        for ch in norm:
            if ch in tok2id:
                symbols.append(ch)
            elif self._byte_fallback:
                for b in ch.encode("utf-8"):
                    symbols.append(self._byte_tokens[b])
            else:
                symbols.append(ch)

        if len(symbols) > 1:
            merge_rank = self._merge_rank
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
                n_sym = len(symbols)
                while i < n_sym:
                    if i + 1 < n_sym and symbols[i] == a and symbols[i + 1] == b:
                        next_syms.append(merged)
                        i += 2
                    else:
                        next_syms.append(symbols[i])
                        i += 1
                symbols = next_syms

        blank_id = self.blank_id
        unk_id = self._unk_id
        ids = [tid for sym in symbols if (tid := tok2id.get(sym, unk_id)) != blank_id]
        if len(self._cache) < 32768:
            self._cache[word] = ids
        return ids


class SimpleTokenizer:
    """Minimal zero-dependency tokenizer for Cohere Transcribe 2.0 (nano & 2.0)."""

    def __init__(self, tokenizer_json: str | Path) -> None:
        data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        vocab = data["model"]["vocab"]
        if isinstance(vocab, dict):
            self._tok2id: dict[str, int] = {k: int(v) for k, v in vocab.items()}
        else:
            self._tok2id = {item[0]: idx for idx, item in enumerate(vocab)}

        self._special_ids: set[int] = set()
        for entry in data.get("added_tokens", ()):
            tid = int(entry["id"])
            self._tok2id[entry["content"]] = tid
            if entry.get("special", False):
                self._special_ids.add(tid)

        max_id = max(self._tok2id.values(), default=-1)
        id2tok = [""] * (max_id + 1)
        for tok, tid in self._tok2id.items():
            id2tok[tid] = tok
        self._id2tok: list[str] = id2tok

        # Precompute byte-fallback table (<0x00> .. <0xFF>) and metaspace-replaced pieces
        self._byte_val: list[int] = [-1] * len(id2tok)
        self._piece_str: list[str] = [""] * len(id2tok)
        for tid, tok in enumerate(id2tok):
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                try:
                    self._byte_val[tid] = int(tok[3:5], 16)
                    continue
                except ValueError:
                    pass
            self._piece_str[tid] = tok.replace("\u2581", " ")

    def token_to_id(self, token: str) -> int | None:
        return self._tok2id.get(token)

    def decode_pieces(self, token_ids: list[int], skip_special_tokens: bool = True) -> list[str]:
        """Decode token IDs into ordered text pieces, coalescing UTF-8 byte-fallback sequences."""
        special = self._special_ids
        byte_val = self._byte_val
        piece_str = self._piece_str
        n_vocab = len(piece_str)

        pieces: list[str] = []
        pending_bytes = bytearray()

        for tid in token_ids:
            if skip_special_tokens and tid in special:
                continue
            if tid < 0 or tid >= n_vocab:
                continue
            bv = byte_val[tid]
            if bv >= 0:
                pending_bytes.append(bv)
            else:
                if pending_bytes:
                    pieces.append(pending_bytes.decode("utf-8", errors="replace"))
                    pending_bytes.clear()
                ps = piece_str[tid]
                if ps:
                    pieces.append(ps)

        if pending_bytes:
            pieces.append(pending_bytes.decode("utf-8", errors="replace"))

        if pieces and pieces[0].startswith(" "):
            pieces[0] = pieces[0][1:]
            if not pieces[0]:
                pieces.pop(0)
        return pieces

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.decode_pieces(token_ids, skip_special_tokens=skip_special_tokens))
