"""Unified native Apple MLX inference engine supporting Cohere Transcribe 2.0 (nano & 2.0) and Qwen3-ASR (0.6B & 1.7B)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .alignment import (
    SubtitleSegment,
    WordTimestamp,
    _AlignedUnit,
    align_chunk_words,
    align_text_by_energy_pauses,
    is_cjk_script,
    segment_words_into_subtitles,
)
from .audio import load_audio_16k_mono
from .features import NativeMelFeatureExtractor
from .mlx_model import QUANT_MODES, CohereAsrV2MLXModel
from .presets import (
    ModelPreset,
    detect_model_family,
    ensure_alignment_tokenizer_file,
    get_preset,
    make_preset_for_model,
    resolve_model_dir,
)
from .qwen3_features import WhisperMelExtractor
from .qwen3_mlx_model import Qwen3AsrMLXModel
from .qwen3_tokenizer import Qwen3ASRTokenizer, parse_qwen3_asr_output
from .segmenter import find_segment_boundaries
from .tokenizer import AlignmentTokenizer, SimpleTokenizer
from .tui import ProgressUI

DEFAULT_PRESET = "cohere-nano"
_NO_SPACE_LANGS = {"zh", "ja"}


@dataclass
class TranscribeResult:
    text: str
    token_ids: list[int]
    prompt_len: int
    num_generated_tokens: int
    prep_ms: float
    enc_ms: float
    dec_ms: float
    total_ms: float
    num_chunks: int = 1
    segments: list[SubtitleSegment] | None = None
    align_ms: float = 0.0


class AsrEngine:
    """Unified Apple MLX ASR engine supporting Cohere Transcribe 2.0 and Qwen3-ASR model families."""

    backend_name: str = "mlx-bf16"

    def __init__(
        self,
        model_path: str | Path | None = None,
        preset: str | ModelPreset | None = None,
        model: str | None = None,
        device: str = "mlx",
        dtype: object = mx.bfloat16,
        feature_backend: str | None = None,
        fft_workers: int | None = None,
        cache_limit_mb: int | None = None,
        init_kv_cache_len: int | None = None,
        quant_mode: str | None = None,
        download_source: str | None = None,
        progress: ProgressUI | None = None,
    ) -> None:
        t_init0 = time.perf_counter()
        self._progress = progress
        if preset is not None and model is not None:
            raise ValueError("Specify either `preset` or `model`, not both.")
        if model is not None:
            p_path = Path(model).expanduser()
            if p_path.is_dir() and (p_path / "config.json").exists():
                target: str | ModelPreset = str(p_path)
            else:
                target = make_preset_for_model(model, quant_mode=quant_mode)
        elif preset is not None:
            target = preset
        elif model_path is not None:
            target = str(model_path)
        else:
            target = DEFAULT_PRESET

        load_label = target.name if isinstance(target, ModelPreset) else str(target)
        if progress is not None:
            progress.on_load_start(load_label)

        root, resolved_preset = resolve_model_dir(target, source=download_source, progress=progress)
        self._root = root
        self._download_source = download_source
        self.preset: ModelPreset | None = resolved_preset
        self.preset_name: str = resolved_preset.name if resolved_preset is not None else root.name
        self.model_family: str = resolved_preset.family if resolved_preset is not None else detect_model_family(root)
        self.model_path = str(root)
        self.device = device
        self.dtype = dtype

        eff_quant = (
            quant_mode
            if quant_mode is not None
            else (resolved_preset.quant_mode if resolved_preset is not None else "bf16")
        )
        if eff_quant not in QUANT_MODES:
            valid = ", ".join(QUANT_MODES.keys())
            raise ValueError(f"Unknown quant_mode {eff_quant!r}. Valid modes: {valid}")
        self.quant_mode = eff_quant
        self.backend_name = f"mlx-{eff_quant}"

        if progress is not None:
            progress.on_load_start(f"{self.preset_name} [{self.quant_mode}]")

        eff_cache_mb = (
            cache_limit_mb
            if cache_limit_mb is not None
            else (resolved_preset.cache_limit_mb if resolved_preset is not None else 512)
        )

        if self.model_family == "qwen3_asr":
            self._init_qwen3(root, resolved_preset, eff_cache_mb, init_kv_cache_len, eff_quant)
        else:
            self._init_cohere(
                root,
                resolved_preset,
                feature_backend,
                fft_workers,
                eff_cache_mb,
                init_kv_cache_len,
                eff_quant,
            )

        if progress is not None:
            load_s = time.perf_counter() - t_init0
            active_gb = mx.get_active_memory() / 1e9
            progress.on_load_done(self.preset_name, self.quant_mode, load_s, active_gb)

    def _init_cohere(
        self,
        root: Path,
        resolved_preset: ModelPreset | None,
        feature_backend: str | None,
        fft_workers: int | None,
        eff_cache_mb: int,
        init_kv_cache_len: int | None,
        eff_quant: str,
    ) -> None:
        proc_cfg_path = root / "processor_config.json"
        self._proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8")) if proc_cfg_path.exists() else {}

        fe_backend = feature_backend or os.environ.get("COHERE_MEL_BACKEND", "mlx")
        fe_workers = fft_workers if fft_workers is not None else int(os.environ.get("COHERE_MEL_WORKERS", "2"))
        self.feature_extractor = NativeMelFeatureExtractor.from_model_dir(
            root, backend=fe_backend, fft_workers=fe_workers
        )
        self._fast_path_max_samples = int(
            round(self.feature_extractor.fast_path_threshold_s * self.feature_extractor.sampling_rate)
        )
        self.tokenizer = SimpleTokenizer(root / "tokenizer.json")
        self._align_tokenizer: AlignmentTokenizer | None = None

        self._subsampling_factor = int(self._proc_cfg.get("subsampling_factor", 8))
        self._wb_window_frames = int(self._proc_cfg.get("word_boundary_window_frames", 48))
        self._wb_penalty = float(self._proc_cfg.get("word_boundary_penalty", 0.05))
        self._wb_min_dur_frames = int(self._proc_cfg.get("word_boundary_min_duration_frames", 6))
        self._hop_duration_s = self.feature_extractor.hop_length / float(self.feature_extractor.sampling_rate)

        eff_init_kv = (
            init_kv_cache_len
            if init_kv_cache_len is not None
            else (resolved_preset.init_kv_cache_len if resolved_preset is not None else 80)
        )
        self.model = CohereAsrV2MLXModel(
            self.model_path,
            cache_limit_mb=eff_cache_mb,
            init_kv_cache_len=eff_init_kv,
            quant_mode=eff_quant,
            on_quantize=self._progress.on_quantize_start if self._progress is not None else None,
        )

        self._prompt_template: list[str] = self._proc_cfg.get(
            "prompt_template",
            ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"],
        )
        self._prompt_slots: dict = self._proc_cfg.get("prompt_slots", {})
        self._prompt_cache: dict[tuple[str | None, str], list[int]] = {}

    def _init_qwen3(
        self,
        root: Path,
        resolved_preset: ModelPreset | None,
        eff_cache_mb: int,
        init_kv_cache_len: int | None,
        eff_quant: str,
    ) -> None:
        self._qwen_fe = WhisperMelExtractor()
        self._fast_path_max_samples = int(round(30.0 * self._qwen_fe.sampling_rate))
        self._qwen_tok = Qwen3ASRTokenizer(root)
        eff_init_kv = (
            init_kv_cache_len
            if init_kv_cache_len is not None
            else (resolved_preset.init_kv_cache_len if resolved_preset is not None else 256)
        )
        self._qwen_model = Qwen3AsrMLXModel(
            self.model_path,
            cache_limit_mb=eff_cache_mb,
            init_kv_cache_len=eff_init_kv,
            quant_mode=eff_quant,
            on_quantize=self._progress.on_quantize_start if self._progress is not None else None,
        )
        self.model = self._qwen_model  # type: ignore[assignment]

    @classmethod
    def from_preset(cls, name: str = DEFAULT_PRESET, **kwargs) -> "AsrEngine":
        return cls(preset=get_preset(name), **kwargs)

    def synchronize(self) -> None:
        mx.synchronize()

    def _get_alignment_tokenizer(self) -> AlignmentTokenizer:
        if self._align_tokenizer is None:
            tok_path = ensure_alignment_tokenizer_file(
                self._root, self.preset, source=self._download_source, progress=self._progress
            )
            self._align_tokenizer = AlignmentTokenizer(tok_path)
        return self._align_tokenizer

    def _get_prompt_ids(self, language: str | None, transcript_mode: str) -> list[int]:
        key = (language, transcript_mode)
        prompt_ids = self._prompt_cache.get(key)
        if prompt_ids is None:
            lang_slot = self._prompt_slots.get("language", {})
            mode_slot = self._prompt_slots.get("transcript_mode", {})
            lang_val = language if language is not None else lang_slot.get("auto", "unklang")
            mode_val = transcript_mode if transcript_mode is not None else mode_slot.get("default", "verbatim")

            ids: list[int] = []
            for tok_tmpl in self._prompt_template:
                tok = tok_tmpl.format(language=lang_val, transcript_mode=mode_val)
                tid = self.tokenizer.token_to_id(tok)
                if tid is None:
                    raise ValueError(f"Unknown prompt token {tok!r} for language={language!r}, mode={transcript_mode!r}")
                ids.append(int(tid))
            prompt_ids = ids
            self._prompt_cache[key] = prompt_ids
        return prompt_ids

    def _extract_features(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        return self.feature_extractor.extract(waveform)

    def _decode_tokens(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def _transcribe_chunk(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        max_new_tokens: int,
        measure_stages: bool,
        return_alignment: bool = False,
        progress: ProgressUI | None = None,
    ) -> tuple[list[int], float, float, float, tuple[np.ndarray, np.ndarray, int] | None]:
        t0 = time.perf_counter()
        if progress is not None:
            progress.on_infer_stage("extracting features…", ratio=0.05, reset_timer=True)
        input_features, valid_len = self._extract_features(chunk)

        if measure_stages:
            if self.feature_extractor.backend == "mlx":
                mx.eval(input_features)
            t_prep = time.perf_counter()
            if progress is not None:
                progress.on_infer_stage("encoding audio…", ratio=0.18)
            if return_alignment:
                cross_kv, ts_logits, wb_logits = self.model.encode(
                    input_features, valid_len=valid_len, return_alignment=True
                )  # type: ignore[misc]
                mx.eval(*[arr for kv in cross_kv for arr in kv], ts_logits, wb_logits)
                align_pack: tuple[np.ndarray, np.ndarray, int] | None = (
                    np.asarray(ts_logits, dtype=np.float32),
                    np.asarray(wb_logits, dtype=np.float32),
                    valid_len,
                )
            else:
                cross_kv = self.model.encode(input_features, valid_len=valid_len)  # type: ignore[assignment]
                mx.eval(*[arr for kv in cross_kv for arr in kv])
                align_pack = None
            t_enc = time.perf_counter()
            on_step = None
            if progress is not None:
                est_toks = max(12.0, (chunk.shape[0] / float(self.feature_extractor.sampling_rate)) * 3.2)

                def _on_step(toks: int, _alive: int) -> None:
                    dt = max(time.perf_counter() - t_enc, 1e-6)
                    r = min(0.92, 0.25 + 0.67 * min(1.0, toks / est_toks))
                    progress.on_infer_stage(f"decoding · {toks} tok · {toks / dt:.0f} tok/s", ratio=r)

                on_step = _on_step
            token_ids = self.model.greedy_decode(
                prompt_ids, cross_kv, max_new_tokens=max_new_tokens, on_step=on_step
            )
            self.synchronize()
            t_dec = time.perf_counter()
            return (
                token_ids,
                (t_prep - t0) * 1e3,
                (t_enc - t_prep) * 1e3,
                (t_dec - t_enc) * 1e3,
                align_pack,
            )

        if return_alignment:
            cross_kv, ts_logits, wb_logits = self.model.encode(
                input_features, valid_len=valid_len, return_alignment=True
            )  # type: ignore[misc]
            mx.async_eval(*[arr for kv in cross_kv for arr in kv], ts_logits, wb_logits)
            token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
            align_pack = (
                np.asarray(ts_logits, dtype=np.float32),
                np.asarray(wb_logits, dtype=np.float32),
                valid_len,
            )
            return token_ids, 0.0, 0.0, 0.0, align_pack

        cross_kv = self.model.encode(input_features, valid_len=valid_len)  # type: ignore[assignment]
        mx.async_eval(*[arr for kv in cross_kv for arr in kv])
        token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
        return token_ids, 0.0, 0.0, 0.0, None

    def _transcribe_one_qwen3(
        self,
        waveform: np.ndarray,
        language: str | None,
        max_new_tokens: int,
        measure_stages: bool,
        return_timestamps: bool,
        max_segment_chars: int | None,
        progress: ProgressUI | None = None,
        file_label: str = "",
    ) -> TranscribeResult:
        t0 = time.perf_counter()
        prefix_ids, suffix_ids = self._qwen_tok.get_prompt_parts(language)
        sr = self._qwen_fe.sampling_rate
        dur_s = waveform.shape[0] / float(sr)
        if progress is not None:
            measure_stages = True

        if waveform.shape[0] <= self._fast_path_max_samples:
            if progress is not None:
                if file_label:
                    progress.on_audio_decoded(file_label, dur_s, 1, 1)
                progress.on_infer_stage("extracting mel…", ratio=0.05, reset_timer=True)
            mel_ft, valid_frames = self._qwen_fe.extract(waveform)
            if measure_stages:
                mx.eval(mel_ft)
                t_prep = time.perf_counter()
                if progress is not None:
                    progress.on_infer_stage("encoding audio…", ratio=0.18)
                audio_emb = self._qwen_model.encode_audio(mel_ft, valid_frames)
                input_emb = self._qwen_model.build_input_embeds(prefix_ids, audio_emb, suffix_ids)
                mx.eval(input_emb)
                t_enc = time.perf_counter()
                on_step = None
                if progress is not None:
                    est_toks = max(12.0, dur_s * 3.0)

                    def _on_step(toks: int, _alive: int) -> None:
                        dt = max(time.perf_counter() - t_enc, 1e-6)
                        r = min(0.92, 0.25 + 0.67 * min(1.0, toks / est_toks))
                        progress.on_infer_stage(f"decoding · {toks} tok · {toks / dt:.0f} tok/s", ratio=r)

                    on_step = _on_step
                gen_ids = self._qwen_model.greedy_decode(
                    input_emb, max_new_tokens=max_new_tokens, on_step=on_step
                )
                self.synchronize()
                t_dec = time.perf_counter()
                prep_ms = (t_prep - t0) * 1e3
                enc_ms = (t_enc - t_prep) * 1e3
                dec_ms = (t_dec - t_enc) * 1e3
            else:
                audio_emb = self._qwen_model.encode_audio(mel_ft, valid_frames)
                input_emb = self._qwen_model.build_input_embeds(prefix_ids, audio_emb, suffix_ids)
                mx.async_eval(input_emb)
                gen_ids = self._qwen_model.greedy_decode(input_emb, max_new_tokens=max_new_tokens)
                prep_ms = enc_ms = dec_ms = 0.0

            raw_text = self._qwen_tok.decode(gen_ids, skip_special_tokens=False)
            _, text = parse_qwen3_asr_output(raw_text)
            segments: list[SubtitleSegment] | None = None
            align_ms = 0.0
            if return_timestamps:
                if progress is not None:
                    progress.on_infer_stage("aligning subtitles…", ratio=0.96)
                ta0 = time.perf_counter()
                segments = align_text_by_energy_pauses(
                    text=text,
                    waveform=waveform,
                    language=language,
                    chunk_offset_s=0.0,
                    sr=sr,
                    max_segment_chars=max_segment_chars,
                )
                align_ms = (time.perf_counter() - ta0) * 1e3

            t_end = time.perf_counter()
            return TranscribeResult(
                text=text,
                token_ids=gen_ids,
                prompt_len=len(prefix_ids) + len(suffix_ids),
                num_generated_tokens=len(gen_ids),
                prep_ms=prep_ms,
                enc_ms=enc_ms,
                dec_ms=dec_ms,
                total_ms=(t_end - t0) * 1e3,
                num_chunks=1,
                segments=segments,
                align_ms=align_ms,
            )

        # Long audio: smart pause DP segmentation + concurrent batched GPU decoding
        t_seg0 = time.perf_counter()
        bounds = find_segment_boundaries(
            waveform,
            max_chunk_s=30.0,
            target_chunk_s=22.0,
            min_chunk_s=6.0,
            sr=sr,
        )
        chunks = [waveform[s:e] for s, e in bounds]
        n_chunks = len(chunks)
        # Single-pass batching up to 12/10 chunks amortizes 28-layer LLM weight reads across all chunks
        # rather than splitting 7-9 chunk clips into two separate full weight-read passes.
        max_batch = 10 if self._qwen_model.dec_hidden >= 2048 else 12

        indexed = list(enumerate(chunks))
        if n_chunks > max_batch:
            indexed.sort(key=lambda item: item[1].shape[0])

        n_batches = (n_chunks + max_batch - 1) // max_batch
        base_b, extra_b = divmod(n_chunks, n_batches)
        micro_batches: list[list[tuple[int, np.ndarray]]] = []
        cursor = 0
        for bi in range(n_batches):
            sz = base_b + (1 if bi < extra_b else 0)
            micro_batches.append(indexed[cursor : cursor + sz])
            cursor += sz

        if progress is not None and file_label:
            progress.on_audio_decoded(file_label, dur_s, n_chunks, n_batches)

        ordered_gen_ids: list[list[int]] = [[] for _ in range(n_chunks)]
        prep_ms = (time.perf_counter() - t_seg0) * 1e3 if measure_stages else 0.0
        enc_ms = dec_ms = align_ms = 0.0
        done_chunks = 0
        done_tokens = 0
        t_infer_start = time.perf_counter()

        for b_idx, micro_batch in enumerate(micro_batches):
            b_len = len(micro_batch)
            if progress is not None:
                progress.on_infer_stage(
                    f"batch {b_idx + 1}/{n_batches} · encoding {b_len} chunks ({done_chunks}/{n_chunks})…",
                    ratio=done_chunks / max(1, n_chunks),
                    reset_timer=(b_idx == 0),
                )
            if measure_stages:
                tp0 = time.perf_counter()
                mels_vf = [self._qwen_fe.extract(chunk) for _, chunk in micro_batch]
                mx.eval(*[m for m, _ in mels_vf])
                tp1 = time.perf_counter()
                prep_ms += (tp1 - tp0) * 1e3

                aud_embs = self._qwen_model.encode_audio_batch(mels_vf)
                batch_embeds = [
                    self._qwen_model.build_input_embeds(prefix_ids, ae, suffix_ids) for ae in aud_embs
                ]
                mx.eval(*batch_embeds)
                te1 = time.perf_counter()
                enc_ms += (te1 - tp1) * 1e3

                td0 = time.perf_counter()
                on_step = None
                if progress is not None:
                    b_audio_s = sum(c.shape[0] for _, c in micro_batch) / float(sr)
                    est_b_toks = max(20.0, b_audio_s * 2.8)
                    base_r = (done_chunks + 0.15 * b_len) / max(1, n_chunks)
                    span_r = (0.85 * b_len) / max(1, n_chunks)
                    progress.on_infer_stage(
                        f"batch {b_idx + 1}/{n_batches} · prefill {b_len} chunks…",
                        ratio=base_r,
                    )

                    def _on_bstep(btoks: int, alive: int) -> None:
                        tot_t = done_tokens + btoks
                        dt = max(time.perf_counter() - t_infer_start, 1e-6)
                        sub = min(0.95, btoks / est_b_toks)
                        r = min(0.96, base_r + span_r * sub)
                        b_tag = f"b{b_idx + 1}/{n_batches} · " if n_batches > 1 else ""
                        progress.on_infer_stage(
                            f"{b_tag}{alive}/{b_len} active · {tot_t} tok · {tot_t / dt:.0f} tok/s",
                            ratio=r,
                        )

                    on_step = _on_bstep
                batch_ids = self._qwen_model.batch_greedy_decode(
                    batch_embeds, max_new_tokens=max_new_tokens, on_step=on_step
                )
                self.synchronize()
                dec_ms += (time.perf_counter() - td0) * 1e3
            else:
                mels_vf = [self._qwen_fe.extract(chunk) for _, chunk in micro_batch]
                aud_embs = self._qwen_model.encode_audio_batch(mels_vf)
                batch_embeds = [
                    self._qwen_model.build_input_embeds(prefix_ids, ae, suffix_ids) for ae in aud_embs
                ]
                mx.async_eval(*batch_embeds)
                batch_ids = self._qwen_model.batch_greedy_decode(batch_embeds, max_new_tokens=max_new_tokens)

            for (orig_idx, _), gids in zip(micro_batch, batch_ids):
                ordered_gen_ids[orig_idx] = gids
                done_tokens += len(gids)
            done_chunks += b_len

        chunk_texts: list[str] = []
        all_gen_ids: list[int] = []
        for gids in ordered_gen_ids:
            all_gen_ids.extend(gids)
            raw_t = self._qwen_tok.decode(gids, skip_special_tokens=False)
            _, ct = parse_qwen3_asr_output(raw_t)
            chunk_texts.append(ct)

        non_empty = [t for t in chunk_texts if t]
        if not non_empty:
            text = ""
            use_nospace = language in _NO_SPACE_LANGS
        else:
            joined_ns = "".join(non_empty)
            use_nospace = (language in _NO_SPACE_LANGS) or (language is None and is_cjk_script(joined_ns))
            text = joined_ns if use_nospace else " ".join(non_empty)

        segments = None
        if return_timestamps:
            if progress is not None:
                progress.on_infer_stage("aligning subtitles…", ratio=0.97)
            ta0 = time.perf_counter()
            all_segs: list[SubtitleSegment] = []
            for (s_samp, e_samp), ct in zip(bounds, chunk_texts):
                if not ct:
                    continue
                all_segs.extend(
                    align_text_by_energy_pauses(
                        text=ct,
                        waveform=waveform[s_samp:e_samp],
                        language=language if language is not None else ("zh" if use_nospace else "en"),
                        chunk_offset_s=s_samp / float(sr),
                        sr=sr,
                        max_segment_chars=max_segment_chars,
                    )
                )
            segments = all_segs
            align_ms = (time.perf_counter() - ta0) * 1e3

        t_end = time.perf_counter()
        return TranscribeResult(
            text=text,
            token_ids=all_gen_ids,
            prompt_len=len(prefix_ids) + len(suffix_ids),
            num_generated_tokens=len(all_gen_ids),
            prep_ms=prep_ms,
            enc_ms=enc_ms,
            dec_ms=dec_ms,
            total_ms=(t_end - t0) * 1e3,
            num_chunks=n_chunks,
            segments=segments,
            align_ms=align_ms,
        )

    def transcribe_one(
        self,
        waveform: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
        return_timestamps: bool = False,
        word_timestamps: bool = False,
        max_segment_chars: int | None = None,
        max_segment_s: float = 8.0,
        pause_split_s: float = 0.7,
        progress: ProgressUI | None = None,
        file_label: str = "",
    ) -> TranscribeResult:
        eff_prog = progress if progress is not None else self._progress
        if self.model_family == "qwen3_asr":
            return self._transcribe_one_qwen3(
                waveform=waveform,
                language=language,
                max_new_tokens=max_new_tokens,
                measure_stages=measure_stages,
                return_timestamps=return_timestamps or word_timestamps,
                max_segment_chars=max_segment_chars,
                progress=eff_prog,
                file_label=file_label,
            )

        t0 = time.perf_counter()
        if eff_prog is not None:
            measure_stages = True
        prompt_ids = self._get_prompt_ids(language, transcript_mode)
        prompt_len = len(prompt_ids)
        need_align = return_timestamps or word_timestamps
        sr = self.feature_extractor.sampling_rate
        dur_s = waveform.shape[0] / float(sr)

        align_tok = self._get_alignment_tokenizer() if need_align else None

        if waveform.shape[0] <= self._fast_path_max_samples:
            if eff_prog is not None and file_label:
                eff_prog.on_audio_decoded(file_label, dur_s, 1, 1)
            token_ids, prep_ms, enc_ms, dec_ms, align_pack = self._transcribe_chunk(
                waveform,
                prompt_ids,
                max_new_tokens,
                measure_stages,
                return_alignment=need_align,
                progress=eff_prog,
            )
            pieces = self.tokenizer.decode_pieces(token_ids, skip_special_tokens=True) if need_align else None
            text = "".join(pieces).strip() if pieces is not None else self._decode_tokens(token_ids)
            segments: list[SubtitleSegment] | None = None
            align_ms = 0.0
            if need_align and align_pack is not None and align_tok is not None:
                if eff_prog is not None:
                    eff_prog.on_infer_stage("aligning subtitles…", ratio=0.96)
                ta0 = time.perf_counter()
                ts_np, wb_np, valid_len = align_pack
                units, no_space = align_chunk_words(
                    text=text,
                    pieces=pieces,
                    language=language,
                    word_timestamp_logits=ts_np,
                    word_boundary_logits=wb_np,
                    valid_mel_frames=valid_len,
                    align_tokenizer=align_tok,
                    chunk_offset_s=0.0,
                    chunk_duration_s=waveform.shape[0] / float(sr),
                    subsampling_factor=self._subsampling_factor,
                    hop_duration_s=self._hop_duration_s,
                    boundary_window_frames=self._wb_window_frames,
                    boundary_penalty=self._wb_penalty,
                    boundary_min_duration_frames=self._wb_min_dur_frames,
                )
                segments = segment_words_into_subtitles(
                    units,
                    no_space=no_space,
                    include_words=word_timestamps,
                    max_segment_chars=max_segment_chars,
                    max_segment_s=max_segment_s,
                    pause_split_s=pause_split_s,
                )
                align_ms = (time.perf_counter() - ta0) * 1e3

            t_end = time.perf_counter()
            return TranscribeResult(
                text=text,
                token_ids=token_ids,
                prompt_len=prompt_len,
                num_generated_tokens=max(0, len(token_ids) - prompt_len),
                prep_ms=prep_ms,
                enc_ms=enc_ms,
                dec_ms=dec_ms,
                total_ms=(t_end - t0) * 1e3,
                segments=segments,
                align_ms=align_ms,
            )

        t_seg0 = time.perf_counter()
        bounds = find_segment_boundaries(
            waveform,
            max_chunk_s=30.0,
            target_chunk_s=22.0,
            min_chunk_s=6.0,
            sr=sr,
        )
        chunks = [waveform[s:e] for s, e in bounds]
        n_chunks = len(chunks)
        max_batch = 8 if self.model.dec_layers_n >= 8 else 12

        indexed = list(enumerate(chunks))
        if n_chunks > max_batch:
            indexed.sort(key=lambda item: item[1].shape[0])

        n_batches = (n_chunks + max_batch - 1) // max_batch
        if eff_prog is not None and file_label:
            eff_prog.on_audio_decoded(file_label, dur_s, n_chunks, n_batches)

        ordered_token_ids: list[list[int]] = [[] for _ in range(n_chunks)]
        ordered_align: list[tuple[np.ndarray, np.ndarray, int] | None] = [None] * n_chunks
        prep_ms = (time.perf_counter() - t_seg0) * 1e3 if measure_stages else 0.0
        enc_ms = dec_ms = align_ms = 0.0
        done_chunks = 0
        done_tokens = 0
        t_infer_start = time.perf_counter()

        for b_idx, b_start in enumerate(range(0, n_chunks, max_batch)):
            micro_batch = indexed[b_start : b_start + max_batch]
            b_len = len(micro_batch)
            batch_cross_kv: list[list[tuple[mx.array, mx.array]]] = []

            if eff_prog is not None:
                eff_prog.on_infer_stage(
                    f"batch {b_idx + 1}/{n_batches} · encoding {b_len} chunks ({done_chunks}/{n_chunks})…",
                    ratio=done_chunks / max(1, n_chunks),
                    reset_timer=(b_idx == 0),
                )

            if measure_stages:
                for orig_idx, chunk in micro_batch:
                    tp0 = time.perf_counter()
                    input_features, valid_len = self._extract_features(chunk)
                    if self.feature_extractor.backend == "mlx":
                        mx.eval(input_features)
                    tp1 = time.perf_counter()
                    prep_ms += (tp1 - tp0) * 1e3

                    if need_align:
                        ckv, ts_l, wb_l = self.model.encode(
                            input_features, valid_len=valid_len, return_alignment=True
                        )  # type: ignore[misc]
                        mx.eval(*[arr for kv in ckv for arr in kv], ts_l, wb_l)
                        ordered_align[orig_idx] = (
                            np.asarray(ts_l, dtype=np.float32),
                            np.asarray(wb_l, dtype=np.float32),
                            valid_len,
                        )
                    else:
                        ckv = self.model.encode(input_features, valid_len=valid_len)  # type: ignore[assignment]
                        mx.eval(*[arr for kv in ckv for arr in kv])
                    te1 = time.perf_counter()
                    enc_ms += (te1 - tp1) * 1e3
                    batch_cross_kv.append(ckv)

                td0 = time.perf_counter()
                on_step = None
                if eff_prog is not None:
                    b_audio_s = sum(c.shape[0] for _, c in micro_batch) / float(sr)
                    est_b_toks = max(20.0, b_audio_s * 3.8)
                    base_r = (done_chunks + 0.35 * b_len) / max(1, n_chunks)
                    span_r = (0.65 * b_len) / max(1, n_chunks)

                    def _on_cbstep(btoks: int, alive: int) -> None:
                        tot_t = done_tokens + btoks
                        dt = max(time.perf_counter() - t_infer_start, 1e-6)
                        sub = min(0.95, btoks / est_b_toks)
                        r = min(0.96, base_r + span_r * sub)
                        b_tag = f"b{b_idx + 1}/{n_batches} · " if n_batches > 1 else ""
                        eff_prog.on_infer_stage(
                            f"{b_tag}{alive}/{b_len} active · {tot_t} tok · {tot_t / dt:.0f} tok/s",
                            ratio=r,
                        )

                    on_step = _on_cbstep
                batch_tids = self.model.batch_greedy_decode(
                    prompt_ids, batch_cross_kv, max_new_tokens=max_new_tokens, on_step=on_step
                )
                self.synchronize()
                dec_ms += (time.perf_counter() - td0) * 1e3
            else:
                pending_align: list[tuple[int, mx.array, mx.array, int]] = []
                for orig_idx, chunk in micro_batch:
                    input_features, valid_len = self._extract_features(chunk)
                    if need_align:
                        ckv, ts_l, wb_l = self.model.encode(
                            input_features, valid_len=valid_len, return_alignment=True
                        )  # type: ignore[misc]
                        mx.async_eval(*[arr for kv in ckv for arr in kv], ts_l, wb_l)
                        pending_align.append((orig_idx, ts_l, wb_l, valid_len))
                    else:
                        ckv = self.model.encode(input_features, valid_len=valid_len)  # type: ignore[assignment]
                        mx.async_eval(*[arr for kv in ckv for arr in kv])
                    batch_cross_kv.append(ckv)

                batch_tids = self.model.batch_greedy_decode(
                    prompt_ids, batch_cross_kv, max_new_tokens=max_new_tokens
                )
                for orig_idx, ts_l, wb_l, valid_len in pending_align:
                    ordered_align[orig_idx] = (
                        np.asarray(ts_l, dtype=np.float32),
                        np.asarray(wb_l, dtype=np.float32),
                        valid_len,
                    )

            for (orig_idx, _), tids in zip(micro_batch, batch_tids):
                ordered_token_ids[orig_idx] = tids
                done_tokens += max(0, len(tids) - prompt_len)
            done_chunks += b_len

        chunk_texts: list[str] = []
        chunk_pieces: list[list[str] | None] = []
        all_token_ids: list[int] = list(prompt_ids)
        gen_tokens = 0
        for tids in ordered_token_ids:
            gen_tokens += max(0, len(tids) - prompt_len)
            all_token_ids.extend(tids[prompt_len:])
            if need_align:
                pcs = self.tokenizer.decode_pieces(tids, skip_special_tokens=True)
                ct = "".join(pcs).strip()
                chunk_pieces.append(pcs)
            else:
                ct = self._decode_tokens(tids)
                chunk_pieces.append(None)
            chunk_texts.append(ct)

        non_empty_texts = [t for t in chunk_texts if t]
        if not non_empty_texts:
            text = ""
            use_nospace = language in _NO_SPACE_LANGS
        else:
            joined_nospace = "".join(non_empty_texts)
            use_nospace = (language in _NO_SPACE_LANGS) or (language is None and is_cjk_script(joined_nospace))
            text = joined_nospace if use_nospace else " ".join(non_empty_texts)

        segments = None
        if need_align and align_tok is not None:
            if eff_prog is not None:
                eff_prog.on_infer_stage("aligning subtitles…", ratio=0.97)
            ta0 = time.perf_counter()
            all_units: list[_AlignedUnit] = []
            for (s_samp, e_samp), ct, pcs, apack in zip(bounds, chunk_texts, chunk_pieces, ordered_align):
                if not ct:
                    continue
                offset_s = s_samp / float(sr)
                dur_s = (e_samp - s_samp) / float(sr)
                if apack is None:
                    all_units.append(_AlignedUnit(text=ct, start=offset_s, end=offset_s + dur_s, no_space=use_nospace))
                    continue
                ts_np, wb_np, valid_len = apack
                units, _ = align_chunk_words(
                    text=ct,
                    pieces=pcs,
                    language=language if language is not None else ("zh" if use_nospace else "en"),
                    word_timestamp_logits=ts_np,
                    word_boundary_logits=wb_np,
                    valid_mel_frames=valid_len,
                    align_tokenizer=align_tok,
                    chunk_offset_s=offset_s,
                    chunk_duration_s=dur_s,
                    subsampling_factor=self._subsampling_factor,
                    hop_duration_s=self._hop_duration_s,
                    boundary_window_frames=self._wb_window_frames,
                    boundary_penalty=self._wb_penalty,
                    boundary_min_duration_frames=self._wb_min_dur_frames,
                )
                all_units.extend(units)

            segments = segment_words_into_subtitles(
                all_units,
                no_space=use_nospace,
                include_words=word_timestamps,
                max_segment_chars=max_segment_chars,
                max_segment_s=max_segment_s,
                pause_split_s=pause_split_s,
            )
            align_ms = (time.perf_counter() - ta0) * 1e3

        t_end = time.perf_counter()
        return TranscribeResult(
            text=text,
            token_ids=all_token_ids,
            prompt_len=prompt_len,
            num_generated_tokens=gen_tokens,
            prep_ms=prep_ms,
            enc_ms=enc_ms,
            dec_ms=dec_ms,
            total_ms=(t_end - t0) * 1e3,
            num_chunks=n_chunks,
            segments=segments,
            align_ms=align_ms,
        )

    def transcribe_waveform(
        self,
        waveform: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
        return_timestamps: bool = False,
        word_timestamps: bool = False,
        max_segment_chars: int | None = None,
        max_segment_s: float = 8.0,
        pause_split_s: float = 0.7,
    ) -> TranscribeResult:
        """Public alias of `transcribe_one` for in-memory 16kHz float32 mono waveforms."""
        return self.transcribe_one(
            waveform,
            language=language,
            transcript_mode=transcript_mode,
            max_new_tokens=max_new_tokens,
            measure_stages=measure_stages,
            return_timestamps=return_timestamps,
            word_timestamps=word_timestamps,
            max_segment_chars=max_segment_chars,
            max_segment_s=max_segment_s,
            pause_split_s=pause_split_s,
        )

    def transcribe_file(
        self,
        audio_path: str | Path,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
        return_timestamps: bool = False,
        word_timestamps: bool = False,
        max_segment_chars: int | None = None,
        max_segment_s: float = 8.0,
        pause_split_s: float = 0.7,
        progress: ProgressUI | None = None,
    ) -> tuple[TranscribeResult, float]:
        """Load an audio file and transcribe it. Returns (TranscribeResult, audio_duration_s)."""
        eff_prog = progress if progress is not None else self._progress
        wav, dur_s = load_audio_16k_mono(audio_path)
        res = self.transcribe_one(
            wav,
            language=language,
            transcript_mode=transcript_mode,
            max_new_tokens=max_new_tokens,
            measure_stages=measure_stages,
            return_timestamps=return_timestamps,
            word_timestamps=word_timestamps,
            max_segment_chars=max_segment_chars,
            max_segment_s=max_segment_s,
            pause_split_s=pause_split_s,
            progress=eff_prog,
            file_label=str(audio_path),
        )
        return res, dur_s

    def teacher_forced_logits(
        self,
        waveform: np.ndarray,
        language: str,
        full_token_ids: list[int],
        transcript_mode: str = "verbatim",
    ) -> np.ndarray:
        """Compute teacher-forced next-token logits for positions [prompt_len-1 : len-1]."""
        if self.model_family == "qwen3_asr":
            prefix_ids, suffix_ids = self._qwen_tok.get_prompt_parts(language)
            mel_ft, valid_frames = self._qwen_fe.extract(waveform)
            audio_emb = self._qwen_model.encode_audio(mel_ft, valid_frames)
            input_emb = self._qwen_model.build_input_embeds(prefix_ids, audio_emb, suffix_ids)
            logits = self._qwen_model.teacher_forced_logits(input_emb, full_token_ids[:-1])
            mx.eval(logits)
            return np.asarray(logits, dtype=np.float32)

        prompt_ids = self._get_prompt_ids(language, transcript_mode)
        prompt_len = len(prompt_ids)
        input_features, valid_len = self._extract_features(waveform)
        logits = self.model.teacher_forced_logits(
            input_features=input_features,
            valid_len=valid_len,
            dec_input_ids=full_token_ids[:-1],
            prompt_len=prompt_len,
        )
        mx.eval(logits)
        return np.asarray(logits, dtype=np.float32)


CohereTranscribeEngine = AsrEngine
