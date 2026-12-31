"""Unified Apple MLX inference engine for Cohere Transcribe 2.0 (nano & 2.0) and Qwen3-ASR (0.6B & 1.7B)."""

from .alignment import SubtitleSegment, WordTimestamp, format_srt, format_timestamped_text, format_vtt
from .engine import AsrEngine, CohereTranscribeEngine, TranscribeResult, load_audio_16k_mono
from .mlx_model import QUANT_MODES
from .presets import (
    DOWNLOAD_SOURCES,
    MODELS,
    PRESETS,
    ModelPreset,
    ModelSpec,
    SourceProbeResult,
    get_model_spec,
    get_preset,
    make_preset_for_model,
    probe_download_sources,
    resolve_model_dir,
)
from .segmenter import find_segment_boundaries, segment_waveform
from .tui import ProgressUI

__all__ = [
    "AsrEngine",
    "CohereTranscribeEngine",
    "ProgressUI",
    "TranscribeResult",
    "SubtitleSegment",
    "WordTimestamp",
    "format_srt",
    "format_vtt",
    "format_timestamped_text",
    "ModelSpec",
    "ModelPreset",
    "SourceProbeResult",
    "DOWNLOAD_SOURCES",
    "MODELS",
    "PRESETS",
    "QUANT_MODES",
    "get_model_spec",
    "get_preset",
    "make_preset_for_model",
    "probe_download_sources",
    "resolve_model_dir",
    "load_audio_16k_mono",
    "find_segment_boundaries",
    "segment_waveform",
]
