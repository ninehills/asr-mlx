"""Unified Apple MLX inference engine for Cohere Transcribe 2.0 (nano & 2.0)."""

from .alignment import SubtitleSegment, WordTimestamp, format_srt, format_timestamped_text, format_vtt
from .engine import CohereTranscribeEngine, TranscribeResult, load_audio_16k_mono
from .mlx_model import QUANT_MODES
from .presets import (
    DOWNLOAD_SOURCES,
    PRESETS,
    ModelPreset,
    SourceProbeResult,
    get_preset,
    probe_download_sources,
    resolve_model_dir,
)
from .segmenter import find_segment_boundaries, segment_waveform

__all__ = [
    "CohereTranscribeEngine",
    "TranscribeResult",
    "SubtitleSegment",
    "WordTimestamp",
    "format_srt",
    "format_vtt",
    "format_timestamped_text",
    "ModelPreset",
    "SourceProbeResult",
    "DOWNLOAD_SOURCES",
    "PRESETS",
    "QUANT_MODES",
    "get_preset",
    "probe_download_sources",
    "resolve_model_dir",
    "load_audio_16k_mono",
    "find_segment_boundaries",
    "segment_waveform",
]
