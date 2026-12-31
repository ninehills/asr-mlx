"""Zero-dependency native Apple MLX Whisper 128-bin log-mel feature extractor for Qwen3-ASR."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / math.log(6.4)
    if np.ndim(freq) == 0:
        f = float(freq)
        return (3.0 * f / 200.0) if f < min_log_hz else (min_log_mel + math.log(f / min_log_hz) * logstep)
    arr = np.asarray(freq, dtype=np.float64)
    out = 3.0 * arr / 200.0
    mask = arr >= min_log_hz
    out[mask] = min_log_mel + np.log(arr[mask] / min_log_hz) * logstep
    return out


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(mels, dtype=np.float64)
    out = 200.0 * arr / 3.0
    mask = arr >= min_log_mel
    out[mask] = min_log_hz * np.exp(logstep * (arr[mask] - min_log_mel))
    return out


def build_slaney_mel_filterbank(
    num_frequency_bins: int = 201,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    """Exact Slaney-normalized Whisper mel filterbank of shape `(num_frequency_bins, num_mel_filters)`."""
    mel_min = float(_hz_to_mel_slaney(min_frequency))
    mel_max = float(_hz_to_mel_slaney(max_frequency))
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz_slaney(mel_freqs)
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    fb *= np.expand_dims(enorm, 0)
    return fb.astype(np.float32)


class WhisperMelExtractor:
    """Fast GPU MLX Whisper 128-mel extractor matching `Qwen3ASRFeatureExtractor` exactly."""

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_window: int = 50,
        min_length: int = 8000,
    ) -> None:
        self.feature_size = int(feature_size)
        self.sampling_rate = int(sampling_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_window = int(n_window)
        self.min_length = int(min_length)
        self.chunk_len = 2 * self.n_window

        # Periodic Hann window matching torch.hann_window(n_fft)
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.n_fft, dtype=np.float64) / self.n_fft)
        fb = build_slaney_mel_filterbank(
            num_frequency_bins=1 + self.n_fft // 2,
            num_mel_filters=self.feature_size,
            min_frequency=0.0,
            max_frequency=self.sampling_rate / 2.0,
            sampling_rate=self.sampling_rate,
        )
        self._window_mx = mx.array(win.astype(np.float32))
        self._fb_mx = mx.array(fb)  # (201, 128)
        self._inv_ln10 = mx.array(1.0 / math.log(10.0), dtype=mx.float32)
        mx.eval(self._window_mx, self._fb_mx, self._inv_ln10)

    def extract(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        """Extract right-padded `(128, padded_T)` float32 mel features and `valid_frames` count."""
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1, dtype=np.float32)
        if wav.shape[0] < self.min_length:
            wav = np.pad(wav, (0, self.min_length - wav.shape[0]))
        if not wav.flags.c_contiguous:
            wav = np.ascontiguousarray(wav, dtype=np.float32)

        n_samples = int(wav.shape[0])
        pad_half = self.n_fft // 2
        # Reflect padding matching torch.stft(..., center=True, pad_mode="reflect")
        padded = np.pad(wav, (pad_half, pad_half), mode="reflect")
        n_frames_full = (padded.shape[0] - self.n_fft) // self.hop_length + 1
        # Drop last frame matching stft[..., :-1]
        n_frames = max(1, n_frames_full - 1)

        # Zero-copy strided framing on CPU then single contiguous copy to MLX GPU for rfft + matmul
        stride = padded.strides[0]
        frames_view = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, self.n_fft),
            strides=(self.hop_length * stride, stride),
        )
        frames_mx = mx.array(np.ascontiguousarray(frames_view, dtype=np.float32))

        spec = mx.fft.rfft(frames_mx * self._window_mx, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag  # (n_frames, 201)
        mel = power @ self._fb_mx  # (n_frames, 128)
        log_mel = mx.log(mx.maximum(mel, 1e-10)) * self._inv_ln10
        log_mel = mx.maximum(log_mel, mx.max(log_mel) - 8.0)
        log_mel = (log_mel + 4.0) * 0.25  # (n_frames, 128)
        mel_ft = log_mel.T  # (128, n_frames)

        valid_frames = n_samples // self.hop_length
        # Right-pad to multiple of 2 * n_window (100)
        rem = n_frames % self.chunk_len
        if rem:
            mel_ft = mx.pad(mel_ft, [(0, 0), (0, self.chunk_len - rem)])
        return mel_ft, valid_frames
