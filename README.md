<div align="center">

# `cohere-asr-mlx`

**Ultra-fast, zero-bloat Apple Silicon (MLX + Metal) speech recognition engine for Cohere Transcribe 2.0 (`nano` & `2.0`) and Qwen3-ASR (`0.6B` & `1.7B`)**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report](REPORT.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/Runtime%20Deps-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`cohere-asr-mlx` is a unified, native Apple Silicon inference engine and single-command CLI (`cohere-asr`) supporting **four ASR models** across two model families:
- **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** (2.1B) & **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (456M)
- **[Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)** (2.0B) & **[Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)** (0.78B)

Built directly on Apple MLX and custom Metal kernels—with **zero PyTorch, Transformers, SciPy, or FFmpeg runtime dependencies**—it delivers up to **135x real-time** (`nano` BF16), **91x–100x real-time** (`2.0` quantized), **30x–47x real-time** (`Qwen3-ASR-0.6B` `q8-q5`), and **140x–400x real-time** on long-form audio via automatic sentence-boundary segmentation and batched GPU decoding.

<p align="center">
  <img src="assets/figures/pareto_frontier.png" alt="Speed-Accuracy Pareto Frontier and Bilingual Recognition Fidelity on Apple M5" width="100%" />
</p>

## Highlights

- **2 Runtime Dependencies Only**: Installs just `mlx` and `numpy` (4 packages total in a clean virtual environment: `cohere-asr-mlx`, `mlx`, `mlx-metal`, `numpy`). No PyTorch, Transformers, Torchaudio, Tokenizers, or FFmpeg required.
- **One Engine, One CLI, 4 Models (`--preset` or `--model` + `--quant`)**: Switch across Cohere `2.0` / `nano` and Qwen3-ASR `1.7B` / `0.6B` with curated Pareto-optimal presets (at most 2 best presets per model via `--preset`), or freely combine any `--model` with `--quant {bf16,q8,q8-q6,q6,q8-q5,q8-q4,q4}`.
- **Custom Apple Metal Acceleration**: 5 hand-tuned Metal kernels (fused FastConformer subsampler, tiled GLU+DWConv1d, batched cross-KV norm, and fused GPU Mel-STFT) + lean 2D compiled GQA decoder, reaching **73.3% of Apple M5's BF16 Speed-of-Light**.
- **Lossless-Quality Quantized `2.0`**: Mixed-precision `q8-q6` (`--preset 2.0`, default for 2.1B) delivers **2.14x** speedup over HF MPS (**91.2x RTFx**, **779 tok/s**), cuts memory from 4.4 GB to **2.23 GB**, preserves **100.0% top-1 logit agreement** with BF16, and warm-loads from a local pre-quantized safetensors cache in **0.10 s**.
- **Transparent Long-Audio Processing**: Pass any audio file (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aac`, `.mp4` via native macOS `afconvert` / stdlib `wave`). Clips `≤ 30 s` take a zero-overhead single-utterance fast path; longer recordings are automatically split at clean inter-sentence pauses using adaptive-noise dynamic programming (0 mid-sentence cuts) and decoded concurrently on the GPU (**139x–401x RTFx**).
- **Native 10ms Subtitle Timestamps & Sentence Splitting**: Lazily runs Cohere's native CTC + 10ms word-boundary alignment heads in pure MLX + NumPy (0.00 s mean diff vs official PyTorch+torchaudio, zero overhead when disabled) to emit sentence-segmented subtitles in JSON (enabled by default for `--json`), SRT, VTT, or timestamped text.
- **Auto Mirror Speed Probing**: On first download, concurrently probes `huggingface`, `modelscope` (China mirror), and `hf-mirror` with a 512 KB range read, automatically switching to the fastest available source with resumable downloads and automatic fallback.

---

## Quick Start

### Requirements

- **Hardware**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5)
- **OS**: macOS 14+ (uses built-in `/usr/bin/afconvert` for non-WAV formats)
- **Python**: 3.11+

### Installation

Install directly as a standalone CLI tool with [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv tool install git+https://github.com/ninehills/cohere-asr-mlx
```

Or install with `pip`:

```bash
pip install git+https://github.com/ninehills/cohere-asr-mlx
```

For local development:

```bash
git clone https://github.com/ninehills/cohere-asr-mlx.git
cd cohere-asr-mlx
uv tool install .
```

> Model weights are downloaded automatically on first run (reusing `~/.cache/huggingface/hub` if already cached, or saving to `~/.cache/cohere-asr/models` via stdlib `urllib`). When downloading, `cohere-asr` automatically probes **Hugging Face**, **ModelScope** (fast China mirror), and **hf-mirror** in parallel and switches to the fastest source (override with `COHERE_DOWNLOAD_SOURCE=huggingface|modelscope|hf-mirror`, `HF_ENDPOINT`, or `HF_TOKEN`).

---

## CLI Usage

```bash
# Default: Cohere Transcribe 2.0 (2.1B Q8-Q6 sweet spot, 91x real-time, 2.2 GB RAM)
cohere-asr recording.wav

# Switch to Qwen3-ASR-1.7B (Q8-Q5 sweet spot: lowest ZH CER 5.86%, 2.14 GB RAM)
cohere-asr --preset qwen3-asr-1.7b meeting.m4a --stats

# Switch to Qwen3-ASR-0.6B (Q8-Q5 sweet spot: 0.92 GB RAM, 46x long-audio) or BF16 lossless
cohere-asr --preset qwen3-asr-0.6b lecture.mp3 --stats
cohere-asr --preset qwen3-asr-0.6b-bf16 lecture.mp3

# Or specify --model and --quant independently
cohere-asr --model qwen3-asr-1.7b --quant q8 recording.wav

# Ultra-low-latency lightweight preset: Cohere Transcribe 2.0 Nano (456M BF16, 135x real-time)
cohere-asr --preset nano clip.wav --stats

# Structured JSONL (includes sentence-level subtitle `segments` by default)
cohere-asr --json clip1.wav clip2.m4a

# Export standard SRT / WebVTT subtitles directly (works for both Cohere & Qwen3-ASR)
cohere-asr --format srt podcast.mp3 > podcast.srt
cohere-asr --preset qwen3-asr-1.7b --format vtt podcast.mp3 > podcast.vtt

# List all supported models and curated presets
cohere-asr --list
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `audio ...` | *(required)* | One or more audio files (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aac`, `.mp4`). |
| `--preset` | `2.0` | Curated `(model, quant)` preset (up to 2 best presets per model; run `--list`). |
| `--model` | *(via preset)* | Model name (`cohere-2.0`, `cohere-nano`, `qwen3-asr-1.7b`, `qwen3-asr-0.6b`) or local directory. |
| `--quant` | *(preset/model)* | Weight quantization mode: `bf16`, `q8`, `q8-q6`, `q6`, `q8-q5`, `q8-q4`, or `q4`. |
| `--language` | `auto` | ISO language code (`en`, `zh`, `ja`, etc.) or `auto` for automatic language detection. |
| `--format` | `text` | Output format: `text` (plain text), `json` (with sentence subtitle `segments`), `srt`, or `vtt`. |
| `--json` | `false` | Shorthand for `--format json` (emits JSON Lines with sentence-level subtitle `segments`). |
| `--max-new-tokens` | `256` | Maximum generated tokens per audio chunk. |
| `--stats` | `false` | Print load time, wall time, RTFx, and chunk count summary to `stderr`. |
| `--list` | `false` | List available models and curated presets and exit. |

---

## Curated Model Presets (Up to 2 Best per Model)

| Preset (`--preset`) | Model (`--model`) | Quant (`--quant`) | Active RAM | Warm Load | 240-Utt EN WER | 240-Utt ZH CER | Recommended Use |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **`2.0`** *(default)* | `cohere-2.0` (2.1B) | `q8-q6` | 2.23 GB | 0.10 s | **3.31%** | 5.95% | **Overall bilingual speed + accuracy sweet spot** (`91x` idle) |
| `2.0-q4` | `cohere-2.0` (2.1B) | `q4` | 1.28 GB | 0.07 s | 3.39% | 6.02% | Compact 2.1B for 8/16 GB Macs (`100x` idle) |
| `nano` | `cohere-nano` (456M) | `bf16` | 0.89 GB | 0.08 s | 3.99% | 8.37% | Ultra-low-latency short/long audio (`135x` / `401x` idle) |
| `nano-q8` | `cohere-nano` (456M) | `q8` | ~0.50 GB | 0.06 s | — | — | Minimal memory footprint |
| **`qwen3-asr-1.7b`** | `qwen3-asr-1.7b` (2.0B) | `q8-q5` | 2.14 GB | 0.43 s | 3.57% | **5.86%** | **Best Chinese CER** across all 4 models (`22.5x` long-audio) |
| `qwen3-asr-1.7b-q8` | `qwen3-asr-1.7b` (2.0B) | `q8` | 2.79 GB | 0.49 s | **3.31%** | 5.95% | Highest Qwen3-ASR bilingual accuracy (ties Cohere 2.0) |
| **`qwen3-asr-0.6b`** | `qwen3-asr-0.6b` (0.78B) | `q8-q5` | **0.92 GB** | **0.20 s** | 4.33% | 6.35% | Compact high-ZH-accuracy model (`30x` B=1 / `46x` long) |
| `qwen3-asr-0.6b-bf16` | `qwen3-asr-0.6b` (0.78B) | `bf16` | 1.88 GB | 0.38 s | 4.81% | 6.63% | Exact lossless BF16 reference (`top-1 = 1.000` vs HF MPS) |

> Quantized weights are automatically quantized once on first use and cached atomically as safetensors under `~/.cache/cohere-asr/quantized/` for sub-second subsequent startups. You can also combine any `--model` with any `--quant` directly.

---

## Python API

```python
from cohere_asr_opt import CohereTranscribeEngine

# Load any preset ("nano", "2.0", "2.0-q8", "2.0-q8-q4", "2.0-q4", "2.0-bf16")
engine = CohereTranscribeEngine(preset="2.0")

# Transcribe any short or long audio file with optional sentence-level subtitle timestamps
result, duration_s = engine.transcribe_file("meeting.m4a", language="auto", return_timestamps=True)
print(result.text)
for seg in result.segments or []:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")

# Or transcribe an in-memory 16kHz float32 mono NumPy waveform
# result = engine.transcribe_waveform(waveform_f32, language="en", transcript_mode="verbatim")
```

---

## Architecture & Performance

<p align="center">
  <img src="assets/figures/architecture.png" alt="Unified Apple Silicon MLX and Metal Inference Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/figures/sol_and_scaling.png" alt="Stage-Level Wall-Time Decomposition and Long-Audio Auto-Batching Scaling" width="100%" />
</p>

### Benchmarks on Apple M5 (10-Core GPU, 32 GB Unified Memory)

Evaluated on **240 duration-stratified utterances** from Google FLEURS (`120 en_us` + `120 cmn_hans_cn`, 43.4 minutes of audio, greedy `verbatim` decoding, single-concurrency `B=1`):

| Model / Backend | EN WER | ZH CER | 16-Sample `top-1` | Active Mem | RTFx | Decode tok/s | Speedup vs HF MPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nano` HF Transformers MPS `bf16` | 3.95% | 8.40% | ref | ~1.00 GB | 93.85x | 490 | 1.00x |
| **`nano` MLX `bf16`** *(this repo)* | **3.99%** | **8.37%** | **1.0000** | 0.89 GB | **135.20x** | **678** | **1.44x** |
| `2.0` HF Transformers MPS `bf16` | 3.31% | 5.86% | ref | ~4.40 GB | 42.66x | 285 | 1.00x |
| `2.0-bf16` MLX `bf16` | 3.27% | 5.86% | 1.0000 | 4.26 GB | 55.22x | 361 | 1.29x |
| `2.0-q8` MLX (`Enc Q8 + Dec Q8`) | **3.23%** | 5.93% | 1.0000 | 2.27 GB | 81.02x | 634 | 1.90x |
| **`2.0` MLX `q8-q6`** *(default)* | **3.31%** | **5.95%** | **1.0000** | 2.23 GB | **91.16x** | **779** | **2.14x** |
| `2.0-q8-q4` MLX (`Enc Q8 + Dec Q4`) | 3.35% | 6.06% | 0.9971 | 2.20 GB | **101.40x** | **1,024** | **2.38x** |
| `2.0-q4` MLX (`Enc Q4 + Dec Q4`) | 3.39% | 6.02% | 0.9928 | **1.28 GB** | 100.42x | 1,025 | 2.35x |
| **`qwen3-asr-0.6b` MLX `q8-q5`** *(default)* | 4.33% | 6.35% | — | **0.92 GB** | 29.69x* | 87* | **~9x vs HF MPS** |
| `qwen3-asr-0.6b` MLX `bf16` | 4.81% | 6.63% | **1.0000** | 1.88 GB | 11.09x* | 31* | **3.17x** |
| **`qwen3-asr-1.7b` MLX `q8-q5`** *(default)* | 3.57% | **5.86%** | — | 2.14 GB | 20–23x (long)* | — | — |
| `qwen3-asr-1.7b` MLX `q8` | **3.31%** | 5.95% | — | 2.79 GB | 17–19x (long)* | — | — |
| `qwen3-asr-1.7b` MLX `bf16` | — | — | **1.0000** | 4.70 GB | 6.63x* | — | **1.70x** |

*\*Note: Cohere benchmarks were measured on an idle M5 (`128.4 GB/s`); Qwen3-ASR speeds were measured under shared desktop load (`~76–86 GB/s`). In an apples-to-apples same-load run (`76 GB/s`, 163 s ZH long audio), `qwen3-asr-0.6b [q8-q5]` achieved `46.3x` vs `cohere-2.0 [q8-q6]` `39.4x`.*

### Long-Audio Auto-Segmentation & Batched GPU Decoding

On stitched multi-sentence FLEURS streams (**149.5 s EN** → 7 chunks; **205.8 s ZH** → 8 chunks), the pure-NumPy adaptive-noise DP segmenter runs in `< 3 ms` per 10 minutes of audio, places **100% of cuts inside real inter-sentence pauses** (0 mid-sentence cuts, even under `-40 dB` continuous background noise), and automatically batches decoder chunks on GPU (`B ≤ 8` for `2.0`, `B ≤ 12` for `nano`) with **8/8 exact token parity** vs sequential decoding:

| Preset | Stream | Sequential Chunks | Auto-Batched GPU | E2E / Decoder Speedup | Error Rate (Long Stream) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`2.0` (`q8-q6`)** | EN 149.5 s (7 chunks) | 102.4x (1.46 s) | **145.9x (1.03 s)** | **1.42x / 3.38x** | **1.80%–2.10%** WER |
| **`2.0` (`q8-q6`)** | ZH 205.8 s (8 chunks) | 92.4x (2.23 s) | **138.6x (1.49 s)** | **1.50x / 3.28x** | **4.54%–4.88%** CER |
| `2.0-q8-q4` | EN 149.5 s (7 chunks) | 113.1x (1.32 s) | **152.3x (0.98 s)** | **1.35x / 3.03x** | **1.50%** WER |
| **`nano` (`bf16`)** | EN 149.5 s (7 chunks) | 147.6x (1.01 s) | **400.6x (0.37 s)** | **2.71x / 5.14x** | 3.90% WER |
| **`nano` (`bf16`)** | ZH 205.8 s (8 chunks) | 128.5x (1.60 s) | **360.5x (0.57 s)** | **2.81x / 4.45x** | 7.91% CER |

For full Speed-of-Light derivations, Apple M5 hardware microbenchmarks, per-iteration ablations, and verified dead ends, see the **[Technical Report (`REPORT.md`)](REPORT.md)**.

---

## Reproducing Benchmarks

Install the optional evaluation dependencies (`transformers`, `torch`, `jiwer`, `soundfile`, etc.) to run the frozen verification and benchmarking suite:

```bash
uv sync --extra eval
.venv/bin/python sre/check/verify.py --skip-full-asr   # Fast 16-sample teacher-forced logit parity check
.venv/bin/python sre/check/verify.py                   # Full 240-utterance EN WER + ZH CER verification
.venv/bin/python sre/bench/run.py --repeats 5          # Authoritative 5-run benchmark
```

---

## Acknowledgments & License

- **Code License**: Released under the [MIT License](LICENSE).
- **Model Weights**: [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) are developed by **Cohere Labs** and distributed under the Apache 2.0 License.
- **Framework**: Powered by [Apple MLX](https://github.com/ml-explore/mlx).
