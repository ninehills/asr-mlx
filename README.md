<div align="center">

# `asr-mlx`

**Ultra-fast, zero-bloat Apple Silicon (MLX + Metal) speech recognition engine for Cohere Transcribe 2.0 (`nano` & `2.0`) and Qwen3-ASR (`0.6B` & `1.7B`)**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report](REPORT.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/Runtime%20Deps-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`asr-mlx` is a unified, native Apple Silicon inference engine and single-command CLI (`asr-mlx`) supporting **four ASR models** across two model families:
- **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** (2.1B) & **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (456M)
- **[Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)** (2.0B) & **[Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)** (0.78B)

Built directly on Apple MLX and custom Metal kernels—with **zero PyTorch, Transformers, SciPy, or FFmpeg runtime dependencies**—it runs up to **163x real-time** (`nano-q8`), **111x real-time** (`nano` BF16), **70x–84x real-time** (`2.0` quantized), **53x real-time** (`Qwen3-ASR-0.6B` `q8-q5`), and up to **461x real-time** on long-form audio via automatic sentence-boundary segmentation and batched GPU decoding.

<p align="center">
  <img src="assets/figures/pareto_frontier.png" alt="Speed-Accuracy Pareto Frontier and Bilingual Recognition Fidelity on Apple M5" width="100%" />
</p>

## Highlights

- **2 Runtime Dependencies Only**: Installs just `mlx` and `numpy` (4 packages total in a clean virtual environment: `asr-mlx`, `mlx`, `mlx-metal`, `numpy`). No PyTorch, Transformers, Torchaudio, Tokenizers, or FFmpeg required.
- **One Engine, One CLI, 4 Models (`--preset` or `--model` + `--quant`)**: Switch across Cohere `2.0` / `nano` and Qwen3-ASR `1.7B` / `0.6B` with curated Pareto-optimal presets (at most 2 best presets per model via `--preset`), or freely combine any `--model` with `--quant {bf16,q8,q8-q6,q6,q8-q5,q8-q4,q4}`.
- **Custom Apple Metal Acceleration**: 5 hand-tuned Metal kernels (fused FastConformer subsampler, tiled GLU+DWConv1d, batched cross-KV norm, and fused GPU Mel-STFT) + lean 2D compiled GQA decoder for Cohere, plus fused QKV / Gate-Up eager Metal QMV with reusable KV pool for 28-layer Qwen3-ASR decoders.
- **Lossless-Quality Quantized Presets**: Mixed-precision `q8-q6` (`--preset 2.0`, default) cuts memory from 4.25 GB to **2.23 GB** with **100.0% top-1 logit agreement** vs BF16 and **70.0x RTFx**; `q8-q5` for Qwen3-ASR cuts RAM by 51%–55% while matching or beating BF16/Q8 accuracy (**53.2x** on `0.6B`, **23.7x** on `1.7B`).
- **Transparent Long-Audio Processing**: Pass any audio file (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aac`, `.mp4` via native macOS `afconvert` / stdlib `wave`). Clips `≤ 30 s` take a zero-overhead single-utterance fast path; longer recordings are automatically split at clean inter-sentence pauses using adaptive-noise dynamic programming (0 mid-sentence cuts) and decoded concurrently on the GPU.
- **Sentence-Level Subtitle Timestamps**: Emits sentence-segmented subtitles in JSON (enabled by default for `--json`), SRT, and WebVTT—using Cohere's native 10ms CTC + word-boundary alignment heads (0.00 s mean diff vs official PyTorch+torchaudio) or energy-pause alignment for Qwen3-ASR.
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
uv tool install git+https://github.com/ninehills/asr-mlx
```

Or install with `pip`:

```bash
pip install git+https://github.com/ninehills/asr-mlx
```

For local development:

```bash
git clone https://github.com/ninehills/asr-mlx.git
cd asr-mlx
uv tool install .
```

> Model weights are downloaded automatically on first run (reusing `~/.cache/huggingface/hub` if already cached, or saving to `~/.cache/asr-mlx/models` via stdlib `urllib`). When downloading, `asr-mlx` automatically probes **Hugging Face**, **ModelScope** (fast China mirror), and **hf-mirror** in parallel and switches to the fastest source (override with `ASR_MLX_DOWNLOAD_SOURCE=huggingface|modelscope|hf-mirror`, `HF_ENDPOINT`, or `HF_TOKEN`).

---

## CLI Usage

```bash
# Default: Cohere Transcribe 2.0 (2.1B Q8-Q6 sweet spot, 70x real-time, 2.23 GB RAM)
asr-mlx recording.wav

# Switch to Qwen3-ASR-1.7B (Q8-Q5 sweet spot: lowest ZH CER 5.86%, 2.14 GB RAM, 23.7x real-time)
asr-mlx --preset qwen3-asr-1.7b meeting.m4a

# Switch to Qwen3-ASR-0.6B (Q8-Q5 sweet spot: 0.92 GB RAM, 53.2x real-time) or BF16 lossless
asr-mlx --preset qwen3-asr-0.6b lecture.mp3
asr-mlx --preset qwen3-asr-0.6b-bf16 lecture.mp3

# Or specify --model and --quant independently
asr-mlx --model qwen3-asr-1.7b --quant q8 recording.wav

# Ultra-low-latency lightweight presets: Cohere Transcribe 2.0 Nano (111x BF16 / 163x Q8)
asr-mlx --preset nano clip.wav
asr-mlx --preset nano-q8 clip.wav

# Structured JSONL (includes sentence-level subtitle `segments` by default)
asr-mlx --json clip1.wav clip2.m4a

# Export standard SRT / WebVTT subtitles directly (works for both Cohere & Qwen3-ASR)
asr-mlx --format srt podcast.mp3 > podcast.srt
asr-mlx --preset qwen3-asr-1.7b --format vtt podcast.mp3 > podcast.vtt

# List all supported models and curated presets
asr-mlx --list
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
| `--list` | `false` | List available models and curated presets and exit. |

> Live progress (mirror probing, model download, loading, chunking, batched decoding, and final performance summary) is rendered automatically to `stderr` so `stdout` stays clean for piping (`--json`, `--format srt|vtt`).

---

## Curated Model Presets (Up to 2 Best per Model)

| Preset (`--preset`) | Model (`--model`) | Quant (`--quant`) | Active RAM | Warm Load | 240-Utt EN WER | 240-Utt ZH CER | Idle `B=1` RTFx | Recommended Use |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`2.0`** *(default)* | `cohere-2.0` (2.1B) | `q8-q6` | 2.23 GB | 0.42 s | **3.31%** | 5.95% | **70.0x** | **Overall bilingual speed + accuracy default** |
| `2.0-q4` | `cohere-2.0` (2.1B) | `q4` | 1.28 GB | 0.29 s | 3.39% | 6.02% | **84.3x** | Compact 2.1B for 8/16 GB Macs |
| `nano` | `cohere-nano` (456M) | `bf16` | 0.89 GB | 0.13 s | 3.99% | 8.37% | **110.7x** | Ultra-low-latency lossless BF16 |
| `nano-q8` | `cohere-nano` (456M) | `q8` | **0.51 GB** | 0.14 s | — | — | **163.5x** | Maximum speed & minimal memory (`461x` long EN) |
| **`qwen3-asr-1.7b`** | `qwen3-asr-1.7b` (2.0B) | `q8-q5` | 2.14 GB | 0.40 s | 3.57% | **5.86%** | **23.7x** | **Best Chinese CER** across all 4 models |
| `qwen3-asr-1.7b-q8` | `qwen3-asr-1.7b` (2.0B) | `q8` | 2.79 GB | 0.50 s | **3.31%** | 5.95% | 16.8x | Highest Qwen3-ASR bilingual accuracy |
| **`qwen3-asr-0.6b`** | `qwen3-asr-0.6b` (0.78B) | `q8-q5` | **0.92 GB** | **0.22 s** | 4.33% | 6.35% | **53.2x** | Compact high-ZH-accuracy sweet spot (`50x` long) |
| `qwen3-asr-0.6b-bf16` | `qwen3-asr-0.6b` (0.78B) | `bf16` | 1.88 GB | 0.38 s | 4.81% | 6.63% | 27.8x | Exact lossless BF16 reference (`top-1 = 1.000`) |

> Quantized weights are automatically quantized once on first use and cached atomically as safetensors under `~/.cache/asr-mlx/quantized/` for sub-second subsequent startups. You can also combine any `--model` with any `--quant` directly.

---

## Python API

```python
from asr_mlx import AsrEngine

# Load any curated preset ("2.0", "2.0-q4", "nano", "qwen3-asr-1.7b", "qwen3-asr-0.6b", ...)
engine = AsrEngine(preset="2.0")

# Or specify model + quantization independently
# engine = AsrEngine(model="qwen3-asr-1.7b", quant_mode="q8-q5")

# Transcribe any short or long audio file with optional sentence-level subtitle timestamps
result, duration_s = engine.transcribe_file("meeting.m4a", language="auto", return_timestamps=True)
print(result.text)
for seg in result.segments or []:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")
```

---

## Architecture & Idle Benchmarks

<p align="center">
  <img src="assets/figures/architecture.png" alt="Unified Apple Silicon MLX and Metal Inference Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/figures/sol_and_scaling.png" alt="Stage-Level Wall-Time Decomposition and Long-Audio Auto-Batching Scaling" width="100%" />
</p>

### Unified Idle Benchmarks on Apple M5 (10-Core GPU, 32 GB Unified Memory)

Accuracy is evaluated on the full **240 duration-stratified utterances** from Google FLEURS (`120 en_us` + `120 cmn_hans_cn`, 43.4 min). All speeds below are measured under a single clean idle protocol (isolated subprocess per config, `~105–112 GB/s` DRAM bandwidth, inter-utterance cooling to eliminate thermal droop) across both `B=1` single-utterance decoding and stitched multi-sentence long audio (**EN 152 s** / **ZH 209 s**, auto-segmented & GPU-batched):

| Model & Quant | Active RAM | Warm Load | EN WER | ZH CER | `top-1` vs HF | Idle `B=1` RTFx | Decode tok/s | Long EN (152 s) | Long ZH (209 s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cohere-nano` (`q8`)** | **0.51 GB** | 0.14 s | — | — | — | **163.5x** | **1,009.2** | **460.8x** (0.33 s) | **300.8x** (0.69 s) |
| **`cohere-nano` (`bf16`)** | 0.89 GB | **0.13 s** | 3.99% | 8.37% | **1.0000** | **110.7x** | 598.5 | **346.3x** (0.44 s) | 104.1x (2.00 s) |
| **`cohere-2.0` (`q4`)** | 1.28 GB | 0.29 s | 3.39% | 6.02% | 0.9928 | **84.3x** | **830.4** | 52.1x (2.92 s) | 52.3x (3.99 s) |
| **`cohere-2.0` (`q8-q6`)** *(default)* | 2.23 GB | 0.42 s | **3.31%** | 5.95% | **1.0000** | **70.0x** | 549.8 | 43.8x (3.48 s) | 46.1x (4.53 s) |
| `cohere-2.0` (`q8`) | 2.27 GB | 0.45 s | **3.23%** | 5.93% | **1.0000** | 69.8x | 534.4 | 50.9x (2.98 s) | 47.9x (4.36 s) |
| `cohere-2.0` (`bf16`) | 4.25 GB | 0.90 s | 3.27% | **5.86%** | **1.0000** | 48.4x | 320.5 | 42.6x (3.57 s) | 36.8x (5.67 s) |
| **`qwen3-asr-0.6b` (`q8-q5`)** | **0.92 GB** | **0.22 s** | 4.33% | 6.35% | — | **53.2x** | **158.3** | **50.2x** (3.03 s) | **52.8x** (3.96 s) |
| `qwen3-asr-0.6b` (`bf16`) | 1.88 GB | 0.37 s | 4.81% | 6.63% | **1.0000** | 27.8x | 73.7 | 37.8x (4.02 s) | 39.2x (5.32 s) |
| **`qwen3-asr-1.7b` (`q8-q5`)** | **2.14 GB** | **0.37 s** | 3.57% | **5.86%** | — | **23.7x** | **62.6** | **22.5x** (6.75 s) | **24.9x** (8.39 s) |
| `qwen3-asr-1.7b` (`q8-q4`) | 1.93 GB | 0.40 s | 3.57% | 6.15% | — | **32.7x** | **90.3** | **28.1x** (5.41 s) | **33.2x** (6.29 s) |
| **`qwen3-asr-1.7b` (`q8`)** | 2.79 GB | 0.50 s | **3.31%** | 5.95% | — | 16.8x | 43.2 | 23.1x (6.59 s) | 28.2x (7.41 s) |
| `qwen3-asr-1.7b` (`bf16`) | 4.70 GB | 0.79 s | — | — | **1.0000** | 9.8x | 24.4 | 16.5x (9.21 s) | 20.2x (10.32 s) |

For full Speed-of-Light derivations, Apple M5 hardware microbenchmarks, per-iteration ablations, and Qwen3-ASR optimization findings, see the **[Technical Report (`REPORT.md`)](REPORT.md)**.

---

## Reproducing Benchmarks

Install the optional evaluation dependencies (`transformers`, `torch`, `jiwer`, `soundfile`, etc.) to run the verification and benchmarking suite:

```bash
uv sync --extra eval
.venv/bin/python sre/check/verify.py --skip-full-asr   # Fast 16-sample teacher-forced logit parity check
.venv/bin/python sre/check/verify.py                   # Full 240-utterance EN WER + ZH CER verification
.venv/bin/python sre/bench/run.py --repeats 5          # Authoritative 5-run benchmark
```

---

## Acknowledgments & License

- **Code License**: Released under the [MIT License](LICENSE).
- **Model Weights**:
  - [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) are developed by **Cohere Labs** (Apache 2.0).
  - [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) and [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) are developed by **Qwen Team, Alibaba Cloud** (Apache 2.0).
- **Framework**: Powered by [Apple MLX](https://github.com/ml-explore/mlx).
