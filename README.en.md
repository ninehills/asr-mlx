<div align="center">

# `asr-mlx`

**Zero-bloat native Apple Silicon (MLX + Metal) speech recognition engine for Cohere Transcribe 2.0 and Qwen3-ASR**

[简体中文](README.md) · English · [Benchmarks & Technical Report](docs/report.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/Runtime%20Deps-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`asr-mlx` requires only `mlx` and `numpy` (no PyTorch, Transformers, or FFmpeg). A single CLI runs **4 open-source ASR models** with automatic audio/video decoding (`.wav`/`.mp3`/`.m4a`/`.flac`/`.mp4`), pause-aware long-audio segmentation & GPU batching, subtitle export (JSON / SRT / VTT), and automatic mirror speed probing.

<p align="center">
  <img src="assets/figures/models_overview.png" alt="asr-mlx All-Model Speed, Accuracy and Memory Overview" width="100%" />
</p>

## Installation

Requires Apple Silicon Mac (M1–M5), macOS 14+, and Python 3.11+:

```bash
uv tool install git+https://github.com/ninehills/asr-mlx
```

Or with `pip`:

```bash
pip install git+https://github.com/ninehills/asr-mlx
```

> On first run, `asr-mlx` probes Hugging Face, ModelScope, and hf-mirror in parallel and downloads from the fastest source into `~/.cache/asr-mlx/` (override via `ASR_MLX_DOWNLOAD_SOURCE=huggingface|modelscope|hf-mirror`).

## Quick Start

```bash
# Default preset (cohere-nano): 111x real-time, 0.89 GB RAM
asr-mlx recording.wav

# Switch models or use -fast compact presets
asr-mlx --preset cohere-2.0 meeting.m4a
asr-mlx --preset qwen3-asr-1.7b video.mp4 --json
asr-mlx --preset qwen3-asr-1.7b-fast video.mp4 --format srt > out.srt

# Freely combine --model and --quant
asr-mlx --model qwen3-asr-1.7b --quant q8 audio.mp3

# List all models and presets
asr-mlx --list
```

> Live progress (mirror probing, download, loading, batched inference) and final performance summary render to `stderr`, keeping `stdout` clean for piping.

<p align="center">
  <img src="assets/figures/cli_demo.gif" alt="asr-mlx CLI live TUI progress and performance summary demo" width="88%" />
</p>

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `audio ...` | *(required)* | One or more audio/video files (auto-resampled to 16 kHz mono). |
| `--preset` | `cohere-nano` | Preset name (`<model>` recommended, plus `-fast` or `-slow`; see below). |
| `--model` | *(via preset)* | Model name or local directory path; optionally paired with `--quant`. |
| `--quant` | *(via preset)* | Quantization: `bf16`, `q8`, `q8-q6`, `q6`, `q8-q5`, `q8-q4`, `q4`. |
| `--language` | `auto` | ISO language code (`en`, `zh`, `ja`, etc.) or `auto`. |
| `--format` | `text` | Output format: `text`, `json` (with sentence subtitle timestamps), `srt`, `vtt`. |
| `--json` | `false` | Shorthand for `--format json`. |
| `--max-new-tokens` | `256` | Max generated tokens per chunk. |
| `--list` | `false` | List available models and presets. |

## Model Presets

Each model provides two canonical presets: `<model>` (recommended) and `<model>-fast` (speed/compact) or `<model>-slow` (lossless reference). Measured idle on Apple M5; accuracy on 240 FLEURS bilingual utterances:

| Preset (`--preset`) | Model | Quant | RAM | EN WER | ZH CER | `B=1` RTFx |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`cohere-nano`** *(default)* | `cohere-nano` (456M) | `bf16` | 0.89 GB | 3.99% | 8.37% | **110.7x** |
| `cohere-nano-fast` | `cohere-nano` (456M) | `q8` | **0.51 GB** | — | — | **163.5x** |
| `cohere-2.0` | `cohere-2.0` (2.1B) | `q8-q6` | 2.23 GB | **3.31%** | 5.95% | **70.0x** |
| `cohere-2.0-fast` | `cohere-2.0` (2.1B) | `q4` | 1.28 GB | 3.39% | 6.02% | **84.3x** |
| `qwen3-asr-1.7b` | `qwen3-asr-1.7b` (2.0B) | `q8-q5` | 2.14 GB | 3.57% | **5.86%** | 23.7x |
| `qwen3-asr-1.7b-fast` | `qwen3-asr-1.7b` (2.0B) | `q8-q4` | 1.93 GB | 3.57% | 6.15% | 32.7x |
| `qwen3-asr-0.6b` | `qwen3-asr-0.6b` (0.78B) | `q8-q5` | 0.92 GB | 4.33% | 6.35% | 53.2x |
| `qwen3-asr-0.6b-slow` | `qwen3-asr-0.6b` (0.78B) | `bf16` | 1.88 GB | 4.81% | 6.63% | 27.8x |

### Why is `cohere-2.0` (2.1B) ~3x faster than `qwen3-asr-1.7b` (2.0B)?

Single-concurrency (`B=1`) autoregressive decoding is strictly memory-bandwidth bound: every generated token must stream all active decoder and vocabulary head (`lm_head`) weights from unified memory, and the two models allocate their ~2B parameters very differently:

- **`cohere-2.0` (heavy encoder, shallow decoder)**: ~1.99B parameters sit in the 48-layer FastConformer encoder (executed once per utterance), while the decoder has only **8 layers** and a **16,384** vocabulary — streaming just **~105 MB/token** in `q8-q6`.
- **`qwen3-asr-1.7b` (audio tower + full LLM decoder)**: the decoder is a full **28-layer Qwen3-1.7B** LLM with a **151,936**-token `lm_head` — streaming **~1,183 MB/token** in `q8-q5` (**11x** more traffic per token, with `lm_head` alone accounting for 18%).

Under the same Apple Silicon memory bandwidth (both engines already saturate 82%–96% of achievable bandwidth during pure decoding), `cohere-2.0` decodes substantially faster, while `qwen3-asr-1.7b` trades throughput for stronger 28-layer LLM language modeling and achieves the lowest Chinese CER (5.86%).

See **[`docs/report.md`](docs/report.md)** for full hardware microbenchmarks, architecture diagrams, long-audio batching results, and optimization ablations.

## Python API

```python
from asr_mlx import AsrEngine

engine = AsrEngine(preset="cohere-nano")  # or "cohere-2.0", "qwen3-asr-1.7b", ...
res, duration_s = engine.transcribe_file("meeting.m4a", language="auto", return_timestamps=True)
print(res.text)
for seg in res.segments or []:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")
```

## License & Acknowledgments

- Code is released under the [MIT License](LICENSE), powered by [Apple MLX](https://github.com/ml-explore/mlx).
- Model weights are released by [Cohere Labs](https://huggingface.co/CohereLabs) and [Qwen Team](https://huggingface.co/Qwen) under Apache 2.0.
