<div align="center">

# `asr-mlx`

**面向 Apple Silicon 的极简原生语音识别工具（MLX + Metal），统一支持 Cohere Transcribe 2.0 与 Qwen3-ASR**

简体中文 · [English](README.en.md) · [性能评测与优化报告](docs/report.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/运行时依赖-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`asr-mlx` 仅依赖 `mlx` 与 `numpy`（无需 PyTorch、Transformers 或 FFmpeg），通过单一命令行支持 **4 个主流开源 ASR 模型**，自动处理任意格式长短音视频（`.wav`/`.mp3`/`.m4a`/`.flac`/`.mp4`）、句间停顿切段并发推理、字幕时间轴导出（JSON / SRT / VTT）以及国内下载源自动测速切换。

<p align="center">
  <img src="assets/figures/models_overview.png" alt="asr-mlx 全模型速度、准确率与显存对比总览" width="100%" />
</p>

## 安装

需要 Apple Silicon Mac（M1–M5）、macOS 14+ 与 Python 3.11+：

```bash
uv tool install git+https://github.com/ninehills/asr-mlx
```

或使用 `pip`：

```bash
pip install git+https://github.com/ninehills/asr-mlx
```

> 首次运行时自动并行测速 Hugging Face、ModelScope（魔搭国内源）与 hf-mirror 并从最快源下载权重至 `~/.cache/asr-mlx/`（可通过 `ASR_MLX_DOWNLOAD_SOURCE=huggingface|modelscope|hf-mirror` 指定）。

## 快速开始

```bash
# 默认预设（cohere-nano）：111x 实时，0.89 GB 显存
asr-mlx recording.wav

# 切换更高精度模型（Cohere 2.0 / Qwen3-ASR 1.7B / 0.6B）或 -fast 极速版
asr-mlx --preset cohere-2.0 meeting.m4a
asr-mlx --preset qwen3-asr-1.7b video.mp4 --json
asr-mlx --preset qwen3-asr-1.7b-fast video.mp4 --format srt > out.srt

# 自由组合 --model 与 --quant
asr-mlx --model qwen3-asr-1.7b --quant q8 audio.mp3

# 查看所有模型与预设
asr-mlx --list
```

> 镜像测速、模型下载、加载、分批推理进度条与最终性能统计均默认展示在 `stderr`，`stdout` 保持纯净可直接管道重定向。

<p align="center">
  <img src="assets/figures/cli_demo.gif" alt="asr-mlx 命令行实时进度与性能统计演示" width="88%" />
</p>

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `audio ...` | *(必填)* | 一个或多个音视频文件路径（自动转 16kHz 单声道）。 |
| `--preset` | `cohere-nano` | 预设名（不带后缀为推荐配置，另提供 `-fast` 或 `-slow`，见下表）。 |
| `--model` | *(随预设)* | 指定模型名或本地模型目录，可配合 `--quant` 使用。 |
| `--quant` | *(随预设)* | 量化档位：`bf16`、`q8`、`q8-q6`、`q6`、`q8-q5`、`q8-q4`、`q4`。 |
| `--language` | `auto` | 语言代码（如 `zh`、`en`、`ja`），默认自动识别。 |
| `--format` | `text` | 输出格式：`text`、`json`（含拆句时间轴）、`srt`、`vtt`。 |
| `--json` | `false` | `--format json` 快捷方式。 |
| `--max-new-tokens` | `256` | 单段最大生成 token 数。 |
| `--list` | `false` | 列出全部模型与预设。 |

## 模型预设一览

每个模型统一提供两个预设：不加后缀为推荐配置，另配 `-fast`（极速轻量）或 `-slow`（原精度无损）。Apple M5 空载实测，准确率基于 FLEURS 240 句双语集：

| 预设 (`--preset`) | 模型 | 量化 | 显存 | 英文 WER | 中文 CER | 单并发 RTFx |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`cohere-nano`** *(默认)* | `cohere-nano` (456M) | `bf16` | 0.89 GB | 3.99% | 8.37% | **110.7x** |
| `cohere-nano-fast` | `cohere-nano` (456M) | `q8` | **0.51 GB** | — | — | **163.5x** |
| `cohere-2.0` | `cohere-2.0` (2.1B) | `q8-q6` | 2.23 GB | **3.31%** | 5.95% | **70.0x** |
| `cohere-2.0-fast` | `cohere-2.0` (2.1B) | `q4` | 1.28 GB | 3.39% | 6.02% | **84.3x** |
| `qwen3-asr-1.7b` | `qwen3-asr-1.7b` (2.0B) | `q8-q5` | 2.14 GB | 3.57% | **5.86%** | 23.7x |
| `qwen3-asr-1.7b-fast` | `qwen3-asr-1.7b` (2.0B) | `q8-q4` | 1.93 GB | 3.57% | 6.15% | 32.7x |
| `qwen3-asr-0.6b` | `qwen3-asr-0.6b` (0.78B) | `q8-q5` | 0.92 GB | 4.33% | 6.35% | 53.2x |
| `qwen3-asr-0.6b-slow` | `qwen3-asr-0.6b` (0.78B) | `bf16` | 1.88 GB | 4.81% | 6.63% | 27.8x |

### 为什么 `cohere-2.0`（2.1B）比 `qwen3-asr-1.7b`（2.0B）快约 3 倍？

单并发语音转写（`B=1`）的自回归解码阶段严格受限于内存带宽，每生成一个 token 都需要把全部解码器与词表输出头（`lm_head`）权重从统一内存读取一遍，而两个模型的参数分布截然不同：

- **`cohere-2.0`（重编码器 + 轻解码器）**：约 1.99B 参数集中在整段音频只需前向一次的 48 层 FastConformer 编码器；解码器仅 **8 层**、词表 **16,384**，`q8-q6` 量化下每 token 仅读取约 **105 MB**。
- **`qwen3-asr-1.7b`（音频塔 + 完整 LLM 解码器）**：解码器是完整的 **28 层 Qwen3-1.7B** 搭配 **151,936** 大词表输出头，`q8-q5` 量化下每 token 需读取约 **1,183 MB**（为 `cohere-2.0` 的 **11 倍**，其中仅 `lm_head` 就占 18%）。

因此在相同的 Apple Silicon 内存带宽下（两者纯解码均已跑满硬件有效带宽的 82%–96%），`cohere-2.0` 的解码速度天然更快；而 `qwen3-asr-1.7b` 依托完整的 28 层 LLM 语言建模能力，在中文识别上取得了最低的字符错误率（5.86% CER）。

完整硬件微基准、架构图、长音频并发评测与优化迭代详情请参阅 **[`docs/report.md`](docs/report.md)**。

## Python API

```python
from asr_mlx import AsrEngine

engine = AsrEngine(preset="cohere-nano")  # 或 "cohere-2.0", "qwen3-asr-1.7b" 等
res, duration_s = engine.transcribe_file("meeting.m4a", language="auto", return_timestamps=True)
print(res.text)
for seg in res.segments or []:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")
```

## 开源协议与致谢

- 代码采用 [MIT License](LICENSE) 开源；底层基于 [Apple MLX](https://github.com/ml-explore/mlx)。
- 模型权重分别归属 [Cohere Labs](https://huggingface.co/CohereLabs) 与 [Qwen Team](https://huggingface.co/Qwen)（Apache 2.0）。
