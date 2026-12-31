<div align="center">

# `asr-mlx`

**面向 Apple Silicon 的极简原生（MLX + Metal）高速语音识别引擎：统一支持 Cohere Transcribe 2.0（`nano` / `2.0`）与 Qwen3-ASR（`0.6B` / `1.7B`）**

[English](README.md) · [简体中文](README.zh-CN.md) · [技术评测报告](REPORT.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/运行时依赖-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`asr-mlx` 是一套专为 Apple Silicon 打造的统一、轻量级语音识别推理引擎与单一命令行工具（`asr-mlx`），原生支持 **4 个主流开源 ASR 模型**：
- **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)**（2.1B）与 **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)**（456M）
- **[Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)**（2.0B）与 **[Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)**（0.78B）

引擎直接基于 Apple MLX 与定制 Metal 内核构建，**运行时彻底移除 PyTorch、Transformers、SciPy 与 FFmpeg 依赖**。在 Apple M5 空载实测中，单并发可达 `nano-q8` **163x 实时**、`nano` BF16 **111x 实时**、`2.0` 量化 **70x–84x 实时**、`Qwen3-ASR-0.6B`（`q8-q5`）**53x 实时**、`Qwen3-ASR-1.7B`（`q8-q5`）**24x 实时**，长音频自动切段并发最高达 **461x 实时**。

<p align="center">
  <img src="assets/figures/pareto_frontier.png" alt="Apple M5 速度-精度帕累托前沿与中英双语识别表现" width="100%" />
</p>

## 核心特性

- **极简双依赖分发**：运行时仅依赖 `mlx` 与 `numpy`（全新虚拟环境共 4 个包：`asr-mlx`、`mlx`、`mlx-metal`、`numpy`），无需安装 PyTorch、Transformers、Tokenizers 或 FFmpeg。
- **一套引擎、单一命令、4 模型自由切换**：既可通过 `--preset` 直接加载每个模型经实测筛选的最多 2 个最佳 `(model, quant)` 预设，也可通过 `--model` + `--quant` 自由组合 `cohere-2.0`、`cohere-nano`、`qwen3-asr-1.7b`、`qwen3-asr-0.6b` 与任意量化档位。
- **深度 Apple Metal 算子优化**：Cohere 路径包含 5 个手写 Metal 内核（融合 FastConformer 下采样、分块 GLU+DWConv1d、批量 Cross-KV 归一化与融合 GPU Mel-STFT）及 2D 编译 GQA 解码器；Qwen3-ASR 路径采用融合 QKV / Gate-Up 的 Eager Metal QMV、局部 `@mx.compile` 与可复用 KV 缓冲池。
- **无损级精度混合量化**：默认 2.1B 预设 `--preset 2.0`（`q8-q6`）显存占用从 4.25 GB 降至 **2.23 GB**，与 BF16 保持 **100.0% top-1 logit 一致**且达 **70.0x RTFx**；Qwen3-ASR 的 `q8-q5` 档位显存减半同时精度持平或优于 BF16/Q8（`0.6B` 达 **53.2x**，`1.7B` 达 **23.7x**）。
- **长音频无感智能切段与自动并发**：直接传入任意格式音频（`.wav` / `.m4a` / `.mp3` / `.flac` / `.aac` / `.mp4`，通过系统内置 `afconvert` 与标准库 `wave` 解码）。`≤ 30s` 走零开销单句直通路径；`> 30s` 自动运行纯 NumPy 自适应底噪动态规划切段（只在真实句间停顿切分，**0 次切在句子中间**）并自动启用 GPU 并发批解码。
- **字幕拆句时间轴输出**：`--json` 默认输出带时间轴的拆句字幕 `segments`，并支持直接导出 `SRT` 与 `WebVTT`。Cohere 模型懒加载原生 10ms CTC + 词边界精修头（与官方 PyTorch + torchaudio 偏差 0.00 s）；Qwen3-ASR 使用零依赖能量停顿对齐。
- **下载源自动测速与国内源切换**：首次下载权重时并行向 `huggingface`、`modelscope`（魔搭国内源）与 `hf-mirror` 发起 512 KB Range 吞吐探测，自动切换至实测最快的可用源，支持断点续传与失败自动降级。

---

## 快速开始

### 环境要求

- **硬件**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5）
- **系统**：macOS 14+（非 WAV 格式自动调用系统内置 `/usr/bin/afconvert`）
- **Python**：3.11+

### 安装

推荐使用 [`uv`](https://docs.astral.sh/uv/) 一键安装独立命令行工具：

```bash
uv tool install git+https://github.com/ninehills/asr-mlx
```

或使用 `pip` 安装：

```bash
pip install git+https://github.com/ninehills/asr-mlx
```

本地源码安装：

```bash
git clone https://github.com/ninehills/asr-mlx.git
cd asr-mlx
uv tool install .
```

> 首次运行时会自动下载模型权重（优先复用已有的 `~/.cache/huggingface/hub` 缓存，否则通过 Python 标准库 `urllib` 下载至 `~/.cache/asr-mlx/models`）。下载前会自动并行探测 **Hugging Face**、**ModelScope（魔搭国内源）** 与 **hf-mirror** 的实时吞吐并切换到最快源；也可通过 `ASR_MLX_DOWNLOAD_SOURCE=huggingface|modelscope|hf-mirror`、`HF_ENDPOINT` 或 `HF_TOKEN` 环境变量手动指定。

---

## 命令行用法

```bash
# 默认模式：Cohere Transcribe 2.0（2.1B Q8-Q6 甜点配置，70x 实时，2.23 GB 内存）
asr-mlx recording.wav

# 切换至 Qwen3-ASR-1.7B（Q8-Q5 默认甜点：中文 CER 5.86% 全榜最低，2.14 GB 内存，23.7x 实时）
asr-mlx --preset qwen3-asr-1.7b meeting.m4a --stats

# 切换至 Qwen3-ASR-0.6B（Q8-Q5 默认：0.92 GB 内存，53.2x 实时）或 BF16 原精度
asr-mlx --preset qwen3-asr-0.6b lecture.mp3 --stats
asr-mlx --preset qwen3-asr-0.6b-bf16 lecture.mp3

# 或者显式拆分指定 --model 与 --quant
asr-mlx --model qwen3-asr-1.7b --quant q8 recording.wav

# 轻量极速模式：Cohere Transcribe 2.0 Nano（BF16 111x / Q8 163x 实时）
asr-mlx --preset nano clip.wav --stats
asr-mlx --preset nano-q8 clip.wav --stats

# 结构化 JSONL 输出（默认自动包含带时间轴的拆句字幕 `segments`）
asr-mlx --json clip1.wav clip2.m4a

# 直接导出标准 SRT / WebVTT 字幕文件（Cohere 与 Qwen3-ASR 均原生支持）
asr-mlx --format srt podcast.mp3 > podcast.srt
asr-mlx --preset qwen3-asr-1.7b --format vtt podcast.mp3 > podcast.vtt

# 查看所有支持的模型与精选最佳预设
asr-mlx --list
```

### 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `audio ...` | *(必填)* | 一个或多个音频文件路径（支持 `.wav`、`.m4a`、`.mp3`、`.flac`、`.aac`、`.mp4`）。 |
| `--preset` | `2.0` | 精选 `(model, quant)` 最佳预设（每个模型最多 2 个，详见 `--list`）。 |
| `--model` | *(随预设)* | 指定模型名（`cohere-2.0`、`cohere-nano`、`qwen3-asr-1.7b`、`qwen3-asr-0.6b`）或本地目录路径。 |
| `--quant` | *(随预设/模型)* | 权重量化模式：`bf16`、`q8`、`q8-q6`、`q6`、`q8-q5`、`q8-q4` 或 `q4`。 |
| `--language` | `auto` | 语言代码（如 `zh`、`en`、`ja`），省略或传 `auto` 时自动识别语种。 |
| `--format` | `text` | 输出格式：`text`（纯文本）、`json`（含拆句时间轴 `segments`）、`srt` 或 `vtt`。 |
| `--json` | `false` | `--format json` 快捷开关，按行输出结构化 JSON（默认含拆句字幕时间轴 `segments`）。 |
| `--max-new-tokens` | `256` | 单段音频最大生成 token 数。 |
| `--stats` | `false` | 在 `stderr` 打印模型加载耗时、推理耗时、实时倍数（RTFx）与切段数。 |
| `--list` | `false` | 列出所有支持的模型与精选最佳预设。 |

---

## 精选模型预设一览（每模型最多 2 个最佳配置）

| 预设 (`--preset`) | 模型 (`--model`) | 量化 (`--quant`) | 运行显存 | 热加载 | 240 句英文 WER | 240 句中文 CER | 空载 `B=1` RTFx | 适用场景 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`2.0`** *(默认)* | `cohere-2.0` (2.1B) | `q8-q6` | 2.23 GB | 0.42 s | **3.31%** | 5.95% | **70.0x** | **综合速度与双语精度默认首选** |
| `2.0-q4` | `cohere-2.0` (2.1B) | `q4` | 1.28 GB | 0.29 s | 3.39% | 6.02% | **84.3x** | 8 GB / 16 GB 内存 Mac 紧凑极速版 |
| `nano` | `cohere-nano` (456M) | `bf16` | 0.89 GB | **0.13 s** | 3.99% | 8.37% | **110.7x** | 极致低延迟无损 BF16 |
| `nano-q8` | `cohere-nano` (456M) | `q8` | **0.51 GB** | 0.14 s | — | — | **163.5x** | 极速与极低内存占用（长音频 `461x`） |
| **`qwen3-asr-1.7b`** | `qwen3-asr-1.7b` (2.0B) | `q8-q5` | 2.14 GB | 0.40 s | 3.57% | **5.86%** | **23.7x** | **全榜最低中文 CER** |
| `qwen3-asr-1.7b-q8` | `qwen3-asr-1.7b` (2.0B) | `q8` | 2.79 GB | 0.50 s | **3.31%** | 5.95% | 16.8x | Qwen3-ASR 最高双语精度 |
| **`qwen3-asr-0.6b`** | `qwen3-asr-0.6b` (0.78B) | `q8-q5` | **0.92 GB** | **0.22 s** | 4.33% | 6.35% | **53.2x** | 轻量高中文精度甜点（长音频 `50x`） |
| `qwen3-asr-0.6b-bf16` | `qwen3-asr-0.6b` (0.78B) | `bf16` | 1.88 GB | 0.38 s | 4.81% | 6.63% | 27.8x | 无损 BF16 原精度参考（`top-1 = 1.000`） |

> 量化模式会在首次加载时自动执行一次性权重量化，并原子化写入 `~/.cache/asr-mlx/quantized/` 缓存，后续启动秒级 mmap 加载。除上述精选预设外，仍可通过 `--model <模型> --quant <量化>` 自由组合任意配置。

---

## Python API 用法

```python
from asr_mlx import AsrEngine

# 加载任意精选预设（"2.0"、"2.0-q4"、"nano"、"qwen3-asr-1.7b"、"qwen3-asr-0.6b" 等）
engine = AsrEngine(preset="2.0")

# 也可显式指定模型与量化档位
# engine = AsrEngine(model="qwen3-asr-1.7b", quant_mode="q8-q5")

# 直接识别任意时长与格式的音频文件，并可选输出带时间轴的拆句字幕
result, duration_s = engine.transcribe_file("meeting.m4a", language="auto", return_timestamps=True)
print(result.text)
for seg in result.segments or []:
    print(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}")
```

---

## 架构与空载性能评测

<p align="center">
  <img src="assets/figures/architecture.png" alt="统一 Apple Silicon MLX + Metal 推理架构图" width="100%" />
</p>

<p align="center">
  <img src="assets/figures/sol_and_scaling.png" alt="分阶段耗时拆解（对比硬件光速上限）与长音频自动并发加速" width="100%" />
</p>

### 统一空载基准测试（Apple M5 10 核 GPU / 32 GB 统一内存）

准确率基于完整的 Google FLEURS 中英双语 **240 句评测集**（`120 en_us` + `120 cmn_hans_cn`，共 43.4 分钟音频，贪心解码）。全部速度指标均在同一套干净空载协议下测得（每档独立子进程、`~105–112 GB/s` 内存带宽、句间冷却消除连续烤机热降频），覆盖 `B=1` 单并发与长音频多句拼接流（**英文 152 s** / **中文 209 s**，自动切段 + GPU 并发批解码）：

| 模型与量化 | 运行显存 | 热加载 | 英文 WER | 中文 CER | `top-1` 一致率 | 空载 `B=1` RTFx | 解码 tok/s | 长音频 EN (152 s) | 长音频 ZH (209 s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cohere-nano` (`q8`)** | **0.51 GB** | 0.14 s | — | — | — | **163.5x** | **1,009.2** | **460.8x** (0.33 s) | **300.8x** (0.69 s) |
| **`cohere-nano` (`bf16`)** | 0.89 GB | **0.13 s** | 3.99% | 8.37% | **1.0000** | **110.7x** | 598.5 | **346.3x** (0.44 s) | 104.1x (2.00 s) |
| **`cohere-2.0` (`q4`)** | 1.28 GB | 0.29 s | 3.39% | 6.02% | 0.9928 | **84.3x** | **830.4** | 52.1x (2.92 s) | 52.3x (3.99 s) |
| **`cohere-2.0` (`q8-q6`)** *(默认)* | 2.23 GB | 0.42 s | **3.31%** | 5.95% | **1.0000** | **70.0x** | 549.8 | 43.8x (3.48 s) | 46.1x (4.53 s) |
| `cohere-2.0` (`q8`) | 2.27 GB | 0.45 s | **3.23%** | 5.93% | **1.0000** | 69.8x | 534.4 | 50.9x (2.98 s) | 47.9x (4.36 s) |
| `cohere-2.0` (`bf16`) | 4.25 GB | 0.90 s | 3.27% | **5.86%** | **1.0000** | 48.4x | 320.5 | 42.6x (3.57 s) | 36.8x (5.67 s) |
| **`qwen3-asr-0.6b` (`q8-q5`)** | **0.92 GB** | **0.22 s** | 4.33% | 6.35% | — | **53.2x** | **158.3** | **50.2x** (3.03 s) | **52.8x** (3.96 s) |
| `qwen3-asr-0.6b` (`bf16`) | 1.88 GB | 0.37 s | 4.81% | 6.63% | **1.0000** | 27.8x | 73.7 | 37.8x (4.02 s) | 39.2x (5.32 s) |
| **`qwen3-asr-1.7b` (`q8-q5`)** | **2.14 GB** | **0.37 s** | 3.57% | **5.86%** | — | **23.7x** | **62.6** | **22.5x** (6.75 s) | **24.9x** (8.39 s) |
| `qwen3-asr-1.7b` (`q8-q4`) | 1.93 GB | 0.40 s | 3.57% | 6.15% | — | **32.7x** | **90.3** | **28.1x** (5.41 s) | **33.2x** (6.29 s) |
| **`qwen3-asr-1.7b` (`q8`)** | 2.79 GB | 0.50 s | **3.31%** | 5.95% | — | 16.8x | 43.2 | 23.1x (6.59 s) | 28.2x (7.41 s) |
| `qwen3-asr-1.7b` (`bf16`) | 4.70 GB | 0.79 s | — | — | **1.0000** | 9.8x | 24.4 | 16.5x (9.21 s) | 20.2x (10.32 s) |

完整的硬件微基准测试、第一性原理 Roofline / 光速上限（SOL）推导、逐轮优化记录与 Qwen3-ASR 剖析，请参阅 **[技术工程报告 (`REPORT.md`)](REPORT.md)**。

---

## 复现评测与校验

如需运行完整的正确性校验与性能基准测试，可安装可选的 `eval` 依赖组：

```bash
uv sync --extra eval
.venv/bin/python sre/check/verify.py --skip-full-asr   # 快速 16 句 teacher-forced logit 一致性校验
.venv/bin/python sre/check/verify.py                   # 完整 240 句中英 WER/CER 校验
.venv/bin/python sre/bench/run.py --repeats 5          # 5 轮基准性能评测
```

---

## 致谢与开源协议

- **代码协议**：本项目代码采用 [MIT License](LICENSE) 开源。
- **模型权重**：
  - [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 与 [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) 由 **Cohere Labs** 发布（Apache 2.0）。
  - [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 与 [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) 由 **阿里云通义千问团队** 发布（Apache 2.0）。
- **底层框架**：基于 [Apple MLX](https://github.com/ml-explore/mlx) 构建。
