# Technical Report: Native Apple Silicon Inference Optimization (`asr-mlx`)

**Author**: Tao Yang · **Platform**: Apple M5 (10-Core CPU / 10-Core GPU with Metal 4 Neural Accelerators, 32 GB Unified Memory, macOS 27.2.1) · **Engine**: `asr-mlx` v0.2.0 (`mlx` + `numpy` only)

---

## Executive Summary

We design, benchmark, and systematically optimize a unified, zero-bloat Apple Silicon inference engine (`asr-mlx`) supporting **`CohereLabs/cohere-transcribe-2.0-nano`** (456M), **`CohereLabs/cohere-transcribe-2.0`** (2.1B), **`Qwen/Qwen3-ASR-0.6B`** (0.78B), and **`Qwen/Qwen3-ASR-1.7B`** (2.0B). Starting from first-principles hardware microbenchmarking and Roofline Speed-of-Light (SOL) modeling on Apple M5, we progress through five controlled BF16 optimization iterations, mixed-precision quantization, minimal 2-dependency packaging, adaptive-noise dynamic-programming long-audio segmentation with automatic GPU batching, and 28-layer Qwen3-ASR decoder optimization.

Key results under the unified clean idle benchmark protocol (`~105–112 GB/s` DRAM bandwidth, isolated subprocesses with inter-utterance cooling) and full **240-utterance bilingual Google FLEURS accuracy evaluation** (`120 en_us` + `120 cmn_hans_cn`, 43.4 min):

1. **`cohere-transcribe-2.0-nano` (456M)**: Reaches **110.7x RTFx** (`598.5 tok/s`, 0.89 GB RAM, `top-1 = 1.0000`, EN WER `3.99%`, ZH CER `8.37%`) in lossless BF16 and **163.5x RTFx** (`1,009.2 tok/s`, 0.51 GB RAM) in `q8`, scaling to **346x–461x RTFx** on long-form English audio.
2. **`cohere-transcribe-2.0` (2.1B)**: Reaches **48.4x RTFx** in lossless BF16 (`4.25 GB`, EN WER `3.27%`, ZH CER `5.86%`), **70.0x RTFx** in default **`q8-q6`** (`2.23 GB`, `top-1 = 1.0000`, EN WER `3.31%`, ZH CER `5.95%`), and **84.3x RTFx** in **`q4`** (`1.28 GB`, `830.4 tok/s`).
3. **`Qwen3-ASR-0.6B` & `1.7B`**: Reaches **53.2x RTFx** (`158.3 tok/s`, `0.92 GB`, EN WER `4.33%`, ZH CER `6.35%`) for `0.6B q8-q5` and **23.7x RTFx** (`62.6 tok/s`, `2.14 GB`, EN WER `3.57%`, **best ZH CER `5.86%`**) for `1.7B q8-q5`, with **100.0% top-1 agreement** vs HF PyTorch MPS in BF16.
4. **Minimal Distribution Footprint**: Stripped runtime dependencies to **`mlx` + `numpy` only** (4 packages total: `asr-mlx`, `mlx`, `mlx-metal`, `numpy`).

<p align="center">
  <img src="../assets/figures/pareto_frontier.png" alt="Figure 1: Speed-Accuracy Pareto Frontier & Bilingual Recognition Fidelity" width="100%" />
</p>

---

## 1. Hardware Microbenchmarking & Roofline Speed-of-Light (SOL)

Before writing any engine code, we measured the achievable silicon ceilings on the target **Apple M5** (`applegpu_g17g`, 10-core GPU, 32 GB Unified Memory, `mlx 0.33.0`, `torch 2.16.0`) via [`sre/microbench_m5.py`](../sre/microbench_m5.py) (raw data in [`sre/hardware_measured.json`](../sre/hardware_measured.json)):

| Microbenchmark Metric | Measured Achievable | Theoretical / Reference | Notes |
| --- | ---: | ---: | --- |
| Unified Memory Bandwidth (`read_sum`) | **128.43 GB/s** | 153.60 GB/s (LPDDR5X-9600) | 83.6% of peak; `copy` 126.63 GB/s, `triad` 126.41 GB/s |
| BF16 Dense GEMM (`4096³`, MPS / MLX) | **14.02 / 13.64 TFLOP/s** | ~16.0 TFLOP/s | FP16: 13.93 / 13.60 TFLOP/s; FP32: 9.24 TFLOP/s (MLX) |
| Roofline Ridge Point (`I* = P / BW`) | **109.1 FLOP/Byte** | 104.2 FLOP/Byte | Ops with `I < 109.1` are bandwidth-bound |
| Kernel Dispatch Overhead | **2.07 µs/op** (MLX compiled) | 4.08 µs/op (MPS eager) | MLX eager: 2.35 µs/op |

### Model Parameter Geometry & First-Principles SOL

Both Cohere Transcribe 2.0 models share the same FastConformer encoder (8x strided subsampling, 12.5 Hz frame rate) + GQA Transformer decoder architecture (`d_dec = 1024`, `n_q = 8`, `n_kv = 4`, `d_head = 128`, `V = 16,384`):

| Architecture Attribute | `cohere-transcribe-2.0-nano` | `cohere-transcribe-2.0` |
| --- | ---: | ---: |
| Encoder Layers × Hidden (`L_e × d_e`) | 24 × 768 | 48 × 1280 |
| Active Encoder + Cross-KV Params | 366.5M | 1,990.1M |
| Decoder Layers × Hidden (`L_d × d_d`) | 4 × 1024 | 8 × 1024 |
| Active Per-Token Decode + LM-Head Params | 75.5M (151.0 MB in BF16) | 151.0M (302.0 MB in BF16) |
| Unused Alignment Head (`aux_ctc`, excluded) | 13.45M | — |

Using the exact duration and token-count distribution of our 240-utterance corpus (2,606.66 s audio, ~10,275 generated tokens), we compute first-principles Achievable SOL ceilings (`sre/compute_asr_sol.py`):

| Model & Precision Regime | Enc+CrossKV SOL | Decode SOL | Total Wall SOL | Decode tok/s SOL | E2E RTFx SOL | Bottleneck Regime |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`nano` BF16 (Achievable)** | 1.82 s (12.9%) | **12.31 s (87.1%)** | **14.13 s** | 835.3 tok/s | **184.49x** | Strictly Decoder BW-bound |
| *`nano` What-if Q8 / Q4* | 1.74 s / 1.74 s | 6.27 s / 3.24 s | 8.00 s / 4.98 s | 1,641 / 3,171 | *325.8x / 523.7x* | Decoder BW → Balanced |
| **`2.0` BF16 (Achievable)** | 9.83 s (31.0%) | **21.90 s (69.0%)** | **31.74 s** | 468.8 tok/s | **82.14x** | Decoder BW (69%) + Enc Compute (31%) |
| *`2.0` What-if Q8 / Q4* | 9.36 s / 9.36 s | 11.17 s / 5.81 s | 20.54 s / 15.17 s | 919.1 / 1,769 | *126.9x / 171.8x* | Balanced → Encoder Compute-bound |

**Key Physics Insight**:
- In single-concurrency decoding (`B=1`), arithmetic intensity is `I ≈ 1 FLOP/Byte << 109.1`: every generated token streams 151 MB (`nano`) or 302 MB (`2.0`) of BF16 decoder + LM-head weights from unified memory.
- In `2.0`, the 48-layer encoder (`1.99B` params) shifts the workload balance: while BF16 is still 69% decoder-bandwidth-bound, quantizing the decoder (`Q6`/`Q4`) pushes `2.0` toward encoder compute saturation, explaining why mixed-precision **`q8-q6`** and **`q8-q4`** sit directly on the Pareto knee.

---

## 2. Frozen Bilingual Evaluation Protocol

To make every iteration reproducible and strictly comparable, we froze a duration-stratified bilingual dataset from **Google FLEURS** (`sre/prepare_dataset.py`, manifest SHA-256 `33edacfa...`):
- **Evaluation Set**: **240 utterances** (`120 en_us` + `120 cmn_hans_cn`), total duration **2,606.66 s** (43.44 min), median duration **10.1 s** (range 2.1 s – 29.8 s).
- **Disjoint Warmup Set**: 6 separate utterances (`3 en_us` + `3 cmn_hans_cn`) executed prior to timed runs to warm Metal shader caches and JIT graphs without contaminating the evaluation set.
- **Correctness Gates** (`sre/check/verify.py`):
  1. **16-sample teacher-forced logit parity** against the frozen HF MPS BF16 reference (`top-1 agreement`, `mean_kl`, `max_abs_diff`).
  2. **Full 240-utterance ASR quality**: English Word Error Rate (WER) and Chinese Character Error Rate (CER) via standard `jiwer` normalization.
- **Multimodal Audio Label Audit**: We independently audited 24 raw `.wav` clips (12 EN + 12 ZH) via native multimodal audio inspection and confirmed 24/24 clips contain genuine aligned speech. *(Methodological note: FLEURS Chinese transcripts occasionally include unspoken parenthetical English acronyms, contributing ~2 percentage points to raw ZH CER across all models equally; all tables in this report and README report standard unmodified frozen FLEURS WER/CER.)*

---

## 3. Five-Iteration BF16 Optimization of `cohere-transcribe-2.0-nano`

Each iteration isolated a single hypothesis against the frozen harness (`sre/ledger.jsonl`), validated with 5 authoritative full-corpus runs (median reported) and full correctness gates:

| Iter | Commit | Mechanism | 5-Run Median RTFx | Wall (s) | % BF16 SOL | Step Gain | Cumul. Gain | 5-Run Spread | EN WER | ZH CER | `mean_kl` | `top-1` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `7dbf919` | HF Transformers MPS BF16 baseline | **93.851x** | 27.775 | 50.9% | — | — | 3.68% | 3.949% | 8.396% | 0.0 | 1.0000 |
| 1 | `75589e1` | Native MLX BF16 engine + BN fold + precomputed cross-KV | **105.522x** | 24.703 | 57.2% | +12.44% | +12.44% | 10.95% | 3.949% | 8.440% | 8.32e-5 | 1.0000 |
| 2 | `40056d6` | Full-encoder `shapeless` compile + 0.5 FFN fold + 512 MB cache cap | **121.852x** | 21.392 | 66.0% | +15.48% | +29.84% | 26.80%* | 3.949% | 8.440% | 8.32e-5 | 1.0000 |
| 3 | `2961135` | Lean 2D decoder (`slice_update`, `addmm`, compiled prefill, growing KV) | **128.972x** | 20.211 | 69.9% | +5.84% | +37.42% | 7.80% | 3.949% | 8.440% | 8.32e-5 | 1.0000 |
| 4 | `0573496` | 5 custom Metal encoder kernels + 2D contiguous NN encoder weights | **131.567x** | 19.812 | 71.3% | +2.01% | +40.19% | 5.48% | 3.949% | 8.440% | **6.35e-5** | 1.0000 |
| 5 | `51f0251` | Zero-PyTorch GPU Mel-STFT (fused Metal pre-kernel + `mx.fft.rfft`) | **135.199x** | **19.280** | **73.3%** | +2.76% | **+44.06%** | **0.85%** | **3.986%** | **8.374%** | 2.54e-4 | **1.0000** |

*\*Runs 4–5 of Iter 2 exhibited fanless MacBook Air M5 thermal throttling after ~90 s of continuous combined CPU+GPU load; moving Mel-STFT onto GPU in Iter 5 eliminated CPU SoC heat and collapsed 5-run spread from 26.8% down to **0.85%**.*

### Stage-Level Wall-Time Decomposition (`nano` BF16)

| Stage | Baseline (`7dbf919`) | Final (`51f0251`) | Speedup | Achievable BF16 SOL | Final Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mel Preprocessing (`prep_s`) | 0.887 s | **0.168 s** (~0.04 s pipelined) | **5.27x** | ~0.00 s | 0.9% |
| Encoder + Cross-KV (`enc_s`) | 7.028 s | **4.343 s** | **1.62x** | 1.820 s | 22.1% |
| Autoregressive Decoder (`dec_s`) | 20.977 s (`490.2 tok/s`) | **15.157 s** (`678.1 tok/s`) | **1.38x** | 12.310 s (`835.3 tok/s`) | 77.0% |
| Detokenize / Other | 0.088 s | **0.018 s** | **4.92x** | ~0.00 s | 0.1% |
| **Non-Staged 5-Run Median Total** | **27.775 s (`93.85x`)** | **19.280 s (`135.20x`)** | **1.441x** | **14.129 s (`184.49x`)** | **100%** |
| Utterance Latency (mean / p50 / p99) | 115.7 / 107.3 / 275.6 ms | **80.3 / 74.3 / 198.3 ms** | **1.44x** | 58.9 ms mean | — |

### Key Engineering Mechanisms

1. **Structural Redundancy Elimination (Iter 1)**: HF Transformers recomputed the encoder projection and cross-attention K/V inside every decode step. Folding `BatchNorm1d` into `depthwise_conv` weights at load time and precomputing cross-KV once per utterance eliminated redundant work immediately.
2. **Graph Compilation & Metal Buffer Pool Hygiene (Iter 2)**: Compiling all 24 Conformer layers + projector + cross-KV as a single `shapeless=True` MLX graph removed Python dispatch overhead. Crucially, dynamic sequence lengths caused MLX's default Metal allocator cache to balloon to **7.63 GB**, thrashing unified memory pages; capping `mx.set_cache_limit(512 MB)` reduced resident cache to **0.54 GB** and stabilized allocation latency.
3. **Lean 2D Decoder Reaching 86% of Hardware GEMV Floor (Iter 3)**: Replaced `mx.where` full-cache copies and `mx.take` gathers with in-place `mx.slice_update`, eliminated `T=1` transposes, fused bias + residual projections into 2D `mx.addmm`, compiled the 4-layer prompt prefill, and switched to a growing KV cache (`80 → 264`). Per-token latency hit **1.389 ms/tok** (86% of Apple M5's measured `1.192 ms/tok` isolated GEMV floor).
4. **Five Custom Apple Metal Compute Kernels (Iter 4, [`metal_kernels.py`](../src/asr_mlx/metal_kernels.py))**:
   - `sub_c0c2_1x4` (fused `conv0 + SiLU + conv2 + bias`): **5.2x** faster than unfused MLX ops.
   - `sub_c5_1x4` (fused `conv3_bias + SiLU + conv5 + bias`): **5.0x** faster.
   - `sub_c6_silu_tr` (fused `conv6_bias + SiLU + NHWC→NTC transpose`).
   - `enc_glu_dw1d_t64` (shared-memory tiled `pw1_bias + GLU + depthwise_conv1d(K=9) + bias + SiLU` in FP32 accumulation — also tightened `mean_kl` from `8.32e-5` to `6.35e-5`).
   - `enc_cross_kv_norm_tr` (batched simdgroup LayerNorm + multi-head transpose across all decoder layers in one launch).
   All five kernels were parameterized for arbitrary `enc_hidden % 32 == 0` and arbitrary `dec_layers_n`, supporting both `nano` (24L×768 / 4L) and `2.0` (48L×1280 / 8L) with zero code duplication.
5. **Zero-PyTorch GPU Mel-STFT (Iter 5, [`features.py`](../src/asr_mlx/features.py))**: Replaced CPU PyTorch/SciPy STFT with a fused Metal pre-kernel (`dither + preemphasis + Hann windowing`) feeding `mx.fft.rfft` and compiled Slaney 128-bin log-mel normalization directly in unified memory (`0.17 ms/utt` effective).

### Verified Dead Ends (Documented to Save Future Effort)

| Hypothesis Tested | Empirical Result | Root Cause |
| --- | --- | --- |
| Built-in `aux_ctc.heads.8` speculative drafting | Rejected | Verified on HF reference to be a Bayes-Risk forced-alignment head; raw argmax collapses to a single class (`8834`). |
| `FP16` weights/compute on Apple M5 | Rejected | Native `BF16` matches checkpoint dtype and marginally beat FP16 GEMVs (`0.2639 ms` vs `0.2695 ms`). |
| `mxfp8` / `mxfp4` encoder quantization on M5 | Rejected | Slower than standard `affine q8g128` (`0.163 ms` / `0.152 ms` vs `0.132 ms`) on M5 GPU. |
| Encoder `T_enc` multiple-of-16/32/64 masked padding | Rejected (`+21..58 ms`) | M5 Steel GEMM kernels already handle arbitrary `T_enc` cleanly; extra padded frames add wasted FLOPs. |
| Multi-step decode chunking (`sync_k >= 2`) | Rejected (`-0.7%` to `-5.2%`) | `sync_k=1` overlaps its single post-EOS step with next-utterance submission; `sync_k >= 2` wastes speculative tokens past EOS. |

---

## 4. Scaling & Mixed-Precision Quantization of `cohere-transcribe-2.0` (2.1B)

To break through the BF16 decoder bandwidth wall (`302 MB/token`) without degrading transcription fidelity, we implemented asymmetric affine quantization modes (`quant_mode: bf16 | q8 | q8-q6 | q6 | q8-q5 | q8-q4 | q4`, group size `128` for encoder Q8 and `64` for decoder Q6/Q4) backed by an atomic local pre-quantized safetensors cache (`~/.cache/asr-mlx/quantized/`):

| Model / Preset | Quantization | EN WER | ZH CER | Avg Err | 16-Sample `top-1` | `mean_kl` | Active RAM | Warm Load | Idle `B=1` RTFx | Decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2.0-bf16` MLX | `bf16` | 3.272% | **5.862%** | **4.567%** | 1.0000 | 8.10e-5 | 4.25 GB | 0.90 s | 48.4x | 320.5 |
| `2.0-q8` MLX | `Enc Q8 + Dec Q8` | **3.234%** | 5.928% | 4.581% | **1.0000** | 1.13e-4 | 2.27 GB | 0.45 s | 69.8x | 534.4 |
| **`2.0` MLX (Default)** | **`Enc Q8 + Dec Q6`** | **3.310%** | **5.950%** | **4.630%** | **1.0000** | 1.72e-4 | **2.23 GB** | **0.42 s** | **70.0x** | **549.8** |
| `2.0-q4` MLX | `Enc Q4 + Dec Q4` | 3.385% | 6.016% | 4.700% | 0.9928 | 1.07e-3 | **1.28 GB** | **0.29 s** | **84.3x** | **830.4** |

*(EN WER, ZH CER, and 16-sample logits measured on the full 240-utterance corpus; speeds measured under the unified cooled idle protocol in Section 7.)*

**Why `q8-q6` is the Default for `2.0`**:
- Quantizing the 48-layer encoder to `Q8 (group=128)` halves its memory footprint (4.25 GB → 2.23 GB) and accelerates memory-bound short clips while keeping encoder representation distortion negligible (`mean_kl = 1.13e-4`).
- Quantizing the bandwidth-bound decoder + LM head to `Q6 (group=64)` increases decode throughput from `320.5 → 549.8 tok/s` while retaining **100.0% top-1 agreement** with BF16 (`EN WER 3.310%`, identical to HF MPS).
- Pre-quantized safetensors caching eliminates on-the-fly quantization cost, bringing cold-process warm-cache load time down to **`0.29–0.42 s`**.

---

## 5. Smart Long-Audio Segmentation & Auto-Batched GPU Decoding

Real-world audio often exceeds Cohere Transcribe's native 30-second encoder window. Naive fixed-window slicing cuts mid-word and destroys contextual recognition at boundaries, while sequential chunk decoding leaves GPU arithmetic units underutilized (`I ≈ 1 << 109.1`).

<p align="center">
  <img src="../assets/figures/sol_and_scaling.png" alt="Figure 2: Stage-Level Wall-Time Decomposition and Long-Audio Scaling" width="100%" />
</p>

### Adaptive-Noise DP Pause Segmenter ([`segmenter.py`](../src/asr_mlx/segmenter.py))

1. **Zero-Overhead Fast Path**: Recordings `≤ 30.0 s` bypass segmentation entirely (`B=1` direct path).
2. **Adaptive Noise-Floor Estimation**: Computes 10 ms frame RMS energy in pure NumPy and estimates the ambient noise floor from the lower energy percentile, automatically adapting to both studio recordings and noisy environments (`-40 dB` continuous noise).
3. **Global Dynamic Programming Cut Selection**: Identifies candidate silence/pause runs (`≥ 350 ms`) and runs DP over segment bounds `[6 s, 30 s]` (target ~22–26 s) to maximize pause depth and duration while avoiding short trailing fragments.
4. **Speed & Accuracy**: Processes **10 minutes of 16 kHz audio in 2.76 ms** on CPU and placed **100% of cut boundaries inside genuine inter-sentence pauses** (0 mid-sentence cuts) across clean and `-40 dB` noisy multi-sentence streams.

### Automatic Batched GPU Decoding ([`mlx_model.py`](../src/asr_mlx/mlx_model.py) & [`qwen3_mlx_model.py`](../src/asr_mlx/qwen3_mlx_model.py))

When segmentation yields multiple chunks, the engine automatically batches decoder execution on GPU (`max_batch = 8` for `2.0`, `max_batch = 12` for `nano`, and left-padded batched decoding for `Qwen3-ASR`):
- **Bucketed Cross-Attention Masking**: Encoded chunk sequences are padded to `padded_t = ceil(max_t / 64) * 64` (at most 6 buckets across 0–30 s) with an exact boolean `cross_mask` passed to `mx.fast.scaled_dot_product_attention`, enabling shape-cached `mx.compile` without graph explosion.
- **Exact Parity**: Verified **8/8 exact token and text parity** vs sequential `B=1` decoding across `nano`, `2.0`, `2.0-bf16`, and `2.0-q8-q4`.
- **Long-Stream Accuracy**: Keeping adjacent sentences inside clean 20–26 s pause-aligned chunks improved English WER from `2.70% → 1.80%–2.10%` on `2.0 (q8-q6)` while holding Chinese CER at `4.54%–4.88%`. Full unified idle long-audio throughput numbers across all 4 models are reported in Section 7.

---

## 6. Minimal 2-Dependency Distribution Architecture

<p align="center">
  <img src="../assets/figures/architecture.png" alt="Figure 3: Unified Apple Silicon MLX + Metal Inference Architecture" width="100%" />
</p>

To make distribution effortless (`uv tool install` / `pip install`), we eliminated every heavy ML and media dependency from the runtime path:

| Subsystem | Removed Dependency | Zero-Bloat Replacement in `asr-mlx` | Parity / Verification |
| --- | --- | --- | --- |
| Deep Learning Runtime | `torch`, `transformers`, `safetensors` | Native `mlx` (`mx.load` safetensors) + 5 Metal kernels | `top-1 = 1.0000` (`nano` & `2.0`) |
| Audio Decoding & Resampling | `torchaudio`, `soundfile`, `librosa`, `ffmpeg` | Stdlib `wave` (16 kHz PCM fast path) + macOS `/usr/bin/afconvert` | Verified on `.wav`, `.m4a`, `.mp3`, `.flac` |
| Mel Spectrogram | `torch.stft`, `scipy` | GPU Metal pre-kernel + `mx.fft.rfft` + Slaney filterbank | `0.17 ms/utt`, `mean_kl = 2.54e-4` |
| Tokenizer & Detokenizer | `tokenizers`, `sentencepiece` | Pure-Python `SimpleTokenizer` parsing `tokenizer.json` | **240/240** exact decode match (both models) |
| Model Snapshot Resolver | `huggingface_hub` | Offline `~/.cache/huggingface/hub` lookup + stdlib `urllib` fallback | Tested in isolated 4-package venv |

Final clean wheel installation footprint: **4 packages total** (`asr-mlx`, `mlx`, `mlx-metal`, `numpy`).

---

## 7. Extending the Unified Engine to Qwen3-ASR (`0.6B` & `1.7B`)

We extended the same zero-bloat MLX runtime (`mlx` + `numpy` only) to support **[Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)** (18L Audio Tower + 28L Qwen3 LLM, 151,936 vocab) and **[Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)** (24L Audio Tower + 28L Qwen3 LLM, 151,936 vocab):
- **Zero-Dep Frontend & Tokenizer**: GPU MLX Whisper 128-mel extractor (`qwen3_features.py`, `mean_abs < 1e-4` vs `Qwen3ASRFeatureExtractor`) and pure-Python GPT-2 byte-level BPE tokenizer + `<asr_text>` parser (`qwen3_tokenizer.py`, 100% prompt/decode parity).
- **Exact BF16 Parity vs Official HF PyTorch MPS**:
  - `Qwen3-ASR-0.6B` BF16: audio emb cosine `0.99959`, 233-token teacher-forced `mean_kl = 2.22e-4`, **`top-1 = 1.0000`**, `8/8` exact text match, `3.17x` faster inference and `63x` faster startup (`0.31 s` vs `19.51 s`).
  - `Qwen3-ASR-1.7B` BF16: audio emb cosine `0.99936`, 176-token teacher-forced `mean_kl = 1.50e-4`, **`top-1 = 1.0000`**, `6/6` exact text match, `1.70x` faster inference and `58x` faster startup (`0.71 s` vs `41.20 s`).

### Key Apple Silicon Optimization Findings for 28-Layer LLM Decoders

1. **Monolithic 28-Layer `mx.compile` Regression on Quantized QMV (`+3.1x` fix)**: Unlike Cohere's shallow 4–8L decoder, wrapping Qwen3's 28-layer `mx.quantized_matmul` decoder + 56 KV cache tensors inside one `mx.compile` graph degraded `q4` throughput by `3.1x` (`28.1 ms/tok` vs `9.1 ms/tok` eager). Switching to fused `QKV` + `Gate-Up` eager Metal QMV (`-43%` dispatches) with targeted `@mx.compile` `_swiglu` / `_bias_gelu` boosted `0.6B q4` microbench decode from `33.0 → 163.4 tok/s` (`5.0x`).
2. **Reusable KV Pool & Minimal `async_eval` Dependency (`+48%` win)**: Removing 56 redundant KV array descriptors from `mx.async_eval(queued_tok, *kv_k, *kv_v)` (since `queued_tok` already transitively evaluates every updated KV slice via SDPA) and reusing pre-allocated KV buffers cut single-utterance wall time from `327.6 ms → 221.7 ms` (`+48%`) with `0/8` determinism diff.
3. **Why `q8-q5` (`Enc Q8 + Dec Q5`) Dominates Both Qwen3-ASR Sizes**:
   - On M5, `bits=6` suffers a 3x bandwidth drop on Qwen3's 151,936-wide `lm_head` (`18.2 GB/s` vs `90–109 GB/s` for `q4`/`q5`/`q8`), `Q3` collapses bilingual accuracy (`EN 35%–90%` on `0.6B`), and `mxfp4` drops 3.4x at `M=8` (`23.3 ms` vs `6.8 ms` affine). `q8-q5` preserves full `bf16`/`q8` accuracy while cutting active RAM by `51%–55%`, and `q8-q4` offers an extra `+20%–35%` single-model throughput option on `1.7B` (`32.7x` B=1, `33.2x` long ZH).
4. **Long-Audio Batched Pipeline Breakthrough (`+23%` to `+37%` on `1.7B`)**:
   - **Per-Chunk Causal Prefill**: Replacing left-padded 4D-boolean-mask batched prefill with per-chunk `mask="causal"` prefill eliminated wasted left-pad compute and unlocked hardware Flash-Causal SDPA, cutting `B=9` prefill latency by **`2.19x`** on `0.6B` (`896 → 409 ms`) and **`1.32x`** on `1.7B` (`3,866 → 2,928 ms`) while reducing peak memory by ~80%.
   - **Zero-Padding `encode_audio_batch` + Single-Pass Batching (`max_batch=12/10`) + Lazy Active-Batch Compaction**: Merging all chunks through one `conv_stem` and unified full-104 windows (`mask=None`), keeping 2–3 minute recordings inside one decode pass, and lazily compacting finished sequences (`dead >= 2` or `alive == 1`) boosted `1.7B q8` long ZH from `20.6x → 28.2x` (`+36.9%`) and `1.7B bf16` from `15.2x → 20.2x` (`+32.9%`).
5. **First-Principles Roofline Comparison (Why Cohere 2.0 Decodes Faster than Qwen3-ASR at `B=1`)**:
   - `Cohere-2.0` uses a shallow **8-layer, 16,384-vocab** decoder (~105 MB/tok in `q8-q6`), whereas `Qwen3-ASR` uses a full **28-layer Qwen3 LLM + 151,936-vocab `lm_head`** (`410 MB/tok` for `0.6B q8-q5`, `1,183 MB/tok` for `1.7B q8-q5` — **4x** and **11.3x** more memory traffic per token). Our MLX engine already sustains **82%–96% of Apple M5's achievable LPDDR5X bandwidth** during pure decode (`~90 GB/s` on `0.6B`, `~108 GB/s` on `1.7B q8-q4`). Adaptive lossless speculative decoding (`0.6B` draft → `1.7B` verify) was also prototyped and confirmed `1.22x` average (`1.69x` peak) speedup with `15–16/16` exact token parity, though single-model `1.7B q8-q4` already matches its speed (`32.7x`) without adding `0.9 GB` second-model RAM overhead.

### Full 240-Utterance Bilingual Accuracy & Unified Idle 4-Model Speed Comparison

*(Accuracy evaluated on full 240 utterances; all speeds measured back-to-back under the clean cooled idle protocol at `~105–112 GB/s` DRAM bandwidth in isolated subprocesses.)*

| Model & Quant | Active RAM | Warm Load | 240-Utt EN WER | 240-Utt ZH CER | Idle `B=1` RTFx | Decode tok/s | Long EN (152 s) | Long ZH (209 s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cohere-nano` (`q8`)** | **0.51 GB** | 0.14 s | — | — | **163.5x** | **1,009.2** | **460.8x** (0.33 s) | **300.8x** (0.69 s) |
| **`cohere-nano` (`bf16`)** | 0.89 GB | **0.13 s** | 3.99% | 8.37% | **110.7x** | 598.5 | **346.3x** (0.44 s) | 104.1x (2.00 s) |
| **`cohere-2.0` (`q4`)** | 1.28 GB | 0.29 s | 3.39% | 6.02% | **84.3x** | **830.4** | 52.1x (2.92 s) | 52.3x (3.99 s) |
| **`cohere-2.0` (`q8-q6`)** | 2.23 GB | 0.42 s | **3.31%** | 5.95% | **70.0x** | 549.8 | 43.8x (3.48 s) | 46.1x (4.53 s) |
| `cohere-2.0` (`q8`) | 2.27 GB | 0.45 s | **3.23%** | 5.93% | 69.8x | 534.4 | 50.9x (2.98 s) | 47.9x (4.36 s) |
| `cohere-2.0` (`bf16`) | 4.25 GB | 0.90 s | 3.27% | **5.86%** | 48.4x | 320.5 | 42.6x (3.57 s) | 36.8x (5.67 s) |
| **`qwen3-asr-0.6b` (`q8-q5`)** | **0.92 GB** | **0.22 s** | 4.33% | 6.35% | **53.2x** | **158.3** | **50.2x** (3.03 s) | **52.8x** (3.96 s) |
| `qwen3-asr-0.6b` (`bf16`) | 1.88 GB | 0.37 s | 4.81% | 6.63% | 27.8x | 73.7 | 37.8x (4.02 s) | 39.2x (5.32 s) |
| **`qwen3-asr-1.7b` (`q8-q5`)** | **2.14 GB** | **0.37 s** | 3.57% | **5.86%** | **23.7x** | **62.6** | **22.5x** (6.75 s) | **24.9x** (8.39 s) |
| `qwen3-asr-1.7b` (`q8-q4`) | 1.93 GB | 0.40 s | 3.57% | 6.15% | **32.7x** | **90.3** | **28.1x** (5.41 s) | **33.2x** (6.29 s) |
| **`qwen3-asr-1.7b` (`q8`)** | 2.79 GB | 0.50 s | **3.31%** | 5.95% | 16.8x | 43.2 | 23.1x (6.59 s) | 28.2x (7.41 s) |
| `qwen3-asr-1.7b` (`bf16`) | 4.70 GB | 0.79 s | — | — | 9.8x | 24.4 | 16.5x (9.21 s) | 20.2x (10.32 s) |

Based on this Pareto frontier, each of the 4 models exposes two canonical `--preset` entries (`<model>` recommended, plus `<model>-fast` or `<model>-slow`: `cohere-nano`/`cohere-nano-fast`, `cohere-2.0`/`cohere-2.0-fast`, `qwen3-asr-1.7b`/`qwen3-asr-1.7b-fast`, `qwen3-asr-0.6b`/`qwen3-asr-0.6b-slow`, with `cohere-nano` as default), while `--model` + `--quant` remains available for arbitrary combinations.
