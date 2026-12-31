"""Native Apple MLX inference implementation of Qwen3-ASR (0.6B & 1.7B) in BF16 and quantized modes.

Optimized for Apple Silicon:
- Fused QKV and Gate-Up projections across all 28 Qwen3 decoder layers (-43% Metal dispatches).
- Eager Metal GEMV/QMV + `@mx.compile` SwiGLU + in-place KVCache slicing (`mask=None`) with
  1-token `mx.async_eval` pipelining — avoids MLX's monolithic 28-layer compile regression on
  quantized matmuls (3.5x-5x faster decode, 0ms bucket recompilation).
- Batched windowed audio-tower attention (`window=104`) with fused QKV.
- Pre-quantized safetensors cache under `~/.cache/asr-mlx/quantized/` (~0.2s warm load).
- Left-padded concurrent batched GPU decoding for multi-chunk long audio.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .mlx_model import QUANT_MODES, QuantWeight, _collect_arrays, _get_q, _put_q

LinearWeight = mx.array | QuantWeight
_QWEN_QUANT_CACHE_VERSION = "v3"


@mx.compile
def _swiglu(g: mx.array, u: mx.array) -> mx.array:
    return nn.silu(g) * u


@mx.compile
def _bias_gelu(x: mx.array, b: mx.array) -> mx.array:
    return nn.gelu(x + b)


def _qwen_quant_cache_path(root: Path, quant_mode: str) -> Path:
    if root.parent.name == "snapshots" and root.parent.parent.name:
        model_dir_name = f"{root.parent.parent.name}_{root.name[:12]}"
    else:
        model_dir_name = root.name
    fname = f"{model_dir_name}_{quant_mode}_{_QWEN_QUANT_CACHE_VERSION}.safetensors"
    primary = Path.home() / ".cache" / "asr-mlx" / "quantized" / fname
    if primary.exists():
        return primary
    legacy = Path.home() / ".cache" / "cohere-asr" / "quantized" / fname
    if legacy.exists():
        return legacy
    return primary


def _load_safetensors_dir(root: Path) -> dict[str, mx.array]:
    single = root / "model.safetensors"
    if single.exists():
        return mx.load(str(single))
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
        merged: dict[str, mx.array] = {}
        for shard in shards:
            merged.update(mx.load(str(root / shard)))
        return merged
    shards = sorted(root.glob("model-*.safetensors"))
    if shards:
        merged = {}
        for shard in shards:
            merged.update(mx.load(str(shard)))
        return merged
    raise FileNotFoundError(f"No safetensors weights found in {root}")


def _build_sinusoids_pos_emb(length: int, channels: int, max_timescale: float = 10000.0) -> mx.array:
    half = channels // 2
    log_inc = math.log(max_timescale) / (half - 1)
    inv = np.exp(-log_inc * np.arange(half, dtype=np.float64))
    scaled = np.arange(length, dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)
    return mx.array(emb).astype(mx.bfloat16)


def _post_cnn_len(n: int) -> int:
    if n <= 0:
        return 0
    for _ in range(3):
        n = (n - 1) // 2 + 1
    return n


def compute_qwen_audio_token_len(valid_mel_frames: int, n_window: int = 50) -> int:
    chunk_len = n_window * 2
    return (valid_mel_frames // chunk_len) * 13 + _post_cnn_len(valid_mel_frames % chunk_len)


@dataclass
class AudioLayerWeights:
    attn_norm_w: mx.array
    attn_norm_b: mx.array
    qkv_w: LinearWeight
    qkv_b: mx.array
    out_w: LinearWeight
    out_b: mx.array
    ffn_norm_w: mx.array
    ffn_norm_b: mx.array
    fc1_w: LinearWeight
    fc1_b: mx.array
    fc2_w: LinearWeight
    fc2_b: mx.array


@dataclass
class TextLayerWeights:
    in_norm: mx.array
    qkv_w: LinearWeight
    q_norm: mx.array
    k_norm: mx.array
    o_w: LinearWeight
    post_norm: mx.array
    gate_up_w: LinearWeight
    down_w: LinearWeight


class Qwen3AsrMLXModel:
    """Optimized native MLX Qwen3-ASR model supporting 0.6B & 1.7B in BF16 and affine quantized modes."""

    def __init__(
        self,
        model_path: str | Path,
        cache_limit_mb: int = 512,
        init_kv_cache_len: int = 256,
        quant_mode: str = "bf16",
    ) -> None:
        if quant_mode not in QUANT_MODES:
            valid = ", ".join(QUANT_MODES.keys())
            raise ValueError(f"Unknown quant_mode {quant_mode!r}. Valid modes: {valid}")

        mx.set_cache_limit(int(cache_limit_mb) * 1024 * 1024)
        self.init_kv_cache_len = int(init_kv_cache_len)
        self.quant_mode = quant_mode
        self._quant_spec = QUANT_MODES[quant_mode]

        root = Path(model_path)
        self._model_root = root
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg["thinker_config"]
        acfg = tcfg["audio_config"]
        lcfg = tcfg["text_config"]

        # Audio tower config
        self.aud_d_model = int(acfg["d_model"])
        self.aud_layers_n = int(acfg["encoder_layers"])
        self.aud_heads = int(acfg["encoder_attention_heads"])
        self.aud_head_dim = self.aud_d_model // self.aud_heads
        self.aud_scale = self.aud_head_dim**-0.5
        self.aud_n_window = int(acfg.get("n_window", 50))
        self.aud_n_window_infer = int(acfg.get("n_window_infer", 800))
        self.aud_window_aftercnn = 13 * (self.aud_n_window_infer // (2 * self.aud_n_window))
        self.aud_max_pos = int(acfg.get("max_source_positions", 1500))

        # Language model config
        self.dec_hidden = int(lcfg["hidden_size"])
        self.dec_layers_n = int(lcfg["num_hidden_layers"])
        self.dec_heads = int(lcfg["num_attention_heads"])
        self.dec_kv_heads = int(lcfg["num_key_value_heads"])
        self.dec_head_dim = int(lcfg["head_dim"])
        self.dec_inter = int(lcfg["intermediate_size"])
        self.dec_q_dim = self.dec_heads * self.dec_head_dim
        self.dec_kv_dim = self.dec_kv_heads * self.dec_head_dim
        self.dec_scale = self.dec_head_dim**-0.5
        self.dec_eps = float(lcfg["rms_norm_eps"])
        self.dec_rope_base = float(lcfg["rope_theta"])
        self.vocab_size = int(lcfg["vocab_size"])

        gen_cfg_path = root / "generation_config.json"
        if gen_cfg_path.exists():
            gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            eos_raw = gcfg.get("eos_token_id", [151643, 151645])
            self.eos_token_ids = frozenset(eos_raw if isinstance(eos_raw, list) else [int(eos_raw)])
        else:
            self.eos_token_ids = frozenset({151643, 151645})

        self.pos_emb_13 = _build_sinusoids_pos_emb(self.aud_max_pos, self.aud_d_model)[:13]
        self.lm_head_q: QuantWeight | None = None
        self.lm_head_w: mx.array | None = None

        if self._quant_spec is None:
            self._load_bf16_weights(root)
            self._enc_lin: Callable = lambda x, w: x @ w
            self._dec_lin: Callable = lambda x, w: x @ w.T
            self._dec_addmm: Callable = lambda acc, x, w: mx.addmm(acc, x, w.T)
        else:
            self._load_quantized_weights(root, self._quant_spec)
            enc_bits, enc_gs = self._quant_spec[0]
            dec_bits, dec_gs = self._quant_spec[1]
            self._enc_lin = lambda x, w: mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=enc_gs, bits=enc_bits)
            self._dec_lin = lambda x, w: mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)
            self._dec_addmm = lambda acc, x, w: acc + mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

        self._conv_stem_fn = self._build_conv_stem()
        self._kv_pool_len: int = 0
        self._kv_k_pool: list[mx.array] = []
        self._kv_v_pool: list[mx.array] = []

    def _get_kv_pool(self, min_len: int) -> tuple[list[mx.array], list[mx.array]]:
        if min_len > self._kv_pool_len:
            alloc_len = max(512, ((min_len + 127) // 128) * 128)
            self._kv_k_pool = [
                mx.zeros((1, self.dec_kv_heads, alloc_len, self.dec_head_dim), dtype=mx.bfloat16)
                for _ in range(self.dec_layers_n)
            ]
            self._kv_v_pool = [
                mx.zeros((1, self.dec_kv_heads, alloc_len, self.dec_head_dim), dtype=mx.bfloat16)
                for _ in range(self.dec_layers_n)
            ]
            mx.eval(*self._kv_k_pool, *self._kv_v_pool)
            self._kv_pool_len = alloc_len
        return self._kv_k_pool, self._kv_v_pool

    def _load_bf16_weights(self, root: Path) -> None:
        raw = _load_safetensors_dir(root)
        bf16 = lambda k: raw[k].astype(mx.bfloat16)
        nn_w = lambda k: mx.contiguous(raw[k].astype(mx.bfloat16).T)

        self.conv2d1_w = mx.contiguous(bf16("thinker.audio_tower.conv2d1.weight").transpose(0, 2, 3, 1))
        self.conv2d1_b = bf16("thinker.audio_tower.conv2d1.bias")
        self.conv2d2_w = mx.contiguous(bf16("thinker.audio_tower.conv2d2.weight").transpose(0, 2, 3, 1))
        self.conv2d2_b = bf16("thinker.audio_tower.conv2d2.bias")
        self.conv2d3_w = mx.contiguous(bf16("thinker.audio_tower.conv2d3.weight").transpose(0, 2, 3, 1))
        self.conv2d3_b = bf16("thinker.audio_tower.conv2d3.bias")
        self.conv_out_w: LinearWeight = nn_w("thinker.audio_tower.conv_out.weight")

        self.audio_layers: list[AudioLayerWeights] = []
        for i in range(self.aud_layers_n):
            p = f"thinker.audio_tower.layers.{i}"
            qkv_w = mx.contiguous(
                mx.concatenate(
                    [bf16(f"{p}.self_attn.q_proj.weight"), bf16(f"{p}.self_attn.k_proj.weight"), bf16(f"{p}.self_attn.v_proj.weight")],
                    axis=0,
                ).T
            )
            qkv_b = mx.concatenate(
                [bf16(f"{p}.self_attn.q_proj.bias"), bf16(f"{p}.self_attn.k_proj.bias"), bf16(f"{p}.self_attn.v_proj.bias")],
                axis=0,
            )
            self.audio_layers.append(
                AudioLayerWeights(
                    attn_norm_w=bf16(f"{p}.self_attn_layer_norm.weight"),
                    attn_norm_b=bf16(f"{p}.self_attn_layer_norm.bias"),
                    qkv_w=qkv_w,
                    qkv_b=qkv_b,
                    out_w=nn_w(f"{p}.self_attn.out_proj.weight"),
                    out_b=bf16(f"{p}.self_attn.out_proj.bias"),
                    ffn_norm_w=bf16(f"{p}.final_layer_norm.weight"),
                    ffn_norm_b=bf16(f"{p}.final_layer_norm.bias"),
                    fc1_w=nn_w(f"{p}.fc1.weight"),
                    fc1_b=bf16(f"{p}.fc1.bias"),
                    fc2_w=nn_w(f"{p}.fc2.weight"),
                    fc2_b=bf16(f"{p}.fc2.bias"),
                )
            )

        self.ln_post_w = bf16("thinker.audio_tower.ln_post.weight")
        self.ln_post_b = bf16("thinker.audio_tower.ln_post.bias")
        self.proj1_w: LinearWeight = nn_w("thinker.audio_tower.proj1.weight")
        self.proj1_b = bf16("thinker.audio_tower.proj1.bias")
        self.proj2_w: LinearWeight = nn_w("thinker.audio_tower.proj2.weight")
        self.proj2_b = bf16("thinker.audio_tower.proj2.bias")

        self.embed_w = bf16("thinker.model.embed_tokens.weight")
        lm_key = "thinker.lm_head.weight" if "thinker.lm_head.weight" in raw else "thinker.model.embed_tokens.weight"
        self.lm_head_w = bf16(lm_key)
        self.dec_final_norm = bf16("thinker.model.norm.weight")

        self.text_layers: list[TextLayerWeights] = []
        for i in range(self.dec_layers_n):
            p = f"thinker.model.layers.{i}"
            qkv_w = mx.contiguous(
                mx.concatenate(
                    [bf16(f"{p}.self_attn.q_proj.weight"), bf16(f"{p}.self_attn.k_proj.weight"), bf16(f"{p}.self_attn.v_proj.weight")],
                    axis=0,
                )
            )
            gu_w = mx.contiguous(
                mx.concatenate([bf16(f"{p}.mlp.gate_proj.weight"), bf16(f"{p}.mlp.up_proj.weight")], axis=0)
            )
            self.text_layers.append(
                TextLayerWeights(
                    in_norm=bf16(f"{p}.input_layernorm.weight"),
                    qkv_w=qkv_w,
                    q_norm=bf16(f"{p}.self_attn.q_norm.weight"),
                    k_norm=bf16(f"{p}.self_attn.k_norm.weight"),
                    o_w=bf16(f"{p}.self_attn.o_proj.weight"),
                    post_norm=bf16(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=gu_w,
                    down_w=bf16(f"{p}.mlp.down_proj.weight"),
                )
            )

        to_eval: list[mx.array] = [
            self.pos_emb_13,
            self.conv2d1_w,
            self.conv2d1_b,
            self.conv2d2_w,
            self.conv2d2_b,
            self.conv2d3_w,
            self.conv2d3_b,
            self.conv_out_w,
            self.ln_post_w,
            self.ln_post_b,
            self.proj1_w,
            self.proj1_b,
            self.proj2_w,
            self.proj2_b,
            self.embed_w,
            self.lm_head_w,
            self.dec_final_norm,
        ]
        for layer in self.audio_layers:
            _collect_arrays(layer, to_eval)
        for layer in self.text_layers:
            _collect_arrays(layer, to_eval)
        mx.eval(*to_eval)
        del raw
        mx.clear_cache()

    def _unpack_quantized_cache(self, store: dict[str, mx.array]) -> None:
        self.conv2d1_w = store["aud.conv2d1_w"]
        self.conv2d1_b = store["aud.conv2d1_b"]
        self.conv2d2_w = store["aud.conv2d2_w"]
        self.conv2d2_b = store["aud.conv2d2_b"]
        self.conv2d3_w = store["aud.conv2d3_w"]
        self.conv2d3_b = store["aud.conv2d3_b"]
        self.conv_out_w = _get_q(store, "aud.conv_out")

        self.audio_layers = []
        for i in range(self.aud_layers_n):
            p = f"al.{i}"
            self.audio_layers.append(
                AudioLayerWeights(
                    attn_norm_w=store[f"{p}.attn_norm_w"],
                    attn_norm_b=store[f"{p}.attn_norm_b"],
                    qkv_w=_get_q(store, f"{p}.qkv"),
                    qkv_b=store[f"{p}.qkv_b"],
                    out_w=_get_q(store, f"{p}.out"),
                    out_b=store[f"{p}.out_b"],
                    ffn_norm_w=store[f"{p}.ffn_norm_w"],
                    ffn_norm_b=store[f"{p}.ffn_norm_b"],
                    fc1_w=_get_q(store, f"{p}.fc1"),
                    fc1_b=store[f"{p}.fc1_b"],
                    fc2_w=_get_q(store, f"{p}.fc2"),
                    fc2_b=store[f"{p}.fc2_b"],
                )
            )

        self.ln_post_w = store["aud.ln_post_w"]
        self.ln_post_b = store["aud.ln_post_b"]
        self.proj1_w = _get_q(store, "aud.proj1")
        self.proj1_b = store["aud.proj1_b"]
        self.proj2_w = _get_q(store, "aud.proj2")
        self.proj2_b = store["aud.proj2_b"]

        self.embed_w = store["dec.embed_w"]
        self.lm_head_q = _get_q(store, "dec.lm_head")
        self.dec_final_norm = store["dec.final_norm"]

        self.text_layers = []
        for i in range(self.dec_layers_n):
            p = f"tl.{i}"
            self.text_layers.append(
                TextLayerWeights(
                    in_norm=store[f"{p}.in_norm"],
                    qkv_w=_get_q(store, f"{p}.qkv"),
                    q_norm=store[f"{p}.q_norm"],
                    k_norm=store[f"{p}.k_norm"],
                    o_w=_get_q(store, f"{p}.o"),
                    post_norm=store[f"{p}.post_norm"],
                    gate_up_w=_get_q(store, f"{p}.gate_up"),
                    down_w=_get_q(store, f"{p}.down"),
                )
            )

    def _load_quantized_weights(
        self,
        root: Path,
        quant_spec: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        cache_path = _qwen_quant_cache_path(root, self.quant_mode)
        if cache_path.exists():
            try:
                cached = mx.load(str(cache_path))
                self._unpack_quantized_cache(cached)
                mx.eval(self.pos_emb_13, *cached.values())
                del cached
                mx.clear_cache()
                return
            except Exception:
                pass

        (enc_bits, enc_gs), (dec_bits, dec_gs) = quant_spec
        raw = _load_safetensors_dir(root)
        bf16 = lambda k: raw[k].astype(mx.bfloat16)
        q_enc = lambda w: mx.quantize(w, group_size=enc_gs, bits=enc_bits)
        q_dec = lambda w: mx.quantize(w, group_size=dec_gs, bits=dec_bits)

        store: dict[str, mx.array] = {}
        put = lambda name, arr: store.__setitem__(name, arr) or arr

        put("aud.conv2d1_w", mx.contiguous(bf16("thinker.audio_tower.conv2d1.weight").transpose(0, 2, 3, 1)))
        put("aud.conv2d1_b", bf16("thinker.audio_tower.conv2d1.bias"))
        put("aud.conv2d2_w", mx.contiguous(bf16("thinker.audio_tower.conv2d2.weight").transpose(0, 2, 3, 1)))
        put("aud.conv2d2_b", bf16("thinker.audio_tower.conv2d2.bias"))
        put("aud.conv2d3_w", mx.contiguous(bf16("thinker.audio_tower.conv2d3.weight").transpose(0, 2, 3, 1)))
        put("aud.conv2d3_b", bf16("thinker.audio_tower.conv2d3.bias"))
        _put_q(store, "aud.conv_out", q_enc(bf16("thinker.audio_tower.conv_out.weight")))

        for i in range(self.aud_layers_n):
            rp = f"thinker.audio_tower.layers.{i}"
            dp = f"al.{i}"
            qkv_w = mx.concatenate(
                [bf16(f"{rp}.self_attn.q_proj.weight"), bf16(f"{rp}.self_attn.k_proj.weight"), bf16(f"{rp}.self_attn.v_proj.weight")],
                axis=0,
            )
            qkv_b = mx.concatenate(
                [bf16(f"{rp}.self_attn.q_proj.bias"), bf16(f"{rp}.self_attn.k_proj.bias"), bf16(f"{rp}.self_attn.v_proj.bias")],
                axis=0,
            )
            put(f"{dp}.attn_norm_w", bf16(f"{rp}.self_attn_layer_norm.weight"))
            put(f"{dp}.attn_norm_b", bf16(f"{rp}.self_attn_layer_norm.bias"))
            _put_q(store, f"{dp}.qkv", q_enc(qkv_w))
            put(f"{dp}.qkv_b", qkv_b)
            _put_q(store, f"{dp}.out", q_enc(bf16(f"{rp}.self_attn.out_proj.weight")))
            put(f"{dp}.out_b", bf16(f"{rp}.self_attn.out_proj.bias"))
            put(f"{dp}.ffn_norm_w", bf16(f"{rp}.final_layer_norm.weight"))
            put(f"{dp}.ffn_norm_b", bf16(f"{rp}.final_layer_norm.bias"))
            _put_q(store, f"{dp}.fc1", q_enc(bf16(f"{rp}.fc1.weight")))
            put(f"{dp}.fc1_b", bf16(f"{rp}.fc1.bias"))
            _put_q(store, f"{dp}.fc2", q_enc(bf16(f"{rp}.fc2.weight")))
            put(f"{dp}.fc2_b", bf16(f"{rp}.fc2.bias"))
            if (i + 1) % 8 == 0:
                mx.eval(*store.values())

        put("aud.ln_post_w", bf16("thinker.audio_tower.ln_post.weight"))
        put("aud.ln_post_b", bf16("thinker.audio_tower.ln_post.bias"))
        _put_q(store, "aud.proj1", q_enc(bf16("thinker.audio_tower.proj1.weight")))
        put("aud.proj1_b", bf16("thinker.audio_tower.proj1.bias"))
        _put_q(store, "aud.proj2", q_enc(bf16("thinker.audio_tower.proj2.weight")))
        put("aud.proj2_b", bf16("thinker.audio_tower.proj2.bias"))

        embed_w = put("dec.embed_w", bf16("thinker.model.embed_tokens.weight"))
        lm_w = bf16("thinker.lm_head.weight") if "thinker.lm_head.weight" in raw else embed_w
        _put_q(store, "dec.lm_head", q_dec(lm_w))
        put("dec.final_norm", bf16("thinker.model.norm.weight"))

        for i in range(self.dec_layers_n):
            rp = f"thinker.model.layers.{i}"
            dp = f"tl.{i}"
            qkv_w = mx.concatenate(
                [bf16(f"{rp}.self_attn.q_proj.weight"), bf16(f"{rp}.self_attn.k_proj.weight"), bf16(f"{rp}.self_attn.v_proj.weight")],
                axis=0,
            )
            gu_w = mx.concatenate([bf16(f"{rp}.mlp.gate_proj.weight"), bf16(f"{rp}.mlp.up_proj.weight")], axis=0)
            put(f"{dp}.in_norm", bf16(f"{rp}.input_layernorm.weight"))
            _put_q(store, f"{dp}.qkv", q_dec(qkv_w))
            put(f"{dp}.q_norm", bf16(f"{rp}.self_attn.q_norm.weight"))
            put(f"{dp}.k_norm", bf16(f"{rp}.self_attn.k_norm.weight"))
            _put_q(store, f"{dp}.o", q_dec(bf16(f"{rp}.self_attn.o_proj.weight")))
            put(f"{dp}.post_norm", bf16(f"{rp}.post_attention_layernorm.weight"))
            _put_q(store, f"{dp}.gate_up", q_dec(gu_w))
            _put_q(store, f"{dp}.down", q_dec(bf16(f"{rp}.mlp.down_proj.weight")))
            if (i + 1) % 7 == 0:
                mx.eval(*store.values())

        mx.eval(self.pos_emb_13, *store.values())
        del raw
        mx.clear_cache()

        self._unpack_quantized_cache(store)

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.parent / f".{cache_path.stem}.{os.getpid()}.tmp.safetensors"
            mx.save_safetensors(
                str(tmp_path),
                store,
                metadata={"quant_mode": self.quant_mode, "format": f"qwen3-asr-mlx-q-{_QWEN_QUANT_CACHE_VERSION}"},
            )
            os.replace(tmp_path, cache_path)
        except OSError:
            pass

    def _build_conv_stem(self) -> Callable:
        c1_w, c1_b = self.conv2d1_w, self.conv2d1_b
        c2_w, c2_b = self.conv2d2_w, self.conv2d2_b
        c3_w, c3_b = self.conv2d3_w, self.conv2d3_b
        conv_out_w = self.conv_out_w
        pos_13 = self.pos_emb_13
        _lin = self._enc_lin

        def _conv_stem(chunked_nhwc: mx.array) -> mx.array:
            h = nn.gelu(mx.conv2d(chunked_nhwc, c1_w, stride=2, padding=1) + c1_b)
            h = nn.gelu(mx.conv2d(h, c2_w, stride=2, padding=1) + c2_b)
            h = nn.gelu(mx.conv2d(h, c3_w, stride=2, padding=1) + c3_b)
            h = mx.flatten(h.transpose(0, 2, 3, 1), -2, -1)
            return _lin(h, conv_out_w) + pos_13

        return mx.compile(_conv_stem, shapeless=True)

    def encode_audio(self, mel_ft: mx.array, valid_frames: int) -> mx.array:
        """Run Qwen3-ASR audio tower + projector, returning `(T_aud, dec_hidden)` BF16 embeddings."""
        chunk_len = self.aud_n_window * 2
        padded_len = int(mel_ft.shape[1])
        num_chunks = padded_len // chunk_len
        chunked = (
            mel_ft.astype(mx.bfloat16)
            .reshape(128, num_chunks, chunk_len)
            .transpose(1, 0, 2)[..., None]
        )
        conv_out = self._conv_stem_fn(chunked)  # (num_chunks, 13, d_model)
        t_aud = compute_qwen_audio_token_len(valid_frames, self.aud_n_window)
        x = conv_out.reshape(-1, self.aud_d_model)[:t_aud]

        d_model = self.aud_d_model
        n_heads = self.aud_heads
        h_dim = self.aud_head_dim
        scale = self.aud_scale
        win_sz = self.aud_window_aftercnn
        n_full = t_aud // win_sz
        rem = t_aud % win_sz
        split_pt = n_full * win_sz
        _lin = self._enc_lin

        for l in self.audio_layers:
            h = mx.fast.layer_norm(x, l.attn_norm_w, l.attn_norm_b, 1e-5)
            qkv = _lin(h, l.qkv_w) + l.qkv_b
            q = qkv[:, :d_model]
            k = qkv[:, d_model : 2 * d_model]
            v = qkv[:, 2 * d_model :]
            if n_full > 0 and rem == 0:
                qf = q.reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                kf = k.reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                vf = v.reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                attn = mx.fast.scaled_dot_product_attention(qf, kf, vf, scale=scale)
                attn = attn.transpose(0, 2, 1, 3).reshape(t_aud, d_model)
            elif n_full == 0:
                qr = q.reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                kr = k.reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                vr = v.reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                attn = mx.fast.scaled_dot_product_attention(qr, kr, vr, scale=scale)
                attn = attn.transpose(0, 2, 1, 3).reshape(rem, d_model)
            else:
                qf = q[:split_pt].reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                kf = k[:split_pt].reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                vf = v[:split_pt].reshape(n_full, win_sz, n_heads, h_dim).transpose(0, 2, 1, 3)
                af = mx.fast.scaled_dot_product_attention(qf, kf, vf, scale=scale).transpose(0, 2, 1, 3).reshape(split_pt, d_model)

                qr = q[split_pt:].reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                kr = k[split_pt:].reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                vr = v[split_pt:].reshape(1, rem, n_heads, h_dim).transpose(0, 2, 1, 3)
                ar = mx.fast.scaled_dot_product_attention(qr, kr, vr, scale=scale).transpose(0, 2, 1, 3).reshape(rem, d_model)
                attn = mx.concatenate([af, ar], axis=0)

            x = x + (_lin(attn, l.out_w) + l.out_b)
            h2 = mx.fast.layer_norm(x, l.ffn_norm_w, l.ffn_norm_b, 1e-5)
            x = x + (_lin(_bias_gelu(_lin(h2, l.fc1_w), l.fc1_b), l.fc2_w) + l.fc2_b)

        x = mx.fast.layer_norm(x, self.ln_post_w, self.ln_post_b, 1e-5)
        x = _bias_gelu(_lin(x, self.proj1_w), self.proj1_b)
        return _lin(x, self.proj2_w) + self.proj2_b

    def build_input_embeds(self, prefix_ids: list[int], audio_embeds: mx.array, suffix_ids: list[int]) -> mx.array:
        pre = self.embed_w[mx.array(prefix_ids, dtype=mx.int32)]
        suf = self.embed_w[mx.array(suffix_ids, dtype=mx.int32)]
        return mx.concatenate([pre, audio_embeds, suf], axis=0)

    def _lm_head_argmax(self, h: mx.array) -> mx.array:
        if self._quant_spec is None:
            return mx.argmax(h @ self.lm_head_w.T, axis=-1)  # type: ignore[union-attr]
        return mx.argmax(self._dec_lin(h, self.lm_head_q), axis=-1)

    def greedy_decode(
        self,
        input_embeds: mx.array,
        max_new_tokens: int = 256,
    ) -> list[int]:
        """Run fused eager prefill + fused eager decode with reusable KVCache pool and 1-token async pipelining."""
        seq_len = int(input_embeds.shape[0])
        if max_new_tokens <= 0:
            return []

        max_needed = seq_len + max_new_tokens
        kv_k, kv_v = self._get_kv_pool(max_needed)

        layers = self.text_layers
        embed_w = self.embed_w
        final_norm = self.dec_final_norm
        eps, scale, rope_base = self.dec_eps, self.dec_scale, self.dec_rope_base
        hidden, h_n, kv_n, hd = self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        q_dim, kv_dim, inter = self.dec_q_dim, self.dec_kv_dim, self.dec_inter
        qkv_k_end = q_dim + kv_dim
        lin = self._dec_lin
        addmm = self._dec_addmm

        # Prefill pass: write active [0:seq_len] directly into reusable KV pool
        x = input_embeds
        for i, l in enumerate(layers):
            h = mx.fast.rms_norm(x, l.in_norm, eps)
            qkv = lin(h, l.qkv_w)
            q = mx.fast.rms_norm(qkv[:, :q_dim].reshape(1, seq_len, h_n, hd), l.q_norm, eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(qkv[:, q_dim:qkv_k_end].reshape(1, seq_len, kv_n, hd), l.k_norm, eps).transpose(0, 2, 1, 3)
            v = qkv[:, qkv_k_end:].reshape(1, seq_len, kv_n, hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, hd, traditional=False, base=rope_base, scale=1.0, offset=0)
            k = mx.fast.rope(k, hd, traditional=False, base=rope_base, scale=1.0, offset=0)
            kv_k[i][:, :, :seq_len, :] = k
            kv_v[i][:, :, :seq_len, :] = v
            sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            x = addmm(x, sa.transpose(0, 2, 1, 3).reshape(seq_len, q_dim), l.o_w)

            h2 = mx.fast.rms_norm(x, l.post_norm, eps)
            gu = lin(h2, l.gate_up_w)
            x = addmm(x, _swiglu(gu[:, :inter], gu[:, inter:]), l.down_w)

        last_h = mx.fast.rms_norm(x[-1:, :], final_norm, eps)
        next_tok = self._lm_head_argmax(last_h)[0]
        mx.async_eval(next_tok)

        eos_ids = self.eos_token_ids
        out_ids: list[int] = []
        offset = seq_len

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                x = embed_w[next_tok].reshape(1, hidden)
                next_end = offset + 1
                for i, l in enumerate(layers):
                    h = mx.fast.rms_norm(x, l.in_norm, eps)
                    qkv = lin(h, l.qkv_w)
                    q = mx.fast.rms_norm(qkv[:, :q_dim].reshape(1, h_n, 1, hd), l.q_norm, eps)
                    k = mx.fast.rms_norm(qkv[:, q_dim:qkv_k_end].reshape(1, kv_n, 1, hd), l.k_norm, eps)
                    v = qkv[:, qkv_k_end:].reshape(1, kv_n, 1, hd)
                    q = mx.fast.rope(q, hd, traditional=False, base=rope_base, scale=1.0, offset=offset)
                    k = mx.fast.rope(k, hd, traditional=False, base=rope_base, scale=1.0, offset=offset)
                    kv_k[i][:, :, offset:next_end, :] = k
                    kv_v[i][:, :, offset:next_end, :] = v
                    sa = mx.fast.scaled_dot_product_attention(
                        q, kv_k[i][:, :, :next_end, :], kv_v[i][:, :, :next_end, :], scale=scale
                    ).reshape(1, q_dim)
                    x = addmm(x, sa, l.o_w)

                    h2 = mx.fast.rms_norm(x, l.post_norm, eps)
                    gu = lin(h2, l.gate_up_w)
                    x = addmm(x, _swiglu(gu[:, :inter], gu[:, inter:]), l.down_w)

                h_out = mx.fast.rms_norm(x, final_norm, eps)
                queued_tok = self._lm_head_argmax(h_out)[0]
                # queued_tok transitively depends on all 28 updated kv_k/kv_v via SDPA; evaluating it alone
                # avoids 56 redundant async_eval barrier descriptors per step (+48% speedup on M5).
                mx.async_eval(queued_tok)
            else:
                queued_tok = None

            tok_val = int(next_tok.item())
            if tok_val in eos_ids:
                break
            out_ids.append(tok_val)
            if queued_tok is None:
                break
            next_tok = queued_tok
            offset += 1

        return out_ids

    def batch_greedy_decode(
        self,
        embeds_list: list[mx.array],
        max_new_tokens: int = 256,
    ) -> list[list[int]]:
        """Left-padded fused eager concurrent batched GPU greedy decoding for multi-chunk long audio."""
        batch_size = len(embeds_list)
        if batch_size == 0:
            return []
        if batch_size == 1:
            return [self.greedy_decode(embeds_list[0], max_new_tokens=max_new_tokens)]
        if max_new_tokens <= 0:
            return [[] for _ in range(batch_size)]

        lens = [int(e.shape[0]) for e in embeds_list]
        max_s = max(lens)
        left_pads_py = [max_s - l for l in lens]
        padded_embeds = [
            mx.pad(e, [(lp, 0), (0, 0)]) if lp > 0 else e for e, lp in zip(embeds_list, left_pads_py)
        ]
        x_batch = mx.stack(padded_embeds, axis=0)  # (B, max_s, H)

        idx = mx.arange(max_s, dtype=mx.int32)
        causal = idx[:, None] >= idx[None, :]
        lp_arr = mx.array(left_pads_py, dtype=mx.int32)
        valid_k = idx[None, :] >= lp_arr[:, None]
        prefill_mask = (causal[None, :, :] & valid_k[:, None, :])[:, None, :, :]
        prefill_rope_offsets = -lp_arr

        cache_len = ((max_s + min(max_new_tokens, 128) + 63) // 64) * 64
        max_needed = max_s + max_new_tokens
        pad_len = cache_len - max_s

        layers = self.text_layers
        embed_w = self.embed_w
        final_norm = self.dec_final_norm
        eps, scale, rope_base = self.dec_eps, self.dec_scale, self.dec_rope_base
        hidden, h_n, kv_n, hd = self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        q_dim, kv_dim, inter = self.dec_q_dim, self.dec_kv_dim, self.dec_inter
        qkv_k_end = q_dim + kv_dim
        lin = self._dec_lin
        addmm = self._dec_addmm
        bs = batch_size * max_s

        kv_k: list[mx.array] = []
        kv_v: list[mx.array] = []
        zero_pad = mx.zeros((batch_size, kv_n, pad_len, hd), dtype=mx.bfloat16) if pad_len > 0 else None

        # Batched prefill
        x2 = x_batch.reshape(bs, hidden)
        for l in layers:
            h = mx.fast.rms_norm(x2, l.in_norm, eps)
            qkv = lin(h, l.qkv_w)
            q = mx.fast.rms_norm(qkv[:, :q_dim].reshape(batch_size, max_s, h_n, hd), l.q_norm, eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(qkv[:, q_dim:qkv_k_end].reshape(batch_size, max_s, kv_n, hd), l.k_norm, eps).transpose(0, 2, 1, 3)
            v = qkv[:, qkv_k_end:].reshape(batch_size, max_s, kv_n, hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, hd, traditional=False, base=rope_base, scale=1.0, offset=prefill_rope_offsets)
            k = mx.fast.rope(k, hd, traditional=False, base=rope_base, scale=1.0, offset=prefill_rope_offsets)
            if zero_pad is not None:
                kv_k.append(mx.concatenate([k, zero_pad], axis=2))
                kv_v.append(mx.concatenate([v, zero_pad], axis=2))
            else:
                kv_k.append(k)
                kv_v.append(v)
            sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=prefill_mask)
            x2 = addmm(x2, sa.transpose(0, 2, 1, 3).reshape(bs, q_dim), l.o_w)

            h2 = mx.fast.rms_norm(x2, l.post_norm, eps)
            gu = lin(h2, l.gate_up_w)
            x2 = addmm(x2, _swiglu(gu[:, :inter], gu[:, inter:]), l.down_w)

        last_x = x2.reshape(batch_size, max_s, hidden)[:, -1, :]
        last_h = mx.fast.rms_norm(last_x, final_norm, eps)
        next_toks = self._lm_head_argmax(last_h)
        mx.async_eval(next_toks)

        eos_ids = self.eos_token_ids
        left_pads_4d = lp_arr.reshape(batch_size, 1, 1, 1)
        pos_full = mx.arange(max_needed + 64, dtype=mx.int32).reshape(1, 1, 1, -1)
        mx.eval(pos_full)

        out_ids: list[list[int]] = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        remaining = batch_size
        slot_offset = max_s

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                if slot_offset >= cache_len:
                    new_cache = min(max_needed, cache_len + 128)
                    new_cache = ((new_cache + 63) // 64) * 64
                    grow = mx.zeros((batch_size, kv_n, new_cache - cache_len, hd), dtype=mx.bfloat16)
                    kv_k = [mx.concatenate([arr, grow], axis=2) for arr in kv_k]
                    kv_v = [mx.concatenate([arr, grow], axis=2) for arr in kv_v]
                    cache_len = new_cache

                next_end = slot_offset + 1
                step_mask = pos_full[:, :, :, :next_end] >= left_pads_4d
                rope_offs = mx.array([l + step for l in lens], dtype=mx.int32)
                x = embed_w[next_toks].reshape(batch_size, hidden)

                for i, l in enumerate(layers):
                    h = mx.fast.rms_norm(x, l.in_norm, eps)
                    qkv = lin(h, l.qkv_w)
                    q = mx.fast.rms_norm(qkv[:, :q_dim].reshape(batch_size, h_n, 1, hd), l.q_norm, eps)
                    k = mx.fast.rms_norm(qkv[:, q_dim:qkv_k_end].reshape(batch_size, kv_n, 1, hd), l.k_norm, eps)
                    v = qkv[:, qkv_k_end:].reshape(batch_size, kv_n, 1, hd)
                    q = mx.fast.rope(q, hd, traditional=False, base=rope_base, scale=1.0, offset=rope_offs)
                    k = mx.fast.rope(k, hd, traditional=False, base=rope_base, scale=1.0, offset=rope_offs)
                    kv_k[i][:, :, slot_offset:next_end, :] = k
                    kv_v[i][:, :, slot_offset:next_end, :] = v
                    sa = mx.fast.scaled_dot_product_attention(
                        q, kv_k[i][:, :, :next_end, :], kv_v[i][:, :, :next_end, :], scale=scale, mask=step_mask
                    ).reshape(batch_size, q_dim)
                    x = addmm(x, sa, l.o_w)

                    h2 = mx.fast.rms_norm(x, l.post_norm, eps)
                    gu = lin(h2, l.gate_up_w)
                    x = addmm(x, _swiglu(gu[:, :inter], gu[:, inter:]), l.down_w)

                h_out = mx.fast.rms_norm(x, final_norm, eps)
                queued_toks = self._lm_head_argmax(h_out)
                mx.async_eval(queued_toks)
            else:
                queued_toks = None

            tok_vals = next_toks.tolist()
            for b in range(batch_size):
                if not finished[b]:
                    tv = int(tok_vals[b])
                    if tv in eos_ids:
                        finished[b] = True
                        remaining -= 1
                    else:
                        out_ids[b].append(tv)

            if remaining == 0 or queued_toks is None:
                break
            next_toks = queued_toks
            slot_offset += 1

        return out_ids

    def teacher_forced_logits(self, input_embeds: mx.array, target_ids: list[int]) -> mx.array:
        """Compute next-token logits for positions [len(input_embeds)-1 : len(input_embeds)+len(target_ids)-1]."""
        prompt_len = int(input_embeds.shape[0])
        if target_ids:
            tgt_emb = self.embed_w[mx.array(target_ids, dtype=mx.int32)]
            x = mx.concatenate([input_embeds, tgt_emb], axis=0)
        else:
            x = input_embeds
        seq_len = int(x.shape[0])

        eps, scale, rope_base = self.dec_eps, self.dec_scale, self.dec_rope_base
        h_n, kv_n, hd = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        q_dim, kv_dim, inter = self.dec_q_dim, self.dec_kv_dim, self.dec_inter
        qkv_k_end = q_dim + kv_dim
        lin = self._dec_lin
        addmm = self._dec_addmm

        for l in self.text_layers:
            h = mx.fast.rms_norm(x, l.in_norm, eps)
            qkv = lin(h, l.qkv_w)
            q = mx.fast.rms_norm(qkv[:, :q_dim].reshape(1, seq_len, h_n, hd), l.q_norm, eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(qkv[:, q_dim:qkv_k_end].reshape(1, seq_len, kv_n, hd), l.k_norm, eps).transpose(0, 2, 1, 3)
            v = qkv[:, qkv_k_end:].reshape(1, seq_len, kv_n, hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, hd, traditional=False, base=rope_base, scale=1.0, offset=0)
            k = mx.fast.rope(k, hd, traditional=False, base=rope_base, scale=1.0, offset=0)
            sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            x = addmm(x, sa.transpose(0, 2, 1, 3).reshape(seq_len, q_dim), l.o_w)

            h2 = mx.fast.rms_norm(x, l.post_norm, eps)
            gu = lin(h2, l.gate_up_w)
            x = addmm(x, _swiglu(gu[:, :inter], gu[:, inter:]), l.down_w)

        h_out = mx.fast.rms_norm(x[prompt_len - 1 :, :], self.dec_final_norm, eps)
        if self._quant_spec is None:
            logits = h_out @ self.lm_head_w.T  # type: ignore[union-attr]
        else:
            logits = lin(h_out, self.lm_head_q)
        return logits.astype(mx.float32)
