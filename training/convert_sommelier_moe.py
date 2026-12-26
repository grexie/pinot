#!/usr/bin/env python3
"""
Streaming HuggingFace MoE Safetensors -> Indexed `SOMM01` `.pinot` Sommelier Bottle Converter.

Supports:
  - `Qwen/Qwen3-30B-A3B` (48 layers, 128 experts, top-8, dim=2048, moe_inter=768, PerHead QK-norm)
  - `allenai/OLMoE-1B-7B-0924-Instruct` (16 layers, 64 experts, top-8, dim=2048, moe_inter=1024, FullDim QK-norm)

Key Design Properties:
  - Constant O(1) memory: downloads and processes ONE safetensors shard at a time (never loads 61 GB
    BF16 weights into RAM simultaneously; runs smoothly on a 16 GB Apple Silicon Mac!).
  - Exact Rust `Q4_0` quantization layout (20 bytes per 32-element block, bit-identical to
    `solid_pinot_core::quantize_f32_to_q4_0`).
  - 4 KiB page-aligned contiguous expert slabs `[w_gate | w_up | w_down]` with 8-byte SHA-256
    integrity prefix per expert for direct `pread` / `F_NOCACHE` / browser OPFS reads.
  - Optionally deletes temporary downloaded HF safetensors shards immediately after converting
    each shard (`--cleanup-shards`) to minimize disk footprint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

SOMMELIER_MAGIC = b"SOMM01\x00\x00"
PAGE_ALIGN = 4096
Q4_0_BLOCK_SIZE = 32


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def quantize_f32_to_q4_0_np(arr: np.ndarray) -> Tuple[bytes, float]:
    """Bit-identical to `solid_pinot_core::quantize_f32_to_q4_0`."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n_elems = flat.size
    n_blocks = (n_elems + Q4_0_BLOCK_SIZE - 1) // Q4_0_BLOCK_SIZE
    padded_len = n_blocks * Q4_0_BLOCK_SIZE
    if padded_len != n_elems:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[:n_elems] = flat
    else:
        padded = flat
    blocks = padded.reshape(n_blocks, Q4_0_BLOCK_SIZE)
    max_abs = np.max(np.abs(blocks), axis=1)
    scale = (max_abs / np.float32(7.0)).astype(np.float32)
    inv_scale = np.where(scale > 0.0, np.float32(1.0) / scale, np.float32(0.0)).astype(np.float32)
    scaled = blocks * inv_scale[:, None]
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    q_signed = np.clip(rounded, -8.0, 7.0).astype(np.int16)
    q_u8 = (q_signed + 8).astype(np.uint8)
    packed = (q_u8[:, :16] & 0x0F) | ((q_u8[:, 16:] & 0x0F) << 4)
    scale_bytes = scale.astype("<f4").view(np.uint8).reshape(n_blocks, 4)
    out = np.concatenate([scale_bytes, packed], axis=1)
    deq = (q_signed.astype(np.float32) * scale[:, None]).reshape(-1)[:n_elems]
    rms = float(np.sqrt(np.mean((flat - deq) ** 2)))
    return out.tobytes(), rms


def f32_bytes_np(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def export_hf_tokenizer_data(tokenizer: Any, vocab_size_model: int, eos_ids: List[int]) -> Dict[str, Any]:
    """Matches `solid_pinot_core::PinotTokenizerData` JSON schema."""
    tok_json_str = tokenizer.backend_tokenizer.to_str()
    tok_json = json.loads(tok_json_str)
    model_obj = tok_json.get("model", {})
    vocab_map: Dict[str, int] = model_obj.get("vocab", {})
    merges_raw = model_obj.get("merges", [])

    # GPT-2 byte-to-unicode reverse map
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    added_tokens: List[Dict[str, Any]] = []
    for at in tok_json.get("added_tokens", []):
        if at.get("content") and at.get("id") is not None:
            added_tokens.append({"id": int(at["id"]), "content": at["content"], "special": bool(at.get("special", False))})

    max_id = max(
        [vocab_size_model - 1]
        + list(vocab_map.values())
        + [at["id"] for at in added_tokens]
    )
    vocab_size = max_id + 1
    vocab_hex = [""] * vocab_size

    for tok_str, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            raw_b = bytes(u2b[ch] for ch in tok_str if ch in u2b)
            if len(raw_b) != len(tok_str):
                raw_b = tok_str.encode("utf-8")
            vocab_hex[tid] = raw_b.hex()

    for at in added_tokens:
        tid = at["id"]
        if 0 <= tid < vocab_size and not vocab_hex[tid]:
            vocab_hex[tid] = at["content"].encode("utf-8").hex()

    merges_out: List[List[int]] = []
    for m in merges_raw:
        if isinstance(m, str):
            parts = m.split(" ", 1)
        else:
            parts = list(m)
        if len(parts) == 2 and parts[0] in vocab_map and parts[1] in vocab_map:
            merges_out.append([int(vocab_map[parts[0]]), int(vocab_map[parts[1]])])

    byte_to_token = [0] * 256
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    for b in range(256):
        ch = b2u[b]
        if ch in vocab_map:
            byte_to_token[b] = int(vocab_map[ch])

    special_tokens = [[at["content"], at["id"]] for at in added_tokens]

    return {
        "merges": merges_out,
        "vocab_hex": vocab_hex,
        "byte_to_token": byte_to_token,
        "special_tokens": special_tokens,
        "eos_ids": eos_ids,
        "bos_id": tokenizer.bos_token_id,
        "pretokenizer_mode": "gpt2",
        "vocab_size": vocab_size,
    }


def extract_rope_theta(cfg: Any, default: float = 10000.0) -> float:
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_theta") is not None:
        return float(rs["rope_theta"])
    rt = getattr(cfg, "rope_theta", None)
    if rt is not None:
        return float(rt)
    return float(default)


def parse_moe_config(repo_id: str, cfg: Any) -> Tuple[Dict[str, Any], str]:
    model_type = getattr(cfg, "model_type", "").lower()
    if model_type == "qwen3_moe":
        n_layers = int(cfg.num_hidden_layers)
        dim = int(cfg.hidden_size)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or (dim // n_heads))
        arch = {
            "vocab_size": int(cfg.vocab_size),
            "dim": dim,
            "moe_intermediate_size": int(cfg.moe_intermediate_size),
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "max_seq_len": min(int(getattr(cfg, "max_position_embeddings", 4096)), 4096),
            "rope_theta": extract_rope_theta(cfg, 1_000_000.0),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
            "rope_half_split": True,
            "tied_lm_head": bool(getattr(cfg, "tie_word_embeddings", False)),
            "n_experts": int(cfg.num_experts),
            "top_k": int(cfg.num_experts_per_tok),
            "norm_topk_prob": bool(getattr(cfg, "norm_topk_prob", True)),
            "qk_norm_mode": "per-head",
            "dense_intermediate_size": 0,
            "shared_expert_intermediate_size": 0,
        }
        return arch, "qwen3_moe"
    elif model_type == "qwen3_next":
        n_layers = int(cfg.num_hidden_layers)
        dim = int(cfg.hidden_size)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or (dim // n_heads))
        arch = {
            "vocab_size": int(cfg.vocab_size),
            "dim": dim,
            "moe_intermediate_size": int(cfg.moe_intermediate_size),
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "max_seq_len": min(int(getattr(cfg, "max_position_embeddings", 4096)), 4096),
            "rope_theta": extract_rope_theta(cfg, 10_000_000.0),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
            "rope_half_split": True,
            "tied_lm_head": bool(getattr(cfg, "tie_word_embeddings", False)),
            "n_experts": int(cfg.num_experts),
            "top_k": int(cfg.num_experts_per_tok),
            "norm_topk_prob": bool(getattr(cfg, "norm_topk_prob", True)),
            "qk_norm_mode": "per-head",
            "dense_intermediate_size": 0,
            "shared_expert_intermediate_size": int(getattr(cfg, "shared_expert_intermediate_size", 0)),
            "full_attention_interval": int(getattr(cfg, "full_attention_interval", 4)),
            "partial_rotary_factor": float(getattr(cfg, "partial_rotary_factor", 0.25)),
            "linear_num_key_heads": int(getattr(cfg, "linear_num_key_heads", 16)),
            "linear_num_value_heads": int(getattr(cfg, "linear_num_value_heads", 32)),
            "linear_key_head_dim": int(getattr(cfg, "linear_key_head_dim", 128)),
            "linear_value_head_dim": int(getattr(cfg, "linear_value_head_dim", 128)),
            "linear_conv_kernel_dim": int(getattr(cfg, "linear_conv_kernel_dim", 4)),
        }
        return arch, "qwen3_next"
    elif model_type == "olmoe":
        n_layers = int(cfg.num_hidden_layers)
        dim = int(cfg.hidden_size)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or (dim // n_heads))
        arch = {
            "vocab_size": int(cfg.vocab_size),
            "dim": dim,
            "moe_intermediate_size": int(cfg.intermediate_size),
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "max_seq_len": min(int(getattr(cfg, "max_position_embeddings", 4096)), 4096),
            "rope_theta": extract_rope_theta(cfg, 10_000.0),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-5)),
            "rope_half_split": True,
            "tied_lm_head": bool(getattr(cfg, "tie_word_embeddings", False)),
            "n_experts": int(cfg.num_experts),
            "top_k": int(cfg.num_experts_per_tok),
            "norm_topk_prob": bool(getattr(cfg, "norm_topk_prob", False)),
            "qk_norm_mode": "full-dim",
            "dense_intermediate_size": 0,
            "shared_expert_intermediate_size": 0,
        }
        return arch, "olmoe"
    else:
        raise ValueError(f"Unsupported MoE model_type '{model_type}' for {repo_id}")


def convert_hf_moe_to_sommelier(
    repo_id: str,
    out_path: Path,
    bottle_id: str,
    version: str,
    cleanup_shards: bool = True,
    max_layers: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"[sommelier-convert] Loading config & tokenizer for {repo_id}...", flush=True)
    cfg = AutoConfig.from_pretrained(repo_id)
    tok = AutoTokenizer.from_pretrained(repo_id)
    arch, family = parse_moe_config(repo_id, cfg)
    if max_layers is not None:
        arch["n_layers"] = min(arch["n_layers"], max_layers)

    n_layers = arch["n_layers"]
    n_experts = arch["n_experts"]
    eos_ids = []
    if isinstance(cfg.eos_token_id, list):
        eos_ids = [int(x) for x in cfg.eos_token_id]
    elif cfg.eos_token_id is not None:
        eos_ids = [int(cfg.eos_token_id)]
    elif tok.eos_token_id is not None:
        eos_ids = [int(tok.eos_token_id)]

    tok_data = export_hf_tokenizer_data(tok, arch["vocab_size"], eos_ids)

    # Fetch weight index map (sharded safetensors)
    idx_file = hf_hub_download(repo_id, "model.safetensors.index.json")
    weight_map: Dict[str, str] = json.loads(Path(idx_file).read_text())["weight_map"]

    # Map HF tensor names -> (somm_name, kind)
    # kind: "q4-0" | "f32" | "f32_plus1" | "qnext_q_gate" | "qnext_qkvz" | "qnext_ba" | "qnext_conv1d"
    def resident_targets() -> Dict[str, Tuple[str, str]]:
        is_qnext = family == "qwen3_next"
        norm_kind = "f32_plus1" if is_qnext else "f32"
        full_interval = int(arch.get("full_attention_interval", 1)) if is_qnext else 1
        m: Dict[str, Tuple[str, str]] = {
            "model.embed_tokens.weight": ("token_emb", "q4-0"),
            "model.norm.weight": ("final_norm", norm_kind),
        }
        if not arch["tied_lm_head"]:
            m["lm_head.weight"] = ("lm_head", "q4-0")
        for l in range(n_layers):
            p = f"model.layers.{l}"
            m[f"{p}.input_layernorm.weight"] = (f"layers.{l}.attn_norm", norm_kind)
            is_linear = is_qnext and ((l + 1) % full_interval != 0)
            if is_linear:
                m[f"{p}.linear_attn.in_proj_qkvz.weight"] = (f"layers.{l}", "qnext_qkvz")
                m[f"{p}.linear_attn.in_proj_ba.weight"] = (f"layers.{l}", "qnext_ba")
                m[f"{p}.linear_attn.conv1d.weight"] = (f"layers.{l}.lin_conv1d", "qnext_conv1d")
                m[f"{p}.linear_attn.A_log"] = (f"layers.{l}.lin_a_log", "f32")
                m[f"{p}.linear_attn.dt_bias"] = (f"layers.{l}.lin_dt_bias", "f32")
                # Qwen3NextRMSNormGated initializes weight to ones (NO +1 offset!)
                m[f"{p}.linear_attn.norm.weight"] = (f"layers.{l}.lin_norm", "f32")
                m[f"{p}.linear_attn.out_proj.weight"] = (f"layers.{l}.w_o", "q4-0")
            else:
                if is_qnext:
                    m[f"{p}.self_attn.q_proj.weight"] = (f"layers.{l}", "qnext_q_gate")
                else:
                    m[f"{p}.self_attn.q_proj.weight"] = (f"layers.{l}.w_q", "q4-0")
                m[f"{p}.self_attn.k_proj.weight"] = (f"layers.{l}.w_k", "q4-0")
                m[f"{p}.self_attn.v_proj.weight"] = (f"layers.{l}.w_v", "q4-0")
                m[f"{p}.self_attn.o_proj.weight"] = (f"layers.{l}.w_o", "q4-0")
                if f"{p}.self_attn.q_norm.weight" in weight_map:
                    m[f"{p}.self_attn.q_norm.weight"] = (f"layers.{l}.q_norm", norm_kind)
                if f"{p}.self_attn.k_norm.weight" in weight_map:
                    m[f"{p}.self_attn.k_norm.weight"] = (f"layers.{l}.k_norm", norm_kind)
            m[f"{p}.post_attention_layernorm.weight"] = (f"layers.{l}.ffn_norm", norm_kind)
            m[f"{p}.mlp.gate.weight"] = (f"layers.{l}.router", "f32")
            if f"{p}.mlp.shared_expert.gate_proj.weight" in weight_map:
                m[f"{p}.mlp.shared_expert.gate_proj.weight"] = (f"layers.{l}.shared_gate", "q4-0")
                m[f"{p}.mlp.shared_expert.up_proj.weight"] = (f"layers.{l}.shared_up", "q4-0")
                m[f"{p}.mlp.shared_expert.down_proj.weight"] = (f"layers.{l}.shared_down", "q4-0")
            if f"{p}.mlp.shared_expert_gate.weight" in weight_map:
                m[f"{p}.mlp.shared_expert_gate.weight"] = (f"layers.{l}.shared_expert_gate", "f32")
        return m

    res_map = resident_targets()

    # Build expected expert tensor names & shard grouping
    # Both Qwen3-MoE and OLMoE use `model.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight`!
    expert_part_map: Dict[str, Tuple[int, int, str]] = {}
    for l in range(n_layers):
        for e in range(n_experts):
            base = f"model.layers.{l}.mlp.experts.{e}"
            expert_part_map[f"{base}.gate_proj.weight"] = (l, e, "gate")
            expert_part_map[f"{base}.up_proj.weight"] = (l, e, "up")
            expert_part_map[f"{base}.down_proj.weight"] = (l, e, "down")

    # Group needed tensors by shard filename so each shard is downloaded & read EXACTLY ONCE!
    shards_needed: Dict[str, List[str]] = {}
    for hf_name in list(res_map.keys()) + list(expert_part_map.keys()):
        if hf_name in weight_map:
            shards_needed.setdefault(weight_map[hf_name], []).append(hf_name)
    shard_list = sorted(shards_needed.keys())
    print(f"[sommelier-convert] {family}: {n_layers} layers x {n_experts} experts across {len(shard_list)} shards", flush=True)

    # Pre-calculate exact Q4_0 expert slab byte layout so we can write slabs DIRECTLY to their
    # final 4 KiB-aligned offsets on disk without storing 18 GB in RAM!
    dim = arch["dim"]
    hd = arch["moe_intermediate_size"]
    gate_blocks = (hd * dim + Q4_0_BLOCK_SIZE - 1) // Q4_0_BLOCK_SIZE
    mat_bytes = gate_blocks * 20
    slab_bytes = mat_bytes * 3
    aligned_slab_stride = align_up(slab_bytes, PAGE_ALIGN)

    # First pass over shards: collect resident tensors + write quantized expert slabs to temp slab file!
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_slabs_path = out_path.with_suffix(".slabs_tmp")
    total_experts = n_layers * n_experts
    expert_entries: List[Dict[str, Any]] = [
        {
            "layer_id": l,
            "expert_id": e,
            "file_offset": 0,
            "byte_len": slab_bytes,
            "gate_len": mat_bytes,
            "up_len": mat_bytes,
            "down_len": mat_bytes,
            "quant_tier": "q4-0",
            "activation_freq": 0.0,
            "cluster_id": 0,
            "disk_order": e,
            "sha256_prefix": "",
        }
        for l in range(n_layers)
        for e in range(n_experts)
    ]

    resident_tensors_raw: Dict[str, Tuple[List[int], str, bytes]] = {}
    # Staging dict for experts split across shard boundaries (rare, usually <= 2 experts at a time)
    partial_experts: Dict[Tuple[int, int], Dict[str, bytes]] = {}
    max_q4_rms = 0.0
    experts_written = 0

    with open(tmp_slabs_path, "wb") as slab_f:
        # Pre-size sparse/zero file so we can seek directly to `(l * E + e) * aligned_slab_stride`
        slab_f.truncate(total_experts * aligned_slab_stride)

        for si, shard_name in enumerate(shard_list):
            t_sh = time.time()
            local_shard = hf_hub_download(repo_id, shard_name)
            names_in_shard = shards_needed[shard_name]
            with safe_open(local_shard, framework="pt", device="cpu") as sf:
                for hf_name in names_in_shard:
                    t = sf.get_tensor(hf_name).float().numpy()
                    if hf_name in res_map:
                        sname, dt = res_map[hf_name]
                        if dt == "q4-0":
                            qb, rms = quantize_f32_to_q4_0_np(t)
                            max_q4_rms = max(max_q4_rms, rms)
                            resident_tensors_raw[sname] = (list(t.shape), "q4-0", qb)
                        elif dt == "f32_plus1":
                            # Fold Qwen3NextRMSNorm `(1.0 + weight)` at conversion time
                            t_eff = (t + np.float32(1.0)).astype(np.float32)
                            resident_tensors_raw[sname] = (list(t_eff.shape), "f32", f32_bytes_np(t_eff))
                        elif dt == "qnext_q_gate":
                            # Split `[n_heads * head_dim * 2, dim]` -> contiguous `w_q` & `w_q_gate`
                            nh = arch["n_heads"]
                            hd_a = arch["head_dim"]
                            t3 = t.reshape(nh, 2 * hd_a, dim)
                            wq = np.ascontiguousarray(t3[:, :hd_a, :].reshape(nh * hd_a, dim))
                            wg = np.ascontiguousarray(t3[:, hd_a:, :].reshape(nh * hd_a, dim))
                            qb, rms = quantize_f32_to_q4_0_np(wq)
                            max_q4_rms = max(max_q4_rms, rms)
                            resident_tensors_raw[f"{sname}.w_q"] = (list(wq.shape), "q4-0", qb)
                            qb2, rms2 = quantize_f32_to_q4_0_np(wg)
                            max_q4_rms = max(max_q4_rms, rms2)
                            resident_tensors_raw[f"{sname}.w_q_gate"] = (list(wg.shape), "q4-0", qb2)
                        elif dt == "qnext_qkvz":
                            # Un-interleave `fix_query_key_value_ordering` at conversion time!
                            nk = arch["linear_num_key_heads"]
                            nv = arch["linear_num_value_heads"]
                            dk = arch["linear_key_head_dim"]
                            dv = arch["linear_value_head_dim"]
                            vp_per_k = (nv // nk) * dv
                            t3 = t.reshape(nk, 2 * dk + 2 * vp_per_k, dim)
                            q_m = t3[:, :dk, :].reshape(nk * dk, dim)
                            k_m = t3[:, dk : 2 * dk, :].reshape(nk * dk, dim)
                            v_m = t3[:, 2 * dk : 2 * dk + vp_per_k, :].reshape(nv * dv, dim)
                            z_m = np.ascontiguousarray(t3[:, 2 * dk + vp_per_k :, :].reshape(nv * dv, dim))
                            qkv_m = np.ascontiguousarray(np.concatenate([q_m, k_m, v_m], axis=0))
                            qb, rms = quantize_f32_to_q4_0_np(qkv_m)
                            max_q4_rms = max(max_q4_rms, rms)
                            resident_tensors_raw[f"{sname}.w_qkv"] = (list(qkv_m.shape), "q4-0", qb)
                            qb2, rms2 = quantize_f32_to_q4_0_np(z_m)
                            max_q4_rms = max(max_q4_rms, rms2)
                            resident_tensors_raw[f"{sname}.w_z"] = (list(z_m.shape), "q4-0", qb2)
                        elif dt == "qnext_ba":
                            nk = arch["linear_num_key_heads"]
                            nv = arch["linear_num_value_heads"]
                            r = nv // nk
                            t3 = t.reshape(nk, 2 * r, dim)
                            b_m = np.ascontiguousarray(t3[:, :r, :].reshape(nv, dim))
                            a_m = np.ascontiguousarray(t3[:, r:, :].reshape(nv, dim))
                            resident_tensors_raw[f"{sname}.w_b"] = (list(b_m.shape), "f32", f32_bytes_np(b_m))
                            resident_tensors_raw[f"{sname}.w_a"] = (list(a_m.shape), "f32", f32_bytes_np(a_m))
                        elif dt == "qnext_conv1d":
                            c2 = np.ascontiguousarray(t.reshape(t.shape[0], -1))
                            resident_tensors_raw[sname] = (list(c2.shape), "f32", f32_bytes_np(c2))
                        else:
                            resident_tensors_raw[sname] = (list(t.shape), "f32", f32_bytes_np(t))
                    elif hf_name in expert_part_map:
                        l, e, part = expert_part_map[hf_name]
                        qb, rms = quantize_f32_to_q4_0_np(t)
                        max_q4_rms = max(max_q4_rms, rms)
                        slot = partial_experts.setdefault((l, e), {})
                        slot[part] = qb
                        if len(slot) == 3:
                            combined = slot["gate"] + slot["up"] + slot["down"]
                            assert len(combined) == slab_bytes, f"slab len {len(combined)} != {slab_bytes}"
                            sha_pfx = hashlib.sha256(combined).hexdigest()[:16]
                            idx = l * n_experts + e
                            expert_entries[idx]["sha256_prefix"] = sha_pfx
                            slab_f.seek(idx * aligned_slab_stride)
                            slab_f.write(combined)
                            del partial_experts[(l, e)]
                            experts_written += 1
                    del t
            gc.collect()
            if cleanup_shards:
                try:
                    real_p = Path(local_shard).resolve()
                    if real_p.is_file():
                        real_p.unlink()
                    if Path(local_shard).is_symlink():
                        Path(local_shard).unlink()
                except OSError:
                    pass
            print(
                f"[sommelier-convert] shard {si + 1}/{len(shard_list)} ({shard_name}) done in {time.time() - t_sh:.1f}s "
                f"| experts={experts_written}/{total_experts} max_rms={max_q4_rms:.5f}",
                flush=True,
            )

    assert experts_written == total_experts, f"Missing experts: wrote {experts_written}/{total_experts}"

    # Assemble resident skeleton blob (16-byte aligned slices)
    resident_blob = bytearray()
    resident_entries: List[Dict[str, Any]] = []
    for sname in sorted(resident_tensors_raw.keys()):
        shape, dt, raw_b = resident_tensors_raw[sname]
        while len(resident_blob) % 16 != 0:
            resident_blob.append(0)
        off = len(resident_blob)
        resident_blob.extend(raw_b)
        resident_entries.append({
            "name": sname,
            "shape": shape,
            "dtype": dt,
            "offset": off,
            "byte_len": len(raw_b),
        })
    del resident_tensors_raw
    gc.collect()

    approx_mb = int((len(resident_blob) + total_experts * aligned_slab_stride) / (1024 * 1024))
    if family == "qwen3_next":
        params_m, bottle_size = 80000, "amarone"
    elif family == "qwen3_moe":
        if n_layers >= 90 or approx_mb >= 90_000:
            params_m, bottle_size = 235000, "port"
        else:
            params_m, bottle_size = 30500, "shiraz"
    else:
        params_m, bottle_size = 6900, "malbec"
    header: Dict[str, Any] = {
        "info": {
            "id": bottle_id,
            "size": bottle_size,
            "vintage": "2026",
            "version": version,
            "variant": None,
            "params_millions": params_m,
            "approx_q4_mb": approx_mb,
            "quantization": "q4-0",
            "vocab_size": arch["vocab_size"],
            "context_length": arch["max_seq_len"],
            "sha256": "",
        },
        "arch": arch,
        "tokenizer": tok_data,
        "resident_base_offset": 0,
        "resident_byte_len": len(resident_blob),
        "resident_tensors": resident_entries,
        "expert_index": expert_entries,
        "affinity": {
            "same_layer_coact": [],
            "cross_layer_transitions": [],
            "trace_tokens_observed": 0,
        },
        "clustered_layout": False,
    }

    # Stabilize JSON header length -> exact 4 KiB-aligned offsets
    hdr_bytes = b""
    for _ in range(4):
        est = 12 + max(len(hdr_bytes), 4096)
        res_off = align_up(est, PAGE_ALIGN)
        header["resident_base_offset"] = res_off
        slabs_base = align_up(res_off + len(resident_blob), PAGE_ALIGN)
        for idx, ent in enumerate(header["expert_index"]):
            ent["file_offset"] = slabs_base + idx * aligned_slab_stride
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if 12 + len(hdr_bytes) <= res_off:
            break

    # Stream final SOMM01 file to disk in 16 MiB chunks (zero extra RAM!)
    tmp_out = out_path.with_suffix(".pinot.writing")
    with open(tmp_out, "wb") as fout:
        fout.write(SOMMELIER_MAGIC)
        fout.write(struct.pack("<I", len(hdr_bytes)))
        fout.write(hdr_bytes)
        cur = fout.tell()
        fout.write(b"\x00" * (header["resident_base_offset"] - cur))
        fout.write(resident_blob)
        cur = fout.tell()
        slabs_base = header["expert_index"][0]["file_offset"]
        fout.write(b"\x00" * (slabs_base - cur))
        with open(tmp_slabs_path, "rb") as fin:
            while True:
                chunk = fin.read(16 * 1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)

    tmp_slabs_path.unlink(missing_ok=True)
    tmp_out.rename(out_path)
    total_gb = out_path.stat().st_size / (1024 ** 3)
    elapsed = time.time() - t0
    meta = {
        "repo_id": repo_id,
        "family": family,
        "bottle_id": bottle_id,
        "version": version,
        "out_path": str(out_path),
        "total_size_gb": round(total_gb, 3),
        "resident_mb": round(len(resident_blob) / (1024 ** 2), 2),
        "expert_slab_kb": round(slab_bytes / 1024, 2),
        "total_experts": total_experts,
        "max_q4_rms": round(max_q4_rms, 5),
        "convert_seconds": round(elapsed, 1),
    }
    print(f"[sommelier-convert] COMPLETE: {json.dumps(meta)}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Convert HuggingFace MoE model to indexed SOMM01 .pinot bottle")
    ap.add_argument("--repo", required=True, help="HF repo ID (e.g. Qwen/Qwen3-30B-A3B or allenai/OLMoE-1B-7B-0924-Instruct)")
    ap.add_argument("--out", required=True, help="Output .pinot path")
    ap.add_argument("--bottle-id", required=True, help="Canonical bottle ID (e.g. qwen3-30b-a3b:2026-q4)")
    ap.add_argument("--version", default="0.1.0", help="Semantic model version (e.g. 0.1.0)")
    ap.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded HF safetensors shards")
    ap.add_argument("--max-layers", type=int, default=None, help="Optional layer cap for fast smoke tests")
    args = ap.parse_args()
    convert_hf_moe_to_sommelier(
        repo_id=args.repo,
        out_path=Path(args.out),
        bottle_id=args.bottle_id,
        version=args.version,
        cleanup_shards=not args.keep_shards,
        max_layers=args.max_layers,
    )


if __name__ == "__main__":
    main()
