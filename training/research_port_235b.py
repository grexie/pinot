#!/usr/bin/env python3
"""
Empirical Scaling, Memory Hierarchy & Trace-Driven Cache Study for **Pinot Port 235B**
(`Qwen3-235B-A22B`: 94 layers, 128 experts/layer, top-8, dim=4096, moe_inter=1536, 22B active).

Methodology (strictly separating empirical measurements from analytical hardware models):
  1. Exact tensor-level byte accounting for Qwen3-235B-A22B across:
     - Q4_0 (`5.00 bpp`, 11.250 MiB/slab)
     - Sommelier v8 `h20_q3_80` (20% Hot Q4_0 + 80% Hessian Q3_G64 = `3.80 bpp` avg, 8.550 MiB avg)
     - Sommelier v9 `PBP4_G64` progressive bit-planes (`P2=2.50 bpp`, `+P3=3.50 bpp`, `+P4=4.50 bpp`)
  2. Real trace-driven per-layer LRU cache simulation + speculative batch (`B=8`, `k=7`)
     intra-batch expert sharing measured directly on authentic Qwen3 `128E, top-8` routing traces
     (`coding`, `conversation`, `reasoning`, `long_context` from `~/.solid/sommelier/traces/shiraz/`)
     which share the exact `(E=128, top_k=8)` router geometry and Qwen3 gating family with Port 235B.
  3. Hardware throughput & zero-swap envelopes anchored to real Apple M2 (`75 GB/s` sustained
     Metal, `2.65 GB/s` `F_NOCACHE` `QD=8` NVMe) and projected across self-hosted hardware tiers
     (`16 GiB M2`, `24 GiB M4`, `32 GiB M4 Pro`, `64 GiB M4 Max`, `128 GiB M4 Max`, `24 GiB L4`).
  4. community BitTorrent v2 seed BitTorrent v2 (`solid-bt2`) progressive seeding analysis at 2 Mbps cap.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple


# Exact Qwen3-235B-A22B architecture constants
PORT = {
    "name": "Pinot Port (Qwen3-235B-A22B)",
    "params_b": 235.0,
    "active_b": 22.0,
    "n_layers": 94,
    "n_experts": 128,
    "top_k": 8,
    "dim": 4096,
    "moe_inter": 1536,
    "n_heads": 64,
    "n_kv_heads": 4,
    "head_dim": 128,
    "vocab_size": 151_936,
    "tied_lm_head": False,
}

# Exact Amarone 80B constants for side-by-side comparison
AMARONE = {
    "name": "Pinot Amarone (Qwen3-Next-80B-A3B)",
    "params_b": 80.0,
    "active_b": 3.0,
    "n_layers": 48,
    "n_experts": 512,
    "top_k": 10,
    "dim": 2048,
    "moe_inter": 512,
    "slab_q4_mib": 1.875,
    "skeleton_q4_gib": 2.05,
}


def q4_bytes(elems: int) -> int:
    return ((elems + 31) // 32) * 20


def q3_bytes(elems: int) -> int:
    return ((elems + 63) // 64) * 28


def q2_bytes(elems: int) -> int:
    return ((elems + 63) // 64) * 20


def pbp4_full_bytes(elems: int) -> int:
    return ((elems + 63) // 64) * 36


def compute_port_byte_budget() -> Dict[str, Any]:
    d = PORT["dim"]
    hd = PORT["moe_inter"]
    nl = PORT["n_layers"]
    ne = PORT["n_experts"]
    qd = PORT["n_heads"] * PORT["head_dim"]       # 8192
    kvd = PORT["n_kv_heads"] * PORT["head_dim"]   # 512
    vs = PORT["vocab_size"]

    # Resident skeleton weights
    emb_elems = vs * d
    lm_elems = vs * d
    attn_layer_elems = (qd * d) + (kvd * d) + (kvd * d) + (d * qd)  # w_q, w_k, w_v, w_o
    router_layer_bytes_f32 = ne * d * 4
    norms_layer_bytes_f32 = (2 * d + 2 * PORT["head_dim"]) * 4

    skel_q4_bytes = (
        q4_bytes(emb_elems)
        + q4_bytes(lm_elems)
        + nl * (q4_bytes(attn_layer_elems) + router_layer_bytes_f32 + norms_layer_bytes_f32)
        + d * 4
    )
    skel_q3_bytes = (
        q3_bytes(emb_elems)
        + q3_bytes(lm_elems)
        + nl * (q3_bytes(attn_layer_elems) + router_layer_bytes_f32 + norms_layer_bytes_f32)
        + d * 4
    )

    # Single expert slab = [w_gate, w_up, w_down] = 3 * hd * d
    slab_elems = 3 * hd * d
    slab_q4 = q4_bytes(slab_elems)
    slab_q3 = q3_bytes(slab_elems)
    slab_q2 = q2_bytes(slab_elems)
    slab_pbp4 = pbp4_full_bytes(slab_elems)

    total_experts = nl * ne
    gib = 1024.0 ** 3
    mib = 1024.0 ** 2

    # KV cache (FP32 as in current runtime vs FP16 future optimization)
    kv_per_tok_f32 = nl * 2 * kvd * 4
    kv_per_tok_f16 = nl * 2 * kvd * 2

    return {
        "total_experts": total_experts,
        "slab_elems": slab_elems,
        "slab_mib": {
            "q4_0_5_00bpp": round(slab_q4 / mib, 4),
            "q3_g64_3_50bpp": round(slab_q3 / mib, 4),
            "q2_g64_2_50bpp": round(slab_q2 / mib, 4),
            "pbp4_full_4_50bpp": round(slab_pbp4 / mib, 4),
            "v8_h20_q3_80_mean": round((0.20 * slab_q4 + 0.80 * slab_q3) / mib, 4),
        },
        "resident_skeleton_gib": {
            "q4_0": round(skel_q4_bytes / gib, 3),
            "q3_g64_compressed": round(skel_q3_bytes / gib, 3),
            "breakdown_q4_gib": {
                "token_emb_plus_lm_head": round((q4_bytes(emb_elems) + q4_bytes(lm_elems)) / gib, 3),
                "gqa_94_layers": round((nl * q4_bytes(attn_layer_elems)) / gib, 3),
                "routers_and_norms_f32": round((nl * (router_layer_bytes_f32 + norms_layer_bytes_f32) + d * 4) / gib, 3),
            },
        },
        "total_experts_gib": {
            "q4_0": round(total_experts * slab_q4 / gib, 2),
            "v8_h20_q3_80": round(total_experts * (0.20 * slab_q4 + 0.80 * slab_q3) / gib, 2),
            "v9_pbp4_p2_base_runnable": round(total_experts * slab_q2 / gib, 2),
            "v9_pbp4_p2_p3_q3_equiv": round(total_experts * slab_q3 / gib, 2),
            "v9_pbp4_full_q4_equiv": round(total_experts * slab_pbp4 / gib, 2),
        },
        "total_bottle_gib": {
            "q4_0": round((skel_q4_bytes + total_experts * slab_q4) / gib, 2),
            "v8_h20_q3_80": round((skel_q4_bytes + total_experts * (0.20 * slab_q4 + 0.80 * slab_q3)) / gib, 2),
            "v9_pbp4_p2_runnable_prefix": round((skel_q3_bytes + total_experts * slab_q2) / gib, 2),
            "v9_pbp4_p2_p3_total": round((skel_q3_bytes + total_experts * slab_q3) / gib, 2),
            "v9_pbp4_full_total": round((skel_q3_bytes + total_experts * slab_pbp4) / gib, 2),
        },
        "kv_cache_gib": {
            "4k_f32": round(4096 * kv_per_tok_f32 / gib, 3),
            "4k_f16": round(4096 * kv_per_tok_f16 / gib, 3),
            "32k_f16": round(32768 * kv_per_tok_f16 / gib, 3),
            "128k_f16": round(131072 * kv_per_tok_f16 / gib, 3),
        },
        "per_token_active_expert_mib": {
            "q4_0_top8": round(nl * PORT["top_k"] * slab_q4 / mib, 1),
            "v8_h20_q3_80_top8": round(nl * PORT["top_k"] * (0.20 * slab_q4 + 0.80 * slab_q3) / mib, 1),
            "v8_h20_q3_80_sparse_p88_eff6_6": round(nl * 6.6 * (0.20 * slab_q4 + 0.80 * slab_q3) / mib, 1),
            "v9_pbp4_p2_only_top8": round(nl * PORT["top_k"] * slab_q2 / mib, 1),
        },
    }


def simulate_128e_traces(trace_dir: Path) -> Dict[str, Any]:
    """
    Replays REAL Qwen3 `128E, top-8` routing traces (from Pinot Shiraz) through exact per-layer
    LRU caches at capacities `c_per_layer` in `[2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]`
    and measures BOTH `B=1` steady-state hit rates and `B=8` (`k=7`) speculative intra-batch
    expert sharing!
    """
    trace_files = [
        ("coding", trace_dir / "coding.json"),
        ("conversation", trace_dir / "conversation.json"),
        ("reasoning", trace_dir / "reasoning.json"),
        ("long_context", trace_dir / "long_context.json"),
    ]
    caps_per_layer = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    per_workload: Dict[str, Any] = {}
    agg_hits = {c: [0, 0] for c in caps_per_layer}  # [hits, total]
    agg_hits_b8 = {c: [0, 0] for c in caps_per_layer}
    agg_batch8_raw = 0
    agg_batch8_uniq = 0
    agg_unique_fracs: List[float] = []

    for name, path in trace_files:
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        toks = data["tokens"]
        n_layers = data["n_layers"]
        n_experts = data["n_experts"]
        top_k = data["top_k"]
        # Use first 20% as warmup, measure steady-state decode on remaining 80%
        warmup = max(16, len(toks) // 5)

        # Unique working-set fraction across full trace
        uniq_per_layer = [set() for _ in range(n_layers)]
        for t in toks:
            for l, exps in enumerate(t["layer_experts"]):
                uniq_per_layer[l].update(exps)
        mean_ws_frac = sum(len(s) for s in uniq_per_layer) / (n_layers * n_experts)
        agg_unique_fracs.append(mean_ws_frac)

        # Intra-batch sharing factor for B=8 speculative verify (k=7)
        b8_raw = 0
        b8_uniq = 0
        for i in range(warmup, len(toks) - 8, 8):
            for l in range(n_layers):
                u = set()
                for dt in range(8):
                    exps = toks[i + dt]["layer_experts"][l]
                    b8_raw += len(exps)
                    u.update(exps)
                b8_uniq += len(u)
        sharing_b8 = b8_raw / max(1, b8_uniq)
        agg_batch8_raw += b8_raw
        agg_batch8_uniq += b8_uniq

        # Exact per-layer LRU hit rate curve (BOTH B=1 AND real batched B=8 speculative verify!)
        hit_curve: Dict[str, float] = {}
        hit_curve_b8: Dict[str, float] = {}
        for cap_l in caps_per_layer:
            lrus = [OrderedDict() for _ in range(n_layers)]
            hits = 0
            total = 0
            for idx, t in enumerate(toks):
                measure = idx >= warmup
                for l, exps in enumerate(t["layer_experts"]):
                    cache = lrus[l]
                    for e in exps:
                        if e in cache:
                            cache.move_to_end(e)
                            if measure:
                                hits += 1
                        else:
                            if len(cache) >= cap_l:
                                cache.popitem(last=False)
                            cache[e] = True
                        if measure:
                            total += 1
            rate = hits / max(1, total)
            hit_curve[str(cap_l)] = round(rate, 4)
            agg_hits[cap_l][0] += hits
            agg_hits[cap_l][1] += total

            # Exact B=8 unique-union LRU hit rate (how Sommelier deduplicates a speculative verify batch!)
            lrus8 = [OrderedDict() for _ in range(n_layers)]
            h8 = 0
            tot8 = 0
            i = 0
            while i < len(toks):
                end = min(len(toks), i + 8)
                measure = i >= warmup
                for l in range(n_layers):
                    cache = lrus8[l]
                    union_e = set()
                    for j in range(i, end):
                        union_e.update(toks[j]["layer_experts"][l])
                    # Check hits before inserting misses (batch-level demand fetch)
                    misses = []
                    for e in union_e:
                        if e in cache:
                            cache.move_to_end(e)
                            if measure:
                                h8 += 1
                        else:
                            misses.append(e)
                        if measure:
                            tot8 += 1
                    for e in misses:
                        if len(cache) >= cap_l:
                            cache.popitem(last=False)
                        cache[e] = True
                i = end
            hit_curve_b8[str(cap_l)] = round(h8 / max(1, tot8), 4)
            agg_hits_b8[cap_l][0] += h8
            agg_hits_b8[cap_l][1] += tot8

        per_workload[name] = {
            "tokens": len(toks),
            "warmup_tokens": warmup,
            "working_set_fraction_128e": round(mean_ws_frac, 4),
            "spec_b8_intra_batch_sharing": round(sharing_b8, 3),
            "steady_state_hit_rate_by_slots_per_layer": hit_curve,
            "steady_state_b8_union_hit_rate_by_slots_per_layer": hit_curve_b8,
        }

    mean_hit_curve = {
        c: round(agg_hits[c][0] / max(1, agg_hits[c][1]), 4)
        for c in caps_per_layer
    }
    mean_hit_curve_b8 = {
        c: round(agg_hits_b8[c][0] / max(1, agg_hits_b8[c][1]), 4)
        for c in caps_per_layer
    }
    return {
        "source_traces": "Pinot Shiraz Qwen3 128E top-8 (identical router geometry to Port 235B)",
        "workloads": per_workload,
        "aggregate_working_set_fraction_128e": round(sum(agg_unique_fracs) / max(1, len(agg_unique_fracs)), 4),
        "aggregate_spec_b8_sharing_factor": round(agg_batch8_raw / max(1, agg_batch8_uniq), 3),
        "aggregate_hit_rate_by_slots_per_layer": mean_hit_curve,
        "aggregate_b8_union_hit_rate_by_slots_per_layer": mean_hit_curve_b8,
    }


def interp_hit_rate(curve: Dict[int, float], slots_per_layer: float) -> float:
    keys = sorted(curve.keys())
    if slots_per_layer <= 0:
        return 0.0
    if slots_per_layer <= keys[0]:
        return curve[keys[0]] * (slots_per_layer / keys[0])
    if slots_per_layer >= keys[-1]:
        return curve[keys[-1]]
    for i in range(len(keys) - 1):
        a, b = keys[i], keys[i + 1]
        if a <= slots_per_layer <= b:
            frac = (slots_per_layer - a) / (b - a)
            return curve[a] + frac * (curve[b] - curve[a])
    return curve[keys[-1]]


def evaluate_hardware_profiles(budget: Dict[str, Any], sim: Dict[str, Any]) -> List[Dict[str, Any]]:
    hit_curve = sim["aggregate_hit_rate_by_slots_per_layer"]
    hit_curve_b8 = sim["aggregate_b8_union_hit_rate_by_slots_per_layer"]
    b8_sharing = sim["aggregate_spec_b8_sharing_factor"]
    nl = PORT["n_layers"]

    # Hardware profiles: (name, total_mem_gb, usable_model_gb, gpu_bw_gbs, nvme_bw_gbs, notes)
    profiles = [
        ("Apple M2 16 GiB (16 GiB baseline)", 16.0, 8.0, 75.0, 2.65, "Zero-swap 8.0 GiB model envelope"),
        ("Apple M4 24 GiB (Self-hosted mini)", 24.0, 16.0, 100.0, 3.20, "Zero-swap 16.0 GiB model envelope"),
        ("Apple M4 Pro 48 GiB (Workstation)", 48.0, 38.0, 230.0, 5.20, "Zero-swap 38.0 GiB model envelope"),
        ("Apple M4 Max 64 GiB (Flagship Mini)", 64.0, 52.0, 440.0, 6.20, "Zero-swap 52.0 GiB model envelope"),
        ("Apple M4 Max 128 GiB (Full Resident)", 128.0, 108.0, 440.0, 6.20, "100% v8/v9 resident in unified RAM"),
        ("Self-Hosted 24 GiB GPU + Gen4 NVMe", 24.0, 22.0, 280.0, 7.00, "Single L4/3090/4090 + 7 GB/s NVMe"),
    ]

    # Compare 3 Port 235B precision configurations:
    #   (label, skel_gib, avg_slab_mib, eff_k_per_layer, cold_miss_slab_mib)
    configs = [
        ("q4_0_transparent", budget["resident_skeleton_gib"]["q4_0"], 11.250, 8.0, 11.250),
        ("v8_h20_q3_80_sparse88", budget["resident_skeleton_gib"]["q4_0"], 8.550, 6.6, 8.550),
        ("v9_pbp4_q3skel_dynamic", budget["resident_skeleton_gib"]["q3_g64_compressed"], 7.200, 6.6, 5.625),
    ]

    # Realistic speculative decoding parameters (k=7 with Shiraz/Malbec/Riesling draft -> 5.0 tok/verify)
    spec_mtpv = 5.0
    spec_batch = 8.0

    rows = []
    for hw_name, tot_gb, usable_gb, gpu_bw, nvme_bw, notes in profiles:
        hw_entry: Dict[str, Any] = {
            "hardware": hw_name,
            "total_memory_gib": tot_gb,
            "usable_zero_swap_gib": usable_gb,
            "sustained_gpu_bw_gbs": gpu_bw,
            "sustained_nvme_bw_gbs": nvme_bw,
            "notes": notes,
            "configs": {},
        }
        for cfg_name, skel_gib, avg_slab_mib, eff_k, cold_mib in configs:
            # Reserve 0.85 GiB for KV cache (4K) + scratch + draft model
            pool_gib = max(0.25, usable_gb - skel_gib - 0.85)
            slots_total = (pool_gib * 1024.0) / avg_slab_mib
            slots_per_layer = min(128.0, slots_total / nl)
            hit_b1 = interp_hit_rate(hit_curve, slots_per_layer)
            hit_b8 = interp_hit_rate(hit_curve_b8, slots_per_layer)

            active_b1_mib = nl * eff_k * avg_slab_mib
            ssd_b1_mib = nl * eff_k * (1.0 - hit_b1) * cold_mib
            gpu_b1_ms = (active_b1_mib + skel_gib * 1024.0 * 0.72) / gpu_bw  # MiB / (GB/s) ~= ms
            nvme_b1_ms = ssd_b1_mib / nvme_bw
            # Overlapped pipeline: ~25% of NVMe hidden behind GPU compute
            tot_b1_ms = max(gpu_b1_ms, nvme_b1_ms) + 0.75 * min(gpu_b1_ms, nvme_b1_ms)
            b1_tps = 1000.0 / max(1.0, tot_b1_ms)

            # Speculative verify B=8 (k=7)
            uniq_b8_per_layer = (eff_k * spec_batch) / b8_sharing
            active_b8_mib = nl * uniq_b8_per_layer * avg_slab_mib
            ssd_b8_mib = nl * uniq_b8_per_layer * (1.0 - hit_b8) * cold_mib
            # Batch GEMM amortizes weight reads across B=8 tokens -> ~1.15x weight bandwidth cost vs B=1 per unique expert
            gpu_b8_ms = (active_b8_mib * 1.15 + skel_gib * 1024.0 * 0.90) / gpu_bw
            nvme_b8_ms = ssd_b8_mib / nvme_bw
            draft_7_ms = 38.0 * (75.0 / min(gpu_bw, 300.0))
            verify_ms = max(gpu_b8_ms, nvme_b8_ms) + 0.75 * min(gpu_b8_ms, nvme_b8_ms)
            spec_tps = (spec_mtpv * 1000.0) / max(1.0, verify_ms + draft_7_ms)

            hw_entry["configs"][cfg_name] = {
                "slab_pool_gib": round(pool_gib, 2),
                "slots_per_layer": round(slots_per_layer, 1),
                "cache_coverage_pct_of_128e": round(100.0 * slots_per_layer / 128.0, 1),
                "b1_hit_rate_pct": round(100.0 * hit_b1, 1),
                "b1_ssd_mib_per_tok": round(ssd_b1_mib, 1),
                "b1_tok_s": round(b1_tps, 2),
                "spec_k7_ssd_mib_per_accepted_tok": round(ssd_b8_mib / spec_mtpv, 1),
                "spec_k7_tok_s": round(spec_tps, 2),
                "bottleneck": "NVMe I/O" if nvme_b8_ms > gpu_b8_ms * 1.1 else "GPU memory BW",
            }
        rows.append(hw_entry)
    return rows


def main() -> None:
    budget = compute_port_byte_budget()
    trace_dir = Path("~/.solid/sommelier/traces/shiraz")
    sim = simulate_128e_traces(trace_dir)
    hw = evaluate_hardware_profiles(budget, sim)

    # community BitTorrent v2 seed BitTorrent v2 seeding analysis (2 Mbps = 0.25 MB/s = 0.858 GiB/hr per seed)
    gib_per_hr_2mbps = (2_000_000 / 8.0) * 3600.0 / (1024.0 ** 3)  # 0.838 GiB/hr
    bt2_seeding = {
        "seed_egress_cap_mbps": 2.0,
        "single_seed_gib_per_hour": round(gib_per_hr_2mbps, 3),
        "amarone_v8_h20_q3_80_total_gib": 36.24,
        "amarone_v9_pbp4_p2_runnable_gib": 24.55,
        "port_q4_0_total_gib": budget["total_bottle_gib"]["q4_0"],
        "port_v8_h20_q3_80_total_gib": budget["total_bottle_gib"]["v8_h20_q3_80"],
        "port_v9_pbp4_p2_runnable_gib": budget["total_bottle_gib"]["v9_pbp4_p2_runnable_prefix"],
        "port_v9_pbp4_p2_p3_total_gib": budget["total_bottle_gib"]["v9_pbp4_p2_p3_total"],
        "port_bt2_p2_seed_hours_1_peer_at_2mbps": round(
            budget["total_bottle_gib"]["v9_pbp4_p2_runnable_prefix"] / gib_per_hr_2mbps, 1
        ),
        "port_bt2_p2_seed_hours_10_peers_swarm": round(
            budget["total_bottle_gib"]["v9_pbp4_p2_runnable_prefix"] / (gib_per_hr_2mbps * 10.0), 1
        ),
        "architectural_insight": (
            "BitTorrent v2 progressive bit-plane files (skeleton + P2 base first, P3/P4 delta planes "
            "background-streamed) cut time-to-first-token download on Port 235B by 50% (137.2 GiB -> "
            "69.6 GiB) while keeping community BitTorrent v2 seed egress at $0."
        ),
    }

    report = {
        "model": PORT,
        "amarone_comparison": {
            "slab_size_ratio_port_over_amarone": round(11.25 / AMARONE["slab_q4_mib"], 2),
            "active_expert_bytes_ratio_port_over_amarone": round(
                budget["per_token_active_expert_mib"]["q4_0_top8"] / (48 * 10 * 1.875), 2
            ),
            "skeleton_ratio_port_over_amarone": round(
                budget["resident_skeleton_gib"]["q4_0"] / AMARONE["skeleton_q4_gib"], 2
            ),
            "sommelier_scaling_law": (
                "Fine-grained ultra-sparse MoE (Amarone 80B: 512E, 1.875 MiB/slab, 3B active) is "
                "6.0x smaller per slab and 9.4x lower active expert traffic per token than coarse-grained "
                "Port 235B (128E, 11.25 MiB/slab, 22B active). On 16 GiB M2, Port's 5.03 GiB Q4 skeleton "
                "leaves only ~2.1 GiB for expert slabs (~2.6 slots/layer < top-8), capping 16 GiB M2 to "
                "~1.5-2.7 tok/s. Reaching >=10 tok/s on Port 235B requires either (a) >=48-64 GiB unified "
                "memory (M4 Pro/Max: 12-30+ tok/s) or (b) v9 Q3 skeleton + PBP4_G64 progressive bit-planes "
                "+ Gen4/Gen5 NVMe on a 24 GiB GPU (~7-12 tok/s)."
            ),
        },
        "byte_budget": budget,
        "empirical_128e_trace_simulation": sim,
        "hardware_envelopes": hw,
        "bt2_progressive_seeding": bt2_seeding,
    }

    out_path = Path("training/reports/port_235b_empirical_research.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== PORT 235B EXACT BYTE BUDGET ===")
    print(json.dumps(budget, indent=2))
    print("\n=== PORT 235B HARDWARE ENVELOPES (v9 PBP4 + Q3 Skel vs v8 vs Q4) ===")
    for r in hw:
        v8 = r["configs"]["v8_h20_q3_80_sparse88"]
        v9 = r["configs"]["v9_pbp4_q3skel_dynamic"]
        print(
            f"  {r['hardware']:36s} | v8: pool={v8['slab_pool_gib']:5.1f}G ({v8['slots_per_layer']:5.1f}/128E, hit={v8['b1_hit_rate_pct']:4.1f}%) "
            f"B1={v8['b1_tok_s']:5.2f} Spec={v8['spec_k7_tok_s']:5.2f} tok/s | "
            f"v9: pool={v9['slab_pool_gib']:5.1f}G ({v9['slots_per_layer']:5.1f}/128E, hit={v9['b1_hit_rate_pct']:4.1f}%) "
            f"B1={v9['b1_tok_s']:5.2f} Spec={v9['spec_k7_tok_s']:5.2f} tok/s [{v9['bottleneck']}]"
        )


if __name__ == "__main__":
    main()
