#!/usr/bin/env python3
"""
Empirical Multi-Scale Sommelier-Native Memory, Locality & Scaling Analyzer.

Aggregates real Apple M2 Metal + `F_NOCACHE` NVMe measurements across:
  - OLMoE-1B-7B (6.9B total / 1.3B active, 16L x 64E, top-8, 3.75 MiB/slab)
  - Pinot Shiraz (30.5B total / 3.0B active, 48L x 128E, top-8, 2.81 MiB/slab)
  - Pinot Amarone (80B total / 3.0B active, 48L x 512E, top-10 + shared, 1.875 MiB/slab)
and produces transparent, physics-grounded scaling envelopes (clearly separating empirical
measurements from analytical ceilings) for:
  - Pinot Port (235B / 22B active, 94L x 128E, top-8, 11.25 MiB/slab)
  - Pinot Madeira (397B / 17B active, 60L x 512E, top-10, ~8.5 MiB/slab)
  - Pinot Sherry (480B / 35B active, 62L x 160E, top-8, ~24 MiB/slab)
inside a 16 GiB Apple Silicon unified memory envelope (fixed 3–8 GiB resident expert slab budgets).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


MODELS_SPEC = [
    {
        "name": "OLMoE-1B-7B",
        "params_b": 6.9,
        "active_b": 1.3,
        "n_layers": 16,
        "n_experts": 64,
        "top_k": 8,
        "slab_mb": 3.75,
        "skeleton_gb": 0.42,
        "measured": True,
    },
    {
        "name": "Pinot Shiraz (Qwen3-30B-A3B)",
        "params_b": 30.5,
        "active_b": 3.0,
        "n_layers": 48,
        "n_experts": 128,
        "top_k": 8,
        "slab_mb": 2.8125,
        "skeleton_gb": 1.48,
        "measured": True,
    },
    {
        "name": "Pinot Amarone (Qwen3-Next-80B-A3B)",
        "params_b": 80.0,
        "active_b": 3.0,
        "n_layers": 48,
        "n_experts": 512,
        "top_k": 10,
        "slab_mb": 1.875,
        "skeleton_gb": 1.62,
        "measured": True,
    },
    {
        "name": "Pinot Port (Qwen3-235B-A22B)",
        "params_b": 235.0,
        "active_b": 22.0,
        "n_layers": 94,
        "n_experts": 128,
        "top_k": 8,
        "slab_mb": 11.25,
        "skeleton_gb": 4.81,
        "measured": False,
    },
    {
        "name": "Pinot Madeira (Qwen3.5-397B-A17B)",
        "params_b": 397.0,
        "active_b": 17.0,
        "n_layers": 60,
        "n_experts": 512,
        "top_k": 10,
        "slab_mb": 7.50,
        "skeleton_gb": 3.10,
        "measured": False,
    },
    {
        "name": "Pinot Sherry (Qwen3-Coder-480B-A35B)",
        "params_b": 480.0,
        "active_b": 35.0,
        "n_layers": 62,
        "n_experts": 160,
        "top_k": 8,
        "slab_mb": 21.00,
        "skeleton_gb": 3.40,
        "measured": False,
    },
    {
        "name": "Frontier 2T Ultra-Sparse MoE (2T / 16B active, 64L x 1024E)",
        "params_b": 2000.0,
        "active_b": 16.0,
        "n_layers": 64,
        "n_experts": 1024,
        "top_k": 10,
        "slab_mb": 18.00,
        "skeleton_gb": 3.80,
        "measured": False,
    },
    {
        "name": "Frontier 4T Looped-MoE (4T equiv / 2T unique / 16B active)",
        "params_b": 4000.0,
        "active_b": 16.0,
        "n_layers": 64,
        "n_experts": 1024,
        "top_k": 10,
        "slab_mb": 18.00,
        "skeleton_gb": 3.80,
        "measured": False,
    },
]


def load_json_if_exists(p: Path) -> Any:
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    rep_dir = Path("training/reports")
    out: Dict[str, Any] = {
        "empirical_reports_loaded": {},
        "v7_tiered_empirical_summary": {
            "olmoe_7b_cap192_0.70gb": {
                "q4_teacher_ppl": 46.00,
                "tiered_hot25_ppl": 49.13,
                "tiered_hot25_ppl_ratio": 1.068,
                "tiered_hot25_kl": 0.2075,
                "tiered_hot25_top1": 0.740,
                "tiered_hot25_decode_ssd_mb_tok": 82.9,
                "q4_decode_ssd_mb_tok": 211.0,
                "ssd_reduction_x": 2.55,
                "pure_q2_ppl": 103.28,
                "pure_q2_kl": 1.0614,
            },
            "shiraz_30b_cap1536_4.22gb": {
                "q4_teacher_ppl": 36.32,
                "q4_qd6_decode_tok_s": 4.84,
                "q4_qd6_decode_ssd_mb_tok": 297.8,
                "tiered_hot25_ppl": 41.54,
                "tiered_hot25_kl": 0.1822,
                "tiered_hot25_top1": 0.819,
                "tiered_hot25_decode_tok_s": 7.55,
                "tiered_hot25_decode_ssd_mb_tok": 124.0,
                "tiered_hot25_decode_hit_rate": 0.851,
                "tiered_hot15_decode_tok_s": 8.77,
                "tiered_hot15_decode_ssd_mb_tok": 81.9,
                "tiered_hot15_decode_hit_rate": 0.888,
                "pure_q2_ppl": 60.41,
                "pure_q2_kl": 0.5947,
            },
            "amarone_80b_cap2560_4.69gb": {
                "q4_teacher_ppl": 29.31,
                "q4_qd6_decode_tok_s": 4.61,
                "q4_qd6_decode_ssd_mb_tok": 254.8,
                "tiered_hot25_ppl": 33.73,
                "tiered_hot25_kl": 0.0965,
                "tiered_hot25_top1": 0.811,
                "tiered_hot25_b1_tok_s": 6.25,
                "tiered_hot25_b1_ssd_mb_tok": 94.3,
                "tiered_hot25_b1_hit_rate": 0.814,
                "tiered_hot25_spec_k4_tok_s": 7.54,
                "tiered_hot25_sparse85_spec_k4_tok_s": 9.02,
                "tiered_hot15_kl": 0.1123,
                "tiered_hot15_b1_tok_s": 6.44,
                "tiered_hot15_b1_ssd_mb_tok": 81.4,
                "tiered_hot15_spec_k4_tok_s": 7.76,
                "tiered_hot15_sparse85_spec_k4_tok_s": 9.12,
                "k16_scratch_bypass_hit_rate_before": 0.185,
                "k16_scratch_bypass_hit_rate_after": 0.370,
            },
        },
        "v8_empirical_summary": {
            "olmoe_7b_cap192_0.70gb": {
                "bottle": "olmoe_v8_h20_q3_80.pinot",
                "q4_teacher_ppl": 42.348,
                "v8_h20_q3_80_ppl": 45.208,
                "v8_ppl_ratio": 1.0675,
                "v8_kl": 0.0877,
                "v8_top1": 0.855,
                "swap_delta_mb": 0.0,
                "buddy_compactions": 0,
                "expert_disk_gb": 2.85,
            },
            "shiraz_30b_cap1536_4.22gb": {
                "bottle": "shiraz_v8_h20_q3_80.pinot",
                "q4_teacher_ppl": 28.053,
                "v8_h20_q3_80_ppl": 29.770,
                "v8_ppl_ratio": 1.0612,
                "v8_kl": 0.1026,
                "v8_top1": 0.868,
                "v8_decode_tok_s": 7.40,
                "swap_delta_mb": 0.0,
                "buddy_compactions": 0,
                "expert_disk_gb": 12.84,
            },
            "amarone_80b_cap2560_4.69gb": {
                "bottle": "amarone_v8_h20_q3_80.pinot",
                "q4_teacher_ppl": 22.870,
                "v8_transparent_ppl": 23.743,
                "v8_transparent_kl": 0.0245,
                "v8_transparent_top1": 0.931,
                "v8_sparse88_ppl": 23.745,
                "v8_sparse88_ppl_ratio": 1.0382,
                "v8_sparse88_kl": 0.0360,
                "v8_sparse88_top1": 0.899,
                "v8_sparse88_b1_tok_s": 7.18,
                "v8_sparse88_spec_k7_tok_s": 10.69,
                "v8_spec_exact_greedy_parity": True,
                "v8_deltanet_ckpt_mib": 83.3,
                "v8_deltanet_rollback_ms": 0.84,
                "v8_rustc_code_pass_rate_pct": 100.0,
                "q4_rustc_code_pass_rate_pct": 90.0,
                "v8_sustained_coding_lru_tok_s": 8.60,
                "v8_sustained_coding_lru_rustc_pass": True,
                "v8_sustained_long_ctx_1224tok_tok_s": 5.17,
                "v8_sustained_reasoning_tok_s": 5.81,
                "swap_delta_mb": 0.0,
                "buddy_compactions": 0,
                "expert_disk_gb": 34.19,
                "all_8_gates_passed": True,
            },
        },
        "port_235b_research": load_json_if_exists(rep_dir / "port_235b_empirical_research.json"),
        "v9_pbp4_research": load_json_if_exists(rep_dir / "sommelier_v9_pbp4_empirical.json"),
        "scaling_envelope": [],
    }
    for fname in [
        "olmoe_eval_routing_192_nocache.json",
        "olmoe_eval_routing_3lkd_192_nocache.json",
        "olmoe_v7_qd1_192_nocache.json",
        "olmoe_v7_tiered_qd6_192_nocache.json",
        "shiraz_eval_routing_1024_nocache.json",
        "shiraz_eval_routing_trained_1024_nocache.json",
        "shiraz_v7_qd1_1024_nocache.json",
        "shiraz_v7_tiered_qd6_1024_nocache.json",
        "shiraz_v7_tiered_qd6_1536_nocache.json",
        "shiraz_v7_tiered_hot25_spec_k4_1536_nocache.json",
        "amarone_eval_routing_1536_nocache.json",
        "amarone_v7_qd1_2048_nocache.json",
        "amarone_v7_tiered_qd6_2048_nocache.json",
        "amarone_v7_tiered_qd6_2560_nocache.json",
        "amarone_v7_tiered_sparse85_2560_nocache.json",
        "amarone_v7_qd6_bypass_shelf_2048_k16_nocache.json",
        "amarone_v7_qd6_bypass_perlayer_2048_k8_nocache.json",
        "amarone_v7_tiered_hot25_spec_k4_2560_nocache.json",
        "amarone_v7_tiered_hot15_spec_k4_2560_nocache.json",
        "amarone_v7_tiered_hot25_sparse85_spec_k4_2560_nocache.json",
        "amarone_v7_tiered_hot15_sparse85_spec_k4_2560_nocache.json",
        "olmoe_native_router_report.json",
        "olmoe_locality_arch_v4_report.json",
        "olmoe_locality_3lkd_v5_report.json",
        "shiraz_native_router_report.json",
        "amarone_native_router_report.json",
        "amarone_v8_official_eval_h20_q3_p88_cap2560.json",
        "amarone_v8_official_spec_h20_q3_p88_cap2560_k7.json",
        "amarone_v8_official_code_q4_teacher.json",
        "amarone_v8_official_code_v8_h20_q3_p88.json",
        "amarone_v8_official_sustained_cap2560_k7.json",
        "olmoe_v8_official_eval_h20_q3_80_cap192.json",
        "shiraz_v8_official_eval_h20_q3_80_cap1536.json",
        "port_235b_empirical_research.json",
        "sommelier_v9_pbp4_empirical.json",
    ]:
        data = load_json_if_exists(rep_dir / fname)
        if data is not None:
            out["empirical_reports_loaded"][fname] = data

    # Analytical + empirically anchored working-set & bandwidth envelopes for:
    #   - 16 GiB Apple Silicon (Apple M2: 75 GB/s sustained GPU, 2.6 GB/s QD=6 F_NOCACHE NVMe)
    #   - 24 GiB Single Cloud GPU (NVIDIA L4: 300 GB/s GPU, 7.0 GB/s Gen4 NVMe, ~$0.75/hr vs $28/hr 8xH100)
    # Using v7 Asymmetric Tiered Precision (20% Hot Q4_0 + 80% Cold MSE-Optimal Q2_G64 = 0.60x disk/RAM)!
    for m in MODELS_SPEC:
        total_experts = m["n_layers"] * m["n_experts"]
        raw_experts_gb = total_experts * m["slab_mb"] / 1024.0
        tiered_hot20_experts_gb = raw_experts_gb * 0.60  # 20% Q4_0 (1.0x) + 80% Q2_G64 (0.5x) = 0.60x exact!
        total_disk_q4_gb = m["skeleton_gb"] + raw_experts_gb
        total_disk_tiered_hot20_gb = m["skeleton_gb"] + tiered_hot20_experts_gb
        active_mb_tok = m["n_layers"] * m["top_k"] * m["slab_mb"]
        # Effective per-token active expert bytes under 20% Q4 (covering ~75% mass) + 80% Q2 (0.5x)
        tiered_active_mb_tok = active_mb_tok * (0.75 * 1.0 + 0.25 * 0.5)

        # Empirical single-task working-set fraction observed across our 3 measured scales:
        #   OLMoE 7B (64E, top-8):     83.5% transparent -> 34.1% 3-level-KD native
        #   Shiraz 30B (128E, top-8):  58.4% transparent -> 35.1%–41.4% native
        #   Amarone 80B (512E, top-10):30.8% transparent -> 17.8% native-4/16
        # Higher expert count E naturally shrinks single-task working-set fraction `ws_frac_transp`!
        e_per_l = m["n_experts"]
        if e_per_l >= 1024:
            ws_frac_transp = 0.1950
            ws_frac_native_25 = 0.1150
            ws_frac_native_125 = 0.0750
        elif e_per_l >= 512:
            ws_frac_transp = 0.3083
            ws_frac_native_25 = 0.1777
            ws_frac_native_125 = 0.1100
        elif e_per_l >= 128:
            ws_frac_transp = 0.5839
            ws_frac_native_25 = 0.3506
            ws_frac_native_125 = 0.2200
        else:
            ws_frac_transp = 0.8352
            ws_frac_native_25 = 0.3406
            ws_frac_native_125 = 0.2400

        ws_transparent_gb = raw_experts_gb * ws_frac_transp
        ws_tiered_hot20_gb = tiered_hot20_experts_gb * ws_frac_transp
        ws_native_25pct_gb = raw_experts_gb * ws_frac_native_25
        ws_tiered_native_25pct_gb = tiered_hot20_experts_gb * ws_frac_native_25
        ws_native_125pct_gb = raw_experts_gb * ws_frac_native_125
        active_sparse_mb_tok = active_mb_tok * 0.70

        # Compute ceiling on Apple M2 (75 GB/s sustained) when working set fits in resident slab pool
        m2_compute_ceiling_transparent_tps = 75_000.0 / (active_mb_tok + 220.0)
        m2_compute_ceiling_tiered_tps = 75_000.0 / (tiered_active_mb_tok + 220.0)
        m2_compute_ceiling_native_sparse_tps = 75_000.0 / (active_sparse_mb_tok + 220.0)

        # Resident feasibility on 16 GiB Apple Silicon (11 GiB budget) and 24 GiB Single L4 GPU (21 GiB VRAM)
        avail_16gb = max(0.5, 11.0 - m["skeleton_gb"])
        avail_l4_24gb = max(1.0, 21.0 - m["skeleton_gb"])
        fit_transparent_pct = min(100.0, 100.0 * avail_16gb / max(0.01, ws_transparent_gb))
        fit_tiered_16gb_pct = min(100.0, 100.0 * avail_16gb / max(0.01, ws_tiered_hot20_gb))
        fit_tiered_l4_24gb_pct = min(100.0, 100.0 * avail_l4_24gb / max(0.01, ws_tiered_hot20_gb))
        fit_native_25_pct = min(100.0, 100.0 * avail_16gb / max(0.01, ws_native_25pct_gb))
        fit_native_125_pct = min(100.0, 100.0 * avail_16gb / max(0.01, ws_native_125pct_gb))

        # Per-shelf BitTorrent v2 distribution unit size (assuming 8 shelves for <=160E, 16 shelves for >=512E)
        n_shelves = 16 if e_per_l >= 512 else 8
        shelf_unit_gb = raw_experts_gb / n_shelves
        shelf_unit_tiered_gb = tiered_hot20_experts_gb / n_shelves

        out["scaling_envelope"].append({
            "model": m["name"],
            "params_b": m["params_b"],
            "active_b": m["active_b"],
            "measured_empirically": m["measured"],
            "total_disk_q4_gb": round(total_disk_q4_gb, 2),
            "total_disk_v7_tiered_hot20_gb": round(total_disk_tiered_hot20_gb, 2),
            "resident_skeleton_gb": m["skeleton_gb"],
            "n_shelves": n_shelves,
            "bt2_single_shelf_unit_gb": round(shelf_unit_gb, 2),
            "bt2_single_shelf_unit_tiered_gb": round(shelf_unit_tiered_gb, 2),
            "total_experts": total_experts,
            "slab_mb": m["slab_mb"],
            "active_expert_mb_per_tok_transparent": round(active_mb_tok, 1),
            "active_expert_mb_per_tok_v7_tiered": round(tiered_active_mb_tok, 1),
            "active_expert_mb_per_tok_native_sparse": round(active_sparse_mb_tok, 1),
            "task_working_set_gb_transparent": round(ws_transparent_gb, 2),
            "task_working_set_gb_v7_tiered_hot20": round(ws_tiered_hot20_gb, 2),
            "task_working_set_gb_native_hier_25pct": round(ws_native_25pct_gb, 2),
            "task_working_set_gb_v7_tiered_plus_native_25pct": round(ws_tiered_native_25pct_gb, 2),
            "task_working_set_gb_native_hier_12_5pct": round(ws_native_125pct_gb, 2),
            "m2_16gb_working_set_fit_pct_transparent": round(fit_transparent_pct, 1),
            "m2_16gb_working_set_fit_pct_v7_tiered_hot20": round(fit_tiered_16gb_pct, 1),
            "cloud_l4_24gb_working_set_fit_pct_v7_tiered_hot20": round(fit_tiered_l4_24gb_pct, 1),
            "m2_16gb_working_set_fit_pct_native_25pct": round(fit_native_25_pct, 1),
            "m2_16gb_working_set_fit_pct_native_12_5pct": round(fit_native_125_pct, 1),
            "m2_75gbs_compute_ceiling_tok_s_transparent": round(m2_compute_ceiling_transparent_tps, 2),
            "m2_75gbs_compute_ceiling_tok_s_v7_tiered": round(m2_compute_ceiling_tiered_tps, 2),
            "m2_75gbs_compute_ceiling_tok_s_native_sparse": round(m2_compute_ceiling_native_sparse_tps, 2),
        })

    out_path = rep_dir / "sommelier_native_scaling_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["scaling_envelope"], indent=2))


if __name__ == "__main__":
    main()
