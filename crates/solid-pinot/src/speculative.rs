//! **Pinot Speculative Inference** — Generic bottle-agnostic speculative decoding engine.
//!
//! Pairs any smaller tokenizer-compatible Pinot draft bottle (e.g. `Riesling 500M`) with any
//! larger Pinot target bottle (e.g. `Merlot 1.5B`, `Malbec 7B`, or future `Shiraz 30B`) so that
//! each memory-bandwidth-bound pass through the target model produces **multiple verified tokens**
//! instead of one, while mathematically preserving the target model's **exact** output distribution:
//!
//! - **Greedy verification (`temperature <= 1e-6 || top_k == 1`):** Uses GPU-resident argmax on
//!   both draft (4-byte readback) and batched target verification (`4*(K+1)`-byte readback).
//!   Bit-for-bit identical token sequence to unaccelerated autoregressive target decoding.
//! - **Exact stochastic rejection sampling (Leviathan et al. 2023 / Chen et al. 2023):**
//!   Accepts each draft token `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`; on first
//!   rejection samples from the exact residual distribution `norm(max(0, p_i - q_i))`; when all
//!   `K` tokens are accepted, samples a bonus token from `p_{K+1}` (guaranteed `1..=K+1` verified
//!   tokens per target pass).
//! - **O(1) KV-cache rollback:** Both draft and target sessions simply reset `pos` upon rejection.
//! - **Adaptive draft horizon:** Optionally widens `K` (up to `max_draft_tokens <= 7`) on high-
//!   acceptance stretches (boilerplate code, structured JSON) and narrows on high-entropy tokens.

use crate::engine::{
    parse_and_filter_tool_calls, sample_logits_with_penalty, GenerationConfig, GenerationOutput,
    PinotModel, PinotSession, SampleRng, ToolSpec,
};
use crate::tokenizer::TOK_BOS;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

/// Configuration for a Pinot Speculative Inference run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeConfig {
    /// Initial number of draft tokens `K` proposed per verification cycle (`1..=7`, since target
    /// verifies `K + 1 <= 8` tokens in one single register-tiled GPU pass).
    pub draft_tokens: usize,
    /// Dynamically adjust `K` within `[min_draft_tokens, max_draft_tokens]` based on recent
    /// acceptance rate.
    pub adaptive_k: bool,
    pub min_draft_tokens: usize,
    pub max_draft_tokens: usize,
    /// Use GPU-resident argmax readback (4 bytes/token) when decoding greedily without repetition
    /// penalty distortion. Set `false` to compare full-logit CPU sampling with repetition penalty.
    pub gpu_argmax_fast_path: bool,
    /// Apply the mild 1.08 repetition penalty window (matching `PinotSession::generate`).
    /// When `false` + greedy, enables the zero-copy GPU argmax fast path for maximum throughput.
    pub repetition_penalty: bool,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_tokens: 6,
            adaptive_k: true,
            min_draft_tokens: 2,
            max_draft_tokens: 7,
            gpu_argmax_fast_path: true,
            repetition_penalty: false,
        }
    }
}

/// Detailed telemetry for one speculative generation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeStats {
    pub draft_bottle: String,
    pub target_bottle: String,
    pub draft_backend: String,
    pub target_backend: String,
    pub prompt_tokens: u32,
    pub tokens_generated: u32,
    pub verify_passes: u64,
    pub draft_tokens_proposed: u64,
    pub draft_tokens_accepted: u64,
    pub acceptance_rate: f64,
    pub mean_tokens_per_verify_pass: f64,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub decode_wall_ms: f64,
    pub draft_tok_per_sec: f64,
    pub verify_ms_per_pass: f64,
    pub effective_tok_per_sec: f64,
    pub final_k: usize,
    /// Number of tokens emitted directly via standalone target decode when the adaptive
    /// break-even controller bypassed speculation (`K = 0`) on low-acceptance stretches.
    #[serde(default)]
    pub standalone_bypass_tokens: u64,
}

/// Output + telemetry from speculative generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeOutput {
    pub output: GenerationOutput,
    pub generated_ids: Vec<u32>,
    pub stats: SpeculativeStats,
}

/// Verifies that `draft` and `target` share an identical token vocabulary & BPE mapping
/// (tolerating harmless embedding-row alignment padding such as Qwen2.5-0.5B `151,936` vs
/// Qwen2.5-7B `152,064`, where rows `>= 151,936` are unused tensor-core padding).
pub fn verify_tokenizer_compatibility(draft: &PinotModel, target: &PinotModel) -> Result<()> {
    let min_v = draft.arch.vocab_size.min(target.arch.vocab_size);
    let max_v = draft.arch.vocab_size.max(target.arch.vocab_size);
    // Reject genuinely distinct tokenizers (e.g. SmolLM2 49,152 vs Qwen 151,936) while allowing
    // small multiple-of-128 weight-matrix padding (<= 512 unused rows).
    if max_v - min_v > 512 {
        bail!(
            "Speculative tokenizer mismatch: draft '{}' has vocab_size={} while target '{}' has vocab_size={} \
             (use a tokenizer-compatible draft bottle such as Riesling 500M for Qwen-family Merlot/Malbec/Shiraz)",
            draft.info.id,
            draft.arch.vocab_size,
            target.info.id,
            target.arch.vocab_size
        );
    }
    if draft.tokenizer.chat_format() != target.tokenizer.chat_format() {
        bail!(
            "Speculative chat format mismatch: draft '{}' ({}) vs target '{}' ({})",
            draft.info.id,
            draft.tokenizer.chat_format(),
            target.info.id,
            target.tokenizer.chat_format()
        );
    }
    if draft.tokenizer.eos_ids() != target.tokenizer.eos_ids() {
        bail!(
            "Speculative EOS token mismatch: draft {:?} vs target {:?}",
            draft.tokenizer.eos_ids(),
            target.tokenizer.eos_ids()
        );
    }
    // Verify byte-exact BPE encoding parity across code, JSON, math, and prose probes.
    const PROBES: &[&str] = &[
        "fn is_prime(n: u64) -> bool { if n < 2 { return false; } true }",
        "{\"status\": \"ok\", \"latency_ms\": 12.5}",
        "<|im_start|>user\nHello Pinot!<|im_end|>\n<|im_start|>assistant\n",
    ];
    for probe in PROBES {
        let d_ids = draft.tokenizer.encode(probe);
        let t_ids = target.tokenizer.encode(probe);
        if d_ids != t_ids {
            bail!(
                "Speculative BPE token-ID mismatch between draft '{}' and target '{}' on probe {:?}",
                draft.info.id,
                target.info.id,
                probe
            );
        }
    }
    Ok(())
}

/// Bottle-agnostic speculative decoding session pairing a fast draft `PinotModel` with an
/// authoritative target `PinotModel`.
pub struct PinotSpeculativeSession {
    draft_model: Arc<PinotModel>,
    target_model: Arc<PinotModel>,
    draft_session: PinotSession,
    target_session: PinotSession,
    system_prompt: Option<String>,
    allowed_tools: Vec<ToolSpec>,
    allowed_tool_names: HashSet<String>,
    initialized_system: bool,
    needs_turn_close: bool,
    draft_pending_sync: Vec<u32>,
}

impl PinotSpeculativeSession {
    pub fn new(
        draft_model: Arc<PinotModel>,
        target_model: Arc<PinotModel>,
        system_prompt: Option<String>,
        tools: Vec<ToolSpec>,
    ) -> Result<Self> {
        verify_tokenizer_compatibility(&draft_model, &target_model)?;
        let allowed_tool_names = tools.iter().map(|t| t.name.clone()).collect();
        let draft_session =
            PinotSession::new(draft_model.clone(), system_prompt.clone(), tools.clone());
        let target_session =
            PinotSession::new(target_model.clone(), system_prompt.clone(), tools.clone());
        Ok(Self {
            draft_model,
            target_model,
            draft_session,
            target_session,
            system_prompt,
            allowed_tools: tools,
            allowed_tool_names,
            initialized_system: false,
            needs_turn_close: false,
            draft_pending_sync: Vec::new(),
        })
    }

    pub fn draft_pos(&self) -> usize {
        self.draft_session.pos()
    }

    pub fn target_pos(&self) -> usize {
        self.target_session.pos()
    }

    fn format_prompt_turn(&mut self, prompt: &str) -> String {
        let is_chatml = self.target_model.tokenizer.chat_format() == "chatml";
        let mut full_turn = String::new();
        if !self.initialized_system {
            if is_chatml {
                let sys_text = self
                    .system_prompt
                    .as_deref()
                    .unwrap_or("You are Pinot, a concise and helpful local AI assistant for Solid, code, and user tasks.");
                full_turn.push_str("<|im_start|>system\n");
                full_turn.push_str(sys_text);
                if !self.allowed_tools.is_empty() && !sys_text.contains("<tools>") {
                    full_turn.push_str("\nAvailable tools: ");
                    if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                        full_turn.push_str(&json);
                    }
                }
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|bos|>");
                if let Some(sys) = &self.system_prompt {
                    full_turn.push_str("<|system|>");
                    full_turn.push_str(sys);
                    if !self.allowed_tools.is_empty() {
                        full_turn.push_str("\nTools: ");
                        if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                            full_turn.push_str(&json);
                        }
                    }
                    full_turn.push_str("<|end|>\n");
                }
            }
            self.initialized_system = true;
        }
        if self.needs_turn_close {
            if is_chatml {
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|end|>\n");
            }
            self.needs_turn_close = false;
        }
        if is_chatml {
            full_turn.push_str("<|im_start|>user\n");
            full_turn.push_str(prompt);
            full_turn.push_str("<|im_end|>\n<|im_start|>assistant\n");
        } else {
            full_turn.push_str("<|user|>");
            full_turn.push_str(prompt);
            full_turn.push_str("<|end|>\n<|assistant|>");
        }
        full_turn
    }

    /// Generates up to `gen_cfg.max_tokens` tokens using exact speculative decoding.
    pub fn generate_speculative(
        &mut self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
        spec_cfg: &SpeculativeConfig,
    ) -> Result<SpeculativeOutput> {
        let full_turn = self.format_prompt_turn(prompt);
        let prompt_tokens = self.target_model.tokenizer.encode(&full_turn);
        let prompt_count = prompt_tokens.len() as u32;
        let max_tokens = gen_cfg.max_tokens as usize;
        let is_greedy = gen_cfg.temperature <= 1e-6 || gen_cfg.top_k == 1;
        let use_gpu_argmax =
            is_greedy && spec_cfg.gpu_argmax_fast_path && !spec_cfg.repetition_penalty;

        let t_total = Instant::now();
        let t_prefill = Instant::now();

        // Catch up any deferred draft tokens from a prior turn that ended in K=0 bypass.
        if !self.draft_pending_sync.is_empty() {
            let _ = self
                .draft_session
                .forward_tokens_prefill_batch(&self.draft_pending_sync, false)?;
            self.draft_pending_sync.clear();
        }

        let mut rng = SampleRng(gen_cfg.seed.unwrap_or(0x5049_4e4f_545f_5350));
        let bos = self.target_model.tokenizer.bos_id().unwrap_or(TOK_BOS);
        let im_end_ids = self.target_model.tokenizer.encode("<|im_end|>");
        let im_end_id = if im_end_ids.len() == 1 { Some(im_end_ids[0]) } else { None };
        let end_ids = self.target_model.tokenizer.encode("<|end|>");
        let end_id = if end_ids.len() == 1 { Some(end_ids[0]) } else { None };

        let is_stop_tok = |tok: u32| -> bool {
            self.target_model.tokenizer.is_eos(tok) || Some(tok) == im_end_id || Some(tok) == end_id
        };

        // 1. Prefill both draft and target sessions with identical prompt tokens.
        // We compute target logits on the final prompt token so we immediately emit verified
        // token #0 (minimizing TTFT and establishing exact target anchor `last_accepted`).
        let (first_tok, mut last_draft_logits) = if !prompt_tokens.is_empty() {
            let max_seq = self
                .target_session
                .max_seq_len()
                .min(self.draft_session.max_seq_len());
            if self.target_session.pos() + prompt_tokens.len() + 1 > max_seq {
                bail!("context length exceeded during speculative prompt prefill");
            }
            // Draft prefill (needs logits on last token only for stochastic mode).
            let d_logits = self
                .draft_session
                .forward_tokens_prefill_batch(&prompt_tokens, !is_greedy)?;
            // Target prefill (always needs final-token logits to emit verified token #0).
            let t_logits = self
                .target_session
                .forward_tokens_prefill_batch(&prompt_tokens, true)?;
            let tok0 = if is_greedy {
                argmax_slice(&t_logits)
            } else {
                sample_logits_with_penalty(&t_logits, gen_cfg, &mut rng, &[])
            };
            (tok0, d_logits)
        } else {
            let d_logits = self.draft_session.forward_token(bos)?;
            let t_logits = self.target_session.forward_token(bos)?;
            let tok0 = if is_greedy {
                argmax_slice(&t_logits)
            } else {
                sample_logits_with_penalty(&t_logits, gen_cfg, &mut rng, &[])
            };
            (tok0, d_logits)
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut finish_reason = "length".to_string();

        let t_decode = Instant::now();
        let mut draft_ns: u128 = 0;
        let mut verify_ns: u128 = 0;
        let mut verify_passes: u64 = 0;
        let mut draft_proposed_total: u64 = 0;
        let mut draft_accepted_total: u64 = 0;

        let min_k = spec_cfg.min_draft_tokens.clamp(1, 7);
        let max_k = spec_cfg.max_draft_tokens.clamp(min_k, 7);
        let mut cur_k = spec_cfg.draft_tokens.clamp(min_k, max_k);
        let mut standalone_bypass_tokens: u64 = 0;

        // Break-even adaptive controller state: tracks empirical per-token conditional
        // acceptance rate `ema_alpha`, draft speed `ema_t_draft_ms`, batched verify latency
        // `ema_t_verify_ms`, and live single-token target latency `ema_t_single_ms`.
        // When no K in [min_k..=max_k] beats standalone target latency, drops to `K = 0`
        // (zero-draft-overhead standalone bypass) and catches the draft KV up lazily in a single
        // batched prefill pass only when probing whether acceptance has recovered!
        let mut ema_alpha: f64 = 0.72;
        let mut ema_t_draft_ms: f64 = 0.0;
        let mut ema_t_verify_ms: f64 = 0.0;
        let mut ema_t_single_ms: f64 = 0.0;
        let mut bypass_remaining: usize = 0;
        let mut consecutive_bypasses: usize = 0;
        let mut draft_pending: Vec<u32> = Vec::new();
        let mut need_single_calibration = spec_cfg.adaptive_k && max_tokens >= 8;

        if max_tokens > 0 {
            if is_stop_tok(first_tok) {
                finish_reason = "stop".to_string();
            } else {
                generated_ids.push(first_tok);
            }
        }

        let max_seq = self
            .target_session
            .max_seq_len()
            .min(self.draft_session.max_seq_len());

        // Main speculative draft-verify loop.
        // Invariant at top of loop:
        // - `generated_ids.last()` is `last_accepted`, which has NOT yet been fed into
        //   either `draft_session` or `target_session`.
        // - `target_session.pos()` equals `committed_pos`.
        // - `draft_session.pos() + draft_pending.len() == target_session.pos()`.
        while finish_reason == "length" && generated_ids.len() < max_tokens {
            let remaining = max_tokens - generated_ids.len();
            let committed_pos = self.target_session.pos();
            if committed_pos + 2 >= max_seq {
                finish_reason = "length".to_string();
                break;
            }
            let last_accepted = *generated_ids.last().unwrap();

            // --- Standalone calibration (1 token) or zero-overhead K=0 bypass mode ---
            let run_standalone_now =
                need_single_calibration || bypass_remaining > 0 || remaining == 1;
            if run_standalone_now {
                let ts = Instant::now();
                let next_tok = if use_gpu_argmax {
                    self.target_session.forward_token_argmax(last_accepted)?
                } else {
                    let tl = self.target_session.forward_token(last_accepted)?;
                    if spec_cfg.repetition_penalty {
                        sample_logits_with_penalty(&tl, gen_cfg, &mut rng, &generated_ids)
                    } else if is_greedy {
                        argmax_slice(&tl)
                    } else {
                        sample_logits_with_penalty(&tl, gen_cfg, &mut rng, &[])
                    }
                };
                let step_ms = ts.elapsed().as_secs_f64() * 1000.0;
                if ema_t_single_ms <= 0.0 {
                    ema_t_single_ms = step_ms;
                } else {
                    ema_t_single_ms = 0.75 * ema_t_single_ms + 0.25 * step_ms;
                }
                if need_single_calibration {
                    need_single_calibration = false;
                } else if bypass_remaining > 0 {
                    bypass_remaining -= 1;
                    standalone_bypass_tokens += 1;
                }
                // Lazily queue `last_accepted` for draft KV sync without invoking draft GPU now!
                draft_pending.push(last_accepted);

                if is_stop_tok(next_tok) {
                    finish_reason = "stop".to_string();
                } else {
                    generated_ids.push(next_tok);
                    if !gen_cfg.stop_sequences.is_empty() {
                        let decoded = self.target_model.tokenizer.decode(&generated_ids, true);
                        if gen_cfg.stop_sequences.iter().any(|s| decoded.contains(s)) {
                            finish_reason = "stop".to_string();
                        }
                    }
                }
                continue;
            }

            // Catch draft KV up in ONE fast batched prefill pass if we were in K=0 bypass mode.
            if !draft_pending.is_empty() {
                let td_sync = Instant::now();
                let _ = self
                    .draft_session
                    .forward_tokens_prefill_batch(&draft_pending, false)?;
                draft_ns += td_sync.elapsed().as_nanos();
                draft_pending.clear();
            }
            debug_assert_eq!(self.draft_session.pos(), self.target_session.pos());

            let room_k = (max_seq - committed_pos - 2).min(7);
            let k = cur_k.min(remaining.saturating_sub(1)).min(room_k);
            if k == 0 {
                bypass_remaining = 1;
                continue;
            }

            // --- Phase 1: Draft K candidate tokens with the fast draft bottle ---
            let td = Instant::now();
            let mut draft_tokens: Vec<u32> = Vec::with_capacity(k);
            let mut draft_dists: Vec<Vec<f32>> = if is_greedy {
                Vec::new()
            } else {
                Vec::with_capacity(k)
            };
            let mut sim_recent = if spec_cfg.repetition_penalty {
                generated_ids.clone()
            } else {
                Vec::new()
            };

            let mut cur_in = last_accepted;
            for _ in 0..k {
                if use_gpu_argmax {
                    let d_tok = self.draft_session.forward_token_argmax(cur_in)?;
                    draft_tokens.push(d_tok);
                    cur_in = d_tok;
                } else {
                    let d_logits = self.draft_session.forward_token(cur_in)?;
                    if is_greedy {
                        let d_tok = if spec_cfg.repetition_penalty {
                            sample_logits_with_penalty(&d_logits, gen_cfg, &mut rng, &sim_recent)
                        } else {
                            argmax_slice(&d_logits)
                        };
                        draft_tokens.push(d_tok);
                        if spec_cfg.repetition_penalty {
                            sim_recent.push(d_tok);
                        }
                        cur_in = d_tok;
                    } else {
                        let q_probs = distribution_from_logits(
                            &d_logits,
                            gen_cfg,
                            if spec_cfg.repetition_penalty {
                                &sim_recent
                            } else {
                                &[]
                            },
                        );
                        let d_tok = sample_from_probs(&q_probs, &mut rng);
                        draft_tokens.push(d_tok);
                        draft_dists.push(q_probs);
                        if spec_cfg.repetition_penalty {
                            sim_recent.push(d_tok);
                        }
                        cur_in = d_tok;
                    }
                    last_draft_logits = d_logits;
                }
            }
            let cycle_draft_ns = td.elapsed().as_nanos();
            draft_ns += cycle_draft_ns;
            draft_proposed_total += k as u64;

            // --- Phase 2: Target verifies [last_accepted, d_0, ..., d_{k-1}] in ONE pass! ---
            let mut verify_in = Vec::with_capacity(k + 1);
            verify_in.push(last_accepted);
            verify_in.extend_from_slice(&draft_tokens);

            let tv = Instant::now();
            let mut accepted = 0usize;
            let mut emitted_after_accept: Option<u32> = None;
            let cycle_verify_ns: u128;

            if use_gpu_argmax {
                let target_argmax = self
                    .target_session
                    .forward_tokens_verify_batch_argmax(&verify_in)?;
                cycle_verify_ns = tv.elapsed().as_nanos();
                verify_ns += cycle_verify_ns;
                verify_passes += 1;

                for i in 0..k {
                    if target_argmax[i] == draft_tokens[i] {
                        accepted += 1;
                    } else {
                        emitted_after_accept = Some(target_argmax[i]);
                        break;
                    }
                }
                if accepted == k {
                    // All K draft tokens matched! Emit free bonus token from position K.
                    emitted_after_accept = Some(target_argmax[k]);
                }
            } else {
                let vs = self.target_model.arch.vocab_size;
                let flat_logits = self
                    .target_session
                    .forward_tokens_verify_batch(&verify_in)?;
                cycle_verify_ns = tv.elapsed().as_nanos();
                verify_ns += cycle_verify_ns;
                verify_passes += 1;

                let mut verify_recent = if spec_cfg.repetition_penalty {
                    generated_ids.clone()
                } else {
                    Vec::new()
                };

                for i in 0..k {
                    let row = &flat_logits[i * vs..(i + 1) * vs];
                    if is_greedy {
                        let t_tok = if spec_cfg.repetition_penalty {
                            sample_logits_with_penalty(row, gen_cfg, &mut rng, &verify_recent)
                        } else {
                            argmax_slice(row)
                        };
                        if t_tok == draft_tokens[i] {
                            accepted += 1;
                            if spec_cfg.repetition_penalty {
                                verify_recent.push(t_tok);
                            }
                        } else {
                            emitted_after_accept = Some(t_tok);
                            break;
                        }
                    } else {
                        // Exact Leviathan / Chen lossless rejection sampling (padding-safe)!
                        let p_probs = distribution_from_logits(
                            row,
                            gen_cfg,
                            if spec_cfg.repetition_penalty {
                                &verify_recent
                            } else {
                                &[]
                            },
                        );
                        let q_probs = &draft_dists[i];
                        let d_tok = draft_tokens[i] as usize;
                        let p_x = p_probs.get(d_tok).copied().unwrap_or(0.0);
                        let q_x = q_probs.get(d_tok).copied().unwrap_or(0.0);
                        let accept_prob = if q_x <= 0.0 {
                            1.0
                        } else {
                            (p_x / q_x).min(1.0)
                        };
                        let u = rng.next_f32();
                        if u < accept_prob {
                            accepted += 1;
                            if spec_cfg.repetition_penalty {
                                verify_recent.push(draft_tokens[i]);
                            }
                        } else {
                            // Sample correction token from exact residual norm(max(0, p - q)).
                            let corr = sample_residual(&p_probs, q_probs, &mut rng);
                            emitted_after_accept = Some(corr);
                            break;
                        }
                    }
                }
                if accepted == k {
                    // All K accepted -> sample bonus token from p_{K+1}!
                    let last_row = &flat_logits[k * vs..(k + 1) * vs];
                    let bonus = if is_greedy {
                        if spec_cfg.repetition_penalty {
                            sample_logits_with_penalty(last_row, gen_cfg, &mut rng, &verify_recent)
                        } else {
                            argmax_slice(last_row)
                        }
                    } else {
                        let p_bonus = distribution_from_logits(
                            last_row,
                            gen_cfg,
                            if spec_cfg.repetition_penalty {
                                &verify_recent
                            } else {
                                &[]
                            },
                        );
                        sample_from_probs(&p_bonus, &mut rng)
                    };
                    emitted_after_accept = Some(bonus);
                }
            }

            draft_accepted_total += accepted as u64;

            // --- Phase 3: Commit accepted prefix + correction/bonus & O(1) KV rollback ---
            let new_committed_pos = committed_pos + accepted + 1;
            self.target_session.truncate_pos(new_committed_pos);
            if accepted == k {
                // Draft processed `last_accepted` and `d_0..d_{k-2}` (`committed_pos + k`);
                // feed `d_{k-1}` once so draft KV aligns at `committed_pos + k + 1`!
                let td2 = Instant::now();
                self.draft_session
                    .forward_token_prefill(draft_tokens[k - 1])?;
                draft_ns += td2.elapsed().as_nanos();
            } else {
                self.draft_session.truncate_pos(new_committed_pos);
            }
            debug_assert_eq!(self.draft_session.pos(), self.target_session.pos());

            // Emit the `accepted` draft tokens + the authoritative target token, checking stops.
            let mut stopped = false;
            for &tok in &draft_tokens[..accepted] {
                if is_stop_tok(tok) {
                    finish_reason = "stop".to_string();
                    stopped = true;
                    break;
                }
                generated_ids.push(tok);
                if generated_ids.len() >= max_tokens {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                if let Some(tok) = emitted_after_accept {
                    if is_stop_tok(tok) {
                        finish_reason = "stop".to_string();
                        stopped = true;
                    } else {
                        generated_ids.push(tok);
                    }
                }
            }

            // Check string stop sequences cleanly.
            if !stopped && !gen_cfg.stop_sequences.is_empty() {
                let decoded = self.target_model.tokenizer.decode(&generated_ids, true);
                if gen_cfg.stop_sequences.iter().any(|s| decoded.contains(s)) {
                    finish_reason = "stop".to_string();
                    break;
                }
            }

            // --- Phase 4: Break-Even Adaptive Horizon Controller (K in [0, min_k..=max_k]) ---
            if spec_cfg.adaptive_k {
                let td_tok_ms = (cycle_draft_ns as f64 / 1e6) / (k.max(1) as f64);
                let tv_pass_ms = cycle_verify_ns as f64 / 1e6;
                ema_t_draft_ms = if ema_t_draft_ms <= 0.0 {
                    td_tok_ms
                } else {
                    0.7 * ema_t_draft_ms + 0.3 * td_tok_ms
                };
                ema_t_verify_ms = if ema_t_verify_ms <= 0.0 {
                    tv_pass_ms
                } else {
                    0.7 * ema_t_verify_ms + 0.3 * tv_pass_ms
                };

                // Exact geometric MLE update for conditional per-token acceptance probability:
                // `accepted` successes in `min(accepted + 1, k)` Bernoulli trials.
                let trials = (accepted + 1).min(k) as f64;
                let obs_alpha = (accepted as f64) / trials.max(1.0);
                // Weight update by number of observed trials so long streaks move fast while
                // single-rejection cycles respond quickly without thrashing.
                let blend = (0.35 + 0.06 * trials).min(0.65);
                ema_alpha = ((1.0 - blend) * ema_alpha + blend * obs_alpha).clamp(0.05, 0.99);

                let t1 = if ema_t_single_ms > 0.0 {
                    ema_t_single_ms
                } else {
                    ema_t_verify_ms * 0.58
                };

                let mut best_k = min_k;
                let mut best_cost_ms = f64::INFINITY;
                for cand_k in min_k..=max_k {
                    let expected_toks = if (1.0 - ema_alpha).abs() < 1e-4 {
                        (cand_k + 1) as f64
                    } else {
                        (1.0 - ema_alpha.powi((cand_k + 1) as i32)) / (1.0 - ema_alpha)
                    };
                    let cycle_ms = (cand_k as f64) * ema_t_draft_ms + ema_t_verify_ms;
                    let cost_ms = cycle_ms / expected_toks.max(1.0);
                    if cost_ms < best_cost_ms {
                        best_cost_ms = cost_ms;
                        best_k = cand_k;
                    }
                }

                // Only speculate when expected ms/tok genuinely beats standalone target decode;
                // allow a 2-cycle warm-up unless cycle 1 accepted 0 tokens so one early mismatch
                // doesn't prematurely abort a high-acceptance code/JSON stretch!
                if best_cost_ms < t1 * 0.98 || (verify_passes < 2 && accepted >= 1) {
                    cur_k = best_k;
                    consecutive_bypasses = 0;
                } else {
                    consecutive_bypasses = consecutive_bypasses.saturating_add(1);
                    bypass_remaining = match consecutive_bypasses {
                        1 => 20,
                        2 => 36,
                        _ => 48,
                    };
                    // Probe at moderate K when bypass window expires
                    cur_k = 4.clamp(min_k, max_k);
                }
            }
        }
        // Defer any trailing draft catch-up to the next turn (zero end-of-turn overhead!).
        self.draft_pending_sync.extend_from_slice(&draft_pending);
        let _ = last_draft_logits;

        let decode_wall_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let draft_ms = (draft_ns as f64) / 1e6;
        let verify_ms = (verify_ns as f64) / 1e6;

        let raw_decoded = self.target_model.tokenizer.decode(&generated_ids, true);
        let mut trimmed = raw_decoded;
        for stop in &gen_cfg.stop_sequences {
            if let Some(idx) = trimmed.find(stop) {
                trimmed.truncate(idx);
            }
        }
        let (clean_text, tool_calls) =
            parse_and_filter_tool_calls(&trimmed, &self.allowed_tool_names);
        if finish_reason == "stop" {
            self.needs_turn_close = true;
        }

        let tokens_generated = generated_ids.len() as u32;
        let acceptance_rate = if draft_proposed_total > 0 {
            draft_accepted_total as f64 / draft_proposed_total as f64
        } else {
            0.0
        };
        let mean_tokens_per_verify_pass = if verify_passes > 0 {
            (draft_accepted_total + verify_passes) as f64 / verify_passes as f64
        } else {
            1.0
        };
        let draft_tok_per_sec = if draft_ms > 0.0 {
            (draft_proposed_total as f64) / (draft_ms / 1000.0)
        } else {
            0.0
        };
        let verify_ms_per_pass = if verify_passes > 0 {
            verify_ms / (verify_passes as f64)
        } else {
            0.0
        };
        let effective_tok_per_sec = if decode_wall_ms > 0.0 && tokens_generated > 0 {
            (tokens_generated as f64) / (decode_wall_ms / 1000.0)
        } else {
            0.0
        };

        let stats = SpeculativeStats {
            draft_bottle: self.draft_model.info.id.clone(),
            target_bottle: self.target_model.info.id.clone(),
            draft_backend: self.draft_model.backend_name(),
            target_backend: self.target_model.backend_name(),
            prompt_tokens: prompt_count,
            tokens_generated,
            verify_passes,
            draft_tokens_proposed: draft_proposed_total,
            draft_tokens_accepted: draft_accepted_total,
            acceptance_rate,
            mean_tokens_per_verify_pass,
            prefill_ms,
            ttft_ms,
            draft_ms,
            verify_ms,
            decode_wall_ms,
            draft_tok_per_sec,
            verify_ms_per_pass,
            effective_tok_per_sec,
            final_k: cur_k,
            standalone_bypass_tokens,
        };

        Ok(SpeculativeOutput {
            output: GenerationOutput {
                text: clean_text,
                tokens_generated,
                prompt_tokens: prompt_count,
                finish_reason,
                tool_calls,
            },
            generated_ids,
            stats,
        })
    }
}

fn argmax_slice(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Computes the exact post-(repetition-penalty, temperature, top-k, top-p) probability vector.
fn distribution_from_logits(
    logits: &[f32],
    cfg: &GenerationConfig,
    recent_ids: &[u32],
) -> Vec<f32> {
    let n = logits.len();
    let mut probs = vec![0.0_f32; n];
    if n == 0 {
        return probs;
    }
    let mut adj = if recent_ids.is_empty() {
        Vec::new()
    } else {
        const REP_PENALTY: f32 = 1.08;
        const WINDOW: usize = 64;
        let start = recent_ids.len().saturating_sub(WINDOW);
        let slice = &recent_ids[start..];
        let mut a = logits.to_vec();
        let mut seen = [false; WINDOW];
        for (idx, &tok) in slice.iter().enumerate() {
            if seen[idx] {
                continue;
            }
            for j in (idx + 1)..slice.len() {
                if slice[j] == tok {
                    seen[j] = true;
                }
            }
            if let Some(v) = a.get_mut(tok as usize) {
                if *v > 0.0 {
                    *v /= REP_PENALTY;
                } else {
                    *v *= REP_PENALTY;
                }
            }
        }
        a
    };
    let src = if adj.is_empty() { logits } else { &adj[..] };
    let inv_temp = 1.0 / cfg.temperature.max(1e-6);
    let k = if cfg.top_k == 0 {
        n
    } else {
        (cfg.top_k as usize).min(n)
    };

    let mut pairs: Vec<(usize, f32)> = if k <= 128 && k < n {
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
        let mut min_pos = 0usize;
        let mut min_val = f32::INFINITY;
        for (i, &v) in src.iter().enumerate() {
            if top.len() < k {
                top.push((i, v));
                if v < min_val {
                    min_val = v;
                    min_pos = top.len() - 1;
                }
            } else if v > min_val {
                top[min_pos] = (i, v);
                min_pos = 0;
                min_val = top[0].1;
                for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_pos = j;
                    }
                }
            }
        }
        for (_, v) in &mut top {
            *v *= inv_temp;
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top
    } else {
        let mut all: Vec<(usize, f32)> = src.iter().enumerate().map(|(i, &v)| (i, v * inv_temp)).collect();
        if k < all.len() {
            all.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            all.truncate(k);
        }
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    };

    let max_l = pairs[0].1;
    let mut sum = 0.0_f32;
    for (_, l) in &mut pairs {
        *l = (*l - max_l).exp();
        sum += *l;
    }
    if sum > 0.0 {
        for (_, p) in &mut pairs {
            *p /= sum;
        }
    }
    let top_p = cfg.top_p.clamp(0.01, 1.0);
    let mut cum = 0.0_f32;
    let mut keep = 0usize;
    for (_, p) in &pairs {
        cum += *p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    pairs.truncate(keep.max(1));
    let norm: f32 = pairs.iter().map(|(_, p)| *p).sum();
    let inv_norm = if norm > 0.0 { 1.0 / norm } else { 1.0 };
    for (idx, p) in pairs {
        probs[idx] = p * inv_norm;
    }
    adj.clear();
    probs
}

fn sample_from_probs(probs: &[f32], rng: &mut SampleRng) -> u32 {
    let mut draw = rng.next_f32();
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            draw -= p;
            if draw <= 0.0 {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Samples from the exact Leviathan / Chen residual distribution `norm(max(0, p - q))`,
/// safely handling slight embedding-matrix alignment padding (`p.len() != q.len()`).
fn sample_residual(p: &[f32], q: &[f32], rng: &mut SampleRng) -> u32 {
    let mut sum = 0.0_f32;
    for (i, &pv) in p.iter().enumerate() {
        let qv = q.get(i).copied().unwrap_or(0.0);
        let diff = pv - qv;
        if diff > 0.0 {
            sum += diff;
        }
    }
    if sum <= 1e-12 {
        return sample_from_probs(p, rng);
    }
    let mut draw = rng.next_f32() * sum;
    let mut last = 0usize;
    for (i, &pv) in p.iter().enumerate() {
        let qv = q.get(i).copied().unwrap_or(0.0);
        let diff = pv - qv;
        if diff > 0.0 {
            last = i;
            draw -= diff;
            if draw <= 0.0 {
                return i as u32;
            }
        }
    }
    last as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cellar::{build_prototype_bottle, BottleSpec};

    #[test]
    fn speculative_greedy_matches_target_bit_for_bit() {
        // Two distinct prototype bottles sharing the exact same Pinot tokenizer:
        // verifies that speculative decoding produces the 100% EXACT same token IDs
        // as standard autoregressive target decoding across multiple draft/reject cycles!
        let draft_b = build_prototype_bottle(&BottleSpec::parse("moscato").unwrap()).unwrap();
        let target_b = build_prototype_bottle(&BottleSpec::parse("riesling").unwrap()).unwrap();
        let draft = Arc::new(PinotModel::from_bottle(&draft_b).unwrap());
        let target = Arc::new(PinotModel::from_bottle(&target_b).unwrap());

        let prompt = "Write a Rust prime checker";
        let gen_cfg = GenerationConfig {
            max_tokens: 24,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: Some(42),
            stop_sequences: vec![],
        };

        // 1. Authoritative unaccelerated target baseline (greedy, no rep penalty).
        let mut base_sess = PinotSession::new(target.clone(), None, vec![]);
        let mut spec_sess =
            PinotSpeculativeSession::new(draft.clone(), target.clone(), None, vec![]).unwrap();
        let turn_str = spec_sess.format_prompt_turn(prompt);
        let ptoks = target.tokenizer.encode(&turn_str);
        let mut base_ids = Vec::new();
        let mut logits = base_sess
            .forward_tokens_prefill_batch(&ptoks, true)
            .unwrap();
        let mut tok = argmax_slice(&logits);
        base_ids.push(tok);
        for _ in 1..gen_cfg.max_tokens {
            tok = base_sess.forward_token_argmax(tok).unwrap();
            base_ids.push(tok);
        }
        let _ = &mut logits;

        // 2. Speculative decoding (reset spec_sess fresh).
        let mut spec_sess = PinotSpeculativeSession::new(draft, target, None, vec![]).unwrap();
        let spec_cfg = SpeculativeConfig {
            draft_tokens: 4,
            adaptive_k: true,
            min_draft_tokens: 2,
            max_draft_tokens: 6,
            gpu_argmax_fast_path: true,
            repetition_penalty: false,
        };
        let res = spec_sess
            .generate_speculative(prompt, &gen_cfg, &spec_cfg)
            .unwrap();

        assert_eq!(
            res.generated_ids, base_ids,
            "Speculative greedy output MUST match autoregressive target bit-for-bit!"
        );
        assert!(res.stats.verify_passes > 0);
        assert!(res.stats.verify_passes <= gen_cfg.max_tokens as u64);
    }

    #[test]
    fn speculative_stochastic_rejection_sampling_preserves_valid_distribution() {
        // Verify exact mathematical property of Leviathan/Chen rejection sampling:
        // E[output distribution] == p_target across 200k draws for mismatched draft q vs target p!
        let p = vec![0.10_f32, 0.55, 0.25, 0.10];
        let q = vec![0.40_f32, 0.20, 0.30, 0.10];
        let mut rng = SampleRng(123456789);
        let mut counts = [0u64; 4];
        let n = 200_000u64;
        for _ in 0..n {
            let x = sample_from_probs(&q, &mut rng) as usize;
            let accept_p = (p[x] / q[x]).min(1.0);
            let out = if rng.next_f32() < accept_p {
                x
            } else {
                sample_residual(&p, &q, &mut rng) as usize
            };
            counts[out] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f64 / n as f64;
            assert!(
                (emp - p[i] as f64).abs() < 0.005,
                "token {i}: empirical {emp:.4} != target {:.4}",
                p[i]
            );
        }
    }
}
