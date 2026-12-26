//! Shared pure-Rust primitives for **Pinot** and **Pinot Firewater**:
//! - Lossless byte-level BPE tokenizer (`PinotTokenizer`, `PinotTokenizerData`)
//! - Symmetric 4-bit `Q4_0` block quantization & fused CPU matvec (`quantize_f32_to_q4_0`,
//!   `dequantize_q4_0_to_f32`, `matvec_q4_0_cpu`)
//! - Bottle quantization & tensor descriptor types (`Quantization`, `TensorStorageDtype`,
//!   `TensorEntry`, `QuantizeReport`)

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DEFAULT_VINTAGE: &str = "2026";
pub const FIREWATER_CURRENT_VERSION: &str = "0.3.1";
pub const MOSCATO_CURRENT_VERSION: &str = "0.2.0";
pub const RIESLING_CURRENT_VERSION: &str = "0.2.0";
pub const MERLOT_CURRENT_VERSION: &str = "0.2.0";
pub const MALBEC_CURRENT_VERSION: &str = "0.1.0";
pub const SHIRAZ_CURRENT_VERSION: &str = "0.1.0";
pub const AMARONE_CURRENT_VERSION: &str = "0.1.0";
pub const PORT_CURRENT_VERSION: &str = "0.1.0";
pub const MADEIRA_CURRENT_VERSION: &str = "0.1.0";
pub const SHERRY_CURRENT_VERSION: &str = "0.1.0";
pub const SOMMELIER_CURRENT_VERSION: &str = "0.1.0";
pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 20;
/// Asymmetric MSE-optimal 2-bit block quantization (`Q2_G64`: 64 weights -> 20 bytes = 2.50 bpp).
///
/// Exact 20-byte (`5 x u32`) block stride matching `Q4_0`, giving an exact **2.00x** compression
/// factor over `Q4_0` and zero-fragmentation buddy-paired unified GPU slab pooling:
/// - `bytes[0..2]`: IEEE-754 `f16` `scale` (`>= 0`)
/// - `bytes[2..4]`: IEEE-754 `f16` `min_val`
/// - `bytes[4..20]`: `4 x u32` packed 2-bit unsigned codes (`q in 0..=3`, 16 consecutive weights per `u32`)
/// - Reconstruction: `w[j] = q[j] * scale + min_val`
pub const Q2_G64_BLOCK_SIZE: usize = 64;
pub const Q2_G64_BLOCK_BYTES: usize = 20;
/// Asymmetric MSE-optimal 3-bit block quantization (`Q3_G64`: 64 weights -> 28 bytes = 3.50 bpp).
///
/// Exact `0.70x` size of `Q4_0` with bit-plane layout (zero cross-word bit-straddling):
/// - `bytes[0..2]`: IEEE-754 `f16` `scale` (`>= 0`)
/// - `bytes[2..4]`: IEEE-754 `f16` `min_val`
/// - `bytes[4..20]`: `4 x u32` low 2-bit codes (`q & 3`, 16 consecutive weights per `u32`)
/// - `bytes[20..28]`: `2 x u32` high 1-bit codes (`(q >> 2) & 1`, 32 consecutive weights per `u32`)
/// - Reconstruction: `w[j] = q[j] * scale + min_val`, `q[j] in 0..=7`
pub const Q3_G64_BLOCK_SIZE: usize = 64;
pub const Q3_G64_BLOCK_BYTES: usize = 28;
/// Sommelier v9 **Progressive Bit-Plane 4-Bit Encoding (`PBP4_G64`)** (64 weights across 3 additive planes).
///
/// A single zero-duplication representation that serves `Q2` (2.50 bpp), `Q3` (3.50 bpp), and
/// `Q4` (4.50 bpp — 10% smaller than `Q4_0`) progressively over NVMe and BitTorrent v2:
/// - **Base Plane `P2`** (`20 B / 64 weights = 2.50 bpp`): `[scale_f16 (2B), min_f16 (2B), MSB (b3,b2) (16B)]`
/// - **Delta Plane `P3`** (`+8 B / 64 weights = +1.00 bpp`, cumulative `28 B = 3.50 bpp`): `[bit b1 (8B)]`
/// - **Delta Plane `P4`** (`+8 B / 64 weights = +1.00 bpp`, cumulative `36 B = 4.50 bpp`): `[bit b0 (8B)]`
///
/// Reconstruction (zero-cost affine shrinkage `gamma_2` / `gamma_3` optional for Gaussian tail fidelity):
/// - Level 2 (`P2`): `w_2 = min + scale * (7.5 + gamma_2 * (4*q2 + 1.5 - 7.5))`
/// - Level 3 (`P2+P3`): `w_3 = min + scale * (7.5 + gamma_3 * (4*q2 + 2*b1 + 0.5 - 7.5))`
/// - Level 4 (`P2+P3+P4`): `w_4 = min + scale * (4*q2 + 2*b1 + b0)`
pub const PBP4_G64_BLOCK_SIZE: usize = 64;
pub const PBP4_G64_BASE_Q2_BYTES: usize = 20;
pub const PBP4_G64_DELTA_Q3_BYTES: usize = 8;
pub const PBP4_G64_DELTA_Q4_BYTES: usize = 8;

pub const TOK_BOS: u32 = 0;
pub const TOK_EOS: u32 = 1;
pub const TOK_SYSTEM: u32 = 2;
pub const TOK_USER: u32 = 3;
pub const TOK_ASSISTANT: u32 = 4;
pub const TOK_TOOL_CALL: u32 = 5;
pub const TOK_TOOL_RESULT: u32 = 6;
pub const TOK_END: u32 = 7;
pub const BYTE_TOKEN_OFFSET: u32 = 8;
pub const FIRST_MERGE_TOKEN: u32 = 264;

pub const SPECIAL_TOKENS: [(&str, u32); 8] = [
    ("<|bos|>", TOK_BOS),
    ("<|eos|>", TOK_EOS),
    ("<|system|>", TOK_SYSTEM),
    ("<|user|>", TOK_USER),
    ("<|assistant|>", TOK_ASSISTANT),
    ("<|tool_call|>", TOK_TOOL_CALL),
    ("<|tool_result|>", TOK_TOOL_RESULT),
    ("<|end|>", TOK_END),
];

/// Weight quantization format stored inside Pinot & Firewater bottles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Quantization {
    Q4_0,
    F16,
    F32,
}

impl Quantization {
    pub fn wit_name(self) -> &'static str {
        match self {
            Self::Q4_0 => "q4",
            Self::F16 => "float16",
            Self::F32 => "float32",
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            Self::Q4_0 => "q4",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

/// Tensor storage dtype inside a bottle payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorStorageDtype {
    F32,
    F16,
    Q4_0,
}

/// Pure-Rust IEEE-754 `f32` to half-precision (`binary16`) conversion (round-to-nearest-even).
/// Clamps overflow to max finite `f16` (`±65504.0`) so weight scales never become `Inf`.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return if frac != 0 { sign | 0x7E00 } else { sign | 0x7BFF };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let remainder = mant & ((1u32 << shift) - 1);
        let mut q = mant >> shift;
        if remainder > half_bit || (remainder == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let half_bit = 1u32 << 12;
    let remainder = frac & 0x1FFF;
    let mut q = frac >> 13;
    if remainder > half_bit || (remainder == half_bit && (q & 1) != 0) {
        q += 1;
    }
    if q == 0x0400 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | (q as u16)
}

/// Pure-Rust IEEE-754 half-precision (`binary16`) to `f32` conversion (zero dependencies).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (f << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Decodes little-endian IEEE-754 `f16` bytes into `Vec<f32>`.
pub fn dequantize_f16_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        bail!("F16 tensor byte len {} not divisible by 2", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// Named tensor slice metadata inside a bottle header.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorStorageDtype,
    pub offset: usize,
    pub byte_len: usize,
}

/// Embedded Grexie Ed25519 signature stored inside Cellar bottle headers
/// (`PINOT01`, `FIRE01`, `ABSN01`, and `SOMM01` Sommelier bottles).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GrexieBottleSignature {
    pub issuer: String,
    pub pubkey_hex: String,
    pub sig_hex: String,
    pub signed_at_unix: u64,
    pub public_redistributable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_digest_hex: Option<String>,
}

/// Summary produced when quantizing a bottle to 4-bit `Q4_0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizeReport {
    pub source_id: String,
    pub target_id: String,
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub compression_ratio: f64,
    pub max_rms_error: f64,
    pub tensors_quantized: usize,
    pub sha256: String,
}

/// Serializable BPE tokenizer table stored inside a bottle header.
///
/// Backwards-compatible:
/// - Legacy/prototype bottles only populate `merges` (special tokens `0..8`, bytes `8..264`).
/// - HuggingFace-derived bottles (SmolLM2, Qwen2.5, Qwen3) populate `vocab_hex` (one hex-encoded
///   raw byte sequence per token ID), `byte_to_token` (256 entries), `special_tokens`, `eos_ids`,
///   `bos_id`, and `chat_format` (`"chatml"`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinotTokenizerData {
    pub merges: Vec<(u32, u32)>,
    #[serde(default)]
    pub vocab_hex: Vec<String>,
    #[serde(default)]
    pub byte_to_token: Vec<u32>,
    #[serde(default)]
    pub special_tokens: Vec<(String, u32)>,
    #[serde(default)]
    pub eos_ids: Vec<u32>,
    #[serde(default)]
    pub bos_id: Option<u32>,
    #[serde(default)]
    pub chat_format: String,
    /// Optional byte-level BPE pre-tokenizer mode: `""` (legacy unsplit), `"qwen2"`, or `"smollm2"`.
    #[serde(default)]
    pub pretokenizer: String,
}

impl Default for PinotTokenizerData {
    fn default() -> Self {
        Self::solid_default()
    }
}

impl PinotTokenizerData {
    pub fn solid_default() -> Self {
        let mut merges: Vec<(u32, u32)> = Vec::new();
        let mut lookup: HashMap<Vec<u8>, u32> = HashMap::new();
        for b in 0u16..=255 {
            lookup.insert(vec![b as u8], BYTE_TOKEN_OFFSET + b as u32);
        }

        let seed_words = [
            "in", "th", "he", "the", "er", "on", "an", "re", "ed", "es", "or", "te", "al",
            "to", "st", "ar", "en", "it", "is", "of", "at", "nd", "and", "fn", "let", "pub",
            "mut", "for", "if", "return", "solid", "pinot", "wasm", "gpu", "true", "false",
            "null", "json", "name", "args", "tool", "call", "  ", "    ", "\n\n", "{\"", "\":",
            "\",", "\"}", "()", "->", "::",
        ];

        for word in seed_words {
            let bytes = word.as_bytes();
            if bytes.len() < 2 {
                continue;
            }
            let mut cur_bytes = vec![bytes[0]];
            let mut cur_id = *lookup.get(&cur_bytes).unwrap();
            for &b in &bytes[1..] {
                let next_byte_id = BYTE_TOKEN_OFFSET + b as u32;
                let mut combined = cur_bytes.clone();
                combined.push(b);
                if let Some(&existing) = lookup.get(&combined) {
                    cur_id = existing;
                    cur_bytes = combined;
                } else {
                    let new_id = FIRST_MERGE_TOKEN + merges.len() as u32;
                    merges.push((cur_id, next_byte_id));
                    lookup.insert(combined.clone(), new_id);
                    cur_id = new_id;
                    cur_bytes = combined;
                }
            }
        }
        Self {
            merges,
            vocab_hex: Vec::new(),
            byte_to_token: Vec::new(),
            special_tokens: Vec::new(),
            eos_ids: vec![TOK_EOS, TOK_END],
            bos_id: Some(TOK_BOS),
            chat_format: "pinot".to_string(),
            pretokenizer: String::new(),
        }
    }
}

fn decode_hex_bytes(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).unwrap_or(0);
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap_or(0);
        out.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    out
}

/// Lossless byte-level BPE tokenizer shared by Pinot and Pinot Firewater.
#[derive(Debug, Clone)]
pub struct PinotTokenizer {
    vocab_bytes: Vec<Vec<u8>>,
    byte_to_token: [u32; 256],
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    special_list: Vec<(String, u32)>,
    special_by_id: HashMap<u32, String>,
    eos_ids: Vec<u32>,
    bos_id: Option<u32>,
    chat_format: String,
    pretokenizer: String,
}

impl PinotTokenizer {
    pub fn from_data(data: &PinotTokenizerData) -> Self {
        if !data.vocab_hex.is_empty() && data.byte_to_token.len() == 256 {
            let mut vocab_bytes: Vec<Vec<u8>> = Vec::with_capacity(data.vocab_hex.len());
            let mut bytes_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(data.vocab_hex.len());
            for (id, hx) in data.vocab_hex.iter().enumerate() {
                let raw = decode_hex_bytes(hx);
                bytes_to_id.entry(raw.clone()).or_insert(id as u32);
                vocab_bytes.push(raw);
            }
            let mut byte_to_token = [0u32; 256];
            for (b, &tid) in data.byte_to_token.iter().enumerate().take(256) {
                byte_to_token[b] = tid;
            }
            let mut merge_ranks = HashMap::with_capacity(data.merges.len());
            for (rank, &(left, right)) in data.merges.iter().enumerate() {
                let mut combined = vocab_bytes.get(left as usize).cloned().unwrap_or_default();
                if let Some(rb) = vocab_bytes.get(right as usize) {
                    combined.extend_from_slice(rb);
                }
                if let Some(&merged_id) = bytes_to_id.get(&combined) {
                    merge_ranks.insert((left, right), (rank, merged_id));
                }
            }
            let special_list = data.special_tokens.clone();
            let mut special_by_id = HashMap::with_capacity(special_list.len());
            for (s, id) in &special_list {
                special_by_id.insert(*id, s.clone());
            }
            let eos_ids = if data.eos_ids.is_empty() {
                vec![TOK_EOS]
            } else {
                data.eos_ids.clone()
            };
            let chat_format = if data.chat_format.is_empty() {
                "chatml".to_string()
            } else {
                data.chat_format.clone()
            };
            return Self {
                vocab_bytes,
                byte_to_token,
                merge_ranks,
                special_list,
                special_by_id,
                eos_ids,
                bos_id: data.bos_id,
                chat_format,
                pretokenizer: data.pretokenizer.clone(),
            };
        }

        let mut vocab_bytes: Vec<Vec<u8>> =
            Vec::with_capacity(FIRST_MERGE_TOKEN as usize + data.merges.len());
        let mut special_list = Vec::with_capacity(SPECIAL_TOKENS.len());
        let mut special_by_id = HashMap::new();
        for &(tok_str, id) in &SPECIAL_TOKENS {
            vocab_bytes.push(tok_str.as_bytes().to_vec());
            special_list.push((tok_str.to_string(), id));
            special_by_id.insert(id, tok_str.to_string());
        }
        let mut byte_to_token = [0u32; 256];
        for b in 0u16..=255 {
            let tid = BYTE_TOKEN_OFFSET + b as u32;
            byte_to_token[b as usize] = tid;
            vocab_bytes.push(vec![b as u8]);
        }

        let mut merge_ranks = HashMap::with_capacity(data.merges.len());
        for (rank, &(left, right)) in data.merges.iter().enumerate() {
            let merged_id = FIRST_MERGE_TOKEN + rank as u32;
            let mut bytes = vocab_bytes.get(left as usize).cloned().unwrap_or_default();
            if let Some(rb) = vocab_bytes.get(right as usize) {
                bytes.extend_from_slice(rb);
            }
            vocab_bytes.push(bytes);
            merge_ranks.insert((left, right), (rank, merged_id));
        }

        Self {
            vocab_bytes,
            byte_to_token,
            merge_ranks,
            special_list,
            special_by_id,
            eos_ids: if data.eos_ids.is_empty() {
                vec![TOK_EOS, TOK_END]
            } else {
                data.eos_ids.clone()
            },
            bos_id: data.bos_id.or(Some(TOK_BOS)),
            chat_format: if data.chat_format.is_empty() {
                "pinot".to_string()
            } else {
                data.chat_format.clone()
            },
            pretokenizer: data.pretokenizer.clone(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn chat_format(&self) -> &str {
        &self.chat_format
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut tokens: Vec<u32> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_token[b as usize])
            .collect();

        loop {
            if tokens.len() < 2 {
                break;
            }
            let mut best: Option<usize> = None;
            for i in 0..(tokens.len() - 1) {
                if let Some(&(rank, _)) = self.merge_ranks.get(&(tokens[i], tokens[i + 1])) {
                    if best.map(|br| rank < br).unwrap_or(true) {
                        best = Some(rank);
                    }
                }
            }
            let Some(best_rank) = best else {
                break;
            };
            let mut next = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() {
                    if let Some(&(rank, merged_id)) =
                        self.merge_ranks.get(&(tokens[i], tokens[i + 1]))
                    {
                        if rank == best_rank {
                            next.push(merged_id);
                            i += 2;
                            continue;
                        }
                    }
                }
                next.push(tokens[i]);
                i += 1;
            }
            tokens = next;
        }
        out.extend_from_slice(&tokens);
    }

    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        match self.pretokenizer.as_str() {
            "qwen2" => {
                for chunk in pretokenize_qwen2(text) {
                    self.bpe_encode_chunk(chunk, &mut out);
                }
            }
            "smollm2" => {
                for chunk in pretokenize_smollm2(text) {
                    self.bpe_encode_chunk(chunk, &mut out);
                }
            }
            _ => {
                self.bpe_encode_chunk(text, &mut out);
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_list {
                if sp.is_empty() {
                    continue;
                }
                if let Some(pos) = rest.find(sp.as_str()) {
                    let better = match earliest {
                        None => true,
                        Some((ep, elen, _)) => pos < ep || (pos == ep && sp.len() > elen),
                    };
                    if better {
                        earliest = Some((pos, sp.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, sp_len, id)) => {
                    if pos > 0 {
                        out.extend(self.encode_plain(&rest[..pos]));
                    }
                    out.push(id);
                    rest = &rest[pos + sp_len..];
                }
                None => {
                    out.extend(self.encode_plain(rest));
                    break;
                }
            }
        }
        out
    }

    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            if skip_special {
                if let Some(sp) = self.special_by_id.get(&id) {
                    // Preserve semantic reasoning & tool-call markers (Qwen3 marks <think> and
                    // <tool_call> as special tokens) so downstream parsers cleanly separate
                    // internal reasoning and tool calls from the final assistant answer.
                    if !matches!(
                        sp.as_str(),
                        "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
                    ) {
                        continue;
                    }
                }
            }
            if let Some(b) = self.vocab_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode_token(&self, id: u32) -> String {
        self.vocab_bytes
            .get(id as usize)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

/// Quantizes `f32` values into symmetric 4-bit `Q4_0` blocks (32 weights -> 20 bytes).
pub fn quantize_f32_to_q4_0(src: &[f32]) -> Vec<u8> {
    let n_blocks = src.len().div_ceil(Q4_0_BLOCK_SIZE);
    let mut out = vec![0u8; n_blocks * Q4_0_BLOCK_BYTES];

    for b in 0..n_blocks {
        let base = b * Q4_0_BLOCK_SIZE;
        let end = (base + Q4_0_BLOCK_SIZE).min(src.len());
        let mut max_abs = 0.0_f32;
        for &v in &src[base..end] {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = max_abs / 7.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

        let ob = b * Q4_0_BLOCK_BYTES;
        out[ob..ob + 4].copy_from_slice(&scale.to_le_bytes());

        for j in 0..16 {
            let v0 = src.get(base + j).copied().unwrap_or(0.0);
            let v1 = src.get(base + j + 16).copied().unwrap_or(0.0);
            let q0 = ((v0 * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let q1 = ((v1 * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            out[ob + 4 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    out
}

/// Dequantizes symmetric 4-bit `Q4_0` blocks back into `n_elems` f32 values.
pub fn dequantize_q4_0_to_f32(raw: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let n_blocks = n_elems.div_ceil(Q4_0_BLOCK_SIZE);
    let expected = n_blocks * Q4_0_BLOCK_BYTES;
    if raw.len() < expected {
        bail!(
            "Q4_0 buffer too short: need {expected} bytes, got {}",
            raw.len()
        );
    }
    let mut out = vec![0.0_f32; n_elems];
    for b in 0..n_blocks {
        let ob = b * Q4_0_BLOCK_BYTES;
        let scale = f32::from_le_bytes(raw[ob..ob + 4].try_into().unwrap());
        let base = b * Q4_0_BLOCK_SIZE;
        for j in 0..16 {
            let packed = raw[ob + 4 + j];
            let q0 = (packed & 0x0F) as i8 - 8;
            let q1 = ((packed >> 4) & 0x0F) as i8 - 8;
            if base + j < n_elems {
                out[base + j] = (q0 as f32) * scale;
            }
            if base + j + 16 < n_elems {
                out[base + j + 16] = (q1 as f32) * scale;
            }
        }
    }
    Ok(out)
}

/// Quantizes `f32` weights into MSE-optimal clipped asymmetric 2-bit `Q2_G64` blocks
/// (64 weights -> 20 bytes = 2.50 bpp, exact 2.00x smaller than `Q4_0`).
///
/// Uses 2-iteration alternating least-squares (Lloyd-Max / OLS) refinement per clip ratio and
/// optional per-input-channel Hessian/importance weights `col_weights` (repeating every `cols`
/// elements if provided, e.g., `E[x_c^2]` from disjoint calibration activations).
pub fn quantize_f32_to_q2_g64(src: &[f32]) -> Vec<u8> {
    quantize_f32_to_q2_g64_weighted(src, 0, None)
}

pub fn quantize_f32_to_q2_g64_weighted(
    src: &[f32],
    cols: usize,
    col_weights: Option<&[f32]>,
) -> Vec<u8> {
    const ALPHAS: [f32; 6] = [1.0, 0.90, 0.80, 0.72, 0.64, 0.56];
    let n_blocks = src.len().div_ceil(Q2_G64_BLOCK_SIZE);
    let mut out = vec![0u8; n_blocks * Q2_G64_BLOCK_BYTES];
    let mut block = [0.0f32; Q2_G64_BLOCK_SIZE];
    let mut imp = [1.0f32; Q2_G64_BLOCK_SIZE];
    let mut qs = [0u8; Q2_G64_BLOCK_SIZE];

    for b in 0..n_blocks {
        let base = b * Q2_G64_BLOCK_SIZE;
        let count = (src.len() - base).min(Q2_G64_BLOCK_SIZE);
        block[..count].copy_from_slice(&src[base..base + count]);
        for v in &mut block[count..] {
            *v = 0.0;
        }
        if let Some(cw) = col_weights {
            if cols > 0 && cw.len() >= cols {
                for i in 0..count {
                    imp[i] = cw[(base + i) % cols].max(1e-6);
                }
            } else {
                imp[..count].fill(1.0);
            }
        } else {
            imp[..count].fill(1.0);
        }

        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &block[..count] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }

        let ob = b * Q2_G64_BLOCK_BYTES;
        if !lo.is_finite() || !hi.is_finite() || (hi - lo) < 1e-12 {
            let sc_h = f32_to_f16(0.0);
            let mn_h = f32_to_f16(if lo.is_finite() { lo } else { 0.0 });
            out[ob..ob + 2].copy_from_slice(&sc_h.to_le_bytes());
            out[ob + 2..ob + 4].copy_from_slice(&mn_h.to_le_bytes());
            continue;
        }

        let mid = 0.5 * (lo + hi);
        let half_rng = 0.5 * (hi - lo);

        let mut best_mse = f32::INFINITY;
        let mut best_sc_h = 0u16;
        let mut best_mn_h = 0u16;
        let mut best_qs = [0u8; Q2_G64_BLOCK_SIZE];

        for &alpha in &ALPHAS {
            let mut mn_cur = mid - alpha * half_rng;
            let mut sc_cur = (2.0 * alpha * half_rng) / 3.0;
            if sc_cur <= 1e-12 {
                continue;
            }
            // 2 iterations of weighted alternating least-squares (Lloyd-Max refinement)
            for _iter in 0..2 {
                let inv_cur = if sc_cur > 1e-12 { 1.0 / sc_cur } else { 0.0 };
                let mut sw0 = 0.0f32;
                let mut sq = 0.0f32;
                let mut sq2 = 0.0f32;
                let mut sw = 0.0f32;
                let mut sqw = 0.0f32;
                for i in 0..count {
                    let w = block[i];
                    let wt = imp[i];
                    let q = ((w - mn_cur) * inv_cur).round().clamp(0.0, 3.0);
                    sw0 += wt;
                    sq += wt * q;
                    sq2 += wt * q * q;
                    sw += wt * w;
                    sqw += wt * q * w;
                }
                let det = sw0 * sq2 - sq * sq;
                if det > 1e-9 {
                    let s = ((sw0 * sqw - sq * sw) / det).max(0.0);
                    let m = (sw - s * sq) / sw0;
                    sc_cur = s;
                    mn_cur = m;
                } else {
                    break;
                }
            }

            let sc_h = f32_to_f16(sc_cur);
            let mn_h = f32_to_f16(mn_cur);
            let sc = f16_to_f32(sc_h);
            let mn = f16_to_f32(mn_h);
            let inv = if sc > 1e-12 { 1.0 / sc } else { 0.0 };

            let mut mse = 0.0f32;
            for i in 0..count {
                let w = block[i];
                let qi = ((w - mn) * inv).round().clamp(0.0, 3.0) as u8;
                qs[i] = qi;
                let diff = w - (qi as f32 * sc + mn);
                mse += imp[i] * diff * diff;
            }
            if mse < best_mse {
                best_mse = mse;
                best_sc_h = sc_h;
                best_mn_h = mn_h;
                best_qs[..count].copy_from_slice(&qs[..count]);
                for v in &mut best_qs[count..] {
                    *v = 0;
                }
            }
        }

        out[ob..ob + 2].copy_from_slice(&best_sc_h.to_le_bytes());
        out[ob + 2..ob + 4].copy_from_slice(&best_mn_h.to_le_bytes());
        for w_idx in 0..4 {
            let mut word = 0u32;
            for j in 0..16 {
                let q = (best_qs[w_idx * 16 + j] & 3) as u32;
                word |= q << (j * 2);
            }
            out[ob + 4 + w_idx * 4..ob + 8 + w_idx * 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    out
}

/// Directly trans-quantizes an existing `Q4_0` matrix (`n_elems` weights) into MSE-optimal
/// asymmetric 2-bit `Q2_G64` blocks (`2.00x` smaller when `n_elems % 64 == 0`).
pub fn quantize_q4_0_to_q2_g64(q4_raw: &[u8], n_elems: usize) -> Result<Vec<u8>> {
    let f32_vals = dequantize_q4_0_to_f32(q4_raw, n_elems)?;
    Ok(quantize_f32_to_q2_g64(&f32_vals))
}

pub fn quantize_q4_0_to_q2_g64_weighted(
    q4_raw: &[u8],
    n_elems: usize,
    cols: usize,
    col_weights: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let f32_vals = dequantize_q4_0_to_f32(q4_raw, n_elems)?;
    Ok(quantize_f32_to_q2_g64_weighted(&f32_vals, cols, col_weights))
}

/// Quantizes `f32` weights into MSE-optimal clipped asymmetric 3-bit `Q3_G64` blocks
/// (64 weights -> 28 bytes = 3.50 bpp, exact `0.70x` of `Q4_0`, `~3.8x` lower MSE than `Q2_G64`).
///
/// Uses 2-iteration weighted alternating least-squares (Lloyd-Max / OLS) refinement per clip ratio
/// and optional per-input-channel Hessian weights `col_weights` (`E[x_c^2]`).
pub fn quantize_f32_to_q3_g64(src: &[f32]) -> Vec<u8> {
    quantize_f32_to_q3_g64_weighted(src, 0, None)
}

pub fn quantize_f32_to_q3_g64_weighted(
    src: &[f32],
    cols: usize,
    col_weights: Option<&[f32]>,
) -> Vec<u8> {
    const ALPHAS: [f32; 6] = [1.0, 0.94, 0.88, 0.82, 0.76, 0.70];
    let n_blocks = src.len().div_ceil(Q3_G64_BLOCK_SIZE);
    let mut out = vec![0u8; n_blocks * Q3_G64_BLOCK_BYTES];
    let mut block = [0.0f32; Q3_G64_BLOCK_SIZE];
    let mut imp = [1.0f32; Q3_G64_BLOCK_SIZE];
    let mut qs = [0u8; Q3_G64_BLOCK_SIZE];

    for b in 0..n_blocks {
        let base = b * Q3_G64_BLOCK_SIZE;
        let count = (src.len() - base).min(Q3_G64_BLOCK_SIZE);
        block[..count].copy_from_slice(&src[base..base + count]);
        for v in &mut block[count..] {
            *v = 0.0;
        }
        if let Some(cw) = col_weights {
            if cols > 0 && cw.len() >= cols {
                for i in 0..count {
                    imp[i] = cw[(base + i) % cols].max(1e-6);
                }
            } else {
                imp[..count].fill(1.0);
            }
        } else {
            imp[..count].fill(1.0);
        }

        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &block[..count] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }

        let ob = b * Q3_G64_BLOCK_BYTES;
        if !lo.is_finite() || !hi.is_finite() || (hi - lo) < 1e-12 {
            let sc_h = f32_to_f16(0.0);
            let mn_h = f32_to_f16(if lo.is_finite() { lo } else { 0.0 });
            out[ob..ob + 2].copy_from_slice(&sc_h.to_le_bytes());
            out[ob + 2..ob + 4].copy_from_slice(&mn_h.to_le_bytes());
            continue;
        }

        let mid = 0.5 * (lo + hi);
        let half_rng = 0.5 * (hi - lo);

        let mut best_mse = f32::INFINITY;
        let mut best_sc_h = 0u16;
        let mut best_mn_h = 0u16;
        let mut best_qs = [0u8; Q3_G64_BLOCK_SIZE];

        for &alpha in &ALPHAS {
            let mut mn_cur = mid - alpha * half_rng;
            let mut sc_cur = (2.0 * alpha * half_rng) / 7.0;
            if sc_cur <= 1e-12 {
                continue;
            }
            for _iter in 0..2 {
                let inv_cur = if sc_cur > 1e-12 { 1.0 / sc_cur } else { 0.0 };
                let mut sw0 = 0.0f32;
                let mut sq = 0.0f32;
                let mut sq2 = 0.0f32;
                let mut sw = 0.0f32;
                let mut sqw = 0.0f32;
                for i in 0..count {
                    let w = block[i];
                    let wt = imp[i];
                    let q = ((w - mn_cur) * inv_cur).round().clamp(0.0, 7.0);
                    sw0 += wt;
                    sq += wt * q;
                    sq2 += wt * q * q;
                    sw += wt * w;
                    sqw += wt * q * w;
                }
                let det = sw0 * sq2 - sq * sq;
                if det > 1e-9 {
                    let s = ((sw0 * sqw - sq * sw) / det).max(0.0);
                    let m = (sw - s * sq) / sw0;
                    sc_cur = s;
                    mn_cur = m;
                } else {
                    break;
                }
            }

            let sc_h = f32_to_f16(sc_cur);
            let mn_h = f32_to_f16(mn_cur);
            let sc = f16_to_f32(sc_h);
            let mn = f16_to_f32(mn_h);
            let inv = if sc > 1e-12 { 1.0 / sc } else { 0.0 };

            let mut mse = 0.0f32;
            for i in 0..count {
                let w = block[i];
                let qi = ((w - mn) * inv).round().clamp(0.0, 7.0) as u8;
                qs[i] = qi;
                let diff = w - (qi as f32 * sc + mn);
                mse += imp[i] * diff * diff;
            }
            if mse < best_mse {
                best_mse = mse;
                best_sc_h = sc_h;
                best_mn_h = mn_h;
                best_qs[..count].copy_from_slice(&qs[..count]);
                for v in &mut best_qs[count..] {
                    *v = 0;
                }
            }
        }

        out[ob..ob + 2].copy_from_slice(&best_sc_h.to_le_bytes());
        out[ob + 2..ob + 4].copy_from_slice(&best_mn_h.to_le_bytes());
        // Low 2-bit plane: 4 x u32 (16 consecutive weights per u32)
        for w_idx in 0..4 {
            let mut word = 0u32;
            for j in 0..16 {
                let q_lo = (best_qs[w_idx * 16 + j] & 3) as u32;
                word |= q_lo << (j * 2);
            }
            out[ob + 4 + w_idx * 4..ob + 8 + w_idx * 4].copy_from_slice(&word.to_le_bytes());
        }
        // High 1-bit plane: 2 x u32 (32 consecutive weights per u32)
        for h_idx in 0..2 {
            let mut hword = 0u32;
            for j in 0..32 {
                let q_hi = ((best_qs[h_idx * 32 + j] >> 2) & 1) as u32;
                hword |= q_hi << j;
            }
            out[ob + 20 + h_idx * 4..ob + 24 + h_idx * 4].copy_from_slice(&hword.to_le_bytes());
        }
    }
    out
}

/// Directly trans-quantizes an existing `Q4_0` matrix (`n_elems` weights) into MSE-optimal
/// asymmetric 3-bit `Q3_G64` blocks (`0.70x` size of `Q4_0`).
pub fn quantize_q4_0_to_q3_g64(q4_raw: &[u8], n_elems: usize) -> Result<Vec<u8>> {
    let f32_vals = dequantize_q4_0_to_f32(q4_raw, n_elems)?;
    Ok(quantize_f32_to_q3_g64(&f32_vals))
}

pub fn quantize_q4_0_to_q3_g64_weighted(
    q4_raw: &[u8],
    n_elems: usize,
    cols: usize,
    col_weights: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let f32_vals = dequantize_q4_0_to_f32(q4_raw, n_elems)?;
    Ok(quantize_f32_to_q3_g64_weighted(&f32_vals, cols, col_weights))
}

/// Dequantizes asymmetric 3-bit `Q3_G64` blocks back into `n_elems` f32 values.
pub fn dequantize_q3_g64_to_f32(raw: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let n_blocks = n_elems.div_ceil(Q3_G64_BLOCK_SIZE);
    let expected = n_blocks * Q3_G64_BLOCK_BYTES;
    if raw.len() < expected {
        bail!(
            "Q3_G64 buffer too short: need {expected} bytes, got {}",
            raw.len()
        );
    }
    let mut out = vec![0.0_f32; n_elems];
    for b in 0..n_blocks {
        let ob = b * Q3_G64_BLOCK_BYTES;
        let sc = f16_to_f32(u16::from_le_bytes([raw[ob], raw[ob + 1]]));
        let mn = f16_to_f32(u16::from_le_bytes([raw[ob + 2], raw[ob + 3]]));
        let hi0 = u32::from_le_bytes(raw[ob + 20..ob + 24].try_into().unwrap());
        let hi1 = u32::from_le_bytes(raw[ob + 24..ob + 28].try_into().unwrap());
        let base = b * Q3_G64_BLOCK_SIZE;
        for w_idx in 0..4 {
            let lo_w = u32::from_le_bytes(
                raw[ob + 4 + w_idx * 4..ob + 8 + w_idx * 4]
                    .try_into()
                    .unwrap(),
            );
            let hi_16 = if w_idx < 2 { hi0 } else { hi1 } >> ((w_idx & 1) * 16);
            for j in 0..16 {
                let idx = base + w_idx * 16 + j;
                if idx < n_elems {
                    let q_lo = (lo_w >> (j * 2)) & 3;
                    let q_hi = (hi_16 >> j) & 1;
                    let q = (q_lo | (q_hi << 2)) as f32;
                    out[idx] = q * sc + mn;
                }
            }
        }
    }
    Ok(out)
}

/// Three strictly additive bit-plane streams for **Sommelier v9 Progressive Precision (`PBP4_G64`)**.
#[derive(Debug, Clone)]
pub struct Pbp4G64Planes {
    /// Base 2-bit MSB plane (`20 B / 64 weights = 2.50 bpp`): immediately runnable `Q2` prefix.
    pub base_q2: Vec<u8>,
    /// `+1 bit` refinement plane (`8 B / 64 weights = +1.00 bpp`): upgrades `Q2 -> Q3` (`3.50 bpp`).
    pub delta_q3: Vec<u8>,
    /// `+1 bit` refinement plane (`8 B / 64 weights = +1.00 bpp`): upgrades `Q3 -> Q4` (`4.50 bpp`).
    pub delta_q4: Vec<u8>,
    /// Optimal affine shrinkage for Level 2 (`P2`-only) dequantization (`1.0` = unbiased mid-tread).
    pub gamma_q2: f32,
    /// Optimal affine shrinkage for Level 3 (`P2+P3`) dequantization (`1.0` = unbiased mid-tread).
    pub gamma_q3: f32,
}

/// Quantizes `f32` weights into Sommelier v9 **Progressive Bit-Plane 4-bit (`PBP4_G64`)** streams
/// using joint multi-precision Hessian-weighted optimization over `(Q4, Q3, Q2)` reconstruction loss.
///
/// `level_weights = [lambda_4, lambda_3, lambda_2]` controls the joint clip-ratio objective
/// (default recommended: `[0.45, 0.40, 0.15]`).
pub fn quantize_f32_to_pbp4_g64_weighted(
    src: &[f32],
    cols: usize,
    col_weights: Option<&[f32]>,
    level_weights: [f32; 3],
    gamma_q2: f32,
    gamma_q3: f32,
) -> Pbp4G64Planes {
    const ALPHAS: [f32; 3] = [1.0, 0.92, 0.84];
    let n_blocks = src.len().div_ceil(PBP4_G64_BLOCK_SIZE);
    let mut base_q2 = vec![0u8; n_blocks * PBP4_G64_BASE_Q2_BYTES];
    let mut delta_q3 = vec![0u8; n_blocks * PBP4_G64_DELTA_Q3_BYTES];
    let mut delta_q4 = vec![0u8; n_blocks * PBP4_G64_DELTA_Q4_BYTES];
    let mut block = [0.0f32; PBP4_G64_BLOCK_SIZE];
    let mut imp = [1.0f32; PBP4_G64_BLOCK_SIZE];
    let mut qs = [0u8; PBP4_G64_BLOCK_SIZE];
    let [lam4, lam3, lam2] = level_weights;
    let lam_sum = lam4 + lam3 + lam2;
    let c3_off = 7.5 - 7.0 * gamma_q3;
    let c2_off = 7.5 - 6.0 * gamma_q2;

    for b in 0..n_blocks {
        let base = b * PBP4_G64_BLOCK_SIZE;
        let count = (src.len() - base).min(PBP4_G64_BLOCK_SIZE);
        block[..count].copy_from_slice(&src[base..base + count]);
        for v in &mut block[count..] {
            *v = 0.0;
        }
        if let Some(cw) = col_weights {
            if cols > 0 && cw.len() >= cols {
                for i in 0..count {
                    imp[i] = cw[(base + i) % cols].max(1e-6);
                }
            } else {
                imp[..count].fill(1.0);
            }
        } else {
            imp[..count].fill(1.0);
        }

        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &block[..count] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }

        let ob2 = b * PBP4_G64_BASE_Q2_BYTES;
        if !lo.is_finite() || !hi.is_finite() || (hi - lo) < 1e-12 {
            let sc_h = f32_to_f16(0.0);
            let mn_h = f32_to_f16(if lo.is_finite() { lo } else { 0.0 });
            base_q2[ob2..ob2 + 2].copy_from_slice(&sc_h.to_le_bytes());
            base_q2[ob2 + 2..ob2 + 4].copy_from_slice(&mn_h.to_le_bytes());
            continue;
        }

        let mid = 0.5 * (lo + hi);
        let half_rng = 0.5 * (hi - lo);
        let mut best_loss = f32::INFINITY;
        let mut best_sc_h = 0u16;
        let mut best_mn_h = 0u16;
        let mut best_qs = [0u8; PBP4_G64_BLOCK_SIZE];

        for &alpha in &ALPHAS {
            let mut mn_cur = mid - alpha * half_rng;
            let mut sc_cur = (2.0 * alpha * half_rng) / 15.0;
            if sc_cur <= 1e-12 {
                continue;
            }
            // 2-iteration joint Hessian-weighted ALS over the 4-bit master grid
            for _iter in 0..2 {
                let inv_cur = if sc_cur > 1e-12 { 1.0 / sc_cur } else { 0.0 };
                let mut sw0 = 0.0f32;
                let mut sq = 0.0f32;
                let mut sq2 = 0.0f32;
                let mut sw = 0.0f32;
                let mut sqw = 0.0f32;
                for i in 0..count {
                    let w = block[i];
                    let wt = imp[i];
                    let q4 = ((w - mn_cur) * inv_cur).round().clamp(0.0, 15.0);
                    let qi = q4 as u8;
                    let q3_eff = c3_off + gamma_q3 * ((qi & 0x0E) as f32);
                    let q2_eff = c2_off + gamma_q2 * ((qi & 0x0C) as f32);
                    let lq = lam4 * q4 + lam3 * q3_eff + lam2 * q2_eff;
                    let lq2 = lam4 * q4 * q4 + lam3 * q3_eff * q3_eff + lam2 * q2_eff * q2_eff;
                    sw0 += wt * lam_sum;
                    sq += wt * lq;
                    sq2 += wt * lq2;
                    sw += wt * lam_sum * w;
                    sqw += wt * lq * w;
                }
                let det = sw0 * sq2 - sq * sq;
                if det > 1e-9 {
                    let s = ((sw0 * sqw - sq * sw) / det).max(0.0);
                    let m = (sw - s * sq) / sw0;
                    sc_cur = s;
                    mn_cur = m;
                } else {
                    break;
                }
            }

            let sc_h = f32_to_f16(sc_cur);
            let mn_h = f32_to_f16(mn_cur);
            let sc = f16_to_f32(sc_h);
            let mn = f16_to_f32(mn_h);
            let inv = if sc > 1e-12 { 1.0 / sc } else { 0.0 };

            let mut loss = 0.0f32;
            for i in 0..count {
                let w = block[i];
                let qi = ((w - mn) * inv).round().clamp(0.0, 15.0) as u8;
                qs[i] = qi;
                let r4 = mn + sc * (qi as f32);
                let r3 = mn + sc * (7.5 + gamma_q3 * (((qi & 0x0E) as f32) + 0.5 - 7.5));
                let r2 = mn + sc * (7.5 + gamma_q2 * (((qi & 0x0C) as f32) + 1.5 - 7.5));
                let d4 = w - r4;
                let d3 = w - r3;
                let d2 = w - r2;
                loss += imp[i] * (lam4 * d4 * d4 + lam3 * d3 * d3 + lam2 * d2 * d2);
            }
            if loss < best_loss {
                best_loss = loss;
                best_sc_h = sc_h;
                best_mn_h = mn_h;
                best_qs[..count].copy_from_slice(&qs[..count]);
                for v in &mut best_qs[count..] {
                    *v = 0;
                }
            }
        }

        // Write Base Plane P2: [scale_f16, min_f16, 4x u32 MSB (b3, b2)]
        base_q2[ob2..ob2 + 2].copy_from_slice(&best_sc_h.to_le_bytes());
        base_q2[ob2 + 2..ob2 + 4].copy_from_slice(&best_mn_h.to_le_bytes());
        for w_idx in 0..4 {
            let mut word = 0u32;
            for j in 0..16 {
                let q_msb2 = ((best_qs[w_idx * 16 + j] >> 2) & 3) as u32;
                word |= q_msb2 << (j * 2);
            }
            base_q2[ob2 + 4 + w_idx * 4..ob2 + 8 + w_idx * 4].copy_from_slice(&word.to_le_bytes());
        }
        // Write Delta Plane P3: [2x u32 bit b1]
        let ob3 = b * PBP4_G64_DELTA_Q3_BYTES;
        for h_idx in 0..2 {
            let mut w1 = 0u32;
            let mut w0 = 0u32;
            for j in 0..32 {
                let q = best_qs[h_idx * 32 + j];
                w1 |= (((q >> 1) & 1) as u32) << j;
                w0 |= ((q & 1) as u32) << j;
            }
            delta_q3[ob3 + h_idx * 4..ob3 + 4 + h_idx * 4].copy_from_slice(&w1.to_le_bytes());
            delta_q4[ob3 + h_idx * 4..ob3 + 4 + h_idx * 4].copy_from_slice(&w0.to_le_bytes());
        }
    }

    Pbp4G64Planes {
        base_q2,
        delta_q3,
        delta_q4,
        gamma_q2,
        gamma_q3,
    }
}

/// Dequantizes a `PBP4_G64` progressive bit-plane representation at precision `bits` (`2`, `3`, or `4`),
/// reading ONLY the planes required for that precision level!
pub fn dequantize_pbp4_g64_to_f32(
    base_q2: &[u8],
    delta_q3: Option<&[u8]>,
    delta_q4: Option<&[u8]>,
    bits: u8,
    gamma_q2: f32,
    gamma_q3: f32,
    n_elems: usize,
) -> Result<Vec<f32>> {
    let n_blocks = n_elems.div_ceil(PBP4_G64_BLOCK_SIZE);
    if base_q2.len() < n_blocks * PBP4_G64_BASE_Q2_BYTES {
        bail!("PBP4 base_q2 buffer too short");
    }
    if bits >= 3 {
        let d3 = delta_q3.ok_or_else(|| anyhow::anyhow!("PBP4 delta_q3 required for bits={bits}"))?;
        if d3.len() < n_blocks * PBP4_G64_DELTA_Q3_BYTES {
            bail!("PBP4 delta_q3 buffer too short");
        }
    }
    if bits >= 4 {
        let d4 = delta_q4.ok_or_else(|| anyhow::anyhow!("PBP4 delta_q4 required for bits=4"))?;
        if d4.len() < n_blocks * PBP4_G64_DELTA_Q4_BYTES {
            bail!("PBP4 delta_q4 buffer too short");
        }
    }
    let mut out = vec![0.0f32; n_elems];
    for b in 0..n_blocks {
        let ob2 = b * PBP4_G64_BASE_Q2_BYTES;
        let obd = b * PBP4_G64_DELTA_Q3_BYTES;
        let sc = f16_to_f32(u16::from_le_bytes([base_q2[ob2], base_q2[ob2 + 1]]));
        let mn = f16_to_f32(u16::from_le_bytes([base_q2[ob2 + 2], base_q2[ob2 + 3]]));
        let (b1_0, b1_1) = if let (true, Some(d3)) = (bits >= 3, delta_q3) {
            (
                u32::from_le_bytes(d3[obd..obd + 4].try_into().unwrap()),
                u32::from_le_bytes(d3[obd + 4..obd + 8].try_into().unwrap()),
            )
        } else {
            (0, 0)
        };
        let (b0_0, b0_1) = if let (true, Some(d4)) = (bits >= 4, delta_q4) {
            (
                u32::from_le_bytes(d4[obd..obd + 4].try_into().unwrap()),
                u32::from_le_bytes(d4[obd + 4..obd + 8].try_into().unwrap()),
            )
        } else {
            (0, 0)
        };
        let base = b * PBP4_G64_BLOCK_SIZE;
        for w_idx in 0..4 {
            let msb_w = u32::from_le_bytes(
                base_q2[ob2 + 4 + w_idx * 4..ob2 + 8 + w_idx * 4]
                    .try_into()
                    .unwrap(),
            );
            let b1_16 = if w_idx < 2 { b1_0 } else { b1_1 } >> ((w_idx & 1) * 16);
            let b0_16 = if w_idx < 2 { b0_0 } else { b0_1 } >> ((w_idx & 1) * 16);
            for j in 0..16 {
                let idx = base + w_idx * 16 + j;
                if idx < n_elems {
                    let q_msb = ((msb_w >> (j * 2)) & 3) as f32;
                    out[idx] = match bits {
                        2 => mn + sc * (7.5 + gamma_q2 * (4.0 * q_msb + 1.5 - 7.5)),
                        3 => {
                            let b1 = ((b1_16 >> j) & 1) as f32;
                            mn + sc * (7.5 + gamma_q3 * (4.0 * q_msb + 2.0 * b1 + 0.5 - 7.5))
                        }
                        _ => {
                            let b1 = ((b1_16 >> j) & 1) as f32;
                            let b0 = ((b0_16 >> j) & 1) as f32;
                            mn + sc * (4.0 * q_msb + 2.0 * b1 + b0)
                        }
                    };
                }
            }
        }
    }
    Ok(out)
}

/// Directly trans-quantizes an existing `Q4_0` matrix (`n_elems` weights) into Sommelier v9
/// **Progressive Bit-Plane 4-bit (`PBP4_G64`)** streams (`P2`, `P3`, `P4`).
pub fn quantize_q4_0_to_pbp4_g64_weighted(
    q4_raw: &[u8],
    n_elems: usize,
    cols: usize,
    col_weights: Option<&[f32]>,
    level_weights: [f32; 3],
    gamma_q2: f32,
    gamma_q3: f32,
) -> Result<Pbp4G64Planes> {
    let f32_vals = dequantize_q4_0_to_f32(q4_raw, n_elems)?;
    Ok(quantize_f32_to_pbp4_g64_weighted(
        &f32_vals,
        cols,
        col_weights,
        level_weights,
        gamma_q2,
        gamma_q3,
    ))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_pbp4_g64_rows(
    base_q2: &[u8],
    delta_q3: Option<&[u8]>,
    delta_q4: Option<&[u8]>,
    bits: u8,
    gamma_q2: f32,
    gamma_q3: f32,
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    let use_p3 = bits >= 3 && delta_q3.is_some();
    let use_p4 = bits >= 4 && delta_q3.is_some() && delta_q4.is_some();
    for (local_r, out_val) in out_slice.iter_mut().enumerate() {
        let r = row_start + local_r;
        let mut acc = 0.0_f32;
        let row_block_base = r * blocks_per_row;
        for b in 0..blocks_per_row {
            let bi = row_block_base + b;
            let ob2 = bi * PBP4_G64_BASE_Q2_BYTES;
            let sc = f16_to_f32(u16::from_le_bytes([base_q2[ob2], base_q2[ob2 + 1]]));
            let mn = f16_to_f32(u16::from_le_bytes([base_q2[ob2 + 2], base_q2[ob2 + 3]]));
            let obd = bi * PBP4_G64_DELTA_Q3_BYTES;
            let (b1_0, b1_1) = if use_p3 {
                let d3 = delta_q3.unwrap();
                (
                    u32::from_le_bytes([d3[obd], d3[obd + 1], d3[obd + 2], d3[obd + 3]]),
                    u32::from_le_bytes([d3[obd + 4], d3[obd + 5], d3[obd + 6], d3[obd + 7]]),
                )
            } else {
                (0, 0)
            };
            let (b0_0, b0_1) = if use_p4 {
                let d4 = delta_q4.unwrap();
                (
                    u32::from_le_bytes([d4[obd], d4[obd + 1], d4[obd + 2], d4[obd + 3]]),
                    u32::from_le_bytes([d4[obd + 4], d4[obd + 5], d4[obd + 6], d4[obd + 7]]),
                )
            } else {
                (0, 0)
            };
            let col_base = b * PBP4_G64_BLOCK_SIZE;
            let xb = &x[col_base..col_base + PBP4_G64_BLOCK_SIZE];
            let mut q_msb = 0.0_f32;
            let mut q_b1 = 0.0_f32;
            let mut q_b0 = 0.0_f32;
            let mut xsum = 0.0_f32;
            for w_idx in 0..4 {
                let msb_w = u32::from_le_bytes([
                    base_q2[ob2 + 4 + w_idx * 4],
                    base_q2[ob2 + 5 + w_idx * 4],
                    base_q2[ob2 + 6 + w_idx * 4],
                    base_q2[ob2 + 7 + w_idx * 4],
                ]);
                let b1_16 = if w_idx < 2 { b1_0 } else { b1_1 } >> ((w_idx & 1) * 16);
                let b0_16 = if w_idx < 2 { b0_0 } else { b0_1 } >> ((w_idx & 1) * 16);
                let xw = &xb[w_idx * 16..w_idx * 16 + 16];
                for j in 0..16 {
                    let xv = xw[j];
                    xsum += xv;
                    q_msb += (((msb_w >> (j * 2)) & 3) as f32) * xv;
                    if use_p3 {
                        q_b1 += (((b1_16 >> j) & 1) as f32) * xv;
                        if use_p4 {
                            q_b0 += (((b0_16 >> j) & 1) as f32) * xv;
                        }
                    }
                }
            }
            if !use_p3 {
                acc += (4.0 * gamma_q2 * sc) * q_msb + (mn + sc * (7.5 - 6.0 * gamma_q2)) * xsum;
            } else if !use_p4 {
                acc += (gamma_q3 * sc) * (4.0 * q_msb + 2.0 * q_b1)
                    + (mn + sc * (7.5 - 7.0 * gamma_q3)) * xsum;
            } else {
                acc += sc * (4.0 * q_msb + 2.0 * q_b1 + q_b0) + mn * xsum;
            }
        }
        *out_val = acc;
    }
}

/// Fused Sommelier v9 `PBP4_G64` CPU matrix-vector product executing at Level 2, 3, or 4 directly
/// from separate bit-plane buffers (bit-exact algebraic match to Metal `solid_moe_pbp4_mega_*_1tok`).
#[allow(clippy::too_many_arguments)]
pub fn matvec_pbp4_g64_cpu(
    base_q2: &[u8],
    delta_q3: Option<&[u8]>,
    delta_q4: Option<&[u8]>,
    bits: u8,
    gamma_q2: f32,
    gamma_q3: f32,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    if cols % PBP4_G64_BLOCK_SIZE == 0 {
        let blocks_per_row = cols / PBP4_G64_BLOCK_SIZE;
        #[cfg(not(target_arch = "wasm32"))]
        if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
            let out_ptr = out.as_mut_ptr() as usize;
            thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(r_start),
                        r_end - r_start,
                    )
                };
                matvec_pbp4_g64_rows(
                    base_q2,
                    delta_q3,
                    delta_q4,
                    bits,
                    gamma_q2,
                    gamma_q3,
                    blocks_per_row,
                    r_start,
                    x,
                    out_slice,
                );
            });
            return;
        }
        matvec_pbp4_g64_rows(
            base_q2,
            delta_q3,
            delta_q4,
            bits,
            gamma_q2,
            gamma_q3,
            blocks_per_row,
            0,
            x,
            &mut out[..rows],
        );
    } else if let Ok(flat) = dequantize_pbp4_g64_to_f32(
        base_q2,
        delta_q3,
        delta_q4,
        bits,
        gamma_q2,
        gamma_q3,
        rows * cols,
    ) {
        matvec_f32_cpu(&flat, rows, cols, x, out);
    }
}

#[inline]
fn matvec_q3_g64_rows(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    for (local_r, out_val) in out_slice.iter_mut().enumerate() {
        let r = row_start + local_r;
        let mut acc = 0.0_f32;
        let row_block_base = r * blocks_per_row;
        for b in 0..blocks_per_row {
            let ob = (row_block_base + b) * Q3_G64_BLOCK_BYTES;
            let sc = f16_to_f32(u16::from_le_bytes([blocks[ob], blocks[ob + 1]]));
            let mn = f16_to_f32(u16::from_le_bytes([blocks[ob + 2], blocks[ob + 3]]));
            let hi0 = u32::from_le_bytes([
                blocks[ob + 20],
                blocks[ob + 21],
                blocks[ob + 22],
                blocks[ob + 23],
            ]);
            let hi1 = u32::from_le_bytes([
                blocks[ob + 24],
                blocks[ob + 25],
                blocks[ob + 26],
                blocks[ob + 27],
            ]);
            let col_base = b * Q3_G64_BLOCK_SIZE;
            let xb = &x[col_base..col_base + Q3_G64_BLOCK_SIZE];
            let mut qdot = 0.0_f32;
            let mut xsum = 0.0_f32;
            for w_idx in 0..4 {
                let lo_w = u32::from_le_bytes([
                    blocks[ob + 4 + w_idx * 4],
                    blocks[ob + 5 + w_idx * 4],
                    blocks[ob + 6 + w_idx * 4],
                    blocks[ob + 7 + w_idx * 4],
                ]);
                let hi_16 = if w_idx < 2 { hi0 } else { hi1 } >> ((w_idx & 1) * 16);
                let xw = &xb[w_idx * 16..w_idx * 16 + 16];
                for j in 0..16 {
                    let xv = xw[j];
                    let q = (((lo_w >> (j * 2)) & 3) | (((hi_16 >> j) & 1) << 2)) as f32;
                    qdot += q * xv;
                    xsum += xv;
                }
            }
            acc += qdot * sc + xsum * mn;
        }
        *out_val = acc;
    }
}

/// Fused asymmetric 3-bit `Q3_G64` dequantize + matrix-vector product on packed 28-byte blocks.
pub fn matvec_q3_g64_cpu(blocks: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    if cols % Q3_G64_BLOCK_SIZE == 0 {
        let blocks_per_row = cols / Q3_G64_BLOCK_SIZE;
        #[cfg(not(target_arch = "wasm32"))]
        if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
            let out_ptr = out.as_mut_ptr() as usize;
            thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(r_start),
                        r_end - r_start,
                    )
                };
                matvec_q3_g64_rows(blocks, blocks_per_row, r_start, x, out_slice);
            });
            return;
        }
        matvec_q3_g64_rows(blocks, blocks_per_row, 0, x, &mut out[..rows]);
    } else if let Ok(flat) = dequantize_q3_g64_to_f32(blocks, rows * cols) {
        matvec_f32_cpu(&flat, rows, cols, x, out);
    }
}

/// Dequantizes asymmetric 2-bit `Q2_G64` blocks back into `n_elems` f32 values.
pub fn dequantize_q2_g64_to_f32(raw: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let n_blocks = n_elems.div_ceil(Q2_G64_BLOCK_SIZE);
    let expected = n_blocks * Q2_G64_BLOCK_BYTES;
    if raw.len() < expected {
        bail!(
            "Q2_G64 buffer too short: need {expected} bytes, got {}",
            raw.len()
        );
    }
    let mut out = vec![0.0_f32; n_elems];
    for b in 0..n_blocks {
        let ob = b * Q2_G64_BLOCK_BYTES;
        let sc = f16_to_f32(u16::from_le_bytes([raw[ob], raw[ob + 1]]));
        let mn = f16_to_f32(u16::from_le_bytes([raw[ob + 2], raw[ob + 3]]));
        let base = b * Q2_G64_BLOCK_SIZE;
        for w_idx in 0..4 {
            let word = u32::from_le_bytes(
                raw[ob + 4 + w_idx * 4..ob + 8 + w_idx * 4]
                    .try_into()
                    .unwrap(),
            );
            for j in 0..16 {
                let idx = base + w_idx * 16 + j;
                if idx < n_elems {
                    let q = ((word >> (j * 2)) & 3) as f32;
                    out[idx] = q * sc + mn;
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn matvec_q2_g64_rows(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    for (local_r, out_val) in out_slice.iter_mut().enumerate() {
        let r = row_start + local_r;
        let mut acc = 0.0_f32;
        let row_block_base = r * blocks_per_row;
        for b in 0..blocks_per_row {
            let ob = (row_block_base + b) * Q2_G64_BLOCK_BYTES;
            let sc = f16_to_f32(u16::from_le_bytes([blocks[ob], blocks[ob + 1]]));
            let mn = f16_to_f32(u16::from_le_bytes([blocks[ob + 2], blocks[ob + 3]]));
            let col_base = b * Q2_G64_BLOCK_SIZE;
            let xb = &x[col_base..col_base + Q2_G64_BLOCK_SIZE];
            let mut qdot = 0.0_f32;
            let mut xsum = 0.0_f32;
            for w_idx in 0..4 {
                let word = u32::from_le_bytes([
                    blocks[ob + 4 + w_idx * 4],
                    blocks[ob + 5 + w_idx * 4],
                    blocks[ob + 6 + w_idx * 4],
                    blocks[ob + 7 + w_idx * 4],
                ]);
                let xw = &xb[w_idx * 16..w_idx * 16 + 16];
                for j in 0..16 {
                    let xv = xw[j];
                    let q = ((word >> (j * 2)) & 3) as f32;
                    qdot += q * xv;
                    xsum += xv;
                }
            }
            acc += qdot * sc + xsum * mn;
        }
        *out_val = acc;
    }
}

/// Fused asymmetric 2-bit `Q2_G64` dequantize + matrix-vector product on packed 20-byte blocks.
pub fn matvec_q2_g64_cpu(blocks: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    if cols % Q2_G64_BLOCK_SIZE == 0 {
        let blocks_per_row = cols / Q2_G64_BLOCK_SIZE;
        #[cfg(not(target_arch = "wasm32"))]
        if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
            let out_ptr = out.as_mut_ptr() as usize;
            thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(r_start),
                        r_end - r_start,
                    )
                };
                matvec_q2_g64_rows(blocks, blocks_per_row, r_start, x, out_slice);
            });
            return;
        }
        matvec_q2_g64_rows(blocks, blocks_per_row, 0, x, &mut out[..rows]);
    } else if let Ok(flat) = dequantize_q2_g64_to_f32(blocks, rows * cols) {
        matvec_f32_cpu(&flat, rows, cols, x, out);
    }
}

fn match_contraction(s: &str, case_insensitive: bool) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = if case_insensitive {
        b[1].to_ascii_lowercase()
    } else {
        b[1]
    };
    if c1 == b's' || c1 == b't' || c1 == b'm' || c1 == b'd' {
        return Some(2);
    }
    if b.len() >= 3 {
        let c2 = if case_insensitive {
            b[2].to_ascii_lowercase()
        } else {
            b[2]
        };
        if (c1 == b'r' && c2 == b'e')
            || (c1 == b'v' && c2 == b'e')
            || (c1 == b'l' && c2 == b'l')
        {
            return Some(3);
        }
    }
    None
}

/// Pure-Rust implementation of Qwen2.5's exact regex pre-tokenizer:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize_qwen2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0;
    let len = text.len();

    while pos < len {
        let rem = &text[pos..];

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = match_contraction(rem, true) {
            chunks.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }

        let mut it = rem.char_indices();
        let (_, c0) = it.next().unwrap();
        let next_pos = pos + c0.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut end = next_pos;
            for (idx, ch) in it {
                if ch.is_alphabetic() {
                    end = pos + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..end]);
            pos = end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
            if let Some((_, c1)) = it.clone().next() {
                if c1.is_alphabetic() {
                    let mut end = next_pos;
                    for (idx, ch) in it {
                        if ch.is_alphabetic() {
                            end = pos + idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[pos..end]);
                    pos = end;
                    continue;
                }
            }
        }

        // 3. \p{N}
        if c0.is_numeric() {
            chunks.push(&text[pos..next_pos]);
            pos = next_pos;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let starts_punct = is_punct(c0)
            || (c0 == ' ' && it.clone().next().map(|(_, c1)| is_punct(c1)).unwrap_or(false));
        if starts_punct {
            let mut scan_pos = if c0 == ' ' { next_pos } else { pos };
            let mut end = scan_pos;
            for (idx, ch) in text[scan_pos..].char_indices() {
                if is_punct(ch) {
                    end = scan_pos + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            scan_pos = end;
            for (idx, ch) in text[scan_pos..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end = scan_pos + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..end]);
            pos = end;
            continue;
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = pos;
            let mut last_nl_end: Option<usize> = None;
            let mut prev_ws_start = pos;
            let mut ws_chars = 0usize;
            for (idx, ch) in rem.char_indices() {
                if ch.is_whitespace() {
                    prev_ws_start = pos + idx;
                    ws_end = prev_ws_start + ch.len_utf8();
                    ws_chars += 1;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                chunks.push(&text[pos..nl_end]);
                pos = nl_end;
            } else if ws_end < len && ws_chars > 1 {
                // \s+(?!\S): leave final whitespace char for next token
                chunks.push(&text[pos..prev_ws_start]);
                pos = prev_ws_start;
            } else {
                chunks.push(&text[pos..ws_end]);
                pos = ws_end;
            }
            continue;
        }

        // Fallback single char
        chunks.push(&text[pos..next_pos]);
        pos = next_pos;
    }
    chunks
}

/// Pure-Rust implementation of SmolLM2's exact pre-tokenizer:
/// `Digits(individual_digits=true)` followed by GPT-2 `ByteLevel(use_regex=true)`.
pub fn pretokenize_smollm2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut seg_start = 0;
    for (idx, ch) in text.char_indices() {
        if ch.is_numeric() {
            if idx > seg_start {
                pretokenize_gpt2_segment(&text[seg_start..idx], &mut chunks);
            }
            chunks.push(&text[idx..idx + ch.len_utf8()]);
            seg_start = idx + ch.len_utf8();
        }
    }
    if seg_start < text.len() {
        pretokenize_gpt2_segment(&text[seg_start..], &mut chunks);
    }
    chunks
}

fn pretokenize_gpt2_segment<'a>(text: &'a str, chunks: &mut Vec<&'a str>) {
    let mut pos = 0;
    let len = text.len();
    let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();

    while pos < len {
        let rem = &text[pos..];

        // 1. 's|'t|'re|'ve|'m|'ll|'d (GPT-2 is case-sensitive lowercase)
        if let Some(clen) = match_contraction(rem, false) {
            chunks.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }

        let mut it = rem.char_indices();
        let (_, c0) = it.next().unwrap();
        let next_pos = pos + c0.len_utf8();

        // 2.  ?\p{L}+
        if c0.is_alphabetic()
            || (c0 == ' '
                && it
                    .clone()
                    .next()
                    .map(|(_, c1)| c1.is_alphabetic())
                    .unwrap_or(false))
        {
            let start_scan = if c0 == ' ' { next_pos } else { pos };
            let mut end = start_scan;
            for (idx, ch) in text[start_scan..].char_indices() {
                if ch.is_alphabetic() {
                    end = start_scan + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..end]);
            pos = end;
            continue;
        }

        // 3.  ?[^\s\p{L}\p{N}]+
        if is_punct(c0)
            || (c0 == ' '
                && it.clone().next().map(|(_, c1)| is_punct(c1)).unwrap_or(false))
        {
            let start_scan = if c0 == ' ' { next_pos } else { pos };
            let mut end = start_scan;
            for (idx, ch) in text[start_scan..].char_indices() {
                if is_punct(ch) {
                    end = start_scan + idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..end]);
            pos = end;
            continue;
        }

        // 4/5. \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut ws_end = pos;
            let mut prev_ws_start = pos;
            let mut ws_chars = 0usize;
            for (idx, ch) in rem.char_indices() {
                if ch.is_whitespace() {
                    prev_ws_start = pos + idx;
                    ws_end = prev_ws_start + ch.len_utf8();
                    ws_chars += 1;
                } else {
                    break;
                }
            }
            if ws_end < len && ws_chars > 1 {
                chunks.push(&text[pos..prev_ws_start]);
                pos = prev_ws_start;
            } else {
                chunks.push(&text[pos..ws_end]);
                pos = ws_end;
            }
            continue;
        }

        chunks.push(&text[pos..next_pos]);
        pos = next_pos;
    }
}

/// Inner scalar/auto-vectorized row range Q4_0 matvec kernel (fallback for non-NEON, non-Wasm-SIMD).
#[cfg(all(
    not(target_arch = "aarch64"),
    not(all(target_arch = "wasm32", target_feature = "simd128"))
))]
#[inline]
fn matvec_q4_0_rows(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    for (local_r, out_val) in out_slice.iter_mut().enumerate() {
        let r = row_start + local_r;
        let mut acc = 0.0_f32;
        let row_block_base = r * blocks_per_row;
        for b in 0..blocks_per_row {
            let ob = (row_block_base + b) * Q4_0_BLOCK_BYTES;
            let scale = f32::from_le_bytes([
                blocks[ob],
                blocks[ob + 1],
                blocks[ob + 2],
                blocks[ob + 3],
            ]);
            let col_base = b * Q4_0_BLOCK_SIZE;
            let xb = &x[col_base..col_base + Q4_0_BLOCK_SIZE];
            let qbytes = &blocks[ob + 4..ob + 20];
            let mut block_acc = 0.0_f32;
            for j in 0..16 {
                let packed = qbytes[j];
                let q0 = ((packed & 0x0F) as i32 - 8) as f32;
                let q1 = (((packed >> 4) & 0x0F) as i32 - 8) as f32;
                block_acc += q0 * xb[j] + q1 * xb[j + 16];
            }
            acc += block_acc * scale;
        }
        *out_val = acc;
    }
}

/// ARM64 NEON (`aarch64`) fused Q4_0 dequantize + FMA matvec kernel.
/// Unpacks 32 4-bit weights per 20-byte block into 8 `float32x4_t` vectors and accumulates with `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn matvec_q4_0_rows(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    use core::arch::aarch64::*;
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias8 = vdupq_n_s8(8);

        for (local_r, out_val) in out_slice.iter_mut().enumerate() {
            let r = row_start + local_r;
            let mut row_acc = vdupq_n_f32(0.0);
            let row_block_base = r * blocks_per_row;
            let base_ptr = blocks.as_ptr();
            let x_ptr = x.as_ptr();

            for b in 0..blocks_per_row {
                let ob = (row_block_base + b) * Q4_0_BLOCK_BYTES;
                let bp = base_ptr.add(ob);
                let scale = core::ptr::read_unaligned(bp as *const f32);
                let xp = x_ptr.add(b * Q4_0_BLOCK_SIZE);

                let qv = vld1q_u8(bp.add(4));
                let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qv, mask_lo)), bias8);
                let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qv)), bias8);

                let lo_s16_0 = vmovl_s8(vget_low_s8(lo_s8));
                let lo_s16_1 = vmovl_high_s8(lo_s8);
                let hi_s16_0 = vmovl_s8(vget_low_s8(hi_s8));
                let hi_s16_1 = vmovl_high_s8(hi_s8);

                let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_0)));
                let w1 = vcvtq_f32_s32(vmovl_high_s16(lo_s16_0));
                let w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_1)));
                let w3 = vcvtq_f32_s32(vmovl_high_s16(lo_s16_1));
                let w4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_0)));
                let w5 = vcvtq_f32_s32(vmovl_high_s16(hi_s16_0));
                let w6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_1)));
                let w7 = vcvtq_f32_s32(vmovl_high_s16(hi_s16_1));

                let mut b_acc = vmulq_f32(w0, vld1q_f32(xp));
                b_acc = vfmaq_f32(b_acc, w1, vld1q_f32(xp.add(4)));
                b_acc = vfmaq_f32(b_acc, w2, vld1q_f32(xp.add(8)));
                b_acc = vfmaq_f32(b_acc, w3, vld1q_f32(xp.add(12)));
                b_acc = vfmaq_f32(b_acc, w4, vld1q_f32(xp.add(16)));
                b_acc = vfmaq_f32(b_acc, w5, vld1q_f32(xp.add(20)));
                b_acc = vfmaq_f32(b_acc, w6, vld1q_f32(xp.add(24)));
                b_acc = vfmaq_f32(b_acc, w7, vld1q_f32(xp.add(28)));

                row_acc = vfmaq_f32(row_acc, b_acc, vdupq_n_f32(scale));
            }
            *out_val = vaddvq_f32(row_acc);
        }
    }
}

/// ARM64 NEON (`aarch64`) batched Q4_0 matrix-matrix kernel (`T=4` tokens tiled per weight load).
/// Dequantizes each 32-weight Q4_0 block ONCE and reuses the 8 NEON weight vectors across 4 tokens.
#[cfg(target_arch = "aarch64")]
#[inline]
fn matmul_q4_0_rows_batch(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    row_count: usize,
    xs: &[f32],
    cols: usize,
    batch: usize,
    outs_ptr: *mut f32,
    total_rows: usize,
) {
    use core::arch::aarch64::*;
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias8 = vdupq_n_s8(8);
        let base_ptr = blocks.as_ptr();
        let xs_base = xs.as_ptr();

        // Process 4 tokens per tile so each row's Q4_0 weights stay hot in L1/L2 across all tiles
        // and each block is unpacked once per 4 tokens (4x fewer unpacks, up to 32x fewer DRAM reads).
        for r in row_start..row_start + row_count {
            let row_block_base = r * blocks_per_row;
            let mut t = 0usize;
            while t + 4 <= batch {
                let x0 = xs_base.add(t * cols);
                let x1 = xs_base.add((t + 1) * cols);
                let x2 = xs_base.add((t + 2) * cols);
                let x3 = xs_base.add((t + 3) * cols);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);

                for b in 0..blocks_per_row {
                    let ob = (row_block_base + b) * Q4_0_BLOCK_BYTES;
                    let bp = base_ptr.add(ob);
                    let vscale = vdupq_n_f32(core::ptr::read_unaligned(bp as *const f32));
                    let col_off = b * Q4_0_BLOCK_SIZE;

                    let qv = vld1q_u8(bp.add(4));
                    let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qv, mask_lo)), bias8);
                    let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qv)), bias8);

                    let lo_s16_0 = vmovl_s8(vget_low_s8(lo_s8));
                    let lo_s16_1 = vmovl_high_s8(lo_s8);
                    let hi_s16_0 = vmovl_s8(vget_low_s8(hi_s8));
                    let hi_s16_1 = vmovl_high_s8(hi_s8);

                    let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_0)));
                    let w1 = vcvtq_f32_s32(vmovl_high_s16(lo_s16_0));
                    let w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_1)));
                    let w3 = vcvtq_f32_s32(vmovl_high_s16(lo_s16_1));
                    let w4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_0)));
                    let w5 = vcvtq_f32_s32(vmovl_high_s16(hi_s16_0));
                    let w6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_1)));
                    let w7 = vcvtq_f32_s32(vmovl_high_s16(hi_s16_1));

                    let p0 = x0.add(col_off);
                    let mut ba0 = vmulq_f32(w0, vld1q_f32(p0));
                    ba0 = vfmaq_f32(ba0, w1, vld1q_f32(p0.add(4)));
                    ba0 = vfmaq_f32(ba0, w2, vld1q_f32(p0.add(8)));
                    ba0 = vfmaq_f32(ba0, w3, vld1q_f32(p0.add(12)));
                    ba0 = vfmaq_f32(ba0, w4, vld1q_f32(p0.add(16)));
                    ba0 = vfmaq_f32(ba0, w5, vld1q_f32(p0.add(20)));
                    ba0 = vfmaq_f32(ba0, w6, vld1q_f32(p0.add(24)));
                    ba0 = vfmaq_f32(ba0, w7, vld1q_f32(p0.add(28)));
                    acc0 = vfmaq_f32(acc0, ba0, vscale);

                    let p1 = x1.add(col_off);
                    let mut ba1 = vmulq_f32(w0, vld1q_f32(p1));
                    ba1 = vfmaq_f32(ba1, w1, vld1q_f32(p1.add(4)));
                    ba1 = vfmaq_f32(ba1, w2, vld1q_f32(p1.add(8)));
                    ba1 = vfmaq_f32(ba1, w3, vld1q_f32(p1.add(12)));
                    ba1 = vfmaq_f32(ba1, w4, vld1q_f32(p1.add(16)));
                    ba1 = vfmaq_f32(ba1, w5, vld1q_f32(p1.add(20)));
                    ba1 = vfmaq_f32(ba1, w6, vld1q_f32(p1.add(24)));
                    ba1 = vfmaq_f32(ba1, w7, vld1q_f32(p1.add(28)));
                    acc1 = vfmaq_f32(acc1, ba1, vscale);

                    let p2 = x2.add(col_off);
                    let mut ba2 = vmulq_f32(w0, vld1q_f32(p2));
                    ba2 = vfmaq_f32(ba2, w1, vld1q_f32(p2.add(4)));
                    ba2 = vfmaq_f32(ba2, w2, vld1q_f32(p2.add(8)));
                    ba2 = vfmaq_f32(ba2, w3, vld1q_f32(p2.add(12)));
                    ba2 = vfmaq_f32(ba2, w4, vld1q_f32(p2.add(16)));
                    ba2 = vfmaq_f32(ba2, w5, vld1q_f32(p2.add(20)));
                    ba2 = vfmaq_f32(ba2, w6, vld1q_f32(p2.add(24)));
                    ba2 = vfmaq_f32(ba2, w7, vld1q_f32(p2.add(28)));
                    acc2 = vfmaq_f32(acc2, ba2, vscale);

                    let p3 = x3.add(col_off);
                    let mut ba3 = vmulq_f32(w0, vld1q_f32(p3));
                    ba3 = vfmaq_f32(ba3, w1, vld1q_f32(p3.add(4)));
                    ba3 = vfmaq_f32(ba3, w2, vld1q_f32(p3.add(8)));
                    ba3 = vfmaq_f32(ba3, w3, vld1q_f32(p3.add(12)));
                    ba3 = vfmaq_f32(ba3, w4, vld1q_f32(p3.add(16)));
                    ba3 = vfmaq_f32(ba3, w5, vld1q_f32(p3.add(20)));
                    ba3 = vfmaq_f32(ba3, w6, vld1q_f32(p3.add(24)));
                    ba3 = vfmaq_f32(ba3, w7, vld1q_f32(p3.add(28)));
                    acc3 = vfmaq_f32(acc3, ba3, vscale);
                }

                *outs_ptr.add(t * total_rows + r) = vaddvq_f32(acc0);
                *outs_ptr.add((t + 1) * total_rows + r) = vaddvq_f32(acc1);
                *outs_ptr.add((t + 2) * total_rows + r) = vaddvq_f32(acc2);
                *outs_ptr.add((t + 3) * total_rows + r) = vaddvq_f32(acc3);
                t += 4;
            }
            while t < batch {
                let mut single = [0.0_f32; 1];
                let x_slice = core::slice::from_raw_parts(xs_base.add(t * cols), cols);
                matvec_q4_0_rows(blocks, blocks_per_row, r, x_slice, &mut single);
                *outs_ptr.add(t * total_rows + r) = single[0];
                t += 1;
            }
        }
    }
}

/// Portable tiled batched Q4_0 matrix-matrix kernel (used on x86_64 and wasm32).
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn matmul_q4_0_rows_batch(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    row_count: usize,
    xs: &[f32],
    cols: usize,
    batch: usize,
    outs_ptr: *mut f32,
    total_rows: usize,
) {
    let mut w_buf = [0.0_f32; Q4_0_BLOCK_SIZE];
    for r in row_start..row_start + row_count {
        let row_block_base = r * blocks_per_row;
        let mut t = 0usize;
        while t + 4 <= batch {
            let x0 = &xs[t * cols..(t + 1) * cols];
            let x1 = &xs[(t + 1) * cols..(t + 2) * cols];
            let x2 = &xs[(t + 2) * cols..(t + 3) * cols];
            let x3 = &xs[(t + 3) * cols..(t + 4) * cols];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for b in 0..blocks_per_row {
                let ob = (row_block_base + b) * Q4_0_BLOCK_BYTES;
                let scale = f32::from_le_bytes([
                    blocks[ob],
                    blocks[ob + 1],
                    blocks[ob + 2],
                    blocks[ob + 3],
                ]);
                let qbytes = &blocks[ob + 4..ob + 20];
                for j in 0..16 {
                    let packed = qbytes[j];
                    w_buf[j] = ((packed & 0x0F) as i32 - 8) as f32 * scale;
                    w_buf[j + 16] = (((packed >> 4) & 0x0F) as i32 - 8) as f32 * scale;
                }
                let col_off = b * Q4_0_BLOCK_SIZE;
                let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                for k in 0..Q4_0_BLOCK_SIZE {
                    let w = w_buf[k];
                    s0 += w * x0[col_off + k];
                    s1 += w * x1[col_off + k];
                    s2 += w * x2[col_off + k];
                    s3 += w * x3[col_off + k];
                }
                a0 += s0;
                a1 += s1;
                a2 += s2;
                a3 += s3;
            }
            unsafe {
                *outs_ptr.add(t * total_rows + r) = a0;
                *outs_ptr.add((t + 1) * total_rows + r) = a1;
                *outs_ptr.add((t + 2) * total_rows + r) = a2;
                *outs_ptr.add((t + 3) * total_rows + r) = a3;
            }
            t += 4;
        }
        while t < batch {
            let mut single = [0.0_f32; 1];
            matvec_q4_0_rows(
                blocks,
                blocks_per_row,
                r,
                &xs[t * cols..(t + 1) * cols],
                &mut single,
            );
            unsafe {
                *outs_ptr.add(t * total_rows + r) = single[0];
            }
            t += 1;
        }
    }
}

/// WebAssembly SIMD128 (`f32x4`) Q4_0 fused dequantize + matvec kernel.
/// Unpacks all 32 4-bit weights per block via 128-bit vector shifts/extends and accumulates 4-wide.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn matvec_q4_0_rows(
    blocks: &[u8],
    blocks_per_row: usize,
    row_start: usize,
    x: &[f32],
    out_slice: &mut [f32],
) {
    use core::arch::wasm32::*;
    let mask_lo = u8x16_splat(0x0F);
    let bias8 = i32x4_splat(8);

    for (local_r, out_val) in out_slice.iter_mut().enumerate() {
        let r = row_start + local_r;
        let mut row_acc = f32x4_splat(0.0);
        let row_block_base = r * blocks_per_row;
        for b in 0..blocks_per_row {
            let ob = (row_block_base + b) * Q4_0_BLOCK_BYTES;
            let scale = f32::from_le_bytes([
                blocks[ob],
                blocks[ob + 1],
                blocks[ob + 2],
                blocks[ob + 3],
            ]);
            let col_base = b * Q4_0_BLOCK_SIZE;
            // SAFETY: caller guarantees x.len() >= blocks_per_row * 32 and blocks has full rows.
            unsafe {
                let xp = x.as_ptr().add(col_base);
                let qv = v128_load(blocks.as_ptr().add(ob + 4) as *const v128);
                let lo_u8 = v128_and(qv, mask_lo);
                let hi_u8 = u8x16_shr(qv, 4);

                let lo_u16_0 = u16x8_extend_low_u8x16(lo_u8);
                let lo_u16_1 = u16x8_extend_high_u8x16(lo_u8);
                let hi_u16_0 = u16x8_extend_low_u8x16(hi_u8);
                let hi_u16_1 = u16x8_extend_high_u8x16(hi_u8);

                let q_lo0 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(lo_u16_0), bias8));
                let q_lo1 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(lo_u16_0), bias8));
                let q_lo2 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(lo_u16_1), bias8));
                let q_lo3 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(lo_u16_1), bias8));

                let q_hi0 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(hi_u16_0), bias8));
                let q_hi1 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(hi_u16_0), bias8));
                let q_hi2 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(hi_u16_1), bias8));
                let q_hi3 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(hi_u16_1), bias8));

                let mut b_acc = f32x4_mul(q_lo0, v128_load(xp as *const v128));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_lo1, v128_load(xp.add(4) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_lo2, v128_load(xp.add(8) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_lo3, v128_load(xp.add(12) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_hi0, v128_load(xp.add(16) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_hi1, v128_load(xp.add(20) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_hi2, v128_load(xp.add(24) as *const v128)));
                b_acc = f32x4_add(b_acc, f32x4_mul(q_hi3, v128_load(xp.add(28) as *const v128)));

                row_acc = f32x4_add(row_acc, f32x4_mul(b_acc, f32x4_splat(scale)));
            }
        }
        *out_val = f32x4_extract_lane::<0>(row_acc)
            + f32x4_extract_lane::<1>(row_acc)
            + f32x4_extract_lane::<2>(row_acc)
            + f32x4_extract_lane::<3>(row_acc);
    }
}

/// Persistent zero-allocation worker pool eliminating per-matvec OS thread creation overhead
/// (~196 matvecs/token × 8 cores previously spawned ~1,568 threads per token).
#[cfg(not(target_arch = "wasm32"))]
mod thread_pool {
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    struct Job {
        func: fn(*const (), usize, usize),
        ctx: *const (),
        total_rows: usize,
        n_shards: usize,
    }
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    struct Shared {
        gen: AtomicUsize,
        done: AtomicUsize,
        sleeping: AtomicUsize,
        job_ptr: AtomicPtr<Job>,
        wake_lock: Mutex<()>,
        wake_cv: Condvar,
    }

    pub struct MatvecPool {
        call_guard: Mutex<()>,
        n_threads: usize,
        shared: Arc<Shared>,
    }

    impl MatvecPool {
        pub fn global() -> &'static Self {
            static POOL: OnceLock<MatvecPool> = OnceLock::new();
            POOL.get_or_init(|| {
                let env_threads = std::env::var("PINOT_THREADS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok());
                let n_threads = env_threads
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(4)
                    })
                    .clamp(1, 16);
                let shared = Arc::new(Shared {
                    gen: AtomicUsize::new(0),
                    done: AtomicUsize::new(0),
                    sleeping: AtomicUsize::new(0),
                    job_ptr: AtomicPtr::new(std::ptr::null_mut()),
                    wake_lock: Mutex::new(()),
                    wake_cv: Condvar::new(),
                });
                for tid in 1..n_threads {
                    let sh = shared.clone();
                    let _ = std::thread::Builder::new()
                        .name(format!("pinot-cpu-{tid}"))
                        .spawn(move || worker_loop(tid, sh));
                }
                MatvecPool {
                    call_guard: Mutex::new(()),
                    n_threads,
                    shared,
                }
            })
        }

        #[inline]
        pub fn parallel_rows<F: Fn(usize, usize) + Sync>(&self, total_rows: usize, f: F) {
            if self.n_threads <= 1 || total_rows < 64 {
                f(0, total_rows);
                return;
            }
            let _guard = self.call_guard.lock().unwrap();
            let n_shards = self.n_threads.min(total_rows / 16).max(1);
            if n_shards <= 1 {
                f(0, total_rows);
                return;
            }
            fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
                let f = unsafe { &*(ctx as *const F) };
                f(start, end);
            }
            let mut job = Job {
                func: trampoline::<F>,
                ctx: (&f as *const F) as *const (),
                total_rows,
                n_shards,
            };
            self.shared.done.store(0, Ordering::Release);
            self.shared
                .job_ptr
                .store(&mut job as *mut Job, Ordering::Release);
            self.shared.gen.fetch_add(1, Ordering::SeqCst);
            if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
                let _g = self.shared.wake_lock.lock().unwrap();
                self.shared.wake_cv.notify_all();
            }

            // Caller executes shard 0 directly so all N cores stay saturated
            let chunk = total_rows.div_ceil(n_shards);
            let end0 = chunk.min(total_rows);
            if end0 > 0 {
                f(0, end0);
            }

            // Wait for the (n_threads - 1) background workers to finish this generation
            let expected = self.n_threads - 1;
            while self.shared.done.load(Ordering::Acquire) < expected {
                std::hint::spin_loop();
            }
            self.shared
                .job_ptr
                .store(std::ptr::null_mut(), Ordering::Release);
        }
    }

    fn worker_loop(tid: usize, sh: Arc<Shared>) {
        let mut last_gen = 0usize;
        loop {
            // Brief spin for sub-microsecond latency between consecutive transformer layers
            let mut cur_gen = sh.gen.load(Ordering::Acquire);
            if cur_gen <= last_gen {
                for _ in 0..8000 {
                    std::hint::spin_loop();
                    cur_gen = sh.gen.load(Ordering::Acquire);
                    if cur_gen > last_gen {
                        break;
                    }
                }
            }
            if cur_gen <= last_gen {
                let mut g = sh.wake_lock.lock().unwrap();
                sh.sleeping.fetch_add(1, Ordering::SeqCst);
                while {
                    cur_gen = sh.gen.load(Ordering::SeqCst);
                    cur_gen <= last_gen
                } {
                    g = sh.wake_cv.wait(g).unwrap();
                }
                sh.sleeping.fetch_sub(1, Ordering::SeqCst);
            }
            last_gen = cur_gen;

            let jptr = sh.job_ptr.load(Ordering::Acquire);
            if !jptr.is_null() {
                let job = unsafe { &*jptr };
                if tid < job.n_shards {
                    let chunk = job.total_rows.div_ceil(job.n_shards);
                    let start = (tid * chunk).min(job.total_rows);
                    let end = (start + chunk).min(job.total_rows);
                    if start < end {
                        (job.func)(job.ctx, start, end);
                    }
                }
            }
            sh.done.fetch_add(1, Ordering::Release);
        }
    }
}

/// Fused Q4_0 dequantize + matrix-vector dot product on packed 20-byte blocks.
///
/// Uses persistent worker threads + ARM64 NEON FMA (native) or SIMD128 (`wasm32`).
pub fn matvec_q4_0_cpu(blocks: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    if cols % Q4_0_BLOCK_SIZE == 0 {
        let blocks_per_row = cols / Q4_0_BLOCK_SIZE;
        #[cfg(not(target_arch = "wasm32"))]
        if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
            let out_ptr = out.as_mut_ptr() as usize;
            thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
                // SAFETY: disjoint row ranges `[r_start..r_end)` within `out[..rows]`.
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(r_start),
                        r_end - r_start,
                    )
                };
                matvec_q4_0_rows(blocks, blocks_per_row, r_start, x, out_slice);
            });
            return;
        }
        matvec_q4_0_rows(blocks, blocks_per_row, 0, x, &mut out[..rows]);
    } else if let Ok(flat) = dequantize_q4_0_to_f32(blocks, rows * cols) {
        matvec_f32_cpu(&flat, rows, cols, x, out);
    }
}

/// Batched Q4_0 matrix-matrix product (`outs[t * rows + r] = dot(W[r], xs[t])`) for fast prefill.
/// Processes `batch` prompt tokens per weight scan across all persistent CPU worker threads.
pub fn matmul_q4_0_batch_cpu(
    blocks: &[u8],
    rows: usize,
    cols: usize,
    xs: &[f32],
    batch: usize,
    outs: &mut [f32],
) {
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_q4_0_cpu(blocks, rows, cols, &xs[..cols], &mut outs[..rows]);
        return;
    }
    if cols % Q4_0_BLOCK_SIZE == 0 {
        let blocks_per_row = cols / Q4_0_BLOCK_SIZE;
        let out_addr = outs.as_mut_ptr() as usize;
        #[cfg(not(target_arch = "wasm32"))]
        if rows >= 64 && rows.saturating_mul(cols) >= 65_536 {
            thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
                matmul_q4_0_rows_batch(
                    blocks,
                    blocks_per_row,
                    r_start,
                    r_end - r_start,
                    xs,
                    cols,
                    batch,
                    out_addr as *mut f32,
                    rows,
                );
            });
            return;
        }
        matmul_q4_0_rows_batch(
            blocks,
            blocks_per_row,
            0,
            rows,
            xs,
            cols,
            batch,
            out_addr as *mut f32,
            rows,
        );
    } else {
        for t in 0..batch {
            matvec_q4_0_cpu(
                blocks,
                rows,
                cols,
                &xs[t * cols..(t + 1) * cols],
                &mut outs[t * rows..(t + 1) * rows],
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_f16_f32_row(row: &[u16], x: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let cols = row.len();
    let mut c = 0usize;
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        while c + 8 <= cols {
            let h8 = vld1q_u16(rp.add(c));
            let f0: float32x4_t;
            let f1: float32x4_t;
            core::arch::asm!(
                "fcvtl {f0:v}.4s, {h:v}.4h",
                "fcvtl2 {f1:v}.4s, {h:v}.8h",
                h = in(vreg) h8,
                f0 = out(vreg) f0,
                f1 = lateout(vreg) f1,
                options(pure, nomem, nostack),
            );
            acc0 = vfmaq_f32(acc0, f0, vld1q_f32(xp.add(c)));
            acc1 = vfmaq_f32(acc1, f1, vld1q_f32(xp.add(c + 4)));
            c += 8;
        }
        let mut acc = vaddvq_f32(vaddq_f32(acc0, acc1));
        while c < cols {
            acc += f16_to_f32(*rp.add(c)) * *xp.add(c);
            c += 1;
        }
        acc
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0_f32; 65536];
        for i in 0..65536 {
            v[i] = f16_to_f32(i as u16);
        }
        v.into_boxed_slice().try_into().unwrap()
    })
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_f16_f32_row(row: &[u16], x: &[f32]) -> f32 {
    let lut = f16_lut();
    let cols = row.len();
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    let mut acc2 = 0.0_f32;
    let mut acc3 = 0.0_f32;
    let mut c = 0usize;
    while c + 4 <= cols {
        acc0 += lut[row[c] as usize] * x[c];
        acc1 += lut[row[c + 1] as usize] * x[c + 1];
        acc2 += lut[row[c + 2] as usize] * x[c + 2];
        acc3 += lut[row[c + 3] as usize] * x[c + 3];
        c += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while c < cols {
        acc += lut[row[c] as usize] * x[c];
        c += 1;
    }
    acc
}

/// Multi-threaded F16 matrix-vector product (for lossless F16 tied embeddings / LM head).
/// Uses hardware ARM64 NEON `fcvtl`/`vfmaq_f32` (8 F16/iter) or 64K LUT fallback on x86_64/wasm32.
pub fn matvec_f16_cpu(data: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let run_range = |r_start: usize, out_slice: &mut [f32]| {
        for (i, dst) in out_slice.iter_mut().enumerate() {
            let row = &data[(r_start + i) * cols..(r_start + i + 1) * cols];
            *dst = dot_f16_f32_row(row, x);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
        let out_ptr = out.as_mut_ptr() as usize;
        thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut(
                    (out_ptr as *mut f32).add(r_start),
                    r_end - r_start,
                )
            };
            run_range(r_start, out_slice);
        });
        return;
    }
    run_range(0, &mut out[..rows]);
}

/// Multi-threaded F32 matrix-vector product.
pub fn matvec_f32_cpu(data: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let run_range = |r_start: usize, out_slice: &mut [f32]| {
        for (i, dst) in out_slice.iter_mut().enumerate() {
            let row = &data[(r_start + i) * cols..(r_start + i + 1) * cols];
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            *dst = acc;
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 64 && rows.saturating_mul(cols) >= 131_072 {
        let out_ptr = out.as_mut_ptr() as usize;
        thread_pool::MatvecPool::global().parallel_rows(rows, |r_start, r_end| {
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut(
                    (out_ptr as *mut f32).add(r_start),
                    r_end - r_start,
                )
            };
            run_range(r_start, out_slice);
        });
        return;
    }
    run_range(0, &mut out[..rows]);
}

/// Multi-threaded batched F32 matrix-matrix product.
pub fn matmul_f32_batch_cpu(
    data: &[f32],
    rows: usize,
    cols: usize,
    xs: &[f32],
    batch: usize,
    outs: &mut [f32],
) {
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_f32_cpu(data, rows, cols, &xs[..cols], &mut outs[..rows]);
        return;
    }
    let out_addr = outs.as_mut_ptr() as usize;
    let run_rows = |r_start: usize, r_end: usize| {
        let out_ptr = out_addr as *mut f32;
        for r in r_start..r_end {
            let row = &data[r * cols..(r + 1) * cols];
            for t in 0..batch {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    acc += row[c] * x[c];
                }
                unsafe {
                    *out_ptr.add(t * rows + r) = acc;
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 64 && rows.saturating_mul(cols) >= 65_536 {
        thread_pool::MatvecPool::global().parallel_rows(rows, run_rows);
        return;
    }
    run_rows(0, rows);
}

/// Multi-threaded batched F16 matrix-matrix product.
pub fn matmul_f16_batch_cpu(
    data: &[u16],
    rows: usize,
    cols: usize,
    xs: &[f32],
    batch: usize,
    outs: &mut [f32],
) {
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_f16_cpu(data, rows, cols, &xs[..cols], &mut outs[..rows]);
        return;
    }
    let out_addr = outs.as_mut_ptr() as usize;
    let run_rows = |r_start: usize, r_end: usize| {
        let out_ptr = out_addr as *mut f32;
        for r in r_start..r_end {
            let row = &data[r * cols..(r + 1) * cols];
            for t in 0..batch {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    acc += f16_to_f32(row[c]) * x[c];
                }
                unsafe {
                    *out_ptr.add(t * rows + r) = acc;
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 64 && rows.saturating_mul(cols) >= 65_536 {
        thread_pool::MatvecPool::global().parallel_rows(rows, run_rows);
        return;
    }
    run_rows(0, rows);
}

/// Resolves the default Cellar directory (`SOLID_CELLAR_DIR` or `~/.solid/cellar`).
pub fn default_cellar_dir() -> std::path::PathBuf {
    std::env::var("SOLID_CELLAR_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join(".solid").join("cellar"))
        })
        .unwrap_or_else(|| std::path::PathBuf::from(".solid-cellar"))
}

#[cfg(test)]
mod q2_g64_tests {
    use super::*;

    #[test]
    fn f32_f16_roundtrip_and_q2_g64_mse_and_matvec() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.125, -0.00390625, 1e-5, 42.5, 65504.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            let tol = v.abs() * 1e-3 + 2e-6;
            assert!((back - v).abs() <= tol, "f16 mismatch for {v}: got {back} (0x{h:04x})");
        }

        // Pseudo-Gaussian weights across 64 rows x 128 cols
        let rows = 64usize;
        let cols = 128usize;
        let mut w = vec![0.0f32; rows * cols];
        for (i, dst) in w.iter_mut().enumerate() {
            // Sum of 4 uniform LCG draws ~ Gaussian
            let mut s = 0.0f32;
            let mut st = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for _ in 0..4 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                s += u;
            }
            *dst = s * 0.08;
        }
        let q4 = quantize_f32_to_q4_0(&w);
        let q2 = quantize_f32_to_q2_g64(&w);
        assert_eq!(q2.len() * 2, q4.len(), "Q2_G64 must be exact 2.00x smaller than Q4_0");

        let w_deq = dequantize_q2_g64_to_f32(&q2, w.len()).unwrap();
        let dot_ww: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let dot_dd: f64 = w_deq.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let dot_wd: f64 = w.iter().zip(&w_deq).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let cosine = dot_wd / (dot_ww.sqrt() * dot_dd.sqrt());
        assert!(cosine > 0.935, "Q2_G64 MSE-opt cosine too low: {cosine:.4}");

        let x: Vec<f32> = (0..cols).map(|c| ((c * 17) % 31) as f32 * 0.05 - 0.7).collect();
        let mut y_q2 = vec![0.0f32; rows];
        let mut y_ref = vec![0.0f32; rows];
        matvec_q2_g64_cpu(&q2, rows, cols, &x, &mut y_q2);
        matvec_f32_cpu(&w_deq, rows, cols, &x, &mut y_ref);
        let max_err = y_q2
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "matvec_q2_g64_cpu error {max_err} >= 1e-4");

        // Verify Q3_G64 (28B/64 weights = 0.70x Q4_0, cosine > 0.985, exact CPU matvec parity!)
        let q3 = quantize_f32_to_q3_g64(&w);
        assert_eq!(q3.len() * 10, q4.len() * 7, "Q3_G64 must be exact 0.70x of Q4_0");
        let w_deq3 = dequantize_q3_g64_to_f32(&q3, w.len()).unwrap();
        let dot_dd3: f64 = w_deq3.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let dot_wd3: f64 = w.iter().zip(&w_deq3).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let cosine3 = dot_wd3 / (dot_ww.sqrt() * dot_dd3.sqrt());
        assert!(cosine3 > 0.985, "Q3_G64 MSE-opt cosine too low: {cosine3:.4}");

        let mut y_q3 = vec![0.0f32; rows];
        let mut y_ref3 = vec![0.0f32; rows];
        matvec_q3_g64_cpu(&q3, rows, cols, &x, &mut y_q3);
        matvec_f32_cpu(&w_deq3, rows, cols, &x, &mut y_ref3);
        let max_err3 = y_q3
            .iter()
            .zip(&y_ref3)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err3 < 1e-4, "matvec_q3_g64_cpu error {max_err3} >= 1e-4");
    }

    #[test]
    fn pbp4_g64_progressive_bitplane_precision_roundtrip_and_monotonic_mse() {
        let rows = 64usize;
        let cols = 128usize;
        let mut w = vec![0.0f32; rows * cols];
        for (i, dst) in w.iter_mut().enumerate() {
            let mut s = 0.0f32;
            let mut st = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for _ in 0..4 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                s += u;
            }
            *dst = s * 0.08;
        }
        let q4 = quantize_f32_to_q4_0(&w);
        let planes = quantize_f32_to_pbp4_g64_weighted(&w, cols, None, [0.45, 0.40, 0.15], 0.90, 0.96);
        assert_eq!(planes.base_q2.len() * 2, q4.len(), "PBP4 base_q2 must be 0.50x of Q4_0");
        assert_eq!((planes.base_q2.len() + planes.delta_q3.len()) * 10, q4.len() * 7, "PBP4 Q3 must be 0.70x of Q4_0");
        assert_eq!((planes.base_q2.len() + planes.delta_q3.len() + planes.delta_q4.len()) * 10, q4.len() * 9, "PBP4 Q4 must be 0.90x of Q4_0");

        let w2 = dequantize_pbp4_g64_to_f32(&planes.base_q2, None, None, 2, planes.gamma_q2, planes.gamma_q3, w.len()).unwrap();
        let w3 = dequantize_pbp4_g64_to_f32(&planes.base_q2, Some(&planes.delta_q3), None, 3, planes.gamma_q2, planes.gamma_q3, w.len()).unwrap();
        let w4 = dequantize_pbp4_g64_to_f32(&planes.base_q2, Some(&planes.delta_q3), Some(&planes.delta_q4), 4, planes.gamma_q2, planes.gamma_q3, w.len()).unwrap();

        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64
        };
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let ww: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum();
            let dd: f64 = b.iter().map(|&v| (v as f64).powi(2)).sum();
            let wd: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
            wd / (ww.sqrt() * dd.sqrt())
        };
        let (m2, m3, m4) = (mse(&w, &w2), mse(&w, &w3), mse(&w, &w4));
        assert!(m4 < m3 && m3 < m2, "PBP4 MSE must strictly decrease with bit-planes: m2={m2} m3={m3} m4={m4}");
        assert!(cos(&w, &w2) > 0.925, "PBP4 Q2 cosine too low: {:.4}", cos(&w, &w2));
        assert!(cos(&w, &w3) > 0.980, "PBP4 Q3 cosine too low: {:.4}", cos(&w, &w3));
        assert!(cos(&w, &w4) > 0.995, "PBP4 Q4 cosine too low: {:.4}", cos(&w, &w4));
    }
}
