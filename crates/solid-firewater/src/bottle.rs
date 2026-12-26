//! `FIRE01` binary bottle format, provisional Firewater model tiers (100M / 500M / 1.5B),
//! SHA-256 verification, and 4-bit `Q4_0` quantization for **Pinot Firewater**.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use solid_pinot_core::{
    default_cellar_dir, dequantize_q4_0_to_f32, quantize_f32_to_q4_0, PinotTokenizer,
    PinotTokenizerData, Quantization, QuantizeReport, TensorEntry, TensorStorageDtype,
    DEFAULT_VINTAGE, FIREWATER_CURRENT_VERSION,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// 8-byte magic header for `.firewater` / `.pinot` Firewater bottles.
pub const FIREWATER_MAGIC: &[u8; 8] = b"FIRE01\0\0";

/// Provisional Pinot Firewater model sizes (100M, 500M, 1.5B).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FirewaterSize {
    M100,
    M500,
    M1500,
}

impl FirewaterSize {
    /// Default production Firewater decision engine (`500M` hardened tier).
    ///
    /// `firewater-100m` remains available as an optional lightweight browser/edge tier, but
    /// `firewater-500m` is the default due to substantially stronger prompt-injection resilience
    /// and negation/nuance calibration for security-sensitive decisions.
    pub const DEFAULT: Self = Self::M500;

    pub const ALL: [FirewaterSize; 3] = [
        FirewaterSize::M500,
        FirewaterSize::M100,
        FirewaterSize::M1500,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::M100 => "firewater-100m",
            Self::M500 => "firewater-500m",
            Self::M1500 => "firewater-1.5b",
        }
    }

    pub fn wit_name(self) -> &'static str {
        match self {
            Self::M100 => "m100",
            Self::M500 => "m500",
            Self::M1500 => "m1500",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::M100 => "Pinot Firewater 100M",
            Self::M500 => "Pinot Firewater 500M",
            Self::M1500 => "Pinot Firewater 1.5B",
        }
    }

    pub fn params_millions(self) -> u32 {
        match self {
            Self::M100 => 100,
            Self::M500 => 500,
            Self::M1500 => 1500,
        }
    }

    pub fn approx_q4_mb(self) -> u32 {
        match self {
            Self::M100 => 50,
            Self::M500 => 250,
            Self::M1500 => 750,
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "firewater-100m" | "firewater-moscato" | "100m" => Some(Self::M100),
            "firewater" | "firewater-500m" | "firewater-riesling" | "500m" => Some(Self::M500),
            "firewater-1.5b" | "firewater-1500m" | "firewater-merlot" | "1.5b" => {
                Some(Self::M1500)
            }
            _ => None,
        }
    }
}

/// Parsed Firewater bottle identifier (e.g. `firewater-500m:2026-q4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirewaterSpec {
    pub size: FirewaterSize,
    pub vintage: String,
    pub quantization: Quantization,
}

impl FirewaterSpec {
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        let trimmed = trimmed
            .strip_prefix("pinot/")
            .or_else(|| trimmed.strip_prefix("pinot:"))
            .or_else(|| trimmed.strip_prefix("pinot/"))
            .or_else(|| trimmed.strip_prefix("pinot:"))
            .unwrap_or(trimmed);
        let (name_part, tag_part) = match trimmed.split_once(':') {
            Some((n, t)) => (n, Some(t)),
            None => (trimmed, None),
        };
        let size = FirewaterSize::from_slug(name_part).ok_or_else(|| {
            anyhow!(
                "unknown Firewater variant '{input}' (expected firewater, firewater-100m, firewater-500m, or firewater-1.5b)"
            )
        })?;
        let (vintage, quantization) = match tag_part {
            None | Some("") => (DEFAULT_VINTAGE.to_string(), Quantization::Q4_0),
            Some(tag) => {
                if let Some(v) = tag.strip_suffix("-q4").or_else(|| tag.strip_suffix("-q4_0")) {
                    (
                        if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(),
                        Quantization::Q4_0,
                    )
                } else if let Some(v) = tag.strip_suffix("-f32") {
                    (
                        if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(),
                        Quantization::F32,
                    )
                } else if let Some(v) = tag.strip_suffix("-f16") {
                    (
                        if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(),
                        Quantization::F16,
                    )
                } else {
                    (tag.to_string(), Quantization::Q4_0)
                }
            }
        };
        Ok(Self {
            size,
            vintage,
            quantization,
        })
    }

    pub fn canonical_id(&self) -> String {
        format!(
            "{}:{}-{}",
            self.size.slug(),
            self.vintage,
            self.quantization.suffix()
        )
    }

    pub fn filename(&self) -> String {
        format!("{}.firewater", self.canonical_id().replace(':', "__"))
    }
}

/// Metadata matching `solid:pinot/firewater.firewater-info`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FirewaterInfo {
    pub id: String,
    pub size: FirewaterSize,
    pub vintage: String,
    /// Semantic model version (`major.minor.patch`, e.g. `"0.3.0"` for Pinot Firewater v0.3.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub params_millions: u32,
    pub approx_q4_mb: u32,
    pub quantization: Quantization,
    pub max_context_tokens: u32,
    pub calibration_temperature: f32,
    pub sha256: String,
}

impl FirewaterInfo {
    /// Human-readable semantic version string (e.g. `"v0.3.0"`).
    pub fn display_version(&self) -> String {
        match self.version.as_deref() {
            Some(v) if !v.trim().is_empty() => {
                let t = v.trim();
                if t.starts_with('v') {
                    t.to_string()
                } else {
                    format!("v{t}")
                }
            }
            _ => "v0.2.0".to_string(),
        }
    }
}

/// Non-autoregressive Encoder + Question-Conditioned Cross-Attention architecture parameters.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FirewaterArchConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    /// Number of shared bidirectional context encoder layers (runs ONCE per request).
    pub n_enc_layers: usize,
    /// Number of question-conditioned cross-attention layers (runs per proposition over shared state K/V).
    pub n_cross_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_context_tokens: usize,
    pub max_question_tokens: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Post-hoc Platt / temperature scaling parameter applied to logits before sigmoid/softmax.
    pub calibration_temperature: f32,
    #[serde(default)]
    pub head_dim_override: Option<usize>,
    #[serde(default)]
    pub rope_half_split: bool,
    /// When true, contextualizes proposition tokens with the shared bidirectional encoder
    /// before cross-attention (captures negation, comparisons, and multi-clause logic).
    #[serde(default)]
    pub contextual_question_encoder: bool,
    /// When true, uses prefix-cached shared-state causal layers: `encode_state` caches `(K, V)`
    /// across all `n_enc_layers` ONCE per request, and each proposition independently attends
    /// into that shared state KV cache at every layer before the F32 scalar scoring head.
    #[serde(default)]
    pub shared_kv_prefix: bool,
    /// Prompt framing version:
    /// - `0`: legacy v2 framing (`canonical_json` + `\nProposition: ...\nTrue?`)
    /// - `1`: v3 hardened untrusted-data framing isolating `context`/`state` from directives
    #[serde(default)]
    pub prompt_version: u8,
    /// Optional additive Platt calibration bias applied prior to dividing by
    /// `calibration_temperature`: `cal_logit = (raw_logit + calibration_bias) / tau`.
    #[serde(default)]
    pub calibration_bias: f32,
}

impl FirewaterArchConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim_override.unwrap_or(self.dim / self.n_heads)
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim()
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    /// Compact prototype dimensions (multiples of Q4_0 block size 32) for fast local verification & CI.
    pub fn prototype_for(size: FirewaterSize, vocab_size: usize) -> Self {
        let (dim, hidden_dim, n_enc, n_cross, max_ctx) = match size {
            FirewaterSize::M100 => (64, 128, 2, 1, 512),
            FirewaterSize::M500 => (96, 192, 2, 2, 1024),
            FirewaterSize::M1500 => (128, 256, 3, 2, 2048),
        };
        Self {
            vocab_size,
            dim,
            hidden_dim,
            n_enc_layers: n_enc,
            n_cross_layers: n_cross,
            n_heads: 4,
            n_kv_heads: 2,
            max_context_tokens: max_ctx,
            max_question_tokens: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            calibration_temperature: 1.0,
            head_dim_override: None,
            rope_half_split: false,
            contextual_question_encoder: false,
            shared_kv_prefix: false,
            prompt_version: 0,
            calibration_bias: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewaterHeader {
    pub info: FirewaterInfo,
    pub arch: FirewaterArchConfig,
    pub tokenizer: PinotTokenizerData,
    pub tensors: Vec<TensorEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grexie_signature: Option<solid_pinot_core::GrexieBottleSignature>,
}

/// Verified `FIRE01` binary Firewater bottle containing encoder, cross-attention, and scalar head weights.
#[derive(Debug, Clone)]
pub struct FirewaterBottle {
    pub header: FirewaterHeader,
    pub payload: Vec<u8>,
    pub sha256_hex: String,
    tensor_index: HashMap<String, usize>,
}

impl FirewaterBottle {
    pub fn build(
        mut info: FirewaterInfo,
        arch: FirewaterArchConfig,
        tokenizer: PinotTokenizerData,
        tensors: Vec<(String, Vec<usize>, TensorStorageDtype, Vec<u8>)>,
    ) -> Self {
        let mut entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        let mut tensor_index = HashMap::with_capacity(tensors.len());

        for (idx, (name, shape, dtype, data)) in tensors.into_iter().enumerate() {
            while payload.len() % 16 != 0 {
                payload.push(0);
            }
            let offset = payload.len();
            let byte_len = data.len();
            payload.extend_from_slice(&data);
            tensor_index.insert(name.clone(), idx);
            entries.push(TensorEntry {
                name,
                shape,
                dtype,
                offset,
                byte_len,
            });
        }

        info.max_context_tokens = arch.max_context_tokens as u32;
        info.calibration_temperature = arch.calibration_temperature;
        info.sha256.clear();

        let header = FirewaterHeader {
            info,
            arch,
            tokenizer,
            tensors: entries,
            grexie_signature: None,
        };
        let mut bottle = Self {
            header,
            payload,
            sha256_hex: String::new(),
            tensor_index,
        };
        let encoded = bottle.to_bytes().expect("firewater serialization");
        let sha_hex = hex::encode(&encoded[encoded.len() - 32..]);
        bottle.sha256_hex = sha_hex.clone();
        bottle.header.info.sha256 = sha_hex;
        bottle
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut h = self.header.clone();
        h.info.sha256.clear();
        let header_json = serde_json::to_vec(&h)?;
        let mut out = Vec::with_capacity(8 + 4 + header_json.len() + self.payload.len() + 32);
        out.extend_from_slice(FIREWATER_MAGIC);
        out.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&self.payload);
        let digest: [u8; 32] = Sha256::digest(&out).into();
        out.extend_from_slice(&digest);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8 + 4 + 32 {
            bail!("Firewater bottle too small ({} bytes)", raw.len());
        }
        if &raw[..8] != FIREWATER_MAGIC {
            bail!("invalid Firewater bottle magic (expected FIRE01)");
        }
        let body = &raw[..raw.len() - 32];
        let trailer = &raw[raw.len() - 32..];
        let actual: [u8; 32] = Sha256::digest(body).into();
        if actual != trailer {
            bail!(
                "Firewater bottle SHA-256 mismatch: expected {}, got {}",
                hex::encode(trailer),
                hex::encode(actual)
            );
        }
        let header_len = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        if 12 + header_len > body.len() {
            bail!("corrupt Firewater bottle header length");
        }
        let mut header: FirewaterHeader = serde_json::from_slice(&body[12..12 + header_len])
            .context("invalid Firewater bottle header JSON")?;
        let payload = body[12 + header_len..].to_vec();

        let mut tensor_index = HashMap::with_capacity(header.tensors.len());
        for (idx, t) in header.tensors.iter().enumerate() {
            let end = t
                .offset
                .checked_add(t.byte_len)
                .ok_or_else(|| anyhow!("tensor '{}' offset overflow", t.name))?;
            if end > payload.len() {
                bail!("tensor '{}' out of bounds", t.name);
            }
            tensor_index.insert(t.name.clone(), idx);
        }

        let sha256_hex = hex::encode(actual);
        header.info.sha256 = sha256_hex.clone();
        Ok(Self {
            header,
            payload,
            sha256_hex,
            tensor_index,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8])> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in Firewater bottle"))?;
        let entry = &self.header.tensors[idx];
        Ok((entry, &self.payload[entry.offset..entry.offset + entry.byte_len]))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (entry, bytes) = self.tensor(name)?;
        match entry.dtype {
            TensorStorageDtype::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            TensorStorageDtype::F16 => solid_pinot_core::dequantize_f16_to_f32(bytes),
            TensorStorageDtype::Q4_0 => {
                let total: usize = entry.shape.iter().product();
                dequantize_q4_0_to_f32(bytes, total)
            }
        }
    }

    /// Updates post-hoc Platt/temperature calibration scalar and re-hashes the bottle.
    pub fn with_calibration_temperature(&self, temperature: f32) -> Self {
        let mut arch = self.header.arch.clone();
        arch.calibration_temperature = temperature.max(1e-4);
        let mut tensors = Vec::with_capacity(self.header.tensors.len());
        for t in &self.header.tensors {
            tensors.push((
                t.name.clone(),
                t.shape.clone(),
                t.dtype,
                self.payload[t.offset..t.offset + t.byte_len].to_vec(),
            ));
        }
        Self::build(
            self.header.info.clone(),
            arch,
            self.header.tokenizer.clone(),
            tensors,
        )
    }
}

/// Quantizes all 2D weight matrices in a Firewater bottle to 4-bit `Q4_0`, keeping 1D norms
/// and the scalar discriminative scoring head in `F32` for calibration accuracy.
pub fn quantize_firewater_to_q4_0(
    bottle: &FirewaterBottle,
) -> Result<(FirewaterBottle, QuantizeReport)> {
    let orig_bytes = bottle.to_bytes()?.len();
    let mut new_tensors = Vec::with_capacity(bottle.header.tensors.len());
    let mut max_rms_error = 0.0_f64;
    let mut quantized_count = 0usize;

    for entry in &bottle.header.tensors {
        let slice = &bottle.payload[entry.offset..entry.offset + entry.byte_len];
        let is_matrix = entry.shape.len() >= 2;
        if is_matrix && entry.dtype == TensorStorageDtype::F32 {
            let vals: Vec<f32> = slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let q_bytes = quantize_f32_to_q4_0(&vals);
            let deq = dequantize_q4_0_to_f32(&q_bytes, vals.len())?;
            let mse: f64 = vals
                .iter()
                .zip(deq.iter())
                .map(|(&a, &b)| {
                    let d = (a - b) as f64;
                    d * d
                })
                .sum::<f64>()
                / (vals.len().max(1) as f64);
            let rms = mse.sqrt();
            if rms > max_rms_error {
                max_rms_error = rms;
            }
            quantized_count += 1;
            new_tensors.push((
                entry.name.clone(),
                entry.shape.clone(),
                TensorStorageDtype::Q4_0,
                q_bytes,
            ));
        } else {
            new_tensors.push((
                entry.name.clone(),
                entry.shape.clone(),
                entry.dtype,
                slice.to_vec(),
            ));
        }
    }

    let mut new_info = bottle.header.info.clone();
    new_info.quantization = Quantization::Q4_0;
    if let Ok(mut spec) = FirewaterSpec::parse(&new_info.id) {
        spec.quantization = Quantization::Q4_0;
        new_info.id = spec.canonical_id();
    }
    let q_bottle = FirewaterBottle::build(
        new_info,
        bottle.header.arch.clone(),
        bottle.header.tokenizer.clone(),
        new_tensors,
    );
    let q_len = q_bottle.to_bytes()?.len();
    let report = QuantizeReport {
        source_id: bottle.header.info.id.clone(),
        target_id: q_bottle.header.info.id.clone(),
        original_bytes: orig_bytes,
        quantized_bytes: q_len,
        compression_ratio: orig_bytes as f64 / (q_len.max(1) as f64),
        max_rms_error,
        tensors_quantized: quantized_count,
        sha256: q_bottle.sha256_hex.clone(),
    };
    Ok((q_bottle, report))
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_weight(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Builds a mathematically valid prototype Pinot Firewater bottle (Encoder + Question-Conditioned
/// Cross-Attention + Scalar Discriminative Head) in `F32` or `Q4_0` for local testing & benchmarks.
pub fn build_prototype_firewater_bottle(spec: &FirewaterSpec) -> Result<FirewaterBottle> {
    let tok_data = PinotTokenizerData::solid_default();
    let tok = PinotTokenizer::from_data(&tok_data);
    let arch = FirewaterArchConfig::prototype_for(spec.size, tok.vocab_size());

    let seed = match spec.size {
        FirewaterSize::M100 => 0x4649_5245_0100,
        FirewaterSize::M500 => 0x4649_5245_0500,
        FirewaterSize::M1500 => 0x4649_5245_1500,
    };
    let mut rng = SplitMix64(seed);
    let d = arch.dim;
    let hd = arch.hidden_dim;
    let kvd = arch.kv_dim();
    let vs = arch.vocab_size;
    let scale = (1.0 / (d as f32).sqrt()) * 0.3;

    let mut make_mat = |rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols).map(|_| rng.next_weight(scale)).collect()
    };

    let mut tensors: Vec<(String, Vec<usize>, TensorStorageDtype, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_emb".into(),
        vec![vs, d],
        TensorStorageDtype::F32,
        f32_bytes(&make_mat(vs, d)),
    ));

    // Bidirectional shared context encoder layers
    for l in 0..arch.n_enc_layers {
        let ones = vec![1.0_f32; d];
        tensors.push((format!("enc.{l}.attn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("enc.{l}.w_q"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d))));
        tensors.push((format!("enc.{l}.w_k"), vec![kvd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(kvd, d))));
        tensors.push((format!("enc.{l}.w_v"), vec![kvd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(kvd, d))));
        tensors.push((format!("enc.{l}.w_o"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d))));
        tensors.push((format!("enc.{l}.ffn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("enc.{l}.w_gate"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d))));
        tensors.push((format!("enc.{l}.w_up"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d))));
        tensors.push((format!("enc.{l}.w_down"), vec![d, hd], TensorStorageDtype::F32, f32_bytes(&make_mat(d, hd))));
    }
    tensors.push(("enc_final_norm".into(), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0_f32; d])));

    // Question-conditioned cross-attention layers (pre-projected K/V shared across all questions!)
    for l in 0..arch.n_cross_layers {
        let ones = vec![1.0_f32; d];
        tensors.push((format!("cross.{l}.q_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("cross.{l}.w_q"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d))));
        tensors.push((format!("cross.{l}.w_k"), vec![kvd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(kvd, d))));
        tensors.push((format!("cross.{l}.w_v"), vec![kvd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(kvd, d))));
        tensors.push((format!("cross.{l}.w_o"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d))));
        tensors.push((format!("cross.{l}.ffn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("cross.{l}.w_gate"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d))));
        tensors.push((format!("cross.{l}.w_up"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d))));
        tensors.push((format!("cross.{l}.w_down"), vec![d, hd], TensorStorageDtype::F32, f32_bytes(&make_mat(d, hd))));
    }

    // Scalar discriminative scoring head (kept in F32 for calibration precision!)
    tensors.push(("score_norm".into(), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0_f32; d])));
    tensors.push(("score_weight".into(), vec![d], TensorStorageDtype::F32, f32_bytes(&make_mat(1, d))));
    tensors.push(("score_bias".into(), vec![1], TensorStorageDtype::F32, f32_bytes(&[0.0_f32])));

    let f32_spec = FirewaterSpec {
        quantization: Quantization::F32,
        ..spec.clone()
    };
    let info = FirewaterInfo {
        id: f32_spec.canonical_id(),
        size: spec.size,
        vintage: spec.vintage.clone(),
        version: Some(FIREWATER_CURRENT_VERSION.to_string()),
        params_millions: spec.size.params_millions(),
        approx_q4_mb: spec.size.approx_q4_mb(),
        quantization: Quantization::F32,
        max_context_tokens: arch.max_context_tokens as u32,
        calibration_temperature: arch.calibration_temperature,
        sha256: String::new(),
    };
    let f32_bottle = FirewaterBottle::build(info, arch, tok_data, tensors);
    match spec.quantization {
        Quantization::Q4_0 => Ok(quantize_firewater_to_q4_0(&f32_bottle)?.0),
        Quantization::F32 | Quantization::F16 => Ok(f32_bottle),
    }
}

/// Returns the 3 canonical catalog entries for Pinot Firewater (100M / 500M / 1.5B).
pub fn canonical_firewater_catalog() -> Vec<FirewaterInfo> {
    FirewaterSize::ALL
        .iter()
        .map(|&size| {
            let spec = FirewaterSpec {
                size,
                vintage: DEFAULT_VINTAGE.to_string(),
                quantization: Quantization::Q4_0,
            };
            let max_ctx = match size {
                FirewaterSize::M100 => 2048,
                FirewaterSize::M500 => 4096,
                FirewaterSize::M1500 => 8192,
            };
            FirewaterInfo {
                id: spec.canonical_id(),
                size,
                vintage: spec.vintage,
                version: Some(FIREWATER_CURRENT_VERSION.to_string()),
                params_millions: size.params_millions(),
                approx_q4_mb: size.approx_q4_mb(),
                quantization: Quantization::Q4_0,
                max_context_tokens: max_ctx,
                calibration_temperature: 1.0,
                sha256: String::new(),
            }
        })
        .collect()
}

/// Local Cellar storage for `.firewater` bottles (shares `SOLID_CELLAR_DIR` / `~/.solid/cellar`).
#[derive(Debug, Clone)]
pub struct LocalFirewaterCellar {
    dir: PathBuf,
}

impl LocalFirewaterCellar {
    pub fn open_default() -> Self {
        Self {
            dir: default_cellar_dir(),
        }
    }

    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn bottle_path(&self, spec: &FirewaterSpec) -> PathBuf {
        self.dir.join(spec.filename())
    }

    pub fn store_bottle(&self, bottle: &FirewaterBottle) -> Result<(PathBuf, String)> {
        std::fs::create_dir_all(&self.dir)?;
        let spec = FirewaterSpec::parse(&bottle.header.info.id)?;
        let path = self.bottle_path(&spec);
        let bytes = bottle.to_bytes()?;
        let sha = hex::encode(&bytes[bytes.len() - 32..]);
        let tmp = path.with_extension("firewater.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &path)?;
        Ok((path, sha))
    }

    pub fn load_bottle(&self, id_or_path: &str) -> Result<FirewaterBottle> {
        let direct = Path::new(id_or_path);
        if direct.is_file() {
            let raw = std::fs::read(direct)?;
            return FirewaterBottle::from_bytes(&raw);
        }
        let spec = FirewaterSpec::parse(id_or_path)?;
        let path = self.bottle_path(&spec);
        if !path.is_file() {
            // If caller asked for generic `firewater` (defaults to 500m) and only 100m is installed, load 100m.
            if id_or_path.trim().eq_ignore_ascii_case("firewater") {
                let fallback = FirewaterSpec {
                    size: FirewaterSize::M100,
                    ..spec.clone()
                };
                let fb_path = self.bottle_path(&fallback);
                if fb_path.is_file() {
                    let raw = std::fs::read(&fb_path)?;
                    return FirewaterBottle::from_bytes(&raw);
                }
            }
            bail!(
                "Firewater bottle '{}' is not in The Cellar ({}) — run `solid pinot pull {} --proto`",
                spec.canonical_id(),
                self.dir.display(),
                id_or_path
            );
        }
        let raw = std::fs::read(&path)?;
        FirewaterBottle::from_bytes(&raw)
    }

    pub fn list_installed(&self) -> Vec<FirewaterInfo> {
        use std::io::{Read, Seek, SeekFrom};

        #[derive(Deserialize)]
        struct HeaderInfoOnly {
            info: FirewaterInfo,
        }

        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("firewater") {
                let Ok(mut f) = std::fs::File::open(&p) else {
                    continue;
                };
                let mut prefix = [0u8; 12];
                if f.read_exact(&mut prefix).is_err() {
                    continue;
                }
                if &prefix[..8] != FIREWATER_MAGIC {
                    continue;
                }
                let header_len = u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize;
                if header_len == 0 || header_len > 64 * 1024 * 1024 {
                    continue;
                }
                let mut hdr_buf = vec![0u8; header_len];
                if f.read_exact(&mut hdr_buf).is_err() {
                    continue;
                }
                if let Ok(mut parsed) = serde_json::from_slice::<HeaderInfoOnly>(&hdr_buf) {
                    let mut trailer = [0u8; 32];
                    if f.seek(SeekFrom::End(-32)).is_ok() && f.read_exact(&mut trailer).is_ok() {
                        parsed.info.sha256 = hex::encode(trailer);
                    }
                    out.push(parsed.info);
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}
