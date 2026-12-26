//! The Cellar — Pinot's 4-bottle model catalog, `PINOT01` binary bottle envelope,
//! SHA-256 verification, and symmetric 4-bit `Q4_0` block quantization.
//!
//! Canonical 4-bottle lineup:
//! - **Pinot Moscato** (`moscato`, 100M, ~50 MB Q4) — classification, routing, autocomplete
//! - **Pinot Riesling** (`riesling`, 500M, ~250 MB Q4) — browser assistants & Grexie Pages
//! - **Pinot Merlot** (`merlot`, 1.5B, ~750 MB Q4) — everyday coding (22 Solid dialects) & tool calling
//! - **Pinot Malbec** (`malbec`, 7B, ~3.5 GB Q4) — deep reasoning & local workstation development

use crate::tokenizer::PinotTokenizerData;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
pub use solid_pinot_core::{
    default_cellar_dir, dequantize_q4_0_to_f32, quantize_f32_to_q4_0, Quantization,
    QuantizeReport, TensorEntry, TensorStorageDtype, AMARONE_CURRENT_VERSION, DEFAULT_VINTAGE,
    MADEIRA_CURRENT_VERSION, MALBEC_CURRENT_VERSION, MERLOT_CURRENT_VERSION,
    MOSCATO_CURRENT_VERSION, PORT_CURRENT_VERSION, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE,
    RIESLING_CURRENT_VERSION, SHERRY_CURRENT_VERSION, SHIRAZ_CURRENT_VERSION,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// 8-byte magic header for `.pinot` bottle files.
pub const PINOT_BOTTLE_MAGIC: &[u8; 8] = b"PINOT01\0";

/// The canonical Pinot weight tiers in The Cellar (dense + sparse MoE Sommelier lineup).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BottleSize {
    Moscato,
    Riesling,
    Merlot,
    Malbec,
    Shiraz,
    Amarone,
    Port,
    Madeira,
    Sherry,
}

impl BottleSize {
    pub const ALL: [BottleSize; 9] = [
        BottleSize::Moscato,
        BottleSize::Riesling,
        BottleSize::Merlot,
        BottleSize::Malbec,
        BottleSize::Shiraz,
        BottleSize::Amarone,
        BottleSize::Port,
        BottleSize::Madeira,
        BottleSize::Sherry,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Moscato => "moscato",
            Self::Riesling => "riesling",
            Self::Merlot => "merlot",
            Self::Malbec => "malbec",
            Self::Shiraz => "shiraz",
            Self::Amarone => "amarone",
            Self::Port => "port",
            Self::Madeira => "madeira",
            Self::Sherry => "sherry",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Moscato => "Pinot Moscato",
            Self::Riesling => "Pinot Riesling",
            Self::Merlot => "Pinot Merlot",
            Self::Malbec => "Pinot Malbec",
            Self::Shiraz => "Pinot Shiraz",
            Self::Amarone => "Pinot Amarone",
            Self::Port => "Pinot Port",
            Self::Madeira => "Pinot Madeira",
            Self::Sherry => "Pinot Sherry",
        }
    }

    pub fn params_millions(self) -> u32 {
        match self {
            Self::Moscato => 100,
            Self::Riesling => 500,
            Self::Merlot => 1500,
            Self::Malbec => 7000,
            Self::Shiraz => 30500,
            Self::Amarone => 80000,
            Self::Port => 235000,
            Self::Madeira => 397000,
            Self::Sherry => 480000,
        }
    }

    pub fn approx_q4_mb(self) -> u32 {
        match self {
            Self::Moscato => 50,
            Self::Riesling => 250,
            Self::Merlot => 750,
            Self::Malbec => 3500,
            Self::Shiraz => 18500,
            Self::Amarone => 46000,
            Self::Port => 120000,
            Self::Madeira => 205000,
            Self::Sherry => 245000,
        }
    }

    pub fn character(self) -> &'static str {
        match self {
            Self::Moscato => "Light, fast classification, routing, autocomplete, structured JSON",
            Self::Riesling => "Browser assistants, Grexie Pages copilot, lightweight agents",
            Self::Merlot => "Everyday coding (22 Solid dialects), conversation, tool calling",
            Self::Malbec => "Full-bodied reasoning, multi-file development, local server",
            Self::Shiraz => "30B sparse MoE (3B active, Qwen3-30B-A3B) via Pinot Sommelier paging",
            Self::Amarone => "80B ultra-sparse hybrid MoE (3B active, Qwen3-Next-80B-A3B / Qwen3-Coder-Next)",
            Self::Port => "235B sparse MoE (22B active, Qwen3-235B-A22B) via hierarchical Sommelier",
            Self::Madeira => "397B sparse MoE (17B active, Qwen3.5-397B-A17B) deep multimodal reasoning",
            Self::Sherry => "480B sparse MoE (35B active, Qwen3-Coder-480B-A35B) autonomous coding flagship",
        }
    }

    pub fn default_version(self) -> &'static str {
        match self {
            Self::Moscato => MOSCATO_CURRENT_VERSION,
            Self::Riesling => RIESLING_CURRENT_VERSION,
            Self::Merlot => MERLOT_CURRENT_VERSION,
            Self::Malbec => MALBEC_CURRENT_VERSION,
            Self::Shiraz => SHIRAZ_CURRENT_VERSION,
            Self::Amarone => AMARONE_CURRENT_VERSION,
            Self::Port => PORT_CURRENT_VERSION,
            Self::Madeira => MADEIRA_CURRENT_VERSION,
            Self::Sherry => SHERRY_CURRENT_VERSION,
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "moscato" | "nano" => Some(Self::Moscato),
            "riesling" | "mini" => Some(Self::Riesling),
            "merlot" | "base" | "pinot" => Some(Self::Merlot),
            "malbec" | "pro" => Some(Self::Malbec),
            "shiraz" | "syrah" | "qwen3-30b-a3b" => Some(Self::Shiraz),
            "amarone" | "qwen3-next-80b-a3b" | "qwen3-coder-next" => Some(Self::Amarone),
            "port" | "qwen3-235b-a22b" => Some(Self::Port),
            "madeira" | "qwen3.5-397b-a17b" => Some(Self::Madeira),
            "sherry" | "qwen3-coder-480b-a35b" => Some(Self::Sherry),
            _ => None,
        }
    }
}

/// Optional specialization suffix on a Pinot bottle (`-code`, `-reserve`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BottleVariant {
    Code,
    Reserve,
}

impl BottleVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Reserve => "reserve",
        }
    }
}

/// Parsed bottle identifier (e.g. `merlot-code:2026-q4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BottleSpec {
    pub size: BottleSize,
    pub variant: Option<BottleVariant>,
    pub vintage: String,
    pub quantization: Quantization,
}

impl BottleSpec {
    /// Parses references like `moscato`, `merlot-code`, `malbec-reserve:2026-q4`, `riesling:2026-f32`.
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

        let (size_str, variant) = if let Some(base) = name_part.strip_suffix("-code") {
            (base, Some(BottleVariant::Code))
        } else if let Some(base) = name_part.strip_suffix("-reserve") {
            (base, Some(BottleVariant::Reserve))
        } else {
            (name_part, None)
        };

        let size = BottleSize::from_slug(size_str).ok_or_else(|| {
            anyhow!(
                "unknown Pinot bottle '{input}' (expected one of: moscato, riesling, merlot, malbec, shiraz, amarone, port, madeira, sherry; optional -code/-reserve)"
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
                } else if let Some(v) = tag.strip_suffix("-f16") {
                    (
                        if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(),
                        Quantization::F16,
                    )
                } else if let Some(v) = tag.strip_suffix("-f32") {
                    (
                        if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(),
                        Quantization::F32,
                    )
                } else if tag == "q4" || tag == "q4-0" {
                    (DEFAULT_VINTAGE.to_string(), Quantization::Q4_0)
                } else if tag == "f32" {
                    (DEFAULT_VINTAGE.to_string(), Quantization::F32)
                } else if tag == "f16" {
                    (DEFAULT_VINTAGE.to_string(), Quantization::F16)
                } else {
                    (tag.to_string(), Quantization::Q4_0)
                }
            }
        };

        Ok(Self {
            size,
            variant,
            vintage,
            quantization,
        })
    }

    /// Canonical bottle ID string, e.g. `merlot-code:2026-q4`.
    pub fn canonical_id(&self) -> String {
        let mut s = self.size.slug().to_string();
        if let Some(v) = self.variant {
            s.push('-');
            s.push_str(v.as_str());
        }
        s.push(':');
        s.push_str(&self.vintage);
        s.push('-');
        s.push_str(self.quantization.suffix());
        s
    }

    /// Safe filename for local Cellar storage (`merlot-code__2026-q4.pinot`).
    pub fn filename(&self) -> String {
        format!("{}.pinot", self.canonical_id().replace(':', "__"))
    }
}

/// Bottle metadata matching `solid:pinot/inference.bottle-info`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BottleInfo {
    pub id: String,
    pub size: BottleSize,
    pub vintage: String,
    /// Semantic model version (`major.minor.patch`, e.g. `"0.2.0"` for Merlot v0.2.0, `"0.1.0"` for Malbec v0.1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub variant: Option<String>,
    pub params_millions: u32,
    pub approx_q4_mb: u32,
    pub quantization: Quantization,
    pub vocab_size: u32,
    pub context_length: u32,
    pub sha256: String,
}

impl BottleInfo {
    /// Human-readable semantic version string (e.g. `"v0.2.0"`).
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
            _ => format!("v{}", self.size.default_version()),
        }
    }
}

/// Transformer hyperparameters stored inside every `.pinot` bottle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PinotArchConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Optional explicit per-head dimension (e.g. Qwen3 where `n_heads * head_dim != dim`).
    #[serde(default)]
    pub head_dim_override: Option<usize>,
    /// True for HuggingFace split-half RoPE (`rotate_half`); false for legacy interleaved RoPE.
    #[serde(default)]
    pub rope_half_split: bool,
    /// True when `lm_head` shares `token_emb` weights (omitting a duplicate `lm_head` tensor).
    #[serde(default)]
    pub tied_lm_head: bool,
}

impl PinotArchConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim_override.unwrap_or(self.dim / self.n_heads)
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim()
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    /// Compact prototype transformer dimensions (divisible by Q4_0 block size 32)
    /// used for fast local smoke-test / prototype bottles.
    pub fn prototype_for(size: BottleSize, vocab_size: usize) -> Self {
        let (dim, hidden_dim, n_layers, n_heads, n_kv_heads, max_seq_len) = match size {
            BottleSize::Moscato => (64, 128, 2, 4, 2, 512),
            BottleSize::Riesling => (96, 192, 2, 4, 2, 1024),
            BottleSize::Merlot => (128, 256, 3, 4, 2, 2048),
            BottleSize::Malbec => (128, 256, 4, 4, 2, 4096),
            BottleSize::Shiraz
            | BottleSize::Amarone
            | BottleSize::Port
            | BottleSize::Madeira
            | BottleSize::Sherry => (128, 256, 4, 4, 2, 8192),
        };
        Self {
            vocab_size,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            max_seq_len,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            head_dim_override: None,
            rope_half_split: false,
            tied_lm_head: false,
        }
    }
}

/// JSON header embedded in every `PINOT01` bottle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleHeader {
    pub info: BottleInfo,
    pub arch: PinotArchConfig,
    pub tokenizer: PinotTokenizerData,
    pub tensors: Vec<TensorEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grexie_signature: Option<solid_pinot_core::GrexieBottleSignature>,
}

/// Loaded, SHA-256-verified Pinot bottle containing architecture metadata, tokenizer, and tensor weights.
#[derive(Debug, Clone)]
pub struct PinotBottle {
    pub header: BottleHeader,
    pub payload: Vec<u8>,
    pub sha256_hex: String,
    tensor_index: HashMap<String, usize>,
}

impl PinotBottle {
    /// Constructs a `PinotBottle` from header metadata + named tensor payloads, encoding aligned slices.
    pub fn build(
        mut info: BottleInfo,
        arch: PinotArchConfig,
        tokenizer: PinotTokenizerData,
        tensors: Vec<(String, Vec<usize>, TensorStorageDtype, Vec<u8>)>,
    ) -> Self {
        let mut entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        let mut tensor_index = HashMap::with_capacity(tensors.len());

        for (idx, (name, shape, dtype, data)) in tensors.into_iter().enumerate() {
            // 16-byte align each tensor slice for SIMD / WebGPU storage buffers.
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

        info.vocab_size = arch.vocab_size as u32;
        info.context_length = arch.max_seq_len as u32;
        info.sha256.clear();

        let header = BottleHeader {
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
        let encoded = bottle.to_bytes().expect("bottle serialization cannot fail");
        let sha_hex = hex::encode(&encoded[encoded.len() - 32..]);
        bottle.sha256_hex = sha_hex.clone();
        bottle.header.info.sha256 = sha_hex;
        bottle
    }

    /// Serializes the bottle into the `PINOT01` binary envelope with trailing 32-byte SHA-256 checksum.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut header_for_hash = self.header.clone();
        header_for_hash.info.sha256.clear();
        let header_json = serde_json::to_vec(&header_for_hash)?;

        let mut out = Vec::with_capacity(8 + 4 + header_json.len() + self.payload.len() + 32);
        out.extend_from_slice(PINOT_BOTTLE_MAGIC);
        out.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&self.payload);

        let digest: [u8; 32] = Sha256::digest(&out).into();
        out.extend_from_slice(&digest);
        Ok(out)
    }
}

/// Zero-copy borrowed view over a verified `PINOT01` binary bottle slice.
pub struct PinotBottleView<'a> {
    pub header: BottleHeader,
    pub payload: &'a [u8],
    pub sha256_hex: String,
    tensor_index: HashMap<String, usize>,
}

impl<'a> PinotBottleView<'a> {
    /// Parses and SHA-256-verifies a `PINOT01` bottle without copying its tensor payload.
    pub fn from_bytes(raw: &'a [u8]) -> Result<Self> {
        if raw.len() < 8 + 4 + 32 {
            bail!("bottle file too small ({} bytes)", raw.len());
        }
        if &raw[..8] != PINOT_BOTTLE_MAGIC && &raw[..8] != b"PINO01\0\0" {
            bail!("invalid Pinot bottle magic (expected PINOT01)");
        }
        let body = &raw[..raw.len() - 32];
        let trailer = &raw[raw.len() - 32..];
        let actual: [u8; 32] = Sha256::digest(body).into();
        if actual != trailer {
            bail!(
                "Pinot bottle SHA-256 verification failed: expected {}, got {}",
                hex::encode(trailer),
                hex::encode(actual)
            );
        }

        let header_len = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        if 12 + header_len > body.len() {
            bail!("corrupt Pinot bottle header length {header_len}");
        }
        let mut header: BottleHeader = serde_json::from_slice(&body[12..12 + header_len])
            .context("invalid Pinot bottle header JSON")?;
        let payload = &body[12 + header_len..];

        let mut tensor_index = HashMap::with_capacity(header.tensors.len());
        for (idx, t) in header.tensors.iter().enumerate() {
            let end = t
                .offset
                .checked_add(t.byte_len)
                .ok_or_else(|| anyhow!("tensor '{}' offset overflow", t.name))?;
            if end > payload.len() {
                bail!(
                    "tensor '{}' slice {}..{} out of payload bounds",
                    t.name,
                    t.offset,
                    end
                );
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

    pub fn tensor(&self, name: &str) -> Result<(&TensorEntry, &'a [u8])> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in Pinot bottle"))?;
        let entry = &self.header.tensors[idx];
        Ok((entry, &self.payload[entry.offset..entry.offset + entry.byte_len]))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (entry, raw) = self.tensor(name)?;
        match entry.dtype {
            TensorStorageDtype::F32 => {
                if raw.len() % 4 != 0 {
                    bail!("tensor '{name}' F32 byte length {} not divisible by 4", raw.len());
                }
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            TensorStorageDtype::F16 => solid_pinot_core::dequantize_f16_to_f32(raw),
            TensorStorageDtype::Q4_0 => {
                let elems: usize = entry.shape.iter().product();
                dequantize_q4_0_to_f32(raw, elems)
            }
        }
    }
}

impl PinotBottle {
    /// Parses and verifies a `PINOT01` binary bottle envelope.
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let view = PinotBottleView::from_bytes(raw)?;
        Ok(Self {
            header: view.header,
            payload: view.payload.to_vec(),
            sha256_hex: view.sha256_hex,
            tensor_index: view.tensor_index,
        })
    }

    /// Looks up a tensor descriptor and raw byte slice by name.
    pub fn tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8])> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in Pinot bottle"))?;
        let entry = &self.header.tensors[idx];
        Ok((entry, &self.payload[entry.offset..entry.offset + entry.byte_len]))
    }

    /// Reads an F32 tensor as a `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (entry, bytes) = self.tensor(name)?;
        match entry.dtype {
            TensorStorageDtype::F32 => {
                if bytes.len() % 4 != 0 {
                    bail!("tensor '{name}' byte len not divisible by 4");
                }
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            TensorStorageDtype::F16 => solid_pinot_core::dequantize_f16_to_f32(bytes),
            TensorStorageDtype::Q4_0 => {
                let total_elems: usize = entry.shape.iter().product();
                dequantize_q4_0_to_f32(bytes, total_elems)
            }
        }
    }
}

/// Quantizes all 2D weight matrices in `bottle` to `Q4_0`, preserving 1D norm vectors in `F32`.
pub fn quantize_bottle_to_q4_0(bottle: &PinotBottle) -> Result<(PinotBottle, QuantizeReport)> {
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
    if let Ok(mut spec) = BottleSpec::parse(&new_info.id) {
        spec.quantization = Quantization::Q4_0;
        new_info.id = spec.canonical_id();
    }

    let q_bottle = PinotBottle::build(
        new_info,
        bottle.header.arch.clone(),
        bottle.header.tokenizer.clone(),
        new_tensors,
    );
    let q_bytes_len = q_bottle.to_bytes()?.len();
    let report = QuantizeReport {
        source_id: bottle.header.info.id.clone(),
        target_id: q_bottle.header.info.id.clone(),
        original_bytes: orig_bytes,
        quantized_bytes: q_bytes_len,
        compression_ratio: orig_bytes as f64 / (q_bytes_len.max(1) as f64),
        max_rms_error,
        tensors_quantized: quantized_count,
        sha256: q_bottle.sha256_hex.clone(),
    };
    Ok((q_bottle, report))
}

/// Deterministic XorShift64 PRNG used to build reproducible prototype bottles for offline testing.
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

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Builds a self-contained, mathematically valid prototype Pinot transformer bottle
/// (in `F32` or quantized `Q4_0`) for local inference verification, benchmarking, and CI.
pub fn build_prototype_bottle(spec: &BottleSpec) -> Result<PinotBottle> {
    let tok_data = PinotTokenizerData::solid_default();
    let tok = crate::tokenizer::PinotTokenizer::from_data(&tok_data);
    let arch = PinotArchConfig::prototype_for(spec.size, tok.vocab_size());

    let seed = match spec.size {
        BottleSize::Moscato => 0x5049_4E4F_0001,
        BottleSize::Riesling => 0x5049_4E4F_0002,
        BottleSize::Merlot => 0x5049_4E4F_0003,
        BottleSize::Malbec => 0x5049_4E4F_0004,
        BottleSize::Shiraz => 0x5049_4E4F_0005,
        BottleSize::Amarone => 0x5049_4E4F_0006,
        BottleSize::Port => 0x5049_4E4F_0007,
        BottleSize::Madeira => 0x5049_4E4F_0008,
        BottleSize::Sherry => 0x5049_4E4F_0009,
    };
    let mut rng = SplitMix64(seed);
    let d = arch.dim;
    let hd = arch.hidden_dim;
    let kvd = arch.kv_dim();
    let vs = arch.vocab_size;
    let scale = (1.0 / (d as f32).sqrt()) * 0.25;

    let mut make_mat = |rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols).map(|_| rng.next_weight(scale)).collect()
    };

    let mut tensors: Vec<(String, Vec<usize>, TensorStorageDtype, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_emb".into(),
        vec![vs, d],
        TensorStorageDtype::F32,
        f32_vec_bytes(&make_mat(vs, d)),
    ));

    for l in 0..arch.n_layers {
        let ones = vec![1.0_f32; d];
        tensors.push((
            format!("layers.{l}.attn_norm"),
            vec![d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&ones),
        ));
        tensors.push((
            format!("layers.{l}.w_q"),
            vec![d, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(d, d)),
        ));
        tensors.push((
            format!("layers.{l}.w_k"),
            vec![kvd, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(kvd, d)),
        ));
        tensors.push((
            format!("layers.{l}.w_v"),
            vec![kvd, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(kvd, d)),
        ));
        tensors.push((
            format!("layers.{l}.w_o"),
            vec![d, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(d, d)),
        ));
        tensors.push((
            format!("layers.{l}.ffn_norm"),
            vec![d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&ones),
        ));
        tensors.push((
            format!("layers.{l}.w_gate"),
            vec![hd, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(hd, d)),
        ));
        tensors.push((
            format!("layers.{l}.w_up"),
            vec![hd, d],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(hd, d)),
        ));
        tensors.push((
            format!("layers.{l}.w_down"),
            vec![d, hd],
            TensorStorageDtype::F32,
            f32_vec_bytes(&make_mat(d, hd)),
        ));
    }

    tensors.push((
        "final_norm".into(),
        vec![d],
        TensorStorageDtype::F32,
        f32_vec_bytes(&vec![1.0_f32; d]),
    ));
    tensors.push((
        "lm_head".into(),
        vec![vs, d],
        TensorStorageDtype::F32,
        f32_vec_bytes(&make_mat(vs, d)),
    ));

    let f32_spec = BottleSpec {
        quantization: Quantization::F32,
        ..spec.clone()
    };
    let info = BottleInfo {
        id: f32_spec.canonical_id(),
        size: spec.size,
        vintage: spec.vintage.clone(),
        version: Some(spec.size.default_version().to_string()),
        variant: spec.variant.map(|v| v.as_str().to_string()),
        params_millions: spec.size.params_millions(),
        approx_q4_mb: spec.size.approx_q4_mb(),
        quantization: Quantization::F32,
        vocab_size: vs as u32,
        context_length: arch.max_seq_len as u32,
        sha256: String::new(),
    };
    let f32_bottle = PinotBottle::build(info, arch, tok_data, tensors);
    match spec.quantization {
        Quantization::Q4_0 => Ok(quantize_bottle_to_q4_0(&f32_bottle)?.0),
        Quantization::F32 | Quantization::F16 => Ok(f32_bottle),
    }
}

/// Returns the 4 canonical catalog entries for **The Cellar**.
pub fn canonical_cellar_catalog() -> Vec<BottleInfo> {
    BottleSize::ALL
        .iter()
        .map(|&size| {
            let spec = BottleSpec {
                size,
                variant: None,
                vintage: DEFAULT_VINTAGE.to_string(),
                quantization: Quantization::Q4_0,
            };
            let ctx = match size {
                BottleSize::Moscato => 2048,
                BottleSize::Riesling => 4096,
                BottleSize::Merlot => 8192,
                BottleSize::Malbec => 16384,
                BottleSize::Shiraz => 32768,
                BottleSize::Port => 131072,
                BottleSize::Amarone | BottleSize::Madeira | BottleSize::Sherry => 262144,
            };
            BottleInfo {
                id: spec.canonical_id(),
                size,
                vintage: spec.vintage,
                version: Some(size.default_version().to_string()),
                variant: None,
                params_millions: size.params_millions(),
                approx_q4_mb: size.approx_q4_mb(),
                quantization: Quantization::Q4_0,
                vocab_size: 32_768,
                context_length: ctx,
                sha256: String::new(),
            }
        })
        .collect()
}

/// Manages the local on-disk Cellar (`SOLID_CELLAR_DIR` or `~/.solid/cellar`).
#[derive(Debug, Clone)]
pub struct LocalCellar {
    dir: PathBuf,
}

impl LocalCellar {
    pub fn open_default() -> Self {
        let dir = std::env::var("SOLID_CELLAR_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".solid").join("cellar"))
            })
            .unwrap_or_else(|| PathBuf::from(".solid-cellar"));
        Self { dir }
    }

    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn bottle_path(&self, spec: &BottleSpec) -> PathBuf {
        self.dir.join(spec.filename())
    }

    /// Saves a bottle into The Cellar and returns its path and SHA-256 digest.
    pub fn store_bottle(&self, bottle: &PinotBottle) -> Result<(PathBuf, String)> {
        std::fs::create_dir_all(&self.dir)?;
        let spec = BottleSpec::parse(&bottle.header.info.id)?;
        let path = self.bottle_path(&spec);
        let bytes = bottle.to_bytes()?;
        let sha = hex::encode(&bytes[bytes.len() - 32..]);
        let tmp = path.with_extension("pinot.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &path)?;
        Ok((path, sha))
    }

    /// Checks whether a `.pinot` file on disk uses the `SOMM01` paged Sommelier MoE format.
    pub fn is_sommelier_bottle(path: &Path) -> bool {
        use std::io::Read;
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && &magic == crate::sommelier::SOMMELIER_MAGIC
    }

    /// Resolves a bottle spec or direct file path across `self.dir` (`~/.solid/cellar`) and
    /// its sibling `~/.solid/sommelier` directory (matching v8 Cellar bottles seamlessly).
    pub fn resolve_bottle_path(&self, id_or_path: &str) -> Result<PathBuf> {
        let direct = Path::new(id_or_path);
        if direct.is_file() {
            return Ok(direct.to_path_buf());
        }
        let spec = BottleSpec::parse(id_or_path)?;
        let exact = self.bottle_path(&spec);
        if exact.is_file() {
            return Ok(exact);
        }
        // Check sibling `sommelier/` directory (e.g. `~/.solid/sommelier/amarone_v8_h20_q3_80.pinot`
        // or `amarone__0.1.0-q4.pinot`, preferring Sommelier v8 release bottles!).
        let sommelier_dir = self
            .dir
            .parent()
            .map(|p| p.join("sommelier"))
            .unwrap_or_else(|| self.dir.clone());
        let slug = spec.size.slug();
        let preferred_names = [
            spec.filename(),
            format!("{slug}_v8.pinot"),
            format!("{slug}_v8_h20_q3_80.pinot"),
            format!("{slug}__{}-q4.clustered.pinot", spec.size.default_version()),
            format!("{slug}__{}-q4.pinot", spec.size.default_version()),
        ];
        for dir in [&self.dir, &sommelier_dir] {
            for name in &preferred_names {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
        bail!(
            "Pinot bottle '{}' is not in The Cellar ({} or {}) — run `solid pinot pull {}`",
            spec.canonical_id(),
            self.dir.display(),
            sommelier_dir.display(),
            id_or_path
        )
    }

    /// Loads and verifies a dense `PINOT01` bottle from The Cellar by spec or raw file path.
    pub fn load_bottle(&self, id_or_path: &str) -> Result<PinotBottle> {
        let path = self.resolve_bottle_path(id_or_path)?;
        let raw = std::fs::read(&path)?;
        PinotBottle::from_bytes(&raw)
    }

    /// Lists all locally installed `.pinot` bottles (`PINOT01` dense + `SOMM01` Sommelier MoE)
    /// across `self.dir` and its sibling `sommelier/` directory.
    pub fn list_installed(&self) -> Vec<BottleInfo> {
        use std::io::{Read, Seek, SeekFrom};

        #[derive(Deserialize)]
        struct HeaderInfoOnly {
            info: BottleInfo,
        }

        let mut dirs = vec![self.dir.clone()];
        if let Some(parent) = self.dir.parent() {
            let sdir = parent.join("sommelier");
            if sdir != self.dir && sdir.is_dir() {
                dirs.push(sdir);
            }
        }
        let mut out = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        for dir in dirs {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) != Some("pinot") {
                    continue;
                }
                let Ok(mut f) = std::fs::File::open(&p) else {
                    continue;
                };
                let mut prefix = [0u8; 12];
                if f.read_exact(&mut prefix).is_err() {
                    continue;
                }
                let is_somm = &prefix[..8] == crate::sommelier::SOMMELIER_MAGIC;
                if !is_somm && &prefix[..8] != PINOT_BOTTLE_MAGIC && &prefix[..8] != b"PINO01\0\0" {
                    continue;
                }
                let header_len = u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize;
                if header_len == 0 || header_len > 256 * 1024 * 1024 {
                    continue;
                }
                let mut hdr_buf = vec![0u8; header_len];
                if f.read_exact(&mut hdr_buf).is_err() {
                    continue;
                }
                if let Ok(mut parsed) = serde_json::from_slice::<HeaderInfoOnly>(&hdr_buf) {
                    if !is_somm {
                        let mut trailer = [0u8; 32];
                        if f.seek(SeekFrom::End(-32)).is_ok() && f.read_exact(&mut trailer).is_ok() {
                            parsed.info.sha256 = hex::encode(trailer);
                        }
                    }
                    if seen_ids.insert(parsed.info.id.clone()) {
                        out.push(parsed.info);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bottle_spec_parses_all_four_weights_and_variants() {
        assert_eq!(
            BottleSpec::parse("moscato").unwrap().canonical_id(),
            "moscato:2026-q4"
        );
        assert_eq!(
            BottleSpec::parse("riesling:2026-f32").unwrap().canonical_id(),
            "riesling:2026-f32"
        );
        assert_eq!(
            BottleSpec::parse("merlot-code").unwrap().canonical_id(),
            "merlot-code:2026-q4"
        );
        assert_eq!(
            BottleSpec::parse("malbec-reserve:2027-q4").unwrap().canonical_id(),
            "malbec-reserve:2027-q4"
        );
        assert_eq!(
            BottleSpec::parse("amarone").unwrap().canonical_id(),
            "amarone:2026-q4"
        );
        assert!(BottleSpec::parse("chardonnay").is_err());
    }

    #[test]
    fn q4_0_quantization_round_trip_and_bottle_compression() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let q = quantize_f32_to_q4_0(&src);
        assert_eq!(q.len(), 2 * Q4_0_BLOCK_BYTES);
        let deq = dequantize_q4_0_to_f32(&q, src.len()).unwrap();
        for (a, b) in src.iter().zip(deq.iter()) {
            assert!((a - b).abs() < 0.25, "q4_0 error too large: {a} vs {b}");
        }

        let spec_f32 = BottleSpec::parse("moscato:2026-f32").unwrap();
        let b_f32 = build_prototype_bottle(&spec_f32).unwrap();
        let (b_q4, report) = quantize_bottle_to_q4_0(&b_f32).unwrap();
        assert!(
            report.compression_ratio > 4.0,
            "expected >4x compression, got {:.2}x",
            report.compression_ratio
        );
        let bytes = b_q4.to_bytes().unwrap();
        let parsed = PinotBottle::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.sha256_hex, report.sha256);
    }
}
