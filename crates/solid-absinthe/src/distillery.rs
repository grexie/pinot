//! **The Distillery** — Absinthe's 4 fruity infusion flavours, `ABSN01` SHA-256-verified
//! binary bottle envelope, and hybrid `Q4_0` DiT + `F32` VAE quantization.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use solid_pinot_core::{
    dequantize_q4_0_to_f32, quantize_f32_to_q4_0, PinotTokenizer, PinotTokenizerData, Quantization,
    QuantizeReport, TensorEntry, TensorStorageDtype, DEFAULT_VINTAGE,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// 8-byte magic header for `.absinthe` infusion bottle files.
pub const ABSINTHE_MAGIC: &[u8; 8] = b"ABSN01\0\0";

/// Four canonical fruity Absinthe flavour tiers (analogous to Pinot's 4 wine bottles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AbsintheFlavour {
    /// 150M (~85 MB Q4) — ultra-fast icons, sprites, live browser canvas.
    Yuzu,
    /// 500M (~280 MB Q4) — UI assets, illustrations, Grexie Pages copilot.
    Peach,
    /// 1.5B (~850 MB Q4) — everyday creative generation & prompt adherence.
    Plum,
    /// 4B (~2.5 GB Q4) — flagship photorealism & studio lighting on native GPU.
    Blackberry,
}

impl AbsintheFlavour {
    pub const ALL: [AbsintheFlavour; 4] = [
        AbsintheFlavour::Yuzu,
        AbsintheFlavour::Peach,
        AbsintheFlavour::Plum,
        AbsintheFlavour::Blackberry,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Yuzu => "yuzu",
            Self::Peach => "peach",
            Self::Plum => "plum",
            Self::Blackberry => "blackberry",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Yuzu => "Absinthe Yuzu",
            Self::Peach => "Absinthe Peach",
            Self::Plum => "Absinthe Plum",
            Self::Blackberry => "Absinthe Blackberry",
        }
    }

    pub fn params_millions(self) -> u32 {
        match self {
            Self::Yuzu => 150,
            Self::Peach => 500,
            Self::Plum => 1500,
            Self::Blackberry => 4000,
        }
    }

    pub fn approx_q4_mb(self) -> u32 {
        match self {
            Self::Yuzu => 85,
            Self::Peach => 280,
            Self::Plum => 850,
            Self::Blackberry => 2500,
        }
    }

    pub fn default_resolution(self) -> (u32, u32) {
        match self {
            Self::Yuzu => (256, 256),
            Self::Peach => (512, 512),
            Self::Plum => (768, 768),
            Self::Blackberry => (1024, 1024),
        }
    }

    pub fn default_steps(self) -> u32 {
        match self {
            Self::Yuzu => 4,
            Self::Peach => 6,
            Self::Plum => 12,
            Self::Blackberry => 20,
        }
    }

    pub fn character(self) -> &'static str {
        match self {
            Self::Yuzu => "Bright citrus speed: icons, sprites, live browser canvas (Wasm/WebGPU)",
            Self::Peach => "Soft & vibrant: illustrations, UI assets, Grexie Pages image copilot",
            Self::Plum => "Rich everyday creativity: strong prompt adherence & crisp typography",
            Self::Blackberry => "Deep flagship photorealism: studio lighting & fine detail on native GPU",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "yuzu" | "citrus" | "nano" | "mini" => Some(Self::Yuzu),
            "peach" | "apricot" => Some(Self::Peach),
            "plum" | "fig" | "absinthe" | "base" => Some(Self::Plum),
            "blackberry" | "berry" | "pro" => Some(Self::Blackberry),
            _ => None,
        }
    }
}

/// Optional stylistic specialization suffix (`-photo`, `-vector`, `-pixel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AbsintheSpecialty {
    Photo,
    Vector,
    Pixel,
}

impl AbsintheSpecialty {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Vector => "vector",
            Self::Pixel => "pixel",
        }
    }
}

/// Parsed Absinthe infusion identifier (e.g. `peach-vector:2026-q4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InfusionSpec {
    pub flavour: AbsintheFlavour,
    pub specialty: Option<AbsintheSpecialty>,
    pub vintage: String,
    pub quantization: Quantization,
}

impl InfusionSpec {
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        let trimmed = trimmed
            .strip_prefix("absinthe/")
            .or_else(|| trimmed.strip_prefix("absinthe:"))
            .unwrap_or(trimmed);
        let (name_part, tag_part) = match trimmed.split_once(':') {
            Some((n, t)) => (n, Some(t)),
            None => (trimmed, None),
        };
        let (flavour_str, specialty) = if let Some(b) = name_part.strip_suffix("-photo") {
            (b, Some(AbsintheSpecialty::Photo))
        } else if let Some(b) = name_part.strip_suffix("-vector") {
            (b, Some(AbsintheSpecialty::Vector))
        } else if let Some(b) = name_part.strip_suffix("-pixel") {
            (b, Some(AbsintheSpecialty::Pixel))
        } else {
            (name_part, None)
        };
        let flavour = AbsintheFlavour::from_slug(flavour_str).ok_or_else(|| {
            anyhow!(
                "unknown Absinthe flavour '{input}' (expected yuzu, peach, plum, or blackberry; optional -photo/-vector/-pixel)"
            )
        })?;
        let (vintage, quantization) = match tag_part {
            None | Some("") => (DEFAULT_VINTAGE.to_string(), Quantization::Q4_0),
            Some(tag) => {
                if let Some(v) = tag.strip_suffix("-q4").or_else(|| tag.strip_suffix("-q4_0")) {
                    (if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(), Quantization::Q4_0)
                } else if let Some(v) = tag.strip_suffix("-f32") {
                    (if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(), Quantization::F32)
                } else if let Some(v) = tag.strip_suffix("-f16") {
                    (if v.is_empty() { DEFAULT_VINTAGE } else { v }.to_string(), Quantization::F16)
                } else if tag == "f32" {
                    (DEFAULT_VINTAGE.to_string(), Quantization::F32)
                } else {
                    (tag.to_string(), Quantization::Q4_0)
                }
            }
        };
        Ok(Self {
            flavour,
            specialty,
            vintage,
            quantization,
        })
    }

    pub fn canonical_id(&self) -> String {
        let mut s = self.flavour.slug().to_string();
        if let Some(sp) = self.specialty {
            s.push('-');
            s.push_str(sp.as_str());
        }
        s.push(':');
        s.push_str(&self.vintage);
        s.push('-');
        s.push_str(self.quantization.suffix());
        s
    }

    pub fn filename(&self) -> String {
        format!("{}.absinthe", self.canonical_id().replace(':', "__"))
    }
}

/// Metadata matching `solid:absinthe/generation.infusion-info`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InfusionInfo {
    pub id: String,
    pub flavour: AbsintheFlavour,
    pub vintage: String,
    pub specialty: Option<String>,
    pub params_millions: u32,
    pub approx_q4_mb: u32,
    pub quantization: Quantization,
    pub default_width: u32,
    pub default_height: u32,
    pub default_steps: u32,
    pub sha256: String,
}

/// Rectified-Flow Latent DiT + VAE hyperparameters stored inside every `.absinthe` bottle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AbsintheArchConfig {
    pub vocab_size: usize,
    /// DiT hidden dimension (multiple of Q4_0 block size 32).
    pub dim: usize,
    /// DiT SwiGLU FFN intermediate dimension.
    pub hidden_dim: usize,
    /// Number of AdaLN-Zero DiT transformer blocks.
    pub n_layers: usize,
    pub n_heads: usize,
    /// Latent channel count (e.g., 4 or 16).
    pub latent_channels: usize,
    /// Spatial patch size in latent grid (e.g., 2).
    pub patch_size: usize,
    /// VAE spatial upsampling factor from latent grid to RGB pixels (e.g., 4 or 8).
    pub vae_scale: usize,
    pub rms_norm_eps: f32,
    pub default_width: u32,
    pub default_height: u32,
    pub default_steps: u32,
    /// Optional converted open-weight architecture tag (e.g. `"sana-sprint-0.6b-dcae-f32c32"`).
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub vae_scaling_factor: f32,
    #[serde(default)]
    pub sigma_data: f32,
}

impl AbsintheArchConfig {
    pub fn patch_dim(&self) -> usize {
        self.latent_channels * self.patch_size * self.patch_size
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    /// Compact prototype DiT + VAE dimensions (multiples of 32) for offline local verification & CI.
    pub fn prototype_for(flavour: AbsintheFlavour, vocab_size: usize) -> Self {
        let (dim, hidden_dim, n_layers, n_heads, def_w, def_h, def_steps) = match flavour {
            AbsintheFlavour::Yuzu => (64, 128, 2, 4, 64, 64, 4),
            AbsintheFlavour::Peach => (96, 192, 2, 4, 64, 64, 6),
            AbsintheFlavour::Plum => (96, 192, 3, 4, 96, 96, 8),
            AbsintheFlavour::Blackberry => (128, 256, 3, 4, 128, 128, 8),
        };
        Self {
            vocab_size,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            latent_channels: 4,
            patch_size: 2,
            vae_scale: 4,
            rms_norm_eps: 1e-5,
            default_width: def_w,
            default_height: def_h,
            default_steps: def_steps,
            family: String::new(),
            vae_scaling_factor: 1.0,
            sigma_data: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbsintheHeader {
    pub info: InfusionInfo,
    pub arch: AbsintheArchConfig,
    pub tokenizer: PinotTokenizerData,
    pub tensors: Vec<TensorEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grexie_signature: Option<solid_pinot_core::GrexieBottleSignature>,
}

/// Loaded, SHA-256-verified `.absinthe` (`ABSN01`) infusion bottle.
#[derive(Debug, Clone)]
pub struct AbsintheInfusion {
    pub header: AbsintheHeader,
    pub payload: Vec<u8>,
    pub sha256_hex: String,
    tensor_index: HashMap<String, usize>,
}

impl AbsintheInfusion {
    pub fn build(
        mut info: InfusionInfo,
        arch: AbsintheArchConfig,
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

        info.default_width = arch.default_width;
        info.default_height = arch.default_height;
        info.default_steps = arch.default_steps;
        info.sha256.clear();

        let header = AbsintheHeader {
            info,
            arch,
            tokenizer,
            tensors: entries,
            grexie_signature: None,
        };
        let mut inf = Self {
            header,
            payload,
            sha256_hex: String::new(),
            tensor_index,
        };
        let encoded = inf.to_bytes().expect("absinthe serialization");
        let sha_hex = hex::encode(&encoded[encoded.len() - 32..]);
        inf.sha256_hex = sha_hex.clone();
        inf.header.info.sha256 = sha_hex;
        inf
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut h = self.header.clone();
        h.info.sha256.clear();
        let header_json = serde_json::to_vec(&h)?;
        let mut out = Vec::with_capacity(8 + 4 + header_json.len() + self.payload.len() + 32);
        out.extend_from_slice(ABSINTHE_MAGIC);
        out.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&self.payload);
        let digest: [u8; 32] = Sha256::digest(&out).into();
        out.extend_from_slice(&digest);
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8 + 4 + 32 {
            bail!("Absinthe infusion file too small ({} bytes)", raw.len());
        }
        if &raw[..8] != ABSINTHE_MAGIC {
            bail!("invalid Absinthe infusion magic (expected ABSN01)");
        }
        let body = &raw[..raw.len() - 32];
        let trailer = &raw[raw.len() - 32..];
        let actual: [u8; 32] = Sha256::digest(body).into();
        if actual != trailer {
            bail!(
                "Absinthe infusion SHA-256 verification failed: expected {}, got {}",
                hex::encode(trailer),
                hex::encode(actual)
            );
        }
        let header_len = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        if 12 + header_len > body.len() {
            bail!("corrupt Absinthe infusion header length");
        }
        let mut header: AbsintheHeader = serde_json::from_slice(&body[12..12 + header_len])
            .context("invalid Absinthe header JSON")?;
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
            .ok_or_else(|| anyhow!("missing tensor '{name}' in Absinthe infusion"))?;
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
}

/// Quantizes DiT 2D matrices to 4-bit `Q4_0` while preserving 1D norms, AdaLN biases, and
/// `vae.*` decoder weights in `F32` to keep decoded pixels crisp and artifact-free.
pub fn quantize_infusion_to_q4_0(
    infusion: &AbsintheInfusion,
) -> Result<(AbsintheInfusion, QuantizeReport)> {
    let orig_bytes = infusion.to_bytes()?.len();
    let mut new_tensors = Vec::with_capacity(infusion.header.tensors.len());
    let mut max_rms_error = 0.0_f64;
    let mut quantized_count = 0usize;

    for entry in &infusion.header.tensors {
        let slice = &infusion.payload[entry.offset..entry.offset + entry.byte_len];
        let keep_f32 = entry.name.starts_with("vae.") || entry.shape.len() < 2;
        if !keep_f32 && entry.dtype == TensorStorageDtype::F32 {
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

    let mut new_info = infusion.header.info.clone();
    new_info.quantization = Quantization::Q4_0;
    if let Ok(mut spec) = InfusionSpec::parse(&new_info.id) {
        spec.quantization = Quantization::Q4_0;
        new_info.id = spec.canonical_id();
    }
    let q_inf = AbsintheInfusion::build(
        new_info,
        infusion.header.arch.clone(),
        infusion.header.tokenizer.clone(),
        new_tensors,
    );
    let q_len = q_inf.to_bytes()?.len();
    let report = QuantizeReport {
        source_id: infusion.header.info.id.clone(),
        target_id: q_inf.header.info.id.clone(),
        original_bytes: orig_bytes,
        quantized_bytes: q_len,
        compression_ratio: orig_bytes as f64 / (q_len.max(1) as f64),
        max_rms_error,
        tensors_quantized: quantized_count,
        sha256: q_inf.sha256_hex.clone(),
    };
    Ok((q_inf, report))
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

/// Builds a verified, runnable offline Q4_0 or F32 prototype Absinthe DiT + VAE infusion bottle.
pub fn build_prototype_infusion(spec: &InfusionSpec) -> Result<AbsintheInfusion> {
    let tok_data = PinotTokenizerData::solid_default();
    let tok = PinotTokenizer::from_data(&tok_data);
    let arch = AbsintheArchConfig::prototype_for(spec.flavour, tok.vocab_size());

    let seed = match spec.flavour {
        AbsintheFlavour::Yuzu => 0x4142_534E_0001,
        AbsintheFlavour::Peach => 0x4142_534E_0002,
        AbsintheFlavour::Plum => 0x4142_534E_0003,
        AbsintheFlavour::Blackberry => 0x4142_534E_0004,
    };
    let mut rng = SplitMix64(seed);
    let d = arch.dim;
    let hd = arch.hidden_dim;
    let pdim = arch.patch_dim();
    let lc = arch.latent_channels;
    let vs = arch.vocab_size;
    let scale = (1.0 / (d as f32).sqrt()) * 0.25;

    let mut make_mat = |rows: usize, cols: usize, s: f32| -> Vec<f32> {
        (0..rows * cols).map(|_| rng.next_weight(s)).collect()
    };

    let mut tensors: Vec<(String, Vec<usize>, TensorStorageDtype, Vec<u8>)> = Vec::new();
    // Text conditioning embeddings + projection
    tensors.push(("text_emb".into(), vec![vs, d], TensorStorageDtype::F32, f32_bytes(&make_mat(vs, d, scale))));
    tensors.push(("time_mlp_w1".into(), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));
    tensors.push(("time_mlp_w2".into(), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));

    // Latent patch embedding & output velocity projection
    tensors.push(("patch_in".into(), vec![d, pdim], TensorStorageDtype::F32, f32_bytes(&make_mat(d, pdim, scale))));
    tensors.push(("patch_out".into(), vec![pdim, d], TensorStorageDtype::F32, f32_bytes(&make_mat(pdim, d, scale))));

    // AdaLN-Zero DiT transformer blocks
    for l in 0..arch.n_layers {
        let ones = vec![1.0_f32; d];
        tensors.push((format!("dit.{l}.attn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("dit.{l}.adaln_w"), vec![4 * d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(4 * d, d, scale * 0.5))));
        tensors.push((format!("dit.{l}.w_q"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));
        tensors.push((format!("dit.{l}.w_k"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));
        tensors.push((format!("dit.{l}.w_v"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));
        tensors.push((format!("dit.{l}.w_o"), vec![d, d], TensorStorageDtype::F32, f32_bytes(&make_mat(d, d, scale))));
        tensors.push((format!("dit.{l}.ffn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&ones)));
        tensors.push((format!("dit.{l}.w_gate"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d, scale))));
        tensors.push((format!("dit.{l}.w_up"), vec![hd, d], TensorStorageDtype::F32, f32_bytes(&make_mat(hd, d, scale))));
        tensors.push((format!("dit.{l}.w_down"), vec![d, hd], TensorStorageDtype::F32, f32_bytes(&make_mat(d, hd, scale))));
    }
    tensors.push(("final_norm".into(), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0_f32; d])));

    // VAE latent-to-RGB color matrix (kept in F32 for clean gradients; initialized to balanced RGB basis)
    // Plus flavour-tinted bias so each prototype flavour has a pleasant, recognizable botanical palette!
    let mut vae_rgb_w = vec![
        // R row (lc=4)
        0.72, 0.25, -0.18, 0.14,
        // G row
        -0.12, 0.78, 0.22, 0.10,
        // B row
        0.10, -0.15, 0.76, 0.24,
    ];
    if lc != 4 {
        vae_rgb_w = make_mat(3, lc, 0.4);
    }
    let vae_rgb_b: [f32; 3] = match spec.flavour {
        AbsintheFlavour::Yuzu => [0.58, 0.62, 0.34],       // bright citrus yuzu gold-green
        AbsintheFlavour::Peach => [0.68, 0.48, 0.42],      // warm peach sunset
        AbsintheFlavour::Plum => [0.46, 0.34, 0.56],       // rich plum twilight
        AbsintheFlavour::Blackberry => [0.28, 0.24, 0.42], // deep midnight blackberry
    };
    tensors.push(("vae.rgb_w".into(), vec![3, lc], TensorStorageDtype::F32, f32_bytes(&vae_rgb_w)));
    tensors.push(("vae.rgb_b".into(), vec![3], TensorStorageDtype::F32, f32_bytes(&vae_rgb_b)));

    let f32_spec = InfusionSpec {
        quantization: Quantization::F32,
        ..spec.clone()
    };
    let info = InfusionInfo {
        id: f32_spec.canonical_id(),
        flavour: spec.flavour,
        vintage: spec.vintage.clone(),
        specialty: spec.specialty.map(|s| s.as_str().to_string()),
        params_millions: spec.flavour.params_millions(),
        approx_q4_mb: spec.flavour.approx_q4_mb(),
        quantization: Quantization::F32,
        default_width: arch.default_width,
        default_height: arch.default_height,
        default_steps: arch.default_steps,
        sha256: String::new(),
    };
    let f32_inf = AbsintheInfusion::build(info, arch, tok_data, tensors);
    match spec.quantization {
        Quantization::Q4_0 => Ok(quantize_infusion_to_q4_0(&f32_inf)?.0),
        Quantization::F32 | Quantization::F16 => Ok(f32_inf),
    }
}

/// Returns the 4 canonical fruity flavours in **The Distillery**.
pub fn canonical_distillery_catalog() -> Vec<InfusionInfo> {
    AbsintheFlavour::ALL
        .iter()
        .map(|&flavour| {
            let spec = InfusionSpec {
                flavour,
                specialty: None,
                vintage: DEFAULT_VINTAGE.to_string(),
                quantization: Quantization::Q4_0,
            };
            let (w, h) = flavour.default_resolution();
            InfusionInfo {
                id: spec.canonical_id(),
                flavour,
                vintage: spec.vintage,
                specialty: None,
                params_millions: flavour.params_millions(),
                approx_q4_mb: flavour.approx_q4_mb(),
                quantization: Quantization::Q4_0,
                default_width: w,
                default_height: h,
                default_steps: flavour.default_steps(),
                sha256: String::new(),
            }
        })
        .collect()
}

/// Resolves the unified Cellar directory (`SOLID_CELLAR_DIR` or `~/.solid/cellar`) shared by
/// Pinot, Pinot Firewater, and Absinthe.
pub fn default_distillery_dir() -> PathBuf {
    solid_pinot_core::default_cellar_dir()
}

/// Manages locally stored `.absinthe` infusion bottles.
#[derive(Debug, Clone)]
pub struct LocalDistillery {
    dir: PathBuf,
}

impl LocalDistillery {
    pub fn open_default() -> Self {
        Self {
            dir: default_distillery_dir(),
        }
    }

    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn infusion_path(&self, spec: &InfusionSpec) -> PathBuf {
        self.dir.join(spec.filename())
    }

    pub fn store_infusion(&self, inf: &AbsintheInfusion) -> Result<(PathBuf, String)> {
        std::fs::create_dir_all(&self.dir)?;
        let spec = InfusionSpec::parse(&inf.header.info.id)?;
        let path = self.infusion_path(&spec);
        let bytes = inf.to_bytes()?;
        let sha = hex::encode(&bytes[bytes.len() - 32..]);
        let tmp = path.with_extension("absinthe.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &path)?;
        Ok((path, sha))
    }

    pub fn load_infusion(&self, id_or_path: &str) -> Result<AbsintheInfusion> {
        let direct = Path::new(id_or_path);
        if direct.is_file() {
            let raw = std::fs::read(direct)?;
            return AbsintheInfusion::from_bytes(&raw);
        }
        let spec = InfusionSpec::parse(id_or_path)?;
        let path = self.infusion_path(&spec);
        if !path.is_file() {
            bail!(
                "Absinthe infusion '{}' is not in The Distillery ({}) — run `solid absinthe pull {} --proto`",
                spec.canonical_id(),
                self.dir.display(),
                id_or_path
            );
        }
        let raw = std::fs::read(&path)?;
        AbsintheInfusion::from_bytes(&raw)
    }

    pub fn list_installed(&self) -> Vec<InfusionInfo> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("absinthe") {
                if let Ok(raw) = std::fs::read(&p) {
                    if let Ok(inf) = AbsintheInfusion::from_bytes(&raw) {
                        out.push(inf.header.info);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}
