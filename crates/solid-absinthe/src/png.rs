//! Pure-Rust RFC-2083 lossless RGB8 & RGBA8 PNG encoder with PNG Sub scanline
//! filtering and `miniz_oxide` zlib DEFLATE compression (100% compatible with
//! `wasm32-unknown-unknown` and native targets — compact 4K/5K RGB & transparent RGBA PNGs).

use anyhow::{bail, Result};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png_internal(width: u32, height: u32, pixels: &[u8], channels: usize, color_type: u8) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("PNG dimensions must be non-zero ({width}x{height})");
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| anyhow::anyhow!("PNG dimensions overflow"))?;
    if pixels.len() != expected {
        bail!(
            "pixel buffer length {} != expected {} ({}x{}x{})",
            pixels.len(),
            expected,
            width,
            height,
            channels
        );
    }

    // PNG Filter type 1 (Sub): dramatically improves DEFLATE ratio on smooth gradients & transparent areas.
    let row_bytes = (width as usize) * channels;
    let mut scanlines = vec![0u8; (row_bytes + 1) * (height as usize)];
    for y in 0..(height as usize) {
        let src = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let dst = &mut scanlines[y * (row_bytes + 1)..(y + 1) * (row_bytes + 1)];
        dst[0] = 1; // Filter type 1: Sub
        dst[1..=channels].copy_from_slice(&src[..channels]);
        for i in channels..row_bytes {
            dst[1 + i] = src[i].wrapping_sub(src[i - channels]);
        }
    }

    // Fast pure-Rust zlib DEFLATE compression (level 3 = fast on 4K/5K even in Wasm)
    let idat = miniz_oxide::deflate::compress_to_vec_zlib(&scanlines, 3);

    let mut out = Vec::with_capacity(8 + 25 + idat.len() + 24);
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);          // bit depth
    ihdr.push(color_type); // 2 = RGB, 6 = RGBA
    ihdr.push(0);          // compression: deflate
    ihdr.push(0);          // filter: standard
    ihdr.push(0);          // interlace: none
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &idat);
    write_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encodes an interleaved `RGB8` buffer (`width * height * 3` bytes) into a compressed PNG image.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    encode_png_internal(width, height, rgb, 3, 2)
}

/// Encodes an interleaved `RGBA8` buffer (`width * height * 4` bytes) into a compressed
/// 32-bit PNG image with full alpha transparency (`color_type = 6`).
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    encode_png_internal(width, height, rgba, 4, 6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_png_with_ihdr_idat_iend() {
        let mut rgb = Vec::with_capacity(8 * 4 * 3);
        for y in 0..4u8 {
            for x in 0..8u8 {
                rgb.extend_from_slice(&[x * 30, y * 60, 180]);
            }
        }
        let png = encode_rgb_png(8, 4, &rgb).unwrap();
        assert_eq!(&png[..8], &PNG_SIG);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(png[25], 2); // RGB color type
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    #[test]
    fn encodes_valid_transparent_rgba_png() {
        let mut rgba = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16u8 {
            for x in 0..16u8 {
                let a = if x > 3 && x < 12 && y > 3 && y < 12 { 255 } else { 0 };
                rgba.extend_from_slice(&[124, 45, 62, a]);
            }
        }
        let png = encode_rgba_png(16, 16, &rgba).unwrap();
        assert_eq!(&png[..8], &PNG_SIG);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(png[25], 6); // RGBA color type
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
