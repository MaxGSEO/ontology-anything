use image::ImageFormat;
use std::io::Cursor;

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{Modality, Provenance};
use crate::preprocess::{ImagePayload, MultimodalChunk, PreprocessedInput};

/// Checks a PNG end to end (every chunk CRC and the whole compressed stream) while
/// holding only a couple of rows. Returns its size, or `None` if it is not a plain
/// (non-interlaced) PNG and must take the decode path.
fn validated_png_size(data: &[u8]) -> Result<Option<(u32, u32)>> {
    if !data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(None);
    }
    let bad = |e: png::DecodingError| {
        EngineError::InvalidMedia(format!("corrupted or undecodable image: {e}"))
    };
    let mut reader = png::Decoder::new(Cursor::new(data))
        .read_info()
        .map_err(bad)?;
    let (w, h, interlaced) = {
        let i = reader.info();
        (i.width, i.height, i.interlaced)
    };
    if interlaced {
        return Ok(None);
    }
    let mut rows = 0u32;
    while reader.next_row().map_err(bad)?.is_some() {
        rows += 1;
    }
    if rows != h {
        return Err(EngineError::InvalidMedia(
            "corrupted or undecodable image: truncated pixel data".to_string(),
        ));
    }
    reader.finish().map_err(bad)?;
    Ok(Some((w, h)))
}

pub fn preprocess_image(
    data: &[u8],
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    let max_dim = cfg.image_max_dimension.max(64);
    // A valid PNG that already fits is sent as is: no RGBA decode, no re-encode.
    if let Some((width, height)) = validated_png_size(data)? {
        if width <= max_dim && height <= max_dim {
            return Ok(single_image(detected_mime, data.to_vec(), width, height));
        }
    }
    let img = image::load_from_memory(data)
        .map_err(|e| EngineError::InvalidMedia(format!("corrupted or undecodable image: {e}")))?;

    let resized = if img.width() > max_dim || img.height() > max_dim {
        img.thumbnail(max_dim, max_dim)
    } else {
        img
    };

    let width = resized.width();
    let height = resized.height();

    let mut out_bytes = Vec::new();
    resized
        .write_to(&mut Cursor::new(&mut out_bytes), ImageFormat::Png)
        .map_err(|e| EngineError::Internal(format!("failed to encode processed image: {e}")))?;

    Ok(single_image(detected_mime, out_bytes, width, height))
}

fn single_image(
    detected_mime: String,
    png_bytes: Vec<u8>,
    width: u32,
    height: u32,
) -> PreprocessedInput {
    let chunk = MultimodalChunk {
        chunk_id: 0,
        modality: Modality::Image,
        text: None,
        images: vec![ImagePayload {
            mime_type: "image/png".to_string(),
            bytes: png_bytes.into(),
            width,
            height,
            frame_index: 0,
        }],
        audio: None,
        provenance: Provenance {
            modality: Modality::Image,
            chunk_id: Some(0),
            char_start: None,
            char_end: None,
            frame_index: Some(0),
            start_ms: None,
            end_ms: None,
            evidence: None,
            bbox: None,
            verified: None,
            doc: Default::default(),
        },
    };

    PreprocessedInput {
        columns: None,
        table_name: None,
        modality: Modality::Image,
        detected_mime,
        duration_ms: None,
        chunks: vec![chunk],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 7])
        });
        let mut out = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn small_png_passes_through_and_damage_is_rejected() {
        let cfg = PreprocessingConfig::default();
        let data = png(120, 80);
        let out = preprocess_image(&data, "image/png".into(), &cfg).unwrap();
        let img = &out.chunks[0].images[0];
        assert_eq!(
            &img.bytes[..],
            &data[..],
            "a PNG within limits is sent unchanged"
        );
        assert_eq!((img.width, img.height), (120, 80));

        // A flipped byte inside the compressed pixel data breaks a CRC or the zlib stream.
        let mut bad = data.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x5a;
        assert!(preprocess_image(&bad, "image/png".into(), &cfg).is_err());
        // Truncated file.
        assert!(preprocess_image(&data[..data.len() / 2], "image/png".into(), &cfg).is_err());
    }

    #[test]
    fn large_png_is_downscaled() {
        let cfg = PreprocessingConfig {
            image_max_dimension: 64,
            ..PreprocessingConfig::default()
        };
        let out = preprocess_image(&png(300, 100), "image/png".into(), &cfg).unwrap();
        let img = &out.chunks[0].images[0];
        assert!(img.width <= 64 && img.height <= 64);
    }
}
