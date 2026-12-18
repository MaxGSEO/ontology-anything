use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{Modality, Provenance};
use crate::preprocess::{ffmpeg, AudioPayload, MultimodalChunk, PreprocessedInput};

pub fn preprocess_audio(
    data: &[u8],
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    if detected_mime == "audio/wav" {
        return preprocess_wav(data, detected_mime, cfg);
    }

    // For MP3 / M4A / FLAC, transcode/validate via ffmpeg to 16kHz mono PCM WAV and reuse WAV splitter.
    let tmp =
        tempfile::tempdir().map_err(|e| EngineError::Internal(format!("tempdir error: {e}")))?;
    let in_path = tmp.path().join("input_audio");
    let out_path = tmp.path().join("normalized.wav");
    std::fs::write(&in_path, data)
        .map_err(|e| EngineError::Internal(format!("write temp audio failed: {e}")))?;

    let output = ffmpeg::run(&[
        "-y",
        "-v",
        "error",
        "-i",
        in_path.to_str().unwrap_or_default(),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        out_path.to_str().unwrap_or_default(),
    ])
    .map_err(|e| EngineError::Internal(format!("failed to invoke ffmpeg: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(EngineError::InvalidMedia(format!(
            "corrupted or undecodable audio stream: {}",
            stderr.trim()
        )));
    }

    let input = preprocess_wav_file(&out_path, detected_mime, cfg)?;
    // The normalize run decoded the whole track.
    ffmpeg::charge_media(input.duration_ms.unwrap_or(0));
    Ok(input)
}

/// Splits a WAV file on disk without loading it whole: the header is read first, then
/// each segment's PCM is read straight into that segment's buffer.
fn preprocess_wav_file(
    path: &std::path::Path,
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    use std::io::{Read, Seek, SeekFrom};
    let read_err =
        |e: std::io::Error| EngineError::Internal(format!("read normalized wav failed: {e}"));
    let mut f = std::fs::File::open(path).map_err(read_err)?;
    let total = f.metadata().map_err(read_err)?.len() as usize;
    let mut prefix = vec![0u8; total.min(64 * 1024)];
    f.read_exact(&mut prefix).map_err(read_err)?;
    let info = parse_wav_prefix(&prefix, total)?;
    drop(prefix);
    split_wav(&info, detected_mime, cfg, |offset, buf| {
        f.seek(SeekFrom::Start((info.data_offset + offset) as u64))
            .map_err(read_err)?;
        f.read_exact(buf).map_err(read_err)
    })
}

#[derive(Debug)]
struct WavInfo {
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_offset: usize,
    data_len: usize,
}

fn parse_wav(data: &[u8]) -> Result<WavInfo> {
    parse_wav_prefix(data, data.len())
}

/// Parses the header from `data`, a prefix of a WAV whose full length is `total_len`.
fn parse_wav_prefix(data: &[u8], total_len: usize) -> Result<WavInfo> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(EngineError::InvalidMedia("invalid WAV header".to_string()));
    }

    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut found_fmt = false;
    let mut data_offset = 0usize;
    let mut data_len = 0usize;
    let mut found_data = false;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;

        if pos + chunk_size > data.len() && chunk_id != b"data" {
            return Err(EngineError::InvalidMedia("truncated WAV chunk".to_string()));
        }

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(EngineError::InvalidMedia(
                    "invalid WAV fmt chunk".to_string(),
                ));
            }
            channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            sample_rate =
                u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
            found_fmt = true;
        } else if chunk_id == b"data" {
            data_offset = pos;
            data_len = chunk_size.min(total_len.saturating_sub(pos));
            found_data = true;
            break;
        }

        pos = pos.saturating_add(chunk_size);
        if chunk_size % 2 == 1 {
            pos = pos.saturating_add(1);
        }
    }

    if !found_fmt || !found_data || channels == 0 || sample_rate == 0 || bits_per_sample == 0 {
        return Err(EngineError::InvalidMedia(
            "incomplete or corrupted WAV metadata".to_string(),
        ));
    }

    Ok(WavInfo {
        channels,
        sample_rate,
        bits_per_sample,
        data_offset,
        data_len,
    })
}

/// A canonical 44-byte header followed by `pcm_len` bytes filled by `fill`.
fn build_wav_with(
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<Vec<u8>> {
    let byte_rate = sample_rate * (channels as u32) * (bits_per_sample as u32) / 8;
    let block_align = channels * (bits_per_sample / 8);
    let data_size = pcm_len as u32;
    let riff_size = 36 + data_size;

    let mut out = Vec::with_capacity(44 + pcm_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    let head = out.len();
    out.resize(head + pcm_len, 0);
    fill(&mut out[head..])?;
    Ok(out)
}

fn preprocess_wav(
    data: &[u8],
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    let info = parse_wav(data)?;
    let pcm_all = &data[info.data_offset..info.data_offset + info.data_len];
    split_wav(&info, detected_mime, cfg, |offset, buf| {
        buf.copy_from_slice(&pcm_all[offset..offset + buf.len()]);
        Ok(())
    })
}

/// Cuts the PCM into overlapping windows; `read_pcm(offset, buf)` fills `buf` with the
/// PCM bytes starting at `offset`.
fn split_wav(
    info: &WavInfo,
    detected_mime: String,
    cfg: &PreprocessingConfig,
    mut read_pcm: impl FnMut(usize, &mut [u8]) -> Result<()>,
) -> Result<PreprocessedInput> {
    let bytes_per_sample = ((info.bits_per_sample / 8) as usize).max(1);
    let frame_size = (info.channels as usize) * bytes_per_sample;
    let bytes_per_sec = (info.sample_rate as usize) * frame_size;

    if bytes_per_sec == 0 || info.data_len == 0 {
        return Err(EngineError::InvalidMedia(
            "WAV audio contains no PCM frames".to_string(),
        ));
    }

    let total_duration_ms = ((info.data_len as u128 * 1000) / bytes_per_sec as u128) as u64;
    let window_secs = cfg.audio_window_secs.max(1) as usize;
    let overlap_secs = (cfg.audio_overlap_secs as usize).min(window_secs.saturating_sub(1));

    let window_bytes = window_secs * bytes_per_sec;
    let step_bytes = (window_secs - overlap_secs).max(1) * bytes_per_sec;
    let pcm_len = info.data_len;

    let mut chunks = Vec::new();
    let mut offset = 0usize;
    let mut chunk_id = 0usize;

    while offset < pcm_len {
        let end = (offset + window_bytes).min(pcm_len);
        // Align to frame_size
        let aligned_end = offset + ((end - offset) / frame_size) * frame_size;
        let seg_len = aligned_end.max(offset) - offset;
        if seg_len == 0 {
            break;
        }

        let start_ms = ((offset as u128 * 1000) / bytes_per_sec as u128) as u64;
        let end_ms = ((aligned_end as u128 * 1000) / bytes_per_sec as u128) as u64;
        let seg_wav = build_wav_with(
            info.channels,
            info.sample_rate,
            info.bits_per_sample,
            seg_len,
            |buf| read_pcm(offset, buf),
        )?;

        chunks.push(MultimodalChunk {
            chunk_id,
            modality: Modality::Audio,
            text: None,
            images: Vec::new(),
            audio: Some(AudioPayload {
                mime_type: "audio/wav".to_string(),
                bytes: seg_wav.into(),
                duration_ms: end_ms.saturating_sub(start_ms),
            }),
            provenance: Provenance {
                modality: Modality::Audio,
                chunk_id: Some(chunk_id),
                char_start: None,
                char_end: None,
                frame_index: None,
                start_ms: Some(start_ms),
                end_ms: Some(end_ms.max(start_ms + 1)),
                evidence: None,
                bbox: None,
                verified: None,
                doc: Default::default(),
            },
        });

        chunk_id += 1;
        if aligned_end >= pcm_len {
            break;
        }
        offset = offset.saturating_add(step_bytes);
    }

    Ok(PreprocessedInput {
        columns: None,
        table_name: None,
        modality: Modality::Audio,
        detected_mime,
        duration_ms: Some(total_duration_ms),
        chunks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_split_matches_in_memory_split() {
        let pcm: Vec<u8> = (0..16000u32 * 2 * 75)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        let wav = build_wav_with(1, 16000, 16, pcm.len(), |b| {
            b.copy_from_slice(&pcm);
            Ok(())
        })
        .unwrap();
        let cfg = PreprocessingConfig::default();
        let mem = preprocess_wav(&wav, "audio/wav".into(), &cfg).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.wav");
        std::fs::write(&path, &wav).unwrap();
        let file = preprocess_wav_file(&path, "audio/wav".into(), &cfg).unwrap();
        assert!(mem.chunks.len() > 1, "75 s of audio spans several windows");
        assert_eq!(mem.chunks.len(), file.chunks.len());
        for (a, b) in mem.chunks.iter().zip(&file.chunks) {
            assert_eq!(
                a.audio.as_ref().unwrap().bytes,
                b.audio.as_ref().unwrap().bytes
            );
            assert_eq!(a.provenance, b.provenance);
        }
    }
}
