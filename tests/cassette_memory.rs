//! Replaying a recorded audio answer for a clip whose bytes differ from the recording (CI's
//! ffmpeg resamples the benchmark's MP3s a little differently from the one that recorded
//! them) stays small in memory. The media-free lookup used to copy every sample into an
//! `f64` vector, 4 bytes of heap per byte of PCM: 2 MB a clip on Linux, which alone failed
//! the benchmark's 2x memory gate on every push to main. One test only: the heap counter
//! is process-wide.

use std::sync::Arc;

use ontology_engine::bench::heap::{self, CountingAlloc};
use ontology_engine::ir::Modality;
use ontology_engine::preprocess::AudioPayload;
use ontology_engine::provider::cassette::{CassetteMode, CassetteProvider};
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::{CompletionRequest, ModelProvider};

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// A 16 kHz mono WAV of `secs` seconds; `encoder_tag` adds the LIST chunk another ffmpeg
/// build writes, and `noise` shifts every sample a little, as another resampler does.
fn wav(secs: u32, encoder_tag: bool, noise: i16) -> Vec<u8> {
    let n = 16_000 * secs;
    let mut pcm = Vec::with_capacity(n as usize * 2);
    for i in 0..n {
        let loud = if (i / 8_000) % 2 == 0 { 9_000.0 } else { 900.0 };
        let s = ((i as f32 * 0.07).sin() * loud) as i16;
        pcm.extend_from_slice(&s.saturating_add(noise * (i % 3) as i16).to_le_bytes());
    }
    let mut chunks = Vec::new();
    chunks.extend_from_slice(b"fmt ");
    chunks.extend_from_slice(&16u32.to_le_bytes());
    chunks.extend_from_slice(&[1, 0, 1, 0]);
    chunks.extend_from_slice(&16_000u32.to_le_bytes());
    chunks.extend_from_slice(&32_000u32.to_le_bytes());
    chunks.extend_from_slice(&[2, 0, 16, 0]);
    if encoder_tag {
        chunks.extend_from_slice(b"LIST");
        chunks.extend_from_slice(&10u32.to_le_bytes());
        chunks.extend_from_slice(b"INFOLavf60");
    }
    chunks.extend_from_slice(b"data");
    chunks.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    chunks.extend_from_slice(&pcm);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(4 + chunks.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&chunks);
    out
}

fn request(audio: Vec<u8>) -> CompletionRequest {
    CompletionRequest {
        max_tokens: None,
        modality: Modality::Audio,
        system_prompt: "Transcribe and extract.".into(),
        user_prompt: "One clip.".into(),
        images: Vec::new(),
        audio: Some(AudioPayload {
            mime_type: "audio/wav".into(),
            bytes: audio.into(),
            duration_ms: 15_000,
        }),
        json_schema: None,
        model_override: Some("m".into()),
        temperature: None,
    }
}

#[tokio::test]
async fn replaying_a_resampled_clip_does_not_copy_its_samples() {
    let dir = tempfile::tempdir().unwrap();
    let inner = Arc::new(MockModelProvider::new("rec").with_handler(|_, _| Ok("ok".into())));
    let rec = CassetteProvider::new(
        dir.path(),
        CassetteMode::Record { budget_usd: 1.0 },
        inner.clone(),
    )
    .with_simulated_latency(false);
    rec.complete(request(wav(15, false, 0))).await.unwrap();

    let play = CassetteProvider::new(dir.path(), CassetteMode::Replay, inner)
        .with_simulated_latency(false);
    let clip = wav(15, true, 1);
    let pcm_bytes = clip.len();
    let req = request(clip);
    assert_ne!(
        CassetteProvider::request_key("m", &req),
        CassetteProvider::request_key("m", &request(wav(15, false, 0))),
        "the clip must miss the exact key and go through the media-free lookup"
    );

    let base = heap::reset_peak();
    let res = play.complete(req).await.expect("resampled clip replays");
    let grew = heap::peak().saturating_sub(base);
    assert_eq!(res.content, "ok");
    // The lookup reads the clip in place: well under one copy of it.
    assert!(
        grew < pcm_bytes / 2,
        "replay allocated {grew} bytes for a {pcm_bytes}-byte clip"
    );
}
