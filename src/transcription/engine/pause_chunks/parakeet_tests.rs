//! Live text on offline Linux Parakeet models. Keep capture and final audio
//! real, substituting a deterministic decoder for model inference.
use std::sync::mpsc;
use std::time::Duration;

use super::*;
use crate::audio::CaptureInstant;
use crate::dictation::{DictationCapture, Finish, live_text};
use crate::transcription::engine::TranscriptionEngine;
use crate::transcription::models::TranscriptionModelId;
use crate::transcription::pause_segmenter::tests::utterance;

fn v3() -> TranscriptionSelection {
    TranscriptionSelection {
        model: TranscriptionModelId::ParakeetV3,
        language: "it".into(),
    }
}

#[test]
fn parakeet_live_text_waits_for_the_engine_and_preserves_the_finished_clip() {
    let (engine, commands) = TranscriptionEngine::for_test_with_selection(v3(), false);
    let engine = Arc::new(engine);
    engine.share();
    let audio = utterance(&[(2_300, 0)], -75.0);
    let start = CaptureInstant::from_nanos(60_000_000_000);
    let end = start + Duration::from_millis(2_300);
    let mut clips = Vec::new();
    for enabled in [false, true] {
        crate::labs::apply(&crate::app_settings::LabsSettings {
            live_text: enabled,
            ..Default::default()
        });
        let _practice = live_text::demand();
        let mut capture = DictationCapture::new(16_000);
        capture.start_programmatic_at(start);
        capture.begin_stream(&engine);
        engine.dictating.store(true, Ordering::Release);
        capture.ingest(&audio[..1_700 * 16], start + Duration::from_millis(1_700));
        assert!(commands.try_recv().is_err(), "another job owns the model");
        engine.dictating.store(false, Ordering::Release);
        capture.ingest(&audio[1_700 * 16..], end);
        if enabled {
            let Command::PreEncodeChunk(chunk) = commands.try_recv().unwrap() else {
                panic!("expected a preview");
            };
            assert!(chunk.preview);
            handle_chunk(&mut None, chunk, |_, _, _| {
                Ok(Heard {
                    text: "Buongiorno".into(),
                    language: None,
                })
            });
            let partial = capture.report_live_text().unwrap();
            assert_eq!(partial.tentative, "Buongiorno");
            assert_eq!(live_text::current(), Some(partial));
        }
        assert!(commands.try_recv().is_err());
        let Finish::Transcribe(clip) = capture.finish(end) else {
            panic!("expected a complete clip");
        };
        assert!(live_text::current().is_none());
        clips.push(clip.into_transcription_samples());
    }
    assert!(!clips[0].is_empty());
    assert_eq!(clips[0], clips[1]);
    crate::labs::apply(&Default::default());
}

/// Parakeet v3 previews while speaking on Linux (Labs › Live text), one
/// reading at a time and only past 1.5 s, and keeps release on the
/// ordinary path.
#[test]
fn parakeet_v3_previews_while_speaking_one_reading_at_a_time() {
    let (tx, rx) = mpsc::channel();
    let mut chunks = PauseChunks::new(1, v3(), Arc::default(), tx);
    assert!(!chunks.enable_preview(false));
    assert!(!chunks.speculating());
    let audio = utterance(&[(3_000, 100)], -75.0);
    let preview = || {
        let Command::PreEncodeChunk(chunk) = rx.try_recv().unwrap() else {
            panic!("expected PreEncodeChunk");
        };
        assert!(chunk.preview && rx.try_recv().is_err());
        chunk
    };
    // Without Live text nothing is read early.
    chunks.observe(&audio[..200 * 16]);
    assert_eq!(rx.try_iter().count(), 0);
    assert!(chunks.enable_preview(true));
    // Nor under 1.5 s, too little audio to tell the language from.
    for end in (200 * 16..=1_400 * 16).step_by(320) {
        chunks.observe(&audio[..end]);
    }
    assert_eq!(rx.try_iter().count(), 0);
    for end in (1_400 * 16..=1_700 * 16).step_by(320) {
        chunks.observe(&audio[..end]);
    }
    // One reading of everything so far, at the first speech frame from
    // 1.5 s on (the test speech has short gaps); the next waits for the
    // engine.
    let first = preview();
    let read = first.samples.len();
    assert!((1_500 * 16..1_600 * 16).contains(&read), "{read}");
    // Even after another half second, don't queue behind a slow reading.
    chunks.observe(&audio[..2_200 * 16]);
    assert!(rx.try_recv().is_err());
    let cancel = first.cancel.clone();
    handle_chunk(&mut None, first, |_, _, _| Err("no hypothesis".into()));
    chunks.observe(&audio[..2_220 * 16]);
    let second = preview();
    assert!(second.samples.len() >= read + 8_000);
    assert!(cancel.is_cancelled());
    assert!(!chunks.prepare_release(&audio));
    assert!(second.cancel.is_cancelled());
    handle_chunk(&mut None, second, |_, _, _| panic!("cancelled at key-up"));
    chunks.observe(&audio[..2_900 * 16]);
    assert!(rx.try_recv().is_err(), "no new preview in the release tail");
    assert!(chunks.into_finish().is_none());
}

#[test]
fn parakeet_preview_uses_trimmed_duration_and_never_seals_provisional_words() {
    let (tx, rx) = mpsc::channel();
    let model = TranscriptionSelection {
        model: TranscriptionModelId::ParakeetV2,
        language: "en".into(),
    };
    let mut chunks = PauseChunks::new(1, model, Arc::default(), tx);
    assert!(chunks.enable_preview(true));
    let audio = utterance(&[(0, 1_000), (4_500, 800)], -75.0);
    let next = || {
        let Command::PreEncodeChunk(chunk) = rx.try_recv().unwrap() else {
            panic!("expected a chunk");
        };
        chunk
    };
    let mut cache = None;
    chunks.observe(&audio[..1_700 * 16]);
    handle_chunk(&mut cache, next(), |_, _, _| {
        panic!("too little after trim")
    });
    assert!(chunks.take_preview().is_none());
    chunks.observe(&audio[..2_600 * 16]);
    handle_chunk(&mut cache, next(), |_, samples, _| {
        assert!(samples.len() >= PREVIEW_MIN_PIECE_SAMPLES);
        Ok(Heard {
            text: "provisional".into(),
            language: None,
        })
    });
    assert_eq!(chunks.take_preview().unwrap().tentative, "provisional");
    assert!(cache.is_none());
    chunks.observe(&audio[..3_200 * 16]);
    let pending = next();
    chunks.observe(&audio);
    assert!(pending.cancel.is_cancelled());
    let sealed = next();
    assert!(!sealed.preview && sealed.attempt.is_none());
    assert_eq!(sealed.samples, audio[..chunks.sealed_end()]);
    assert_eq!(chunks.submitted_chunks(), 1);
}
