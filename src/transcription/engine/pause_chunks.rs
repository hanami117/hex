//! Background offline encoding of completed pause-separated chunks during
//! long dictations.
//!
//! When a capture has no live stream (for example Unified English with Live
//! Text off, or a non-streaming GGUF model), short dictations normally send
//! nothing until release. Fast Cohere also pre-encodes short phrases. Once
//! the speaker talks past the dictation minimum and pauses cleanly, each
//! sealed chunk runs through the exact same offline whole-clip decoder on the
//! single [`TranscriptionEngine`] thread while capture continues. Release then
//! decodes only the unencoded tail and joins the pieces in order.
//!
//! Labs › Words on screen reads the window as the capture becomes real, long
//! before the first chunk seals, so each chunk is decoded with the terms that
//! read found by then ([`crate::dictation::screen_vocabulary::live`]). Release
//! keeps the chunks only when every one heard exactly the capture's final
//! terms; a read that landed after a chunk sealed decodes the whole clip.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use transcribe_cpp::CancelToken;

use crate::transcription::models::TranscriptionSelection;
use crate::transcription::pause_segmenter::{FRAME_SAMPLES, PauseSegmenter, SpeechFrames};

use super::{Command, HeldModel, Job, Offline, Source, Transcribed, Worker, held};
use crate::transcription::Heard;

/// Most sealed chunks allowed to be queued or running on the engine at once.
/// Keeps the queue strictly bounded on slow devices; any pause that arrives
/// while full stays unsealed so the next pause or release picks it up cleanly.
const MAX_IN_FLIGHT_CHUNKS: usize = 2;
/// Release speculation replaces stale attempts as the tail arrives. Those
/// attempts stay counted until the engine reaches their cancellation, so the
/// time-critical final attempt needs one more slot than background work.
const MAX_IN_FLIGHT_RELEASE_ATTEMPTS: usize = 3;
/// Leading room audio kept before the first non-quiet frame of a chunk (100 ms
/// at 16 kHz). Keeps opening phonemes intact while preventing long inter-chunk
/// pauses at the start of a slice from biasing Unified English into
/// unpunctuated output.
const CHUNK_LEAD_IN_SAMPLES: usize = 1_600;
/// Maximum quiet tail sent to the decoder (80 ms at 16 kHz).
const CHUNK_TAIL_SAMPLES: usize = 1_280;
/// The shortest unsealed piece an offline preview reads (1.5 s at 16 kHz).
/// Parakeet v3 tells the language from the audio alone, and on less than
/// this it often reads the opening words of a non-English dictation as
/// English before correcting itself.
const PREVIEW_MIN_PIECE_SAMPLES: usize = 24_000;

/// One capture's background pause-chunk pre-encoder.
///
/// Short dictations that never cross a pause cut submit zero commands and fall
/// straight through to the untouched single-clip offline path. Dropping before
/// finish (cancel, short tap, near-silent discard, or model/vocabulary
/// mismatch) aborts any in-flight chunk and discards cached results.
pub struct PauseChunks {
    id: u64,
    selection: TranscriptionSelection,
    /// Where each sealed chunk reads the capture's screen terms so far.
    screen_terms: fn() -> Vec<String>,
    /// The screen terms the submitted chunks were decoded with, and whether
    /// they differed from one chunk to the next.
    heard: Option<Vec<String>>,
    mixed_terms: bool,
    cancel: CancelToken,
    in_flight: Arc<AtomicUsize>,
    requests: Arc<AtomicU64>,
    commands: Sender<Command>,
    segmenter: PauseSegmenter,
    partials: Option<super::Partials>,
    seen: u64,
    preview: Option<Arc<Attempt>>,
    speculate: bool,
    /// Reads the unsealed audio while the speaker talks, for Labs › Live
    /// text, without `speculate`'s release work.
    preview_offline: bool,
    release: bool,
    preview_end: usize,
    scanned: usize,
    sealed_end: usize,
    /// A positive detector verdict for this capture's first untrimmed piece.
    speech_prefix: Arc<OnceLock<usize>>,
    submitted: usize,
    finished: bool,
}

impl PauseChunks {
    pub(super) fn new(
        id: u64,
        selection: TranscriptionSelection,
        requests: Arc<AtomicU64>,
        commands: Sender<Command>,
    ) -> Self {
        use crate::transcription::models::TranscriptionModelId;
        let fast = crate::labs::feature_on(crate::labs::Feature::CohereFast);
        // Safe end-of-utterance speculation and release-tail overlap apply to
        // English Cohere 2 Nano on macOS even when `cohere_fast` is off, while
        // keeping `for_dictation()` (650 ms pause) so expressive mid-sentence
        // pauses are never chopped.
        let speculate = cfg!(target_os = "macos")
            && selection.model == TranscriptionModelId::CohereTranscribe2Nano
            && selection.language == "en";
        #[cfg(test)]
        let speculate = speculate && std::env::var_os("HEX_BENCH_BASELINE").is_none();
        // Linux has no Nano release speculation, but an offline Parakeet reads
        // a few seconds of audio fast enough to show provisional words twice a
        // second (Labs › Live text). Its release and final text stay the
        // ordinary pause-chunk path.
        let preview_offline = !speculate
            && cfg!(target_os = "linux")
            && matches!(
                selection.model,
                TranscriptionModelId::ParakeetV3 | TranscriptionModelId::ParakeetV2
            );
        let segmenter = match selection.model {
            TranscriptionModelId::CohereTranscribe2Nano if fast && selection.language == "en" => {
                PauseSegmenter::for_english_nano()
            }
            TranscriptionModelId::CohereTranscribe2
            | TranscriptionModelId::CohereTranscribe2Nano
                if fast =>
            {
                PauseSegmenter::for_cohere()
            }
            _ => PauseSegmenter::for_dictation(),
        };
        Self {
            id,
            selection,
            screen_terms: crate::dictation::screen_vocabulary::live,
            heard: None,
            mixed_terms: false,
            cancel: CancelToken::new(),
            in_flight: Arc::new(AtomicUsize::new(0)),
            requests,
            commands,
            segmenter,
            partials: None,
            seen: 0,
            preview: None,
            speculate,
            preview_offline,
            release: false,
            preview_end: 0,
            scanned: 0,
            sealed_end: 0,
            speech_prefix: Arc::default(),
            submitted: 0,
            finished: false,
        }
    }

    pub(crate) fn confirmed_speech(&self, released: usize) -> bool {
        self.speech_prefix.get().is_some_and(|&end| end <= released)
    }

    pub(crate) fn speculating(&self) -> bool {
        self.speculate
    }

    /// Whether this capture can show provisional words (Labs › Live text):
    /// Nano's speculation, or an offline model's previews while speaking.
    pub(crate) fn previews(&self) -> bool {
        self.speculate || self.preview_offline
    }

    /// Exercise the macOS English Nano path with synthetic audio on every
    /// CI host, checking the real platform default before overriding it.
    #[cfg(test)]
    pub(crate) fn emulate_nano_speculation(&mut self) {
        let baseline = std::env::var_os("HEX_BENCH_BASELINE").is_some();
        assert_eq!(self.speculate, cfg!(target_os = "macos") && !baseline);
        self.speculate = true;
    }

    pub(crate) fn enable_preview(&mut self) {
        self.partials = Some(super::Partials::default());
    }

    pub(crate) fn take_preview(&mut self) -> Option<super::Partial> {
        self.partials.as_ref()?.newer_than(&mut self.seen)
    }

    /// Scans newly available 16 kHz audio in final-clip coordinates and
    /// enqueues any newly sealed pause-separated chunk to the engine.
    pub(crate) fn observe(&mut self, recorded: &[f32]) {
        if recorded.len() <= self.scanned {
            return;
        }
        let fresh = &recorded[self.scanned..];
        self.scanned = recorded.len();
        for block in fresh.chunks(FRAME_SAMPLES) {
            let Some(cut) = self.segmenter.push(block) else {
                continue;
            };
            self.seal_cut(recorded, cut);
        }
        self.preview_speech(recorded);
    }

    /// Confirms a pause cut and queues its decode. A speculative attempt is
    /// reused only for exactly the same endpoint and vocabulary; anything else
    /// is cancelled so the engine does not spend the release tail finishing it.
    fn seal_cut(&mut self, recorded: &[f32], cut: usize) {
        if cut <= self.sealed_end || cut > recorded.len() {
            return;
        }
        if !self.release && self.in_flight.load(Ordering::Acquire) >= MAX_IN_FLIGHT_CHUNKS {
            self.segmenter.set_piece_start(self.sealed_end);
            return;
        }
        let samples = recorded[self.sealed_end..cut].to_vec();
        let screen_terms = (self.screen_terms)();
        let attempt = self.preview.take().filter(|attempt| {
            let matches = attempt.end == cut && attempt.terms == screen_terms;
            if !matches {
                attempt.cancel.cancel();
            }
            matches
        });
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.requests.fetch_add(1, Ordering::AcqRel);
        let command = Command::PreEncodeChunk(PreEncodeChunk {
            session: self.id,
            partials: self.partials.clone(),
            preview: false,
            speech_prefix: (self.speculate && !self.release && self.sealed_end == 0)
                .then(|| self.speech_prefix.clone()),
            attempt,
            selection: self.selection.clone(),
            cancel: self.cancel.clone(),
            in_flight: self.in_flight.clone(),
            samples,
            screen_terms: screen_terms.clone(),
        });
        if self.commands.send(command).is_ok() {
            self.sealed_end = cut;
            self.segmenter.confirm_cut(cut);
            self.submitted += 1;
            match &self.heard {
                Some(heard) => self.mixed_terms |= *heard != screen_terms,
                None => self.heard = Some(screen_terms),
            }
        } else {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn cancel_preview(&mut self) {
        if let Some(attempt) = self.preview.take() {
            attempt.cancel.cancel();
        }
    }

    /// Once the unsealed piece is long enough to tell its language, each half
    /// second of new speech asks for another provisional reading of it, only
    /// while the engine is idle, so readings never queue behind each other or
    /// delay a sealed chunk. A pause seals the chunk instead, and release
    /// cancels whatever reading is still running.
    fn preview_while_speaking(&mut self, recorded: &[f32]) {
        if self.partials.is_none()
            || !self.segmenter.speaking()
            || self.in_flight.load(Ordering::Acquire) != 0
            || recorded.len() < self.sealed_end + PREVIEW_MIN_PIECE_SAMPLES
            || recorded.len() < self.preview_end.max(self.sealed_end) + 8_000
        {
            return;
        }
        self.cancel_preview();
        self.submit_preview(recorded, recorded.len(), false);
    }

    fn preview_speech(&mut self, recorded: &[f32]) {
        if !self.speculate {
            if self.preview_offline {
                self.preview_while_speaking(recorded);
            }
            return;
        }
        if self.release {
            self.preview_release(recorded, false);
            return;
        }
        // Cancel any stale end-of-utterance preview the instant speech resumes
        // so mid-sentence pauses never keep the engine busy.
        if self.partials.is_none() && self.segmenter.quiet_frames() == 0 {
            self.cancel_preview();
        }
        let fast = self.fast_english_nano();
        // Start at the pause midpoint. A real cut can claim this attempt
        // only for exactly the same audio and vocabulary. The HUD may request a
        // provisional reading twice a second with either pause policy.
        let predicted = if fast {
            self.segmenter.predicted_cut()
        } else {
            self.segmenter.speculative_end_cut()
        };
        let end = if let Some(cut) = predicted {
            if self.preview.as_ref().is_some_and(|a| a.end == cut) {
                return;
            }
            self.cancel_preview();
            cut
        } else if self.partials.is_some()
            && self.segmenter.speaking()
            && recorded.len() >= self.preview_end.max(self.sealed_end) + 8_000
        {
            recorded.len()
        } else {
            return;
        };
        self.submit_preview(recorded, end, false);
    }

    /// Key-up is the strongest end-of-dictation signal Hex gets. Decode the
    /// piece immediately with silence filling the unarrived tail, then keep
    /// the result only when the real frames prove that projection right.
    /// Speech in those frames moves the cut, so the attempt is cancelled and
    /// the confirmed path falls back to the audio it actually captured.
    fn preview_release(&mut self, recorded: &[f32], initial: bool) {
        if !initial && self.segmenter.quiet_frames() == 0 {
            self.cancel_preview();
            return;
        }
        let Some(end) = self.segmenter.release_cut() else {
            self.cancel_preview();
            return;
        };
        if self.preview.as_ref().is_some_and(|a| a.end == end) {
            return;
        }
        self.cancel_preview();
        self.submit_preview(recorded, end, true);
    }

    fn submit_preview(&mut self, recorded: &[f32], end: usize, may_queue: bool) {
        let in_flight = self.in_flight.load(Ordering::Acquire);
        let limit = if may_queue {
            MAX_IN_FLIGHT_RELEASE_ATTEMPTS
        } else {
            MAX_IN_FLIGHT_CHUNKS
        };
        if end <= self.sealed_end
            || end - self.sealed_end > 35 * 16_000
            || (in_flight != 0 && (!may_queue || in_flight >= limit))
        {
            return;
        }
        self.preview_end = end;
        let attempt = Arc::new(Attempt {
            end,
            // Half-second HUD updates during speech are not final cuts.
            // Only score a potential pause or an explicit release.
            prepare_cleanup: self.release || !self.segmenter.speaking(),
            terms: (self.screen_terms)(),
            cancel: CancelToken::new(),
            result: OnceLock::new(),
        });
        self.preview = Some(attempt.clone());
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.requests.fetch_add(1, Ordering::AcqRel);
        let available_end = end.min(recorded.len());
        let mut samples = recorded[self.sealed_end..available_end].to_vec();
        samples.resize(end - self.sealed_end, 0.0);
        let command = Command::PreEncodeChunk(PreEncodeChunk {
            session: self.id,
            partials: self.partials.clone(),
            preview: true,
            speech_prefix: None,
            selection: self.selection.clone(),
            cancel: attempt.cancel.clone(),
            in_flight: self.in_flight.clone(),
            samples,
            screen_terms: attempt.terms.clone(),
            attempt: Some(attempt),
        });
        if self.commands.send(command).is_err() {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn fast_english_nano(&self) -> bool {
        self.selection.model
            == crate::transcription::models::TranscriptionModelId::CohereTranscribe2Nano
            && self.selection.language == "en"
            && crate::labs::feature_on(crate::labs::Feature::CohereFast)
    }

    /// Permit Nano to inspect the release tail as it arrives. Only a complete
    /// pause can submit a chunk, and take_usable rejects any prefix past
    /// the actual finish if the capture ended early.
    pub(crate) fn prepare_release(&mut self, recorded: &[f32]) -> bool {
        if self.speculate {
            self.partials = None;
            // In fast mode, a pause already half open before key-up has a
            // decode running at the ordinary cut; confirm that cut once it
            // completes Nano's release pause. In safe mode, `expect_end()`'s
            // `release_cut()` matches `speculative_end_cut()`'s exact endpoint.
            let predicted = if self.fast_english_nano() {
                self.segmenter.predicted_cut()
            } else {
                None
            };
            self.segmenter.expect_end();
            self.release = true;
            if let Some(cut) = predicted {
                self.seal_cut(recorded, cut);
            } else if self.segmenter.release_pause_complete() {
                if let Some(cut) = self.segmenter.release_cut() {
                    self.seal_cut(recorded, cut);
                } else {
                    self.cancel_preview();
                }
            }
            // Keep an in-flight preview at the exact release midpoint.
            self.preview_release(recorded, true);
            true
        } else {
            false
        }
    }

    /// Claims an active release preview whose audio is already fully covered
    /// by the finished clip when 10 ms half-frame silence confirmation ends
    /// before the segmenter's 20 ms frame boundary completes.
    pub(crate) fn claim_release_preview(&mut self, samples: &[f32]) {
        if !self.release || self.segmenter.quiet_frames() < 3 {
            return;
        }
        let Some(end) = self.preview.as_ref().map(|a| a.end) else {
            return;
        };
        if end > self.sealed_end && end <= samples.len() {
            self.seal_cut(samples, end);
        }
    }

    /// Whether the chunks were encoded against `selection`. A capture whose
    /// selection changed mid-hold drops this handle and decodes whole.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        &self.selection == selection
    }

    /// Whether these chunks may stand in for the start of a clip finished
    /// with `selection` and the capture's final `screen_terms`. A model that
    /// reads vocabulary (`uses_terms`) needs every chunk to have heard exactly
    /// those terms; one that ignores them only needs the same model.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn reusable_for(
        &self,
        selection: &TranscriptionSelection,
        screen_terms: &[String],
        uses_terms: bool,
    ) -> bool {
        if !self.matches_selection(selection) {
            return false;
        }
        let heard_these = self.submitted == 0
            || (!self.mixed_terms && self.heard.as_deref() == Some(screen_terms));
        if uses_terms && !heard_these {
            // Counts only: a term is never logged.
            tracing::info!(
                chunks = self.submitted,
                screen_terms = screen_terms.len(),
                heard_terms = self.heard.as_ref().map_or(0, Vec::len),
                "pause chunks heard other screen terms; transcribing the full clip"
            );
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn with_screen_terms(mut self, source: fn() -> Vec<String>) -> Self {
        self.screen_terms = source;
        self
    }

    /// Converts into finish metadata, or `None` when no chunk was submitted so
    /// the finish takes the ordinary single-clip path.
    pub(super) fn into_finish(mut self) -> Option<PauseChunkFinish> {
        self.finished = true;
        (self.submitted > 0).then(|| PauseChunkFinish {
            session: self.id,
            sealed_end: self.sealed_end,
            model: self.selection.model,
            cancel: self.cancel.clone(),
            screen_terms: self.heard.take().unwrap_or_default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn submitted_chunks(&self) -> usize {
        self.submitted
    }

    #[cfg(test)]
    pub(crate) fn sealed_end(&self) -> usize {
        self.sealed_end
    }
}

impl Drop for PauseChunks {
    fn drop(&mut self) {
        self.cancel_preview();
        if !self.finished {
            self.cancel.cancel();
            if self.submitted > 0 {
                let _ = self
                    .commands
                    .send(Command::CancelChunks { session: self.id });
            }
        }
    }
}

// The same engine thread runs the attempt before the confirmed cut.
// A missing result simply falls back to the ordinary decode.
struct Attempt {
    end: usize,
    prepare_cleanup: bool,
    terms: Vec<String>,
    cancel: CancelToken,
    result: OnceLock<Heard>,
}

/// One pause-separated chunk queued for offline decoding on the engine.
pub(crate) struct PreEncodeChunk {
    preview: bool,
    speech_prefix: Option<Arc<OnceLock<usize>>>,
    attempt: Option<Arc<Attempt>>,
    partials: Option<super::Partials>,
    pub(super) session: u64,
    pub(super) selection: TranscriptionSelection,
    pub(super) cancel: CancelToken,
    pub(super) in_flight: Arc<AtomicUsize>,
    pub(super) samples: Vec<f32>,
    /// Labs › Words on screen's terms for this capture when it sealed.
    pub(super) screen_terms: Vec<String>,
}

/// Finish-time descriptor verifying that the engine's cached chunks cover
/// `0..sealed_end` of the final clip contiguously.
pub(crate) struct PauseChunkFinish {
    pub(super) session: u64,
    pub(super) sealed_end: usize,
    model: crate::transcription::models::TranscriptionModelId,
    pub(super) cancel: CancelToken,
    /// Labs › Words on screen's terms the chunks were decoded with, so a join
    /// keeps a term's capital.
    pub(super) screen_terms: Vec<String>,
}

/// Cached chunk transcripts held on the engine thread for the active capture.
pub(super) struct ChunkCache {
    session: u64,
    covered_samples: usize,
    texts: Vec<String>,
    /// The language the model reported for each of `texts`, if any.
    languages: Vec<Option<String>>,
    /// Where each of `texts` lies in the capture's clip, so a seam can be
    /// decoded again without the rest of the clip.
    spans: Vec<Range<usize>>,
    /// The model selection the chunks were decoded with.
    selection: Option<TranscriptionSelection>,
    failed: bool,
    /// Untrimmed audio of the last sealed question, until its next piece.
    pending_question: Option<(usize, Vec<f32>)>,
}

/// The cached transcripts that cover a finish's sealed prefix.
pub(super) struct Prefix {
    pub(super) texts: Vec<String>,
    pub(super) languages: Vec<Option<String>>,
    pub(super) spans: Vec<Range<usize>>,
    pub(super) selection: Option<TranscriptionSelection>,
}

impl ChunkCache {
    pub(super) fn matches(&self, session: u64) -> bool {
        self.session == session
    }
}

struct InFlightGuard(Arc<AtomicUsize>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Decodes one sealed chunk on the worker thread using `run_chunk`, updating
/// `cache`. Any cancellation, model mismatch, or decode failure marks the
/// session unusable so release falls back to decoding the full clip.
pub(super) fn handle_chunk(
    cache: &mut Option<ChunkCache>,
    chunk: PreEncodeChunk,
    run_chunk: impl FnOnce(&TranscriptionSelection, Vec<f32>, &CancelToken) -> Result<Heard, String>,
) {
    let _guard = InFlightGuard(chunk.in_flight);
    if chunk.cancel.is_cancelled() {
        return;
    }
    // A preview never changes the cached prefix or its coverage, even
    // when interrupted by the real cut or by key-up.
    if chunk.preview {
        let samples = trim_leading_silence(trim_trailing_silence(chunk.samples));
        let started = Instant::now();
        let result = run_chunk(&chunk.selection, samples, &chunk.cancel);
        tracing::debug!(
            decode_us = started.elapsed().as_micros(),
            cancelled = chunk.cancel.is_cancelled(),
            "dictation preview finished"
        );
        if let Ok(heard) = result
            && !chunk.cancel.is_cancelled()
            && !heard.text.trim().is_empty()
            && (chunk.partials.is_some() || chunk.attempt.is_some())
        {
            let prefix = cache
                .as_ref()
                .filter(|c| c.matches(chunk.session) && !c.failed)
                .map(|c| c.texts.as_slice())
                .unwrap_or_default();
            let candidate = join_transcripts(prefix, &heard.text, &chunk.screen_terms);
            if let Some(attempt) = chunk.attempt {
                if attempt.prepare_cleanup {
                    crate::dictation::cleanup::prefetch(
                        &candidate,
                        Some(chunk.selection.model),
                        &chunk.selection.language,
                    );
                }
                let _ = attempt.result.set(heard);
            }
            if let Some(partials) = chunk.partials {
                partials.publish(super::Partial {
                    stable: String::new(),
                    tentative: candidate,
                });
            }
        }
        return;
    }
    let entry = match cache {
        Some(existing) if existing.session == chunk.session => existing,
        slot => slot.insert(ChunkCache {
            session: chunk.session,
            covered_samples: 0,
            texts: Vec::new(),
            languages: Vec::new(),
            spans: Vec::new(),
            selection: Some(chunk.selection.clone()),
            failed: false,
            pending_question: None,
        }),
    };
    if entry.failed {
        return;
    }
    let chunk_len = chunk.samples.len();
    // Only a confirmed positive from sample zero survives to release. A
    // preview may contain projected silence and never supplies this proof.
    let detected = if let Some(prefix) = &chunk.speech_prefix
        && crate::transcription::speech_detector::confirmed_prefix(&chunk.samples)
    {
        let _ = prefix.set(chunk_len);
        Some(true)
    } else {
        crate::transcription::speech_detector::contains_speech(&chunk.samples)
    };
    let unheard = detected == Some(false);
    if !worth_decoding(unheard, &chunk.samples) {
        entry.covered_samples += chunk_len;
        return;
    }
    let started = Instant::now();
    let cached = chunk.attempt.as_ref().and_then(|a| a.result.get());
    let result = match cached {
        Some(heard) => Ok(heard.clone()),
        None => {
            let samples = trim_leading_silence(trim_trailing_silence(chunk.samples));
            run_chunk(&chunk.selection, samples, &chunk.cancel)
        }
    };
    match result {
        Ok(heard) if !chunk.cancel.is_cancelled() => {
            let text = drop_silence_phrase(unheard, heard.text);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                entry.texts.push(trimmed.to_string());
                if let Some(partials) = chunk.partials {
                    let candidate = join_transcripts(&entry.texts, "", &chunk.screen_terms);
                    if cached.is_none() && chunk.selection.model == crate::transcription::models::TranscriptionModelId::CohereTranscribe2Nano {
                        crate::dictation::cleanup::prefetch(
                            &candidate,
                            Some(chunk.selection.model),
                            &chunk.selection.language,
                        );
                    }
                    // A seam repair or updated screen terms can still change the result.
                    partials.publish(super::Partial {
                        stable: String::new(),
                        tentative: candidate,
                    });
                }
                entry.languages.push(heard.language);
                let start = entry.covered_samples;
                entry.spans.push(start..start + chunk_len);
            } else if detected == Some(true) {
                // The detector confirmed speech in this chunk and the decoder
                // returned none of it. Counting it as covered would let
                // release reuse an empty prefix and drop the clause (#3900);
                // fail the cache so release transcribes the whole clip.
                tracing::warn!(
                    session = chunk.session,
                    chunk_ms = chunk_len / 16,
                    "a pause chunk with speech decoded empty; transcribing the full clip"
                );
                entry.failed = true;
                return;
            }
            entry.covered_samples += chunk_len;
            tracing::debug!(
                session = chunk.session,
                chunk_ms = chunk_len / 16,
                decode_ms = started.elapsed().as_millis(),
                reused = cached.is_some(),
                chunks = entry.texts.len(),
                "pre-encoded dictation pause chunk"
            );
        }
        Ok(_) => {
            entry.failed = true;
        }
        Err(reason) => {
            tracing::warn!(
                session = chunk.session,
                %reason,
                "background pause chunk failed; will transcribe full clip on finish"
            );
            entry.failed = true;
        }
    }
}

/// Claims the cached prefix texts when they cover `0..finish.sealed_end`
/// contiguously and without error.
pub(super) fn take_usable(
    cache: &mut Option<ChunkCache>,
    finish: &PauseChunkFinish,
    clip_len: usize,
) -> Result<Prefix, &'static str> {
    let cached = cache.take();
    if finish.sealed_end > clip_len {
        return Err("sealed chunks exceeded the clip's end");
    }
    let Some(entry) = cached.filter(|entry| entry.session == finish.session) else {
        return Err("pre-encoded pause chunks were not available");
    };
    if entry.failed {
        return Err("a pre-encoded pause chunk failed");
    }
    if entry.covered_samples != finish.sealed_end {
        return Err("pre-encoded pause chunks did not cover the sealed prefix");
    }
    Ok(Prefix {
        texts: entry.texts,
        languages: entry.languages,
        spans: entry.spans,
        selection: entry.selection,
    })
}

/// Whether a pause chunk or the tail after the last one goes to the decoder.
/// The speech detector alone misses short, soft last words ("they can't
/// be", "way too token heavy") on a few hundred milliseconds of audio, and a
/// skipped tail drops them from the dictation. Audio with any frame at
/// speech level is decoded; only a piece that is quiet by both measures is
/// skipped. `unheard` is [`detector_heard_nothing`] for the same samples.
fn worth_decoding(unheard: bool, samples: &[f32]) -> bool {
    !unheard || speech_level(samples)
}

/// Whether the speech detector ran and heard no speech in `samples`, so the
/// piece reached the decoder only by its level ([`worth_decoding`]).
pub(super) fn detector_heard_nothing(samples: &[f32]) -> bool {
    !crate::transcription::gguf_session::chunk_may_hold_speech(samples)
}

/// Drops the decode of a piece the detector heard nothing in when it is only
/// a stock phrase Whisper invents for silence ("Thank you.", "Okay.", #3573),
/// so a breath after the last word no longer appends one.
pub(super) fn drop_silence_phrase(unheard: bool, text: String) -> String {
    if unheard && crate::transcription::subtitle_credits::is_silence_phrase(&text) {
        String::new()
    } else {
        text
    }
}

/// Whether any frame rises to speech over the piece's own noise floor.
fn speech_level(samples: &[f32]) -> bool {
    let mut frames = SpeechFrames::default();
    samples
        .as_chunks::<FRAME_SAMPLES>()
        .0
        .iter()
        .any(|frame| frames.classify(frame).speech)
}

/// Trims excess leading silence before the first non-quiet frame down to
/// [`CHUNK_LEAD_IN_SAMPLES`]. Leaves an all-quiet slice untouched so quiet
/// microphones (#841) are never stripped.
pub(crate) fn trim_leading_silence(mut samples: Vec<f32>) -> Vec<f32> {
    let mut frames = SpeechFrames::default();
    let mut first_active = None;
    for (index, frame) in samples.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        if !frames.classify(frame).quiet {
            first_active = Some(index * FRAME_SAMPLES);
            break;
        }
    }
    if let Some(active) = first_active {
        let trim = active.saturating_sub(CHUNK_LEAD_IN_SAMPLES);
        if trim > 0 {
            samples.drain(..trim);
        }
    }
    samples
}

/// Caps only confirmed quiet tail frames; original sample coverage is counted
/// before this trim, so the next chunk still starts at the pause midpoint.
pub(super) fn trim_trailing_silence(mut samples: Vec<f32>) -> Vec<f32> {
    let frames = samples.as_chunks::<FRAME_SAMPLES>().0;
    // A fixed whole-chunk floor cannot climb into continuous speech.
    let floor = frames
        .iter()
        .map(|frame| SpeechFrames::level_db(frame))
        .fold(f32::INFINITY, f32::min);
    if let Some(index) = frames
        .iter()
        .rposition(|frame| !SpeechFrames::quiet_at(SpeechFrames::level_db(frame), floor))
    {
        let end = (index + 1) * FRAME_SAMPLES;
        samples.truncate(samples.len().min(end + CHUNK_TAIL_SAMPLES));
    }
    samples
}

/// Joins non-empty chunk transcripts and the tail transcript without inserting
/// ASCII spaces between adjacent spaceless CJK characters. A piece that follows
/// one ending without sentence punctuation loses a bogus leading capital, since
/// each chunk was decoded as its own clip: "they No longer" reads "they no
/// longer", while names, acronyms, camelCase, "I", and active terms stay.
pub(super) fn join_transcripts(
    prefix: impl AsRef<[String]>,
    tail: &str,
    terms: &[String],
) -> String {
    let prefix = prefix.as_ref();
    let mut pieces: Vec<String> = Vec::with_capacity(prefix.len() + 1);
    for piece in prefix
        .iter()
        .map(String::as_str)
        .chain(std::iter::once(tail))
    {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let piece = match pieces.last_mut() {
            Some(previous) => super::pause_casing::join(previous, piece, terms),
            None => piece.to_string(),
        };
        pieces.push(piece);
    }
    crate::transcription::cjk_spacing::join_pieces(pieces.iter().map(String::as_str))
}

#[cfg(target_os = "macos")]
pub(super) fn transcribe_dictation_chunk(
    model: &mut HeldModel,
    samples: Vec<f32>,
) -> Result<Heard, String> {
    model
        .transcribe_dictation(samples)
        .map_err(|error| error.to_string())
}

#[cfg(not(target_os = "macos"))]
pub(super) fn transcribe_dictation_chunk(
    model: &mut HeldModel,
    samples: Vec<f32>,
) -> Result<Heard, String> {
    let samples =
        super::padded_whole_clip(samples, crate::labs::skip_pauses(), Some(model.model_id()));
    model
        .transcribe_with_language(&samples)
        .map_err(|error| format!("{error:#}"))
}

impl Worker {
    pub(super) fn pre_encode_chunk(&mut self, chunk: PreEncodeChunk) {
        let running = &self.running;
        let slot = &mut self.slot;
        let held_state = &self.held;
        let screen_terms = chunk.screen_terms.clone();
        // Work only on confirmed cuts during recording. A preview may
        // change, and release already handles every outstanding question.
        let background = !chunk.preview
            && chunk.partials.is_some()
            && chunk.selection.model
                == crate::transcription::models::TranscriptionModelId::CohereTranscribe2Nano
            && chunk.selection.language == "en"
            && chunk.samples.len() <= 35 * 16_000;
        let needs_audio = self
            .chunk_cache
            .as_ref()
            .is_some_and(|c| c.pending_question.is_some())
            || chunk
                .attempt
                .as_ref()
                .and_then(|a| a.result.get())
                .is_none_or(|heard| super::pause_casing::asks_at_seam(&heard.text));
        let audio = (background && needs_audio).then(|| chunk.samples.clone());
        let cancel = chunk.cancel.clone();
        let session = chunk.session;
        crate::dictation::vocabulary::for_capture(&screen_terms, || {
            let mut decode = |selection: &TranscriptionSelection, samples, cancel: &CancelToken| {
                running.enter(cancel);
                let Some(model) = super::reload_if_parked(slot, held_state) else {
                    return Err("the speech model could not be reloaded".into());
                };
                let Some(held_model) = held(model, selection) else {
                    return Err("the speech model changed during capture".into());
                };
                crate::transcription::gguf_session::with_job_cancel(cancel, || {
                    transcribe_dictation_chunk(held_model, samples)
                })
            };
            handle_chunk(&mut self.chunk_cache, chunk, &mut decode);
            if let Some(audio) = audio
                && let Some(entry) = self.chunk_cache.as_mut()
                && entry.matches(session)
                && !entry.failed
                && !cancel.is_cancelled()
                && let Some(selection) = entry.selection.as_ref()
                && super::pause_seams::repair_pair(
                    &mut entry.pending_question,
                    &mut entry.texts,
                    &entry.spans,
                    entry.covered_samples,
                    audio,
                    |samples| decode(selection, samples, &cancel).ok(),
                )
            {
                tracing::info!(session, "resolved a question during dictation");
                let candidate = join_transcripts(&entry.texts, "", &screen_terms);
                crate::dictation::cleanup::prefetch(
                    &candidate,
                    Some(selection.model),
                    &selection.language,
                );
            }
        });
    }

    pub(super) fn run_chunked_finish(
        &mut self,
        finish: PauseChunkFinish,
        clip: Vec<f32>,
        offline: Offline,
        job: Job,
    ) {
        if job.cancel.is_cancelled() {
            self.chunk_cache = None;
            job.finish(Err("transcription was abandoned".into()));
            return;
        }
        let started = Instant::now();
        self.start(&job);
        // Active terms keep their own capital at a chunk start ("Alice",
        // "Monday"); the saved list and the capture's screen terms both apply.
        let mut terms = finish.screen_terms.clone();
        terms.extend(crate::dictation::vocabulary::terms());
        let prefix = match take_usable(&mut self.chunk_cache, &finish, clip.len()) {
            Ok(texts) => texts,
            Err(reason) => {
                tracing::info!(
                    session = finish.session,
                    %reason,
                    "pre-encoded pause chunks unusable; transcribing the full clip"
                );
                self.offline(clip, offline, Source::Offline, started, job);
                return;
            }
        };
        let chunks = prefix.texts.len();
        // Each cached piece's own report; a seam decoded again hears the
        // same audio, so it adds nothing to them.
        let chunk_languages = prefix.languages.clone();
        let language = |tail: Option<Option<&str>>| {
            crate::transcription::transcript::agreed_language(
                chunk_languages.iter().map(Option::as_deref).chain(tail),
            )
        };
        let sealed_tail = &clip[finish.sealed_end..];
        // Even without a downloaded VAD, digital silence needs no second
        // inference. Reuse the verdict when the tail is unchanged.
        let tail_unheard = crate::transcription::speech_detector::holds_no_speech(sealed_tail);
        let tail_skipped = sealed_tail.is_empty() || !worth_decoding(tail_unheard, sealed_tail);
        let windows = super::pause_seams::seam_windows(&prefix.texts, !tail_skipped);
        let (prefix, tail_start) = if windows.is_empty() {
            (prefix.texts, finish.sealed_end)
        } else {
            // Counts only: the transcript is never logged.
            tracing::info!(
                session = finish.session,
                chunks,
                windows = windows.len(),
                "a pause chunk ended in a question mark; decoding the pieces around it again"
            );
            match self.redecode_seams(prefix, &windows, !tail_skipped, &clip, &finish, &job.cancel)
            {
                Ok(redecoded) => redecoded,
                Err(_) if job.cancel.is_cancelled() => {
                    self.publish_slot();
                    job.finish(Err("transcription was abandoned".into()));
                    return;
                }
                Err(reason) => {
                    tracing::info!(
                        session = finish.session,
                        %reason,
                        "could not decode a question mark's seam again; transcribing the full clip"
                    );
                    self.offline(clip, offline, Source::Offline, started, job);
                    return;
                }
            }
        };
        let tail_ms = (clip.len() - tail_start) / 16;
        if tail_skipped {
            let text = join_transcripts(prefix, "", &terms);
            let finish_ms = started.elapsed().as_millis() as u64;
            tracing::info!(
                chunks,
                tail_ms,
                tail_skipped = true,
                finish_ms,
                "finished chunked dictation"
            );
            job.finish(Ok(Transcribed {
                model: Some(finish.model),
                text,
                language: language(None),
                source: Source::Chunked,
                finish_ms,
            }));
            return;
        }
        self.running.enter(&job.cancel);
        let Some(model) = self.model() else {
            let reason = match self.slot.reload_error() {
                Some(error) => format!("the speech model could not be reloaded: {error}"),
                None => "the speech model could not be reloaded".into(),
            };
            job.finish(Err(reason));
            return;
        };
        let tail = &clip[tail_start..];
        let unheard = if tail_start == finish.sealed_end {
            tail_unheard
        } else {
            detector_heard_nothing(tail)
        };
        let tail = trim_leading_silence(tail.to_vec());
        let result = crate::transcription::gguf_session::with_job_cancel(&job.cancel, || {
            offline(model, tail)
        })
        .map(|tail| {
            let tail_text = drop_silence_phrase(unheard, tail.text);
            // A tail that came out empty heard nothing to report on.
            let language =
                language((!tail_text.trim().is_empty()).then_some(tail.language.as_deref()));
            let text = join_transcripts(prefix, &tail_text, &terms);
            let finish_ms = started.elapsed().as_millis() as u64;
            tracing::info!(
                chunks,
                tail_ms,
                tail_skipped = false,
                finish_ms,
                "finished chunked dictation"
            );
            Transcribed {
                model: super::model_id(model),
                text,
                language,
                source: Source::Chunked,
                finish_ms,
            }
        });
        self.publish_slot();
        job.finish(result);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use crate::transcription::models::{TranscriptionModelId, TranscriptionSelection};
    use crate::transcription::pause_segmenter::tests::utterance;

    use super::*;

    fn selection() -> TranscriptionSelection {
        TranscriptionSelection {
            model: TranscriptionModelId::ParakeetUnifiedEnglish,
            language: "en".into(),
        }
    }

    #[test]
    fn join_transcripts_preserves_english_spaces_and_omits_bogus_cjk_spaces() {
        assert_eq!(
            join_transcripts(vec!["First sentence.".into()], "Second sentence.", &[]),
            "First sentence. Second sentence."
        );
        assert_eq!(
            join_transcripts(
                vec!["帮我把这个功能".into(), "测试一下".into()],
                "再合并",
                &[]
            ),
            "帮我把这个功能测试一下再合并"
        );
        assert_eq!(
            join_transcripts(vec!["帮我把这个".into()], "PR merge 一下", &[]),
            "帮我把这个 PR merge 一下"
        );
    }

    #[test]
    fn join_transcripts_lowercases_an_ordinary_word_started_mid_sentence() {
        assert_eq!(
            join_transcripts(
                vec!["along the lines that they".into()],
                "No longer allow it.",
                &[]
            ),
            "along the lines that they no longer allow it."
        );
        assert_eq!(
            join_transcripts(vec!["let someone know".into()], "In the right place.", &[]),
            "let someone know in the right place."
        );
        assert_eq!(
            join_transcripts(vec!["the big plan for".into()], "Maybe you should.", &[]),
            "the big plan for maybe you should."
        );
        // The tail decode starts a fresh clip too, so it obeys the same rule.
        assert_eq!(
            join_transcripts(vec!["and then he said".into()], "How will that work?", &[]),
            "and then he said how will that work?"
        );
        // Live seams where the chunk after one without punctuation opens a
        // fresh clip with an ordinary capitalized word.
        assert_eq!(
            join_transcripts(vec!["maybe store".into()], "These best practices.", &[]),
            "maybe store these best practices."
        );
        assert_eq!(
            join_transcripts(
                vec!["comparing to the phone".into()],
                "Various other things.",
                &[]
            ),
            "comparing to the phone various other things."
        );
        // A contraction and a quoted start still read as words.
        assert_eq!(
            join_transcripts(vec!["he told me".into()], "It's fine.", &[]),
            "he told me it's fine."
        );
        assert_eq!(
            join_transcripts(vec!["he said".into()], "\"Yeah, sure.\"", &[]),
            "he said \"yeah, sure.\""
        );
    }

    #[test]
    fn join_transcripts_keeps_a_capital_after_a_sentence_ends() {
        assert_eq!(
            join_transcripts(vec!["finish the work.".into()], "No longer needed.", &[]),
            "finish the work. No longer needed."
        );
        assert_eq!(
            join_transcripts(vec!["Is it done?".into()], "No.", &[]),
            "Is it done? No."
        );
        assert_eq!(
            join_transcripts(vec!["we are done!".into()], "Then we ship.", &[]),
            "we are done! Then we ship."
        );
        assert_eq!(
            join_transcripts(vec!["he said \"stop.\"".into()], "Then left.", &[]),
            "he said \"stop.\" Then left."
        );
        assert_eq!(
            join_transcripts(vec!["完成了。".into()], "No.", &[]),
            "完成了。No."
        );
    }

    #[test]
    fn join_transcripts_keeps_i_acronyms_camel_case_names_and_active_terms() {
        assert_eq!(
            join_transcripts(vec!["talk to".into()], "I think so.", &[]),
            "talk to I think so."
        );
        assert_eq!(
            join_transcripts(vec!["talk to".into()], "I'm sure.", &[]),
            "talk to I'm sure."
        );
        assert_eq!(
            join_transcripts(vec!["swap the".into()], "API keys.", &[]),
            "swap the API keys."
        );
        assert_eq!(
            join_transcripts(vec!["open it in".into()], "OpenCode now.", &[]),
            "open it in OpenCode now."
        );
        assert_eq!(
            join_transcripts(vec!["merge on".into()], "GitHub later.", &[]),
            "merge on GitHub later."
        );
        assert_eq!(
            join_transcripts(vec!["meet on".into()], "Monday morning.", &[]),
            "meet on Monday morning."
        );
        let terms = vec!["Alice".to_string()];
        assert_eq!(
            join_transcripts(vec!["ask".into()], "Alice about it.", &terms),
            "ask Alice about it."
        );
        assert_eq!(
            join_transcripts(vec!["speak".into()], "English only.", &[]),
            "speak English only."
        );
        assert_eq!(
            join_transcripts(vec!["write it in".into()], "Rust today.", &[]),
            "write it in Rust today."
        );
        // A saved or on-screen term keeps its capital even when it is a word
        // the list would otherwise lower.
        let terms = vec!["Swift".to_string()];
        assert_eq!(
            join_transcripts(vec!["ship it in".into()], "Swift soon.", &terms),
            "ship it in Swift soon."
        );
        let terms = vec!["Not".to_string()];
        assert_eq!(
            join_transcripts(vec!["and".into()], "Not yet.", &terms),
            "and Not yet."
        );
    }

    #[test]
    fn join_transcripts_leaves_a_lowercase_or_cjk_start_untouched() {
        assert_eq!(
            join_transcripts(vec!["we should".into()], "keep going.", &[]),
            "we should keep going."
        );
        assert_eq!(
            join_transcripts(vec!["帮我把这个".into()], "测试一下", &[]),
            "帮我把这个测试一下"
        );
        assert_eq!(
            join_transcripts(vec!["I said".into()], "\"3 items\".", &[]),
            "I said \"3 items\"."
        );
    }

    static LABS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Parakeet v3 previews while speaking on Linux (Labs › Live text), one
    /// reading at a time and only past 1.5 s, and keeps release on the
    /// ordinary path.
    #[cfg(target_os = "linux")]
    #[test]
    fn parakeet_v3_previews_while_speaking_one_reading_at_a_time() {
        let (tx, rx) = mpsc::channel();
        let mut v3 = selection();
        v3.model = TranscriptionModelId::ParakeetV3;
        v3.language = "it".into();
        let mut chunks = PauseChunks::new(1, v3, Arc::default(), tx);
        assert!(chunks.previews());
        assert!(!chunks.speculating());
        let audio = utterance(&[(3_000, 100)], -75.0);
        let preview = |command: Command| {
            let Command::PreEncodeChunk(chunk) = command else {
                panic!("expected PreEncodeChunk");
            };
            assert!(chunk.preview);
            chunk
        };
        // Without Live text nothing is read early.
        chunks.observe(&audio[..200 * 16]);
        assert_eq!(rx.try_iter().count(), 0);
        chunks.enable_preview();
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
        let first: Vec<_> = rx.try_iter().map(preview).collect();
        assert_eq!(first.len(), 1);
        let read = first[0].samples.len();
        assert!((1_500 * 16..1_600 * 16).contains(&read), "{read}");
        // The engine finished it: half a second more speech reads again and
        // the old attempt is cancelled.
        first[0].in_flight.fetch_sub(1, Ordering::AcqRel);
        for end in (1_700 * 16..=2_200 * 16).step_by(320) {
            chunks.observe(&audio[..end]);
        }
        let second: Vec<_> = rx.try_iter().map(preview).collect();
        assert_eq!(second.len(), 1);
        assert!(second[0].samples.len() >= read + 8_000);
        assert!(first[0].cancel.is_cancelled());
        // No Nano release speculation.
        assert!(!chunks.prepare_release(&audio));
    }

    #[test]
    fn nano_uses_the_release_tail_without_splitting_continuing_speech() {
        let _guard = LABS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::labs::apply(&crate::app_settings::LabsSettings {
            cohere_fast: true,
            ..Default::default()
        });
        let (tx, _rx) = mpsc::channel();
        let mut nano = selection();
        nano.model = TranscriptionModelId::CohereTranscribe2Nano;
        let mut chunks = PauseChunks::new(1, nano, Arc::default(), tx);
        chunks.emulate_nano_speculation();
        let audio = utterance(&[(1_100, 100)], -75.0);
        chunks.observe(&audio[..1_000 * 16]);
        assert!(chunks.prepare_release(&audio[..1_000 * 16]));
        chunks.observe(&audio[..1_180 * 16]);
        assert_eq!(chunks.submitted_chunks(), 1);
        chunks.observe(&audio);
        assert_eq!(chunks.sealed_end(), 1_140 * 16);
        crate::labs::apply(&crate::app_settings::LabsSettings::default());
    }

    #[test]
    fn nano_release_speculation_moves_when_speech_continues() {
        let _guard = LABS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::labs::apply(&crate::app_settings::LabsSettings {
            cohere_fast: true,
            ..Default::default()
        });
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut nano = selection();
        nano.model = TranscriptionModelId::CohereTranscribe2Nano;
        let mut chunks = PauseChunks::new(1, nano, requests, tx);
        chunks.emulate_nano_speculation();
        let audio = utterance(&[(1_000, 40), (100, 100)], -75.0);
        chunks.observe(&audio[..1_000 * 16]);
        assert!(chunks.prepare_release(&audio[..1_000 * 16]));
        for end in (1_020 * 16..=audio.len()).step_by(320) {
            chunks.observe(&audio[..end]);
        }
        assert_eq!(chunks.submitted_chunks(), 1);
        assert_eq!(chunks.sealed_end(), 1_180 * 16);
        let queued: Vec<_> = rx.try_iter().collect();
        let mut previews = queued.iter().map(|command| {
            let Command::PreEncodeChunk(chunk) = command else {
                panic!("expected PreEncodeChunk");
            };
            (chunk.preview, chunk.cancel.is_cancelled())
        });
        assert_eq!(previews.next(), Some((true, true)));
        assert_eq!(previews.next(), Some((true, false)));
        assert_eq!(previews.next(), Some((false, false)));
        assert_eq!(previews.next(), None);
        crate::labs::apply(&crate::app_settings::LabsSettings::default());
    }

    #[test]
    fn nano_safe_speculation_does_not_chop_mid_sentence_and_reuses_end_preview() {
        let _guard = LABS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::labs::apply(&crate::app_settings::LabsSettings {
            cohere_fast: false,
            ..Default::default()
        });
        let (tx, rx) = mpsc::channel();
        let mut nano = selection();
        nano.model = TranscriptionModelId::CohereTranscribe2Nano;
        let mut chunks = PauseChunks::new(1, nano, Arc::default(), tx);
        chunks.emulate_nano_speculation();
        // 1.0 s speech, 200 ms mid-sentence pause, 1.0 s speech, 200 ms final pause.
        let audio = utterance(&[(1_000, 200), (1_000, 200)], -75.0);
        let mut saw_cancelled_mid_preview = false;
        let mut saw_end_preview = false;
        for end in (320..=audio.len()).step_by(320) {
            chunks.observe(&audio[..end]);
            // Simulate engine thread completing/dropping queued previews.
            while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
                let _guard = InFlightGuard(chunk.in_flight);
                if chunk.preview {
                    if chunk.cancel.is_cancelled() {
                        saw_cancelled_mid_preview = true;
                    } else if end > 2_000 * 16 {
                        saw_end_preview = true;
                    }
                }
            }
        }
        // Mid-sentence 200 ms pause must NEVER seal a chunk in safe mode.
        assert_eq!(chunks.submitted_chunks(), 0);
        // Stopping at end reuses the exact speculative preview endpoint.
        assert!(chunks.prepare_release(&audio));
        assert_eq!(chunks.submitted_chunks(), 1);
        assert_eq!(chunks.sealed_end(), 2_240 * 16);
        let mut saw_claimed_sealed = false;
        for command in rx.try_iter() {
            if let Command::PreEncodeChunk(chunk) = command
                && !chunk.preview
                && chunk.attempt.is_some()
            {
                saw_claimed_sealed = true;
            }
        }
        assert!(
            saw_cancelled_mid_preview || saw_end_preview,
            "end-of-utterance preview must be scheduled"
        );
        assert!(
            saw_end_preview,
            "end-of-utterance preview must run at final pause"
        );
        assert!(
            saw_claimed_sealed,
            "release must claim the matching end-of-utterance preview"
        );
    }

    #[test]
    fn short_dictations_submit_zero_chunks_and_return_none_on_finish() {
        for parts in [
            vec![(4_000, 600), (4_000, 0)],
            vec![(3_500, 800), (1_500, 0)],
        ] {
            let (tx, rx) = mpsc::channel();
            let requests = Arc::new(AtomicU64::new(0));
            let mut chunks = PauseChunks::new(1, selection(), requests.clone(), tx);
            let audio = utterance(&parts, -70.0);
            for end in (320..=audio.len()).step_by(320) {
                chunks.observe(&audio[..end]);
            }
            assert_eq!(chunks.submitted_chunks(), 0, "{parts:?}");
            assert_eq!(requests.load(Ordering::Acquire), 0, "{parts:?}");
            assert!(chunks.into_finish().is_none(), "{parts:?}");
            assert!(rx.try_iter().next().is_none(), "{parts:?}");
        }
    }

    #[test]
    fn medium_dictation_seals_and_pre_encodes_first_chunk_during_hold() {
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut chunks = PauseChunks::new(2, selection(), requests.clone(), tx);
        // 7.6 s capture with an 800 ms pause after 5.2 s of speech: crosses the
        // 5 s dictation floor and pre-encodes its first chunk before key-up.
        let audio = utterance(&[(5_200, 800), (1_600, 0)], f32::NEG_INFINITY);
        let mut cache = None;
        let mut decoded = None;
        let mut tail_trimmed_len = None;

        for end in (1_600..=audio.len()).step_by(1_600) {
            chunks.observe(&audio[..end]);
            while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
                assert!(
                    end < audio.len(),
                    "first chunk must seal during the hold before key-up"
                );
                let tail_trimmed = trim_trailing_silence(chunk.samples.clone());
                tail_trimmed_len = Some(tail_trimmed.len());
                let expected = trim_leading_silence(tail_trimmed);
                handle_chunk(&mut cache, chunk, |_, samples, _| {
                    assert_eq!(samples, expected);
                    decoded = Some(samples.len());
                    Ok("We should probably do.".into())
                });
            }
        }

        assert_eq!(chunks.submitted_chunks(), 1);
        assert_eq!(requests.load(Ordering::Acquire), 1);
        assert!(decoded.is_some());
        // Trailing pause in the sealed chunk is capped to CHUNK_TAIL_SAMPLES.
        assert_eq!(tail_trimmed_len, Some(5_200 * 16 + CHUNK_TAIL_SAMPLES));
        let finish = chunks.into_finish().expect("sealed first chunk");
        assert_eq!(finish.sealed_end, 5_530 * 16);
        // Tail trims the 470 ms post-cut pause down to CHUNK_LEAD_IN_SAMPLES
        // (plus up to one 20 ms frame for the 10 ms half-frame cut offset).
        let tail = trim_leading_silence(audio[finish.sealed_end..].to_vec());
        assert_eq!(
            tail.len(),
            CHUNK_LEAD_IN_SAMPLES + FRAME_SAMPLES / 2 + 1_600 * 16
        );
        let prefix = take_usable(&mut cache, &finish, audio.len())
            .expect("usable")
            .texts;
        // Seam repair strips dangling period & fresh-clip capital across 5 s cut.
        assert_eq!(
            join_transcripts(prefix.clone(), "Onboarding audits.", &[]),
            "We should probably do onboarding audits."
        );
        // Active screen/saved terms keep their capital across the seam.
        assert_eq!(
            join_transcripts(prefix, "Qdrant indexing.", &["Qdrant".into()]),
            "We should probably do Qdrant indexing."
        );
    }

    #[test]
    fn long_dictations_seal_and_join_chunks_contiguously_in_order() {
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut chunks = PauseChunks::new(7, selection(), requests.clone(), tx);
        let audio = utterance(&[(12_500, 800), (13_000, 800), (4_000, 0)], -70.0);
        let mut cache = None;
        let mut chunk_index = 0;

        for end in (1_600..=audio.len()).step_by(1_600) {
            chunks.observe(&audio[..end]);
            while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
                let label = format!("Chunk {chunk_index}.");
                chunk_index += 1;
                handle_chunk(&mut cache, chunk, |_, _, _| Ok(label.into()));
            }
        }
        chunks.observe(&audio);
        while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
            let label = format!("Chunk {chunk_index}.");
            chunk_index += 1;
            handle_chunk(&mut cache, chunk, |_, _, _| Ok(label.into()));
        }

        assert_eq!(chunks.submitted_chunks(), 2);
        let finish = chunks.into_finish().expect("sealed chunks");
        assert!(finish.sealed_end < audio.len());
        let prefix = take_usable(&mut cache, &finish, audio.len())
            .expect("usable")
            .texts;
        assert_eq!(
            join_transcripts(prefix, "Tail sentence.", &[]),
            "Chunk 0. Chunk 1. Tail sentence."
        );
    }

    #[test]
    fn in_flight_cap_keeps_queue_bounded_and_preserves_audio() {
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut chunks = PauseChunks::new(3, selection(), requests, tx);
        let audio = utterance(
            &[(13_000, 800), (13_000, 800), (13_000, 800), (2_000, 0)],
            -70.0,
        );
        chunks.observe(&audio);
        assert_eq!(chunks.submitted_chunks(), MAX_IN_FLIGHT_CHUNKS);
        let queued: Vec<_> = rx.try_iter().collect();
        assert_eq!(queued.len(), MAX_IN_FLIGHT_CHUNKS);
        let mut total = 0;
        for cmd in queued {
            let Command::PreEncodeChunk(chunk) = cmd else {
                panic!("expected PreEncodeChunk");
            };
            assert_eq!(
                &audio[total..total + chunk.samples.len()],
                &chunk.samples[..]
            );
            total += chunk.samples.len();
        }
        assert_eq!(total, chunks.sealed_end());
    }

    #[test]
    fn deferred_cut_retries_at_the_next_pause_without_a_new_minimum_piece() {
        let (tx, rx) = mpsc::channel();
        let mut chunks = PauseChunks::new(77, selection(), Arc::new(AtomicU64::new(0)), tx);
        let mut audio = utterance(&[(13_000, 800), (13_000, 800), (13_000, 800)], -70.0);
        chunks.observe(&audio);
        assert_eq!(chunks.submitted_chunks(), 2);
        let sealed = chunks.sealed_end();
        let Command::PreEncodeChunk(first) = rx.try_recv().unwrap() else {
            panic!("chunk")
        };
        handle_chunk(&mut None, first, |_, _, _| Ok("first".into()));
        audio.extend(utterance(&[(2_000, 800)], -70.0));
        chunks.observe(&audio);
        assert_eq!(chunks.submitted_chunks(), 3);
        assert!(chunks.sealed_end() > sealed);
        assert!(chunks.sealed_end() < audio.len());
    }

    #[test]
    fn dropping_unsubmitted_or_cancelled_chunks_aborts_and_notifies_engine() {
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut chunks = PauseChunks::new(9, selection(), requests, tx);
        let audio = utterance(&[(13_000, 800), (2_000, 0)], -70.0);
        chunks.observe(&audio);
        assert_eq!(chunks.submitted_chunks(), 1);
        let Command::PreEncodeChunk(chunk) = rx.try_recv().unwrap() else {
            panic!("expected PreEncodeChunk");
        };
        assert!(!chunk.cancel.is_cancelled());
        drop(chunks);
        assert!(chunk.cancel.is_cancelled());
        assert!(matches!(
            rx.try_recv(),
            Ok(Command::CancelChunks { session: 9 })
        ));
        let mut cache = None;
        let mut ran = false;
        handle_chunk(&mut cache, chunk, |_, _, _| {
            ran = true;
            Ok("should not run".into())
        });
        assert!(!ran);
        assert!(cache.is_none());
    }

    #[test]
    // One span is the case under test: a chunk that covers one span of audio.
    #[allow(clippy::single_range_in_vec_init)]
    fn failed_or_over_end_chunks_refuse_and_trigger_full_clip_fallback() {
        let (tx, rx) = mpsc::channel();
        let mut chunks = PauseChunks::new(5, selection(), Arc::new(AtomicU64::new(0)), tx);
        let audio = utterance(&[(13_000, 800), (2_000, 0)], -70.0);
        chunks.observe(&audio);
        let Command::PreEncodeChunk(chunk) = rx.try_recv().unwrap() else {
            panic!("expected chunk");
        };
        let mut cache = None;
        handle_chunk(&mut cache, chunk, |_, _, _| Err("model changed".into()));
        let finish = chunks.into_finish().unwrap();
        assert!(take_usable(&mut cache, &finish, audio.len()).is_err());

        let mut cache = Some(ChunkCache {
            session: 5,
            covered_samples: finish.sealed_end,
            texts: vec!["Hello.".into()],
            languages: vec![None],
            spans: vec![0..1],
            selection: None,
            failed: false,
            pending_question: None,
        });
        assert!(take_usable(&mut cache, &finish, finish.sealed_end - 1).is_err());
    }

    fn finish_for(session: u64, sealed_end: usize) -> PauseChunkFinish {
        PauseChunkFinish {
            session,
            sealed_end,
            model: selection().model,
            cancel: CancelToken::new(),
            screen_terms: Vec::new(),
        }
    }

    fn speech_chunk(session: u64, audio: Vec<f32>) -> PreEncodeChunk {
        PreEncodeChunk {
            session,
            preview: false,
            speech_prefix: None,
            attempt: None,
            partials: None,
            selection: selection(),
            cancel: CancelToken::new(),
            in_flight: Arc::new(AtomicUsize::new(1)),
            samples: audio,
            screen_terms: Vec::new(),
        }
    }

    /// Regression: a chunk the detector heard speech in that decoded to
    /// nothing advanced coverage without keeping a transcript, so release
    /// reused an empty prefix and dropped that clause (#3900). It must make
    /// the cache unusable so release decodes the whole clip instead.
    #[test]
    fn an_empty_decode_of_a_chunk_that_holds_speech_falls_back_to_the_whole_clip() {
        let _heard = crate::transcription::speech_detector::override_for_test(Some(true));
        let audio = utterance(&[(4_000, 800)], -70.0);
        let len = audio.len();
        let mut cache = None;
        handle_chunk(&mut cache, speech_chunk(31, audio), |_, _, _| {
            Ok(String::new().into())
        });
        assert!(
            cache.as_ref().expect("cache entry").failed,
            "an empty decode of speech must not stand in for the chunk"
        );
        // A later chunk cannot revive a prefix that already lost speech.
        handle_chunk(
            &mut cache,
            speech_chunk(31, utterance(&[(2_000, 0)], -70.0)),
            |_, _, _| Ok("Later.".into()),
        );
        assert!(cache.as_ref().expect("cache entry").failed);
        assert!(take_usable(&mut cache, &finish_for(31, len), len).is_err());
    }

    /// Genuine silence is not a failed chunk: a quiet piece never reaches the
    /// decoder and still counts as covered, so it adds no whole-clip retry.
    #[test]
    fn an_empty_decode_of_a_quiet_piece_still_covers_it() {
        let _silent = crate::transcription::speech_detector::override_for_test(Some(false));
        let audio = vec![0.0_f32; 16_000];
        let len = audio.len();
        let mut cache = None;
        handle_chunk(&mut cache, speech_chunk(32, audio), |_, _, _| {
            panic!("a quiet piece must not decode")
        });
        let entry = cache.as_ref().expect("cache entry");
        assert!(!entry.failed);
        assert_eq!(entry.covered_samples, len);
        assert!(take_usable(&mut cache, &finish_for(32, len), len).is_ok());
    }

    /// A piece the detector heard nothing in but whose level sent it to the
    /// decoder can decode empty as room sound; that is not confirmed speech,
    /// so it stays covered rather than forcing a whole-clip retry.
    #[test]
    fn an_empty_decode_of_a_level_only_piece_is_not_speech_loss() {
        use crate::transcription::pause_segmenter::tests::noise;
        let _silent = crate::transcription::speech_detector::override_for_test(Some(false));
        let mut seed = 5;
        let mut audio = noise(300, -60.0, &mut seed);
        audio.extend(noise(250, -30.0, &mut seed));
        audio.extend(noise(200, -60.0, &mut seed));
        assert!(worth_decoding_alone(&audio));
        assert!(detector_heard_nothing(&audio));
        let len = audio.len();
        let mut cache = None;
        handle_chunk(&mut cache, speech_chunk(33, audio), |_, _, _| {
            Ok(String::new().into())
        });
        assert!(!cache.as_ref().expect("cache entry").failed);
        assert!(take_usable(&mut cache, &finish_for(33, len), len).is_ok());
    }

    /// A detector that is still downloading says nothing about a chunk; its
    /// empty decode must not be read as confirmed speech loss.
    #[test]
    fn an_unavailable_detector_does_not_fail_an_empty_decode() {
        use crate::transcription::pause_segmenter::tests::noise;
        let _unavailable = crate::transcription::speech_detector::override_for_test(None);
        let mut seed = 9;
        let audio = noise(1_000, -60.0, &mut seed);
        let len = audio.len();
        let mut cache = None;
        handle_chunk(&mut cache, speech_chunk(34, audio), |_, _, _| {
            Ok(String::new().into())
        });
        let entry = cache.as_ref().expect("cache entry");
        assert!(!entry.failed);
        assert_eq!(entry.covered_samples, len);
        assert!(take_usable(&mut cache, &finish_for(34, len), len).is_ok());
    }

    fn qdrant() -> Vec<String> {
        vec!["Qdrant".into(), "OpenCode".into()]
    }

    /// Feeds `audio` in 100 ms blocks, decoding each sealed chunk and
    /// keeping the screen terms it was sent with.
    fn record(
        chunks: &mut PauseChunks,
        rx: &mpsc::Receiver<Command>,
        audio: &[f32],
        cache: &mut Option<ChunkCache>,
    ) -> Vec<Vec<String>> {
        let mut heard = Vec::new();
        for end in (1_600..=audio.len()).step_by(1_600) {
            chunks.observe(&audio[..end]);
            while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
                heard.push(chunk.screen_terms.clone());
                handle_chunk(cache, chunk, |_, _, _| Ok("Chunk.".into()));
            }
        }
        heard
    }

    /// Regression: Labs › Words on screen gave every long dictation's
    /// capture screen terms, and release threw away all of its pre-encoded
    /// chunks (0 of 152 live dictations reused one). Chunks sealed after the
    /// window read decode with its terms and are kept.
    #[test]
    fn pause_chunks_are_kept_when_words_on_screen_found_terms_during_the_hold() {
        let (tx, rx) = mpsc::channel();
        let mut chunks = PauseChunks::new(12, selection(), Arc::new(AtomicU64::new(0)), tx)
            .with_screen_terms(qdrant);
        let audio = utterance(&[(12_500, 800), (13_000, 800), (4_000, 0)], -70.0);
        let mut cache = None;
        let heard = record(&mut chunks, &rx, &audio, &mut cache);

        assert_eq!(heard, [qdrant(), qdrant()], "each chunk hears the terms");
        assert!(chunks.reusable_for(&selection(), &qdrant(), true));
        // Other terms at release, or none, decode the whole clip.
        assert!(!chunks.reusable_for(&selection(), &[], true));
        assert!(!chunks.reusable_for(&selection(), &["Rune".into()], true));
        // A model that ignores vocabulary keeps them whatever the terms.
        assert!(chunks.reusable_for(&selection(), &[], false));
        let finish = chunks.into_finish().expect("sealed chunks");
        let prefix = take_usable(&mut cache, &finish, audio.len())
            .expect("usable")
            .texts;
        assert_eq!(
            join_transcripts(prefix, "Tail.", &[]),
            "Chunk. Chunk. Tail."
        );
    }

    thread_local! {
        static READ_LANDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn a_screen_read_that_lands_after_a_chunk_sealed_decodes_the_whole_clip() {
        fn landing() -> Vec<String> {
            if READ_LANDED.with(std::cell::Cell::get) {
                qdrant()
            } else {
                Vec::new()
            }
        }
        let (tx, rx) = mpsc::channel();
        let mut chunks = PauseChunks::new(13, selection(), Arc::new(AtomicU64::new(0)), tx)
            .with_screen_terms(landing);
        let audio = utterance(&[(12_500, 800), (13_000, 800), (4_000, 0)], -70.0);
        let first = utterance(&[(12_500, 800)], -70.0).len() + 3_200;
        let mut cache = None;
        let mut heard = record(&mut chunks, &rx, &audio[..first], &mut cache);
        READ_LANDED.with(|landed| landed.set(true));
        for end in (first..=audio.len()).step_by(1_600) {
            chunks.observe(&audio[..end]);
            while let Ok(Command::PreEncodeChunk(chunk)) = rx.try_recv() {
                heard.push(chunk.screen_terms.clone());
            }
        }
        assert_eq!(heard, [Vec::new(), qdrant()]);
        assert!(!chunks.reusable_for(&selection(), &qdrant(), true));
        assert!(!chunks.reusable_for(&selection(), &[], true));
        assert!(chunks.reusable_for(&selection(), &qdrant(), false));
    }

    #[test]
    fn trim_leading_silence_caps_lead_in_and_keeps_all_quiet_slices() {
        let mut audio = vec![0.0_f32; 16_000 * 2];
        audio.extend(utterance(&[(1_000, 0)], -70.0));
        let trimmed = trim_leading_silence(audio.clone());
        assert!(
            trimmed.len() < audio.len() - 16_000,
            "2 s leading silence should be trimmed down to ~100 ms"
        );
        assert!(
            trimmed.len() >= 16_000 + CHUNK_LEAD_IN_SAMPLES,
            "100 ms lead-in plus speech must remain"
        );

        // An all-quiet slice is never stripped (#841).
        let quiet = vec![0.0_f32; 16_000];
        assert_eq!(trim_leading_silence(quiet.clone()), quiet);
    }

    #[test]
    // One span is the case under test: the cache entry a later session must not claim.
    #[allow(clippy::single_range_in_vec_init)]
    fn consecutive_sessions_never_cross_contaminate_chunk_cache() {
        let (tx, rx) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let mut first = PauseChunks::new(10, selection(), requests.clone(), tx.clone());
        let mut second = PauseChunks::new(11, selection(), requests, tx);
        let audio = utterance(&[(13_000, 800), (2_000, 0)], -70.0);

        first.observe(&audio);
        let Command::PreEncodeChunk(chunk1) = rx.try_recv().unwrap() else {
            panic!("expected first chunk");
        };
        let mut cache = None;
        handle_chunk(&mut cache, chunk1, |_, _, _| Ok("First.".into()));

        // Second session starts before first finishes (e.g. first was abandoned):
        // cache replaces session 10 with session 11.
        second.observe(&audio);
        let Command::PreEncodeChunk(chunk2) = rx.try_recv().unwrap() else {
            panic!("expected second chunk");
        };
        handle_chunk(&mut cache, chunk2, |_, _, _| Ok("Second.".into()));

        let first_finish = first.into_finish().unwrap();
        let second_finish = second.into_finish().unwrap();
        assert!(
            take_usable(&mut cache, &first_finish, audio.len()).is_err(),
            "stale session 10 must not claim session 11's cache"
        );
        // Re-populate session 11 and confirm it claims cleanly.
        let mut cache = Some(ChunkCache {
            session: 11,
            covered_samples: second_finish.sealed_end,
            texts: vec!["Second.".into()],
            languages: vec![None],
            spans: vec![0..1],
            selection: None,
            failed: false,
            pending_question: None,
        });
        assert_eq!(
            take_usable(&mut cache, &second_finish, audio.len())
                .unwrap()
                .texts,
            vec!["Second.".to_string()]
        );
    }
    #[test]
    fn continuous_speech_never_loses_its_final_three_seconds() {
        use crate::transcription::pause_segmenter::tests::noise;
        let mut seed = 17;
        let mut audio = noise(200, -45.0, &mut seed);
        audio.extend(noise(10_000, -20.0, &mut seed));
        let speech_end = audio.len();
        assert_eq!(trim_trailing_silence(audio.clone()).len(), speech_end);
        audio.extend(noise(800, -45.0, &mut seed));
        let trimmed = trim_trailing_silence(audio.clone());
        assert_eq!(trimmed.len(), speech_end + CHUNK_TAIL_SAMPLES);
        assert!(trimmed == audio[..trimmed.len()]);
    }

    #[test]
    fn sealed_chunk_caps_quiet_tail_without_changing_coverage() {
        let (tx, rx) = mpsc::channel();
        let mut chunks = PauseChunks::new(42, selection(), Arc::new(AtomicU64::new(0)), tx);
        let audio = utterance(&[(12_500, 800), (2_000, 0)], f32::NEG_INFINITY);
        chunks.observe(&audio);
        let Command::PreEncodeChunk(chunk) = rx.try_recv().unwrap() else {
            panic!("expected chunk");
        };
        let covered = chunk.samples.len();
        let tail_trimmed = trim_trailing_silence(chunk.samples.clone());
        assert_eq!(tail_trimmed.len(), 12_500 * 16 + CHUNK_TAIL_SAMPLES);
        assert_eq!(tail_trimmed, audio[..tail_trimmed.len()]);
        let expected = trim_leading_silence(tail_trimmed);
        let mut cache = None;
        handle_chunk(&mut cache, chunk, |_, samples, _| {
            assert_eq!(samples, expected);
            Ok("A clause".into())
        });
        let finish = chunks.into_finish().unwrap();
        assert_eq!(finish.sealed_end, covered);
        assert_eq!(covered, 12_830 * 16);
        assert_eq!(
            take_usable(&mut cache, &finish, audio.len()).unwrap().texts,
            ["A clause"]
        );
        let quiet = vec![0.; 16_000];
        assert_eq!(trim_trailing_silence(quiet.clone()), quiet);
        let speech = utterance(&[(1_000, 0)], -70.0);
        assert_eq!(trim_trailing_silence(speech.clone()), speech);
    }

    fn worth_decoding_alone(samples: &[f32]) -> bool {
        worth_decoding(detector_heard_nothing(samples), samples)
    }

    #[test]
    fn a_last_word_the_detector_misses_is_still_decoded() {
        use crate::transcription::pause_segmenter::tests::noise;
        let _detector = crate::transcription::speech_detector::override_for_test(Some(false));
        let mut seed = 5;
        // The pause the cut sat in, then a short soft word, then the release tail.
        let mut tail = noise(300, -60.0, &mut seed);
        tail.extend(noise(250, -30.0, &mut seed));
        tail.extend(noise(200, -60.0, &mut seed));
        assert!(worth_decoding_alone(&tail));
        // Room noise alone the detector hears nothing in stays skipped.
        assert!(!worth_decoding_alone(&noise(800, -60.0, &mut seed)));
        let _detector = crate::transcription::speech_detector::override_for_test(Some(true));
        assert!(worth_decoding_alone(&noise(800, -60.0, &mut seed)));
    }

    #[test]
    fn a_stock_phrase_from_a_piece_the_detector_heard_nothing_in_is_dropped() {
        use crate::transcription::pause_segmenter::tests::noise;
        let mut seed = 7;
        let mut tail = noise(300, -60.0, &mut seed);
        tail.extend(noise(250, -30.0, &mut seed));
        tail.extend(noise(200, -60.0, &mut seed));
        let silent = crate::transcription::speech_detector::override_for_test(Some(false));
        let unheard = detector_heard_nothing(&tail);
        assert!(unheard && worth_decoding(unheard, &tail));
        assert_eq!(drop_silence_phrase(unheard, " Thank you.".into()), "");
        assert_eq!(drop_silence_phrase(unheard, "Okay.".into()), "");
        // A soft last word the detector missed is still kept.
        assert_eq!(
            drop_silence_phrase(unheard, "they can't be".into()),
            "they can't be"
        );
        drop(silent);
        let _heard = crate::transcription::speech_detector::override_for_test(Some(true));
        let unheard = detector_heard_nothing(&tail);
        assert_eq!(drop_silence_phrase(unheard, "Okay.".into()), "Okay.");
    }
}
