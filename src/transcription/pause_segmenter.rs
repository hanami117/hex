//! Pause detection over 16 kHz meeting audio, so rolling transcription cuts
//! chunks at natural pauses.
//!
//! Speech is any 20 ms frame at least 12 dB above an adaptive noise floor and
//! never quieter than -55 dBFS. The floor starts at the first frame, falls
//! immediately, and rises slowly, so speech between word gaps cannot drag it
//! up to the speech level. A piece ends in the middle of a pause, leaving both
//! neighbours some silence as padding.

use std::time::Duration;

const SAMPLE_RATE: usize = 16_000;
pub(crate) const FRAME_SAMPLES: usize = SAMPLE_RATE / 50;
const SPEECH_MARGIN_DB: f32 = 12.0;
/// How far above the floor a frame may sit and still count as quiet.
const QUIET_MARGIN_DB: f32 = 4.0;
const MINIMUM_SPEECH_DB: f32 = -55.0;
/// Below this a frame is quiet whatever the floor. Lower than
/// `MINIMUM_SPEECH_DB`: a quiet built-in microphone can carry whole
/// dictations under -55 dBFS (#841).
const QUIET_MINIMUM_DB: f32 = -70.0;
const LOWEST_FLOOR_DB: f32 = -90.0;
/// About 3 dB per second at 50 frames per second.
const FLOOR_RISE_DB_PER_FRAME: f32 = 0.06;
const MINIMUM_PIECE: Duration = Duration::from_secs(3);
const PAUSE: Duration = Duration::from_millis(600);
const LONG_PIECE: Duration = Duration::from_secs(8);
const LONG_PIECE_PAUSE: Duration = Duration::from_millis(300);

/// Dictation pause-chunking thresholds: short dictations (<5 s) stay on the
/// single-clip path untouched, while longer dictations seal completed chunks at
/// natural ≥650 ms pauses (or ≥480 ms once a piece reaches 18 s).
const DICTATION_MINIMUM_PIECE: Duration = Duration::from_secs(5);
const DICTATION_PAUSE: Duration = Duration::from_millis(650);
const DICTATION_LONG_PIECE: Duration = Duration::from_secs(18);
const DICTATION_LONG_PIECE_PAUSE: Duration = Duration::from_millis(480);

/// Meeting chunking thresholds: cuts at natural ≥600 ms pauses after 3 s, and
/// ≥480 ms pauses once a chunk reaches 8 s so brief mid-clause breaths do not
/// split sentences before the chunker's 6..14 s soft-valley ceiling.
const MEETING_MINIMUM_PIECE: Duration = Duration::from_secs(3);
const MEETING_PAUSE: Duration = Duration::from_millis(600);
const MEETING_LONG_PIECE: Duration = Duration::from_secs(8);
const MEETING_LONG_PIECE_PAUSE: Duration = Duration::from_millis(480);

#[derive(Clone, Copy)]
struct Thresholds {
    minimum_piece: Duration,
    pause: Duration,
    long_piece: Duration,
    long_piece_pause: Duration,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            minimum_piece: MINIMUM_PIECE,
            pause: PAUSE,
            long_piece: LONG_PIECE,
            long_piece_pause: LONG_PIECE_PAUSE,
        }
    }
}

/// One frame against the noise floor. A frame can be neither quiet nor
/// speech, but never both.
pub(crate) struct FrameLevel {
    /// The frame sits at the noise floor (within `QUIET_MARGIN_DB`) or below
    /// `QUIET_MINIMUM_DB`. Stricter than "not speech": speech only a few dB
    /// above steady room noise, or from a quiet microphone, is not quiet, so
    /// audio that is dropped as quiet is never quiet speech the speech
    /// margin missed.
    pub quiet: bool,
    pub speech: bool,
}

/// Classifies consecutive 20 ms frames of 16 kHz audio as speech or not
/// against the adaptive noise floor described above.
#[derive(Default)]
pub(crate) struct SpeechFrames {
    floor_db: Option<f32>,
}

impl SpeechFrames {
    /// DC-removed frame energy, independent of the adaptive streaming floor.
    pub(crate) fn level_db(frame: &[f32]) -> f32 {
        let count = frame.len() as f32;
        let mean = frame.iter().sum::<f32>() / count;
        let energy = frame
            .iter()
            .map(|sample| (sample - mean) * (sample - mean))
            .sum::<f32>()
            / count;
        if energy.is_finite() {
            10.0 * energy.max(1e-18).log10()
        } else {
            0.0
        }
    }

    pub(crate) fn quiet_at(level: f32, floor: f32) -> bool {
        level <= (floor.max(LOWEST_FLOOR_DB) + QUIET_MARGIN_DB).max(QUIET_MINIMUM_DB)
    }

    pub(crate) fn floor_db(&self) -> Option<f32> {
        self.floor_db
    }

    /// Whether `frame`, the next `FRAME_SAMPLES` samples, is speech.
    pub(crate) fn is_speech(&mut self, frame: &[f32]) -> bool {
        self.classify(frame).speech
    }

    /// How `frame`, the next `FRAME_SAMPLES` samples, sits against the noise
    /// floor.
    pub(crate) fn classify(&mut self, frame: &[f32]) -> FrameLevel {
        let (level_db, floor_db) = self.measure(frame);
        FrameLevel {
            quiet: Self::quiet_at(level_db, floor_db),
            speech: level_db > (floor_db + SPEECH_MARGIN_DB).max(MINIMUM_SPEECH_DB),
        }
    }

    /// The frame's DC-removed level and the noise floor after it, both in
    /// dBFS. Some microphones (a Ryzen built-in digital microphone, #841)
    /// carry a DC offset far louder than the speech on it; counted as level,
    /// it pins every frame to the floor and the whole dictation reads as a
    /// pause. The dictation silence gate removes DC the same way.
    fn measure(&mut self, frame: &[f32]) -> (f32, f32) {
        let level_db = Self::level_db(frame);
        let floor_db = match self.floor_db {
            Some(floor_db) if level_db >= floor_db => floor_db + FLOOR_RISE_DB_PER_FRAME,
            _ => level_db.max(LOWEST_FLOOR_DB),
        };
        self.floor_db = Some(floor_db);
        (level_db, floor_db)
    }
}

#[derive(Default)]
pub struct PauseSegmenter {
    thresholds: Thresholds,
    speech: SpeechFrames,
    // Independent speech detector on a rumble-filtered copy, only for
    // Nano's short English gaps. It may veto a cut, never force one.
    rumble_guard: Option<(SpeechFrames, f32)>,
    frame: Vec<f32>,
    position: usize,
    piece_start: usize,
    silent_frames: usize,
    heard_speech: bool,
}

impl PauseSegmenter {
    /// Nano can finish a short English phrase during a normal release gap.
    /// Leave 80 ms on each side and never cut just because time elapsed.
    pub(crate) fn for_english_nano() -> Self {
        let mut detector = Self::with_thresholds(
            Duration::from_millis(800),
            Duration::from_millis(160),
            Duration::from_secs(6),
            Duration::from_millis(160),
        );
        detector.rumble_guard = Some((SpeechFrames::default(), 0.0));
        detector
    }

    /// Key-up is a stronger end signal than an ordinary gap between words.
    /// Keep the current noise floor and speech history as the tail arrives.
    pub(crate) fn expect_end(&mut self) {
        // A short command or a short final clause after an earlier sealed pause
        // chunk can end on release; relax minimum_piece on release while
        // keeping the full 80 ms pause and speech checks (60 ms regressed WER
        // +2 words on the 66-clip release suite).
        self.thresholds.minimum_piece = Duration::from_millis(300);
        self.thresholds.pause = Duration::from_millis(80);
        self.thresholds.long_piece_pause = self.thresholds.pause;
    }

    /// Start decoding while the speaker thinks, keeping at least 120 ms
    /// either side of a cut. Never force a cut through continuous speech.
    pub(crate) fn for_cohere() -> Self {
        Self::with_thresholds(
            Duration::from_millis(1200),
            Duration::from_millis(320),
            Duration::from_secs(6),
            Duration::from_millis(240),
        )
    }

    /// A segmenter tuned for dictations: leaves short dictations (<5 s)
    /// whole and seals completed chunks at natural pauses so they can decode
    /// offline while the speaker keeps talking.
    pub fn for_dictation() -> Self {
        Self::with_thresholds(
            DICTATION_MINIMUM_PIECE,
            DICTATION_PAUSE,
            DICTATION_LONG_PIECE,
            DICTATION_LONG_PIECE_PAUSE,
        )
    }

    /// A segmenter tuned for meeting tracks: raises the ≥8 s pause threshold
    /// to 480 ms so short mid-clause breaths wait for a sentence pause or the
    /// chunker's soft-valley ceiling.
    pub fn for_meeting() -> Self {
        Self::with_thresholds(
            MEETING_MINIMUM_PIECE,
            MEETING_PAUSE,
            MEETING_LONG_PIECE,
            MEETING_LONG_PIECE_PAUSE,
        )
    }

    /// Aligns the current piece's start sample with an external chunker that
    /// deferred an early pause cut or cut at a ceiling.
    pub fn set_piece_start(&mut self, piece_start: usize) {
        self.piece_start = piece_start.min(self.position);
    }

    pub fn with_thresholds(
        minimum_piece: Duration,
        pause: Duration,
        long_piece: Duration,
        long_piece_pause: Duration,
    ) -> Self {
        Self {
            thresholds: Thresholds {
                minimum_piece,
                pause,
                long_piece,
                long_piece_pause,
            },
            ..Self::default()
        }
    }

    /// The exact midpoint we would seal if this gap lasts for the full
    /// pause. Never predict a cut beyond the audio already captured.
    pub(crate) fn predicted_cut(&self) -> Option<usize> {
        let pause = samples(self.thresholds.pause);
        let quiet = self.silent_frames * FRAME_SAMPLES;
        (self.heard_speech
            && quiet >= pause / 2
            && quiet < pause
            && self.position - self.piece_start + pause - quiet
                >= samples(self.thresholds.minimum_piece))
        .then(|| self.position - quiet + pause / 2)
    }

    /// Non-sealing speculative end-of-utterance cut matching [`Self::expect_end`]
    /// Start when the 40 ms midpoint is available. Only the preview starts
    /// early. Sealing still requires the full 80 ms pause and a matching cut.
    pub(crate) fn speculative_end_cut(&self) -> Option<usize> {
        let release_pause = samples(Duration::from_millis(80));
        let quiet = self.silent_frames * FRAME_SAMPLES;
        let min_piece = samples(Duration::from_millis(300));
        (self.heard_speech
            && quiet >= release_pause / 2
            && self.position - self.piece_start >= min_piece)
            .then(|| self.position - quiet + release_pause / 2)
    }

    /// The midpoint release will seal if no more speech arrives. Unlike
    /// `predicted_cut`, key-up lets the cut project into the future; the
    /// capture validates it as the tail frames actually arrive.
    pub(crate) fn release_cut(&self) -> Option<usize> {
        let pause = samples(self.thresholds.pause);
        let quiet = self.silent_frames * FRAME_SAMPLES;
        (self.heard_speech
            && self.position - self.piece_start + pause - quiet
                >= samples(self.thresholds.minimum_piece))
        .then(|| self.position - quiet + pause / 2)
    }

    pub(crate) fn release_pause_complete(&self) -> bool {
        self.silent_frames * FRAME_SAMPLES >= samples(self.thresholds.pause)
    }

    pub(crate) fn quiet_frames(&self) -> usize {
        self.silent_frames
    }

    /// Marks a cut confirmed outside the segmenter's own pause completion,
    /// so speech after it starts a fresh piece rather than extending the one
    /// whose decode was just sealed.
    pub(crate) fn confirm_cut(&mut self, cut: usize) {
        self.piece_start = cut.min(self.position);
        self.silent_frames = 0;
        self.heard_speech = false;
    }

    pub(crate) fn speaking(&self) -> bool {
        self.heard_speech && self.silent_frames == 0
    }

    /// Consumes contiguous samples and returns the last cut found within them,
    /// as an absolute sample offset from the first sample ever pushed.
    pub fn push(&mut self, mut samples: &[f32]) -> Option<usize> {
        let mut cut = None;
        while !samples.is_empty() {
            let take = samples.len().min(FRAME_SAMPLES - self.frame.len());
            self.frame.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.frame.len() == FRAME_SAMPLES {
                cut = self.complete_frame().or(cut);
                self.frame.clear();
            }
        }
        cut
    }

    fn complete_frame(&mut self) -> Option<usize> {
        self.position += FRAME_SAMPLES;
        let level = self.speech.classify(&self.frame);
        if let Some((filtered, dc)) = &mut self.rumble_guard {
            // The scratch frame is cleared after this decision. Neither
            // the capture nor the detector's original floor is modified.
            for sample in &mut self.frame {
                if sample.is_finite() {
                    *dc += 0.029 * (*sample - *dc);
                    *sample -= *dc;
                }
            }
            if filtered.is_speech(&self.frame) && !level.speech && !level.quiet {
                self.silent_frames = 0;
                return None;
            }
        }
        if level.speech {
            self.silent_frames = 0;
            self.heard_speech = true;
            return None;
        }
        self.silent_frames += 1;
        let piece = self.position - self.piece_start;
        let pause = if piece >= samples(self.thresholds.long_piece) {
            self.thresholds.long_piece_pause
        } else {
            self.thresholds.pause
        };
        if !self.heard_speech
            || piece < samples(self.thresholds.minimum_piece)
            || self.silent_frames * FRAME_SAMPLES < samples(pause)
        {
            return None;
        }
        let cut = self.position - self.silent_frames * FRAME_SAMPLES / 2;
        self.piece_start = cut;
        self.silent_frames = 0;
        self.heard_speech = false;
        Some(cut)
    }
}

const fn samples(duration: Duration) -> usize {
    duration.as_millis() as usize * SAMPLE_RATE / 1_000
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic noise at a target RMS level in dBFS.
    pub(crate) fn noise(duration_ms: usize, level_db: f32, seed: &mut u32) -> Vec<f32> {
        let amplitude = 10f32.powf(level_db / 20.0) * 3f32.sqrt();
        (0..duration_ms * SAMPLE_RATE / 1_000)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                amplitude * ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0)
            })
            .collect()
    }

    /// Alternating speech and pauses: `(speech_ms, pause_ms)`. Speech is
    /// syllable-like bursts separated by 60 ms dips to the room level.
    pub(crate) fn utterance(parts: &[(usize, usize)], floor_db: f32) -> Vec<f32> {
        let mut seed = 7;
        let mut audio = Vec::new();
        let room = |audio: &mut Vec<f32>, duration_ms: usize, seed: &mut u32| {
            if floor_db.is_finite() {
                audio.extend(noise(duration_ms, floor_db, seed));
            } else {
                audio.resize(audio.len() + duration_ms * SAMPLE_RATE / 1_000, 0.0);
            }
        };
        for &(speech, pause) in parts {
            let mut remaining = speech;
            while remaining > 0 {
                let burst = if remaining <= 360 { remaining } else { 240 };
                audio.extend(noise(burst, -20.0, &mut seed));
                remaining -= burst;
                if remaining > 0 {
                    room(&mut audio, 60, &mut seed);
                    remaining -= 60;
                }
            }
            room(&mut audio, pause, &mut seed);
        }
        audio
    }

    fn cuts(audio: &[f32], chunk: usize) -> Vec<usize> {
        let mut segmenter = PauseSegmenter::default();
        audio
            .chunks(chunk)
            .filter_map(|chunk| segmenter.push(chunk))
            .collect()
    }

    fn ms(samples: usize) -> usize {
        samples * 1_000 / SAMPLE_RATE
    }

    #[test]
    fn nano_does_not_split_a_soft_syllable_under_rumble() {
        let mut detector = PauseSegmenter::for_english_nano();
        let mut cuts = Vec::new();
        for frame in 0..76 {
            let samples: Vec<_> = (0..320)
                .map(|i| {
                    let t = std::f32::consts::TAU * (frame * 320 + i) as f32 / 16000.0;
                    let amplitude = match frame {
                        10..=39 => 0.09,
                        40..=59 => 0.009,
                        _ => 0.0,
                    };
                    0.005 * (35.0 * t).sin() + amplitude * (270.0 * t).sin()
                })
                .collect();
            if let Some(cut) = detector.push(&samples) {
                cuts.push(cut);
            }
        }
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0] > 60 * 320);
    }

    #[test]
    fn nano_short_command_needs_release_and_a_complete_pause() {
        let audio = utterance(&[(420, 100)], -75.0);
        let mut nano = PauseSegmenter::for_english_nano();
        assert_eq!(nano.push(&audio[..420 * 16]), None);
        nano.expect_end();
        assert_eq!(nano.push(&audio[420 * 16..500 * 16]), Some(460 * 16));
        assert_eq!(nano.push(&audio[500 * 16..]), None);
        assert_eq!(PauseSegmenter::for_english_nano().push(&audio), None);
        let mut silence = PauseSegmenter::for_english_nano();
        silence.expect_end();
        assert_eq!(silence.push(&[0.0; 16000]), None);
    }

    #[test]
    fn nano_starts_during_release_but_keeps_short_word_gaps() {
        let audio = utterance(&[(1200, 100), (800, 160)], -75.0);
        let mut segmenter = PauseSegmenter::for_english_nano();
        assert_eq!(segmenter.push(&audio[..2100 * 16]), None);
        assert_eq!(segmenter.push(&audio[2100 * 16..]), Some(2180 * 16));
    }

    #[test]
    fn cohere_seals_a_short_phrase_during_a_thinking_pause() {
        let audio = utterance(&[(1800, 420), (1200, 0)], -75.0);
        let cut = PauseSegmenter::for_cohere().push(&audio).unwrap();
        assert!((1800 * 16..2220 * 16).contains(&cut));
        assert_eq!(PauseSegmenter::for_dictation().push(&audio), None);
        assert_eq!(
            PauseSegmenter::for_cohere().push(&utterance(&[(8000, 0)], -75.0)),
            None
        );
    }

    #[test]
    fn cuts_in_the_middle_of_a_pause_after_a_long_enough_piece() {
        let audio = utterance(&[(4_000, 1_000), (2_000, 0)], -70.0);
        let found = cuts(&audio, 147);
        assert_eq!(found.len(), 1);
        // Speech ends at 4.0 s; the 600 ms pause completes at 4.6 s.
        assert_eq!(ms(found[0]), 4_300);
    }

    #[test]
    fn short_pieces_wait_for_a_later_pause() {
        let audio = utterance(&[(800, 650), (800, 650), (2_000, 800), (500, 0)], -70.0);
        let found = cuts(&audio, 320);
        assert_eq!(found.len(), 1, "{found:?}");
        // The first two pauses close pieces under three seconds.
        assert_eq!(ms(found[0]), 5_200);
    }

    #[test]
    fn short_pauses_split_only_long_pieces() {
        let audio = utterance(&[(5_000, 400), (4_000, 400), (1_000, 0)], -70.0);
        let found = cuts(&audio, 480);
        assert_eq!(found.len(), 1, "{found:?}");
        // 400 ms is too short at 5.4 s but enough after 8 s.
        assert_eq!(ms(found[0]), 9_550);
    }

    #[test]
    fn noise_floor_adapts_to_room_noise() {
        let audio = utterance(&[(4_000, 1_000), (4_000, 1_000), (500, 0)], -40.0);
        assert_eq!(cuts(&audio, 320).len(), 2);

        // A noisy room with no speech never cuts.
        let mut seed = 3;
        assert!(cuts(&noise(20_000, -40.0, &mut seed), 320).is_empty());
    }

    #[test]
    fn digital_silence_counts_as_a_pause_and_speech_still_registers_after_it() {
        let audio = utterance(
            &[(4_000, 1_000), (4_000, 2_000), (4_000, 1_000), (500, 0)],
            f32::NEG_INFINITY,
        );
        let found = cuts(&audio, 512);
        assert_eq!(found.len(), 3, "{found:?}");
        assert_eq!(ms(found[0]), 4_300);
        assert_eq!(ms(found[1]), 9_300);
    }

    #[test]
    fn leading_silence_alone_never_cuts() {
        let mut audio = vec![0.0; SAMPLE_RATE * 5];
        audio.extend(utterance(&[(2_000, 0)], -70.0));
        assert!(cuts(&audio, 320).is_empty());
    }

    #[test]
    fn dictation_segmenter_keeps_short_dictations_whole_and_cuts_long_ones() {
        let short = utterance(&[(4_000, 800), (4_000, 0)], -70.0);
        let mut segmenter = PauseSegmenter::for_dictation();
        let short_cuts: Vec<_> = short
            .chunks(320)
            .filter_map(|chunk| segmenter.push(chunk))
            .collect();
        assert!(
            short_cuts.is_empty(),
            "short dictations under 5 s must stay whole: {short_cuts:?}"
        );

        let medium = utterance(&[(5_200, 800), (2_000, 0)], -70.0);
        let mut segmenter = PauseSegmenter::for_dictation();
        let medium_cuts: Vec<_> = medium
            .chunks(320)
            .filter_map(|chunk| segmenter.push(chunk))
            .collect();
        assert_eq!(medium_cuts.len(), 1, "{medium_cuts:?}");
        // 650 ms rounds up to 660 ms frames; the cut retains half that pause.
        assert_eq!(ms(medium_cuts[0]), 5_530);

        let long = utterance(&[(12_500, 800), (13_000, 800), (4_000, 0)], -70.0);
        let mut segmenter = PauseSegmenter::for_dictation();
        let long_cuts: Vec<_> = long
            .chunks(320)
            .filter_map(|chunk| segmenter.push(chunk))
            .collect();
        assert_eq!(long_cuts.len(), 2, "{long_cuts:?}");
        // 650 ms rounds up to 660 ms frames; the cut retains half that pause.
        assert_eq!(ms(long_cuts[0]), 12_830);
        assert_eq!(ms(long_cuts[1]), 26_630);
    }

    #[test]
    fn meeting_segmenter_ignores_brief_breaths_and_syncs_piece_start() {
        // After an early 600 ms pause at 3.5 s that a meeting chunker defers
        // (< 6 s target), syncing `piece_start` back to 0 lets an 8.5 s piece
        // ignore a 360 ms mid-clause breath yet cut cleanly on a 500 ms pause.
        let audio = utterance(
            &[(3_500, 600), (4_400, 360), (1_500, 500), (2_000, 0)],
            -70.0,
        );
        let mut segmenter = PauseSegmenter::for_meeting();
        let mut found = Vec::new();
        for chunk in audio.chunks(320) {
            if let Some(cut) = segmenter.push(chunk) {
                if cut < 6 * SAMPLE_RATE {
                    segmenter.set_piece_start(0);
                } else {
                    found.push(cut);
                }
            }
        }
        assert_eq!(found.len(), 1, "{found:?}");
        // 3.5 + 0.6 + 4.4 + 0.36 + 1.5 = 10.36 s; 480 ms of the 500 ms pause
        // completes at 10.84 s, cutting at its midpoint 10.60 s.
        assert_eq!(ms(found[0]), 10_600);
    }
    #[test]
    fn dictation_waits_for_clause_pauses_and_relaxes_after_eighteen_seconds() {
        for (parts, expected) in [
            (vec![(4_000, 800), (1_000, 0)], vec![]),
            (vec![(5_200, 600), (1_000, 0)], vec![]),
            (vec![(5_200, 660), (1_000, 0)], vec![5_530]),
            (vec![(12_500, 600), (1_000, 0)], vec![]),
            (vec![(12_500, 660), (1_000, 0)], vec![12_830]),
            (vec![(18_500, 460), (1_000, 0)], vec![]),
            (vec![(18_500, 480), (1_000, 0)], vec![18_740]),
        ] {
            let mut segmenter = PauseSegmenter::for_dictation();
            let cuts: Vec<_> = utterance(&parts, -70.0)
                .chunks(320)
                .filter_map(|chunk| segmenter.push(chunk))
                .map(ms)
                .collect();
            assert_eq!(cuts, expected, "{parts:?}");
        }
    }
}
