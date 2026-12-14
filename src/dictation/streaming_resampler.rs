//! Incremental resampling to Parakeet's 16 kHz for recordings too long to
//! hold in memory.

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, Indexing, Resampler};

use super::{PARAKEET_SAMPLE_RATE, Recording};
use crate::audio::CaptureInstant;

/// Write a complete block straight into its destination. Only the final
/// partial block needs padding. The FFT can vary its output size per block.
pub(super) fn append_block(resampler: &mut Fft<f32>, samples: &[f32], output: &mut Vec<f32>) {
    let start = output.len();
    let frames = resampler.output_frames_next();
    output.resize(start + frames, 0.0);
    let input = InterleavedSlice::new(samples, 1, samples.len()).expect("mono input fits");
    let mut dest =
        InterleavedSlice::new_mut(&mut output[start..], 1, frames).expect("mono output fits");
    let (_, written) = resampler
        .process_into_buffer(&input, &mut dest, None)
        .expect("fixed-rate resampling must succeed");
    output.truncate(start + written);
}

/// Resamples one mono chunk. A partial chunk is padded with silence, so an
/// empty partial chunk flushes the resampler's delay.
pub(super) fn flush_chunk(resampler: &mut Fft<f32>, samples: &[f32]) -> Vec<f32> {
    let input =
        InterleavedSlice::new(samples, 1, samples.len()).expect("mono chunk fits its slice");
    let indexing = Indexing {
        partial_len: Some(samples.len()),
        ..Indexing::default()
    };
    resampler
        .process(&input, Some(&indexing))
        .expect("fixed-rate resampling must succeed")
        .take_data()
}

/// Incremental [`resample_for_parakeet`] for long recordings that must not be
/// held in memory. Output excludes the resampler delay, and the total length
/// after `finish` matches the whole-buffer conversion.
pub struct StreamingResampler {
    source_rate: u32,
    resampler: Option<Fft<f32>>,
    input: Vec<f32>,
    source_samples: usize,
    delay_remaining: usize,
    produced: usize,
}

impl StreamingResampler {
    pub fn new(source_rate: u32) -> Result<Self, String> {
        let recording = Recording::try_new(CaptureInstant::ZERO, source_rate)?;
        let delay_remaining = recording.resampler.as_ref().map_or(0, Fft::output_delay);
        Ok(Self {
            source_rate,
            resampler: recording.resampler,
            input: Vec::with_capacity(Recording::CHUNK_SIZE),
            source_samples: 0,
            delay_remaining,
            produced: 0,
        })
    }

    pub fn push(&mut self, mut samples: &[f32]) -> Vec<f32> {
        self.source_samples += samples.len();
        let Some(resampler) = &mut self.resampler else {
            self.produced += samples.len();
            return samples.to_vec();
        };
        let mut output = Vec::new();
        while !samples.is_empty() {
            let take = samples.len().min(Recording::CHUNK_SIZE - self.input.len());
            self.input.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.input.len() == Recording::CHUNK_SIZE {
                append_block(resampler, &self.input, &mut output);
                self.input.clear();
            }
        }
        self.trim_delay(output)
    }

    pub fn finish(mut self) -> Vec<f32> {
        let expected =
            self.source_samples * PARAKEET_SAMPLE_RATE as usize / self.source_rate as usize;
        let Some(mut resampler) = self.resampler.take() else {
            return Vec::new();
        };
        let mut output = Vec::new();
        if !self.input.is_empty() {
            let flushed = flush_chunk(&mut resampler, &self.input);
            output.extend(self.trim_delay(flushed));
        }
        for _ in 0..8 {
            if self.produced >= expected {
                break;
            }
            let flushed = flush_chunk(&mut resampler, &[]);
            output.extend(self.trim_delay(flushed));
        }
        let excess = self.produced.saturating_sub(expected);
        output.truncate(output.len().saturating_sub(excess));
        output
    }

    fn trim_delay(&mut self, mut output: Vec<f32>) -> Vec<f32> {
        let trimmed = self.delay_remaining.min(output.len());
        output.drain(..trimmed);
        self.delay_remaining -= trimmed;
        self.produced += output.len();
        output
    }
}
