//! In-place conditioning for low-level 16 kHz dictation chunks, on the
//! inference worker. Never change the samples used for VAD or History.

pub(crate) fn prepare(
    samples: &mut [f32],
    model: Option<crate::transcription::models::TranscriptionModelId>,
) {
    if model == Some(crate::transcription::models::TranscriptionModelId::CohereTranscribe2Nano)
        && crate::labs::feature_on(crate::labs::Feature::CohereFast)
    {
        clean(samples);
    }
}

fn clean(samples: &mut [f32]) {
    // Leave normal levels, silence, steady noise and invalid input alone.
    // Require at least 9 dB of variation between complete 20 ms frames.
    let (mut peak, mut low, mut high) = (0.0_f32, f32::MAX, 0.0_f32);
    for frame in samples.chunks(320) {
        let mut energy = 0.0;
        for &x in frame {
            if !x.is_finite() || x.abs() >= 0.20 {
                return;
            }
            peak = peak.max(x.abs());
            energy += x * x;
        }
        if frame.len() == 320 {
            low = low.min(energy);
            high = high.max(energy);
        }
    }
    if peak < 0.004 || high <= 8.0 * low {
        return;
    }

    // Two 75 Hz DC blockers attenuate rumble. Start with the first
    // sample as the DC estimate to avoid a pop. One gain per chunk
    // preserves consonants without pumping between words.
    let (mut dc, mut bass, mut filtered_peak) = (samples[0], 0.0_f32, 0.0_f32);
    for sample in samples.iter_mut() {
        dc += 0.029 * (*sample - dc);
        let ac = *sample - dc;
        bass += 0.029 * (ac - bass);
        *sample = ac - bass;
        filtered_peak = filtered_peak.max(sample.abs());
    }
    let gain = (0.45 / filtered_peak.max(0.001)).min(8.0);
    for sample in samples {
        *sample *= gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaves_silence_steady_input_and_normal_levels_alone() {
        for mut x in [vec![0.0; 1600], vec![0.03; 1600], vec![0.0001; 1600], {
            let mut x = vec![0.; 1600];
            x[1320] = 0.6;
            x
        }] {
            let original = x.clone();
            clean(&mut x);
            assert_eq!(x, original);
        }
    }

    #[test]
    fn raises_quiet_speech_and_reduces_relative_rumble_without_clipping() {
        let mut x: Vec<_> = (0..16000)
            .map(|i| {
                let t = std::f32::consts::TAU * i as f32 / 16000.;
                0.01 * (30. * t).sin()
                    + if i > 8000 {
                        0.06 * (250. * t).sin()
                    } else {
                        0.
                    }
            })
            .collect();
        clean(&mut x);
        let peak = |x: &[f32]| x.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
        assert!(peak(&x[1000..7900]) < 0.02);
        assert!((0.3..=0.451).contains(&peak(&x)));
        assert_eq!(x.len(), 16000);
    }
}
