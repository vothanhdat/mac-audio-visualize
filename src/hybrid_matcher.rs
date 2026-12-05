//! Level matching across hybrid mode's seams.
//!
//! Tones already read the same level on both sides of every seam: the
//! resonators and the /2 FFT divide out their decimation filters, and both
//! analyzers are calibrated for an on-centre tone. Noise is different: each
//! analyzer reads it in proportion to its noise bandwidth, so the side with
//! the wider bandwidth shows noise brighter. No single gain matches both.
//!
//! The matcher therefore does not compare levels directly; instantaneous
//! comparisons are dominated by ringing tails and by neighbouring partials'
//! skirts, which differ greatly between a resonator and an FFT bin. It
//! estimates the noise-like share of the energy next to each seam and moves the
//! FFT band that fraction of the way from the tone calibration toward the
//! noise calibration.

use crate::multirate_fft::MultirateConfig;

/// Regions narrower than this are widened around their centre, so the median
/// below always has enough bins to separate noise from partials.
const MIN_REGION_BINS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridMatchConfig {
    /// FFT band shown just above the resonator crossover: 0 = /2, 1 = /1.
    pub first_band: usize,
    /// Whether the /1 band sits above the /2 band and is matched to it.
    pub chained: bool,
    /// How much brighter (dB) noise reads below each seam than above it:
    /// `[resonators vs first FFT band, /2 vs /1 FFT]`.
    pub noise_offsets_db: [f32; 2],
    /// Frequency span measured for each seam, in that seam's upper FFT band.
    pub regions_hz: [[f32; 2]; 2],
    pub adapt_seconds: f32,
    pub max_correction_db: f32,
}

#[derive(Default)]
pub struct HybridBandMatcher {
    config: Option<HybridMatchConfig>,
    /// Running averages of noise-like and total bin power for each seam.
    noise_power: [f64; 2],
    total_power: [f64; 2],
}

impl HybridBandMatcher {
    pub fn reset(&mut self, config: HybridMatchConfig) {
        *self = Self {
            config: Some(config),
            ..Self::default()
        };
    }

    pub fn requires_reset(&self, config: HybridMatchConfig) -> bool {
        self.config != Some(config)
    }

    pub fn update(
        &mut self,
        magnitudes: &[f32],
        fft_config: MultirateConfig,
        sample_rate: f32,
        elapsed_seconds: f32,
    ) {
        let Some(config) = self.config else {
            return;
        };
        let alpha = f64::from(1.0 - (-elapsed_seconds / config.adapt_seconds.max(0.01)).exp());
        let seam_count = if config.chained { 2 } else { 1 };
        for seam in 0..seam_count {
            let band = if seam == 0 { config.first_band } else { 1 };
            let Some((noise, total)) = noise_and_total_power(
                magnitudes,
                fft_config,
                band,
                config.regions_hz[seam],
                sample_rate,
            ) else {
                continue;
            };
            // Both averages decay together through silence, so their ratio
            // keeps describing the last audible material.
            self.noise_power[seam] += (noise - self.noise_power[seam]) * alpha;
            self.total_power[seam] += (total - self.total_power[seam]) * alpha;
        }
    }

    /// Share of the averaged energy next to each seam that is noise-like.
    pub fn noise_fractions(&self) -> [f32; 2] {
        std::array::from_fn(|seam| {
            if self.total_power[seam] > 1.0e-24 {
                (self.noise_power[seam] / self.total_power[seam]).clamp(0.0, 1.0) as f32
            } else {
                0.0
            }
        })
    }

    pub fn corrections_db(&self) -> [f32; 4] {
        let Some(config) = self.config else {
            return [0.0; 4];
        };
        let limit = config.max_correction_db;
        let fractions = self.noise_fractions();
        let first = (fractions[0] * config.noise_offsets_db[0]).clamp(-limit, limit);
        let (half, full) = if config.first_band == 0 {
            let full = if config.chained {
                first + fractions[1] * config.noise_offsets_db[1]
            } else {
                first
            };
            (first, full.clamp(-limit, limit))
        } else {
            (first, first)
        };
        [half, half, full, full]
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Mean bin power in a region, and the part of it a noise floor explains.
///
/// The power of a noise-filled bin is exponentially distributed, whose median
/// is `ln 2` times its mean. Partials occupy few bins and leave the median
/// near the noise floor, so `median / ln 2` estimates the noise power per bin
/// whatever the partials do, while transients such as cymbals, which fill
/// every bin, count as noise.
fn noise_and_total_power(
    magnitudes: &[f32],
    config: MultirateConfig,
    band: usize,
    region_hz: [f32; 2],
    sample_rate: f32,
) -> Option<(f64, f64)> {
    if band >= config.band_count {
        return None;
    }
    let size = config.fft_sizes[band];
    let effective_rate = sample_rate / config.decimations[band].max(1) as f32;
    let last_bin = size / 2;
    if size < 64 {
        return None;
    }
    let to_bin = |frequency: f32| frequency * size as f32 / effective_rate;
    let (mut low, mut high) = (
        to_bin(region_hz[0].min(region_hz[1])).ceil().max(1.0) as usize,
        to_bin(region_hz[0].max(region_hz[1])).floor() as usize,
    );
    high = high.min(last_bin - 1);
    if low > high || high + 1 - low < MIN_REGION_BINS {
        let centre =
            ((low + high) / 2).clamp(MIN_REGION_BINS / 2 + 1, last_bin - 1 - MIN_REGION_BINS / 2);
        low = centre - MIN_REGION_BINS / 2;
        high = centre + MIN_REGION_BINS / 2;
    }
    let offset: usize = config.fft_sizes[..band]
        .iter()
        .map(|size| size / 2 + 1)
        .sum();
    let mut powers: Vec<f64> = magnitudes
        .get(offset + low..=offset + high)?
        .iter()
        .map(|&magnitude| f64::from(magnitude) * f64::from(magnitude))
        .collect();
    let total = powers.iter().sum::<f64>() / powers.len() as f64;
    let middle = powers.len() / 2;
    let (_, median, _) = powers.select_nth_unstable_by(middle, f64::total_cmp);
    let noise = (*median / std::f64::consts::LN_2).min(total);
    Some((noise, total))
}

#[cfg(test)]
mod tests {
    use super::{HybridBandMatcher, HybridMatchConfig};
    use crate::multirate_fft::{MultirateConfig, MultirateFft};

    const SAMPLE_RATE: f32 = 44_100.0;
    const FRAME: usize = 735;

    struct Noise(u64);

    impl Noise {
        /// Uniform in [-1, 1).
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn tone(frequency: f32, index: usize) -> f32 {
        (std::f32::consts::TAU * frequency * index as f32 / SAMPLE_RATE).sin()
    }

    fn fft_config() -> MultirateConfig {
        MultirateConfig {
            band_count: 2,
            fft_sizes: [1024, 512, 0, 0, 0],
            decimations: [2, 1, 1, 1, 1],
            window_kind: 3,
            kaiser_beta: 8.1,
            flanagan_alpha: 8.0,
            compensate_decimation: true,
        }
    }

    fn match_config() -> HybridMatchConfig {
        HybridMatchConfig {
            first_band: 0,
            chained: true,
            noise_offsets_db: [1.5, -6.0],
            regions_hz: [[2828.0, 5657.0], [6335.0, 10057.0]],
            adapt_seconds: 1.0,
            max_correction_db: 12.0,
        }
    }

    /// Run the matcher at 60 frames per second and return the noise fractions
    /// it settles on, with the largest swing of the first correction seen
    /// over the last half of the signal.
    fn settle(audio: &[f32]) -> ([f32; 2], f32) {
        let mut fft = MultirateFft::default();
        fft.reset(fft_config(), &[]);
        let mut matcher = HybridBandMatcher::default();
        matcher.reset(match_config());
        let (mut lowest, mut highest) = (f32::MAX, f32::MIN);
        let frames = audio.len() / FRAME;
        for (frame, block) in audio.chunks_exact(FRAME).enumerate() {
            fft.ingest(block);
            let magnitudes = fft.analyze_if_due(false, 1).unwrap();
            matcher.update(
                magnitudes,
                fft_config(),
                SAMPLE_RATE,
                FRAME as f32 / SAMPLE_RATE,
            );
            if frame >= frames / 2 {
                let correction = matcher.corrections_db()[0];
                lowest = lowest.min(correction);
                highest = highest.max(correction);
            }
        }
        (matcher.noise_fractions(), highest - lowest)
    }

    fn seconds(seconds: f32) -> usize {
        (seconds * SAMPLE_RATE) as usize
    }

    #[test]
    fn steady_tones_keep_the_tone_calibration() {
        for frequency in [3000.0, 4013.0, 4600.0, 5300.0] {
            let audio: Vec<f32> = (0..seconds(6.0))
                .map(|index| 0.2 * tone(frequency, index) + 0.2 * tone(8000.0, index))
                .collect();
            let (fractions, _) = settle(&audio);
            assert!(fractions[0] < 0.08, "{frequency} Hz: {fractions:?}");
            assert!(fractions[1] < 0.08, "{frequency} Hz: {fractions:?}");
        }
    }

    #[test]
    fn white_noise_moves_to_the_noise_calibration() {
        let mut noise = Noise(7);
        let audio: Vec<f32> = (0..seconds(6.0)).map(|_| 0.2 * noise.next()).collect();
        let (fractions, swing) = settle(&audio);
        assert!(
            fractions.iter().all(|&fraction| fraction > 0.9),
            "{fractions:?}"
        );
        let mut matcher = HybridBandMatcher::default();
        matcher.reset(match_config());
        matcher.noise_power = [1.0; 2];
        matcher.total_power = [1.0; 2];
        assert_eq!(matcher.corrections_db(), [1.5, 1.5, -4.5, -4.5]);
        assert!(swing < 0.3, "{swing} dB");
    }

    #[test]
    fn fast_hi_hats_count_as_noise_and_fast_plucks_as_tones() {
        // Sixteenth-note hi-hats at 120 BPM: 15 ms bursts every 125 ms.
        let mut noise = Noise(11);
        let period = seconds(0.125);
        let hats: Vec<f32> = (0..seconds(8.0))
            .map(|index| {
                let age = (index % period) as f32 / SAMPLE_RATE;
                0.6 * noise.next() * (-age / 0.015).exp()
            })
            .collect();
        let (fractions, swing) = settle(&hats);
        assert!(
            fractions.iter().all(|&fraction| fraction > 0.8),
            "{fractions:?}"
        );
        assert!(swing < 0.4, "hats swing {swing} dB");

        // Plucked notes at random pitches every 100 ms, 40 ms decay.
        let period = seconds(0.1);
        let mut pitch = 4000.0;
        let plucks: Vec<f32> = (0..seconds(8.0))
            .map(|index| {
                if index % period == 0 {
                    pitch = 4000.0 + 1000.0 * noise.next();
                }
                let age = (index % period) as f32 / SAMPLE_RATE;
                0.4 * tone(pitch, index) * (-age / 0.04).exp()
            })
            .collect();
        let (fractions, swing) = settle(&plucks);
        assert!(fractions[0] < 0.25, "{fractions:?}");
        assert!(swing < 0.4, "plucks swing {swing} dB");
    }

    #[test]
    fn corrections_stay_within_the_limit_and_follow_the_first_band() {
        let mut matcher = HybridBandMatcher::default();
        assert_eq!(matcher.corrections_db(), [0.0; 4]);
        let config = HybridMatchConfig {
            first_band: 1,
            chained: false,
            noise_offsets_db: [9.0, -6.0],
            max_correction_db: 4.0,
            ..match_config()
        };
        matcher.reset(config);
        matcher.noise_power = [1.0, 1.0];
        matcher.total_power = [1.0, 1.0];
        assert_eq!(matcher.corrections_db(), [4.0; 4]);
        matcher.clear();
        assert_eq!(matcher.corrections_db(), [0.0; 4]);
    }
}
