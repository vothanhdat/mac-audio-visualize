use super::ChannelMode;

pub(super) const MAX_CORRECTION_DB: f32 = 12.0;
const REFERENCE_DBFS: f32 = -20.0;
const QUIET_POWER: f32 = 0.000_001; // -60 dBFS RMS
const METER_SECONDS: f32 = 0.05;
const QUIET_HOLD_SECONDS: f32 = 1.0;
const CUT_SECONDS: f32 = 0.25;
const BOOST_SECONDS: f32 = 3.0;
const RETURN_SECONDS: f32 = 1.0;

#[derive(Default)]
pub(super) struct AutoGain {
    correction_db: f32,
    target_db: f32,
    quiet_seconds: f32,
    power_sum: [f32; 2],
    sample_count: usize,
    delay_samples: usize,
}

impl AutoGain {
    pub(super) fn correction_db(&self) -> f32 {
        self.correction_db
    }

    pub(super) fn observe(
        &mut self,
        channel_mode: ChannelMode,
        delay_samples: usize,
        sample_rate: f32,
        mut left: &[f32],
        mut right: &[f32],
    ) {
        if self.delay_samples != delay_samples {
            // A delay change can repeat or skip audio. Start a new meter block.
            self.power_sum = [0.0; 2];
            self.sample_count = 0;
            self.quiet_seconds = 0.0;
            self.target_db = self.correction_db;
            self.delay_samples = delay_samples;
        }
        let block_size = (sample_rate * METER_SECONDS).round().max(1.0) as usize;
        let block_seconds = block_size as f32 / sample_rate;
        while !left.is_empty() {
            let count = (block_size - self.sample_count).min(left.len());
            // Follow the last complete measurement between meter blocks.
            self.advance(count as f32 / sample_rate);
            let (left_block, left_rest) = left.split_at(count);
            let (right_block, right_rest) = right.split_at(count);
            match channel_mode {
                ChannelMode::Mono => {
                    for (&l, &r) in left_block.iter().zip(right_block) {
                        let mono = (l + r) * 0.5;
                        self.power_sum[0] += mono * mono;
                    }
                }
                ChannelMode::Left => accumulate_power(&mut self.power_sum[0], left_block),
                ChannelMode::Right => accumulate_power(&mut self.power_sum[0], right_block),
                ChannelMode::StereoMirror => {
                    accumulate_power(&mut self.power_sum[0], left_block);
                    accumulate_power(&mut self.power_sum[1], right_block);
                }
            }
            self.sample_count += count;
            if self.sample_count == block_size {
                // The louder stereo channel sets one shared gain for both sides.
                let power = self.power_sum[0].max(self.power_sum[1]) / block_size as f32;
                self.update_target(power, block_seconds);
                self.power_sum = [0.0; 2];
                self.sample_count = 0;
            }
            left = left_rest;
            right = right_rest;
        }
    }

    fn update_target(&mut self, power: f32, seconds: f32) {
        if !power.is_finite() {
            return;
        }
        self.target_db = if power < QUIET_POWER {
            self.quiet_seconds += seconds;
            if self.quiet_seconds < QUIET_HOLD_SECONDS {
                self.correction_db
            } else {
                0.0
            }
        } else {
            self.quiet_seconds = 0.0;
            let level_db = 10.0 * power.log10();
            (REFERENCE_DBFS - level_db).clamp(-MAX_CORRECTION_DB, MAX_CORRECTION_DB)
        };
    }

    fn advance(&mut self, seconds: f32) {
        if self.correction_db == self.target_db {
            return;
        }
        let time_constant = if self.quiet_seconds >= QUIET_HOLD_SECONDS {
            RETURN_SECONDS
        } else if self.target_db < self.correction_db {
            CUT_SECONDS
        } else {
            BOOST_SECONDS
        };
        self.correction_db +=
            (self.target_db - self.correction_db) * (1.0 - (-seconds / time_constant).exp());
        if (self.correction_db - self.target_db).abs() < 0.01 {
            self.correction_db = self.target_db;
        }
    }
}

fn accumulate_power(sum: &mut f32, samples: &[f32]) {
    for &sample in samples {
        *sum += sample * sample;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_RATE: f32 = 1000.0;

    fn feed(gain: &mut AutoGain, mode: ChannelMode, left: f32, right: f32, blocks: usize) {
        for _ in 0..blocks {
            gain.observe(mode, 0, TEST_RATE, &[left; 50], &[right; 50]);
        }
    }

    #[test]
    fn cuts_faster_than_it_boosts_and_stays_within_twelve_db() {
        let mut loud = AutoGain::default();
        let mut quiet = AutoGain::default();
        feed(&mut loud, ChannelMode::Mono, 0.9, 0.9, 6);
        feed(&mut quiet, ChannelMode::Mono, 0.01, 0.01, 6);
        assert!(loud.correction_db() < -7.0);
        assert!(quiet.correction_db() > 0.5 && quiet.correction_db() < 1.5);

        feed(&mut loud, ChannelMode::Mono, 0.9, 0.9, 400);
        feed(&mut quiet, ChannelMode::Mono, 0.01, 0.01, 400);
        assert!((-12.0..-11.9).contains(&loud.correction_db()));
        assert!((11.9..=12.0).contains(&quiet.correction_db()));
    }

    #[test]
    fn holds_through_pauses_and_returns_to_manual_gain_in_sustained_quiet() {
        for level in [0.01, 0.9] {
            let mut gain = AutoGain::default();
            feed(&mut gain, ChannelMode::Mono, level, level, 60);
            // The first silent block is measured before the meter holds.
            feed(&mut gain, ChannelMode::Mono, 0.0, 0.0, 1);
            let correction = gain.correction_db();
            feed(&mut gain, ChannelMode::Mono, 0.0, 0.0, 15);
            assert_eq!(gain.correction_db(), correction);
            feed(&mut gain, ChannelMode::Mono, 0.0005, 0.0005, 25);
            assert!(gain.correction_db().abs() < correction.abs());
            feed(&mut gain, ChannelMode::Mono, 0.0, 0.0, 145);
            assert_eq!(gain.correction_db(), 0.0);
        }
    }

    #[test]
    fn follows_the_displayed_channels_and_links_stereo_gain() {
        for (mode, expected_sign) in [
            (ChannelMode::Left, 1.0),
            (ChannelMode::Right, -1.0),
            (ChannelMode::StereoMirror, -1.0),
        ] {
            let mut gain = AutoGain::default();
            feed(&mut gain, mode, 0.01, 0.9, 20);
            assert!(gain.correction_db() * expected_sign > 0.0);
        }
        let mut mono = AutoGain::default();
        feed(&mut mono, ChannelMode::Mono, 0.9, -0.9, 20);
        assert_eq!(mono.correction_db(), 0.0);
    }

    #[test]
    fn metering_is_independent_of_render_batch_size() {
        let input = [vec![0.01; 253], vec![0.9; 149], vec![0.0; 1037]].concat();
        let mut batched = AutoGain::default();
        for block in input.chunks(8) {
            batched.observe(ChannelMode::Mono, 0, TEST_RATE, block, block);
        }
        let mut contiguous = AutoGain::default();
        contiguous.observe(ChannelMode::Mono, 0, TEST_RATE, &input, &input);
        assert!((batched.correction_db() - contiguous.correction_db()).abs() < 0.001);
    }
}
