// Per-note subtractive resonator cascade.
//
// The analysis grid is fixed at four bins per semitone, tuned to A4 = 440 Hz.
// Notes are processed one after another. Each note measures its four sub-bins
// from the residual it receives, then subtracts the output of one resonator
// centred on the note before the residual moves on. A bin therefore no longer
// responds to sound that an earlier note has already taken.
//
// High → low gives every tone a steep edge below it; low → high gives a steep
// edge above it. Both runs the two chains and keeps the lower reading per bin
// (or a soft minimum of the two), so each tone has steep edges on both sides,
// and attack leakage, which each chain sends only one way, is hidden by the other.
//
// Subtracting once per note (instead of once per quarter-tone) keeps tones on
// their own bin even where the measuring resonators are several bins wide.
// The cascade is linear, so its steady-state gain at every bin's own frequency
// is known in closed form and divided out when the levels are read.
//
// High → low lets lower notes run at /2 … /16 of the sample rate, decimating
// the residual with the GPU resonator bank's half-band filters. Low → high
// runs at the full rate: its residual flows up to notes that need the full band.

use serde::{Deserialize, Serialize};

use crate::resonator_resampler::{HALF_RATE_TAPS, HalfRateStage};

/// Most bins per semitone; also the SIMD lane count of each note.
pub const MAX_BINS_PER_NOTE: usize = 8;
/// Grid positions are counted in eighth-tones, eight per semitone.
const UNITS_PER_NOTE: i32 = 8;
/// Header floats before the levels: grid origin (eighth-tones from A4), bin
/// count, and grid step in eighth-tones.
pub const GRID_HEADER: usize = 3;
/// Upper bound on grid bins, used to size the GPU upload buffer.
pub const MAX_GRID_BINS: usize = 2048;
const STAGE_COUNT: usize = 5;
/// Highest frequency, as a fraction of the sample rate, each stage handles.
/// These match the GPU resonator bank's multirate thresholds.
const STAGE_LIMITS: [f64; STAGE_COUNT] = [0.46, 0.181, 0.091, 0.041, 0.0205];
/// Lowest gain the calibration will undo (-80 dB).
const MIN_CALIBRATED_GAIN: f64 = 1.0e-4;

/// Which way the residual travels through the notes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CascadeDirection {
    /// Highest note first: tones get a steep edge below. Runs multirate.
    HighToLow,
    /// Lowest note first: tones get a steep edge above. Runs at the full rate.
    LowToHigh,
    /// Both chains; each bin shows the lower reading, so both edges are steep.
    Both,
}

impl CascadeDirection {
    pub const ALL: [Self; 3] = [Self::HighToLow, Self::LowToHigh, Self::Both];

    pub fn label(self) -> &'static str {
        match self {
            Self::HighToLow => "High → low",
            Self::LowToHigh => "Low → high",
            Self::Both => "Both (lower reading)",
        }
    }
}

/// How `Both` merges the two chains' readings of each bin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CascadeCombine {
    /// The lower reading: the deepest edges, but noise-like sound reads about
    /// 1.6 dB low because the chains' noise readings dip independently.
    Minimum,
    /// sqrt(2)·a·b / sqrt(a² + b²): equal readings pass unchanged, and a much
    /// lower one wins with 3 dB to spare. Noise reads about 0.5 dB low.
    SoftMinimum,
}

impl CascadeCombine {
    pub const ALL: [Self; 2] = [Self::Minimum, Self::SoftMinimum];

    pub fn label(self) -> &'static str {
        match self {
            Self::Minimum => "Minimum",
            Self::SoftMinimum => "Soft minimum",
        }
    }

    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Minimum => a.min(b),
            Self::SoftMinimum => {
                // 1 / sqrt((1/a² + 1/b²) / 2), arranged so silence stays finite.
                let sum = a * a + b * b;
                if sum > 0.0 {
                    std::f32::consts::SQRT_2 * a * b / sum.sqrt()
                } else {
                    0.0
                }
            }
        }
    }
}

/// Eighth-tone offsets of a note's bins. One bin sits exactly on the note, and
/// every grid point belongs to exactly one note.
fn sub_bin_offsets(bins_per_note: u32) -> &'static [i32] {
    match bins_per_note {
        1 => &[0],
        2 => &[-4, 0],
        8 => &[-4, -3, -2, -1, 0, 1, 2, 3],
        _ => &[-4, -2, 0, 2],
    }
}

/// Frequency of a grid position, in eighth-tones from A4.
fn grid_frequency(position: i32) -> f64 {
    440.0 * 2f64.powf(position as f64 / (12 * UNITS_PER_NOTE) as f64)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeConfig {
    pub sample_rate: f32,
    pub min_frequency_hz: f32,
    pub max_frequency_hz: f32,
    pub q_50_hz: f32,
    pub q_10_khz: f32,
    /// Bandwidth of each note's subtraction resonator, in semitones.
    pub subtraction_semitones: f32,
    /// Fraction of the subtraction resonator's output removed, 0 to 1.
    pub subtraction_amount: f32,
    pub direction: CascadeDirection,
    /// Grid resolution: 1, 2 or 4 bins per semitone.
    pub bins_per_note: u32,
    /// How `Both` merges its two chains. Ignored for one direction.
    pub combine: CascadeCombine,
}

/// Q of the measuring resonators, interpolated in square-root frequency the
/// same way as the GPU resonator bank.
fn measuring_q(frequency: f64, q_50_hz: f64, q_10_khz: f64) -> f64 {
    let t = ((frequency.sqrt() - 50f64.sqrt()) / (10_000f64.sqrt() - 50f64.sqrt())).clamp(0.0, 1.0);
    (q_50_hz + (q_10_khz - q_50_hz) * t).max(0.01)
}

fn subtraction_q(semitones: f64) -> f64 {
    1.0 / (2f64.powf(semitones.max(0.05) / 12.0) - 1.0)
}

/// One-pole input weight: 1 - exp(-pi f / (Q rate)).
fn input_weight(frequency: f64, q: f64, rate: f64) -> f64 {
    -(-std::f64::consts::PI * frequency / (q * rate)).exp_m1()
}

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn from_angle(angle: f64) -> Self {
        Self::new(angle.cos(), angle.sin())
    }
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
    fn div(self, other: Self) -> Self {
        let norm = other.re * other.re + other.im * other.im;
        Self::new(
            (self.re * other.re + self.im * other.im) / norm,
            (self.im * other.re - self.re * other.im) / norm,
        )
    }
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// Response of the demodulated one-pole low-pass at an offset of `delta`
/// radians per sample: w / (1 - (1 - w) e^{-j delta}).
fn low_pass_response(delta: f64, weight: f64) -> Complex {
    let pole = Complex::from_angle(-delta);
    Complex::new(weight, 0.0).div(Complex::new(
        1.0 - (1.0 - weight) * pole.re,
        -(1.0 - weight) * pole.im,
    ))
}

/// Real band-pass formed by re-modulating the one-pole output,
/// y = 2 Re(value e^{j w_k n}), evaluated at `frequency`.
fn band_pass_response(frequency: f64, centre: f64, weight: f64, rate: f64) -> Complex {
    let omega = std::f64::consts::TAU * frequency / rate;
    let centre_omega = std::f64::consts::TAU * centre / rate;
    let wanted = low_pass_response(omega - centre_omega, weight);
    let image = low_pass_response(-omega - centre_omega, weight).conj();
    Complex::new(wanted.re + image.re, wanted.im + image.im)
}

fn half_band_response(frequency: f64, rate: f64) -> Complex {
    let mut sum = Complex::default();
    for (tap, &coefficient) in HALF_RATE_TAPS.iter().enumerate() {
        let angle = -std::f64::consts::TAU * frequency * tap as f64 / rate;
        let term = Complex::from_angle(angle);
        sum.re += coefficient as f64 * term.re;
        sum.im += coefficient as f64 * term.im;
    }
    sum
}

/// Settled image response used by the GPU bank's phase-corrected measurement.
fn image_response(phase: f64, weight: f64) -> [f32; 2] {
    let damping = 1.0 - weight;
    let sine = phase.sin();
    let denominator_real = weight + 2.0 * damping * sine * sine;
    let denominator_imag = -damping * (2.0 * phase).sin();
    let norm = weight * weight + 4.0 * damping * sine * sine;
    [
        (weight * denominator_real / norm) as f32,
        (weight * denominator_imag / norm) as f32,
    ]
}

struct Note {
    stage: usize,
    /// Measured bins; the remaining lanes have zero weight and are never read.
    bin_count: usize,
    /// Lanes processed per sample: 4, or 8 for the finest grid.
    lanes: usize,
    // Up to eight measuring sub-bins, laid out for vectorization.
    oscillator_re: [f32; MAX_BINS_PER_NOTE],
    oscillator_im: [f32; MAX_BINS_PER_NOTE],
    rotation_re: [f32; MAX_BINS_PER_NOTE],
    rotation_im: [f32; MAX_BINS_PER_NOTE],
    value_re: [f32; MAX_BINS_PER_NOTE],
    value_im: [f32; MAX_BINS_PER_NOTE],
    weight: [f32; MAX_BINS_PER_NOTE],
    image: [[f32; 2]; MAX_BINS_PER_NOTE],
    /// 1 / cascade gain at each sub-bin's own frequency.
    calibration: [f32; MAX_BINS_PER_NOTE],
    /// Grid index of the first sub-bin (ascending frequency order).
    grid_index: usize,
    // Subtraction resonator, centred on the note.
    subtract_oscillator: [f32; 2],
    subtract_rotation: [f32; 2],
    subtract_value: [f32; 2],
    subtract_weight: f32,
    /// 2 × subtraction amount, folded into the re-synthesis.
    subtract_scale: f32,
}

impl Note {
    fn reset(&mut self) {
        self.oscillator_re = [1.0; MAX_BINS_PER_NOTE];
        self.oscillator_im = [0.0; MAX_BINS_PER_NOTE];
        self.value_re = [0.0; MAX_BINS_PER_NOTE];
        self.value_im = [0.0; MAX_BINS_PER_NOTE];
        self.subtract_oscillator = [1.0, 0.0];
        self.subtract_value = [0.0, 0.0];
    }

    /// Measure the sub-bins from `residual`, then subtract this note from it.
    fn process(&mut self, residual: &mut [f32]) {
        // A compile-time lane count keeps the inner loop vectorized.
        if self.lanes > 4 {
            self.process_lanes::<8>(residual);
        } else {
            self.process_lanes::<4>(residual);
        }
    }

    fn process_lanes<const LANES: usize>(&mut self, residual: &mut [f32]) {
        let mut oscillator_re = self.oscillator_re;
        let mut oscillator_im = self.oscillator_im;
        let mut value_re = self.value_re;
        let mut value_im = self.value_im;
        let rotation_re = self.rotation_re;
        let rotation_im = self.rotation_im;
        let weight = self.weight;
        let [mut sub_osc_re, mut sub_osc_im] = self.subtract_oscillator;
        let [mut sub_re, mut sub_im] = self.subtract_value;
        let [sub_rot_re, sub_rot_im] = self.subtract_rotation;
        let sub_weight = self.subtract_weight;
        let scale = self.subtract_scale;

        for sample in residual.iter_mut() {
            let input = *sample;
            for bin in 0..LANES {
                value_re[bin] += weight[bin] * (oscillator_re[bin] * input - value_re[bin]);
                value_im[bin] += weight[bin] * (oscillator_im[bin] * input - value_im[bin]);
                let re =
                    oscillator_re[bin] * rotation_re[bin] - oscillator_im[bin] * rotation_im[bin];
                let im =
                    oscillator_re[bin] * rotation_im[bin] + oscillator_im[bin] * rotation_re[bin];
                oscillator_re[bin] = re;
                oscillator_im[bin] = im;
            }
            sub_re += sub_weight * (sub_osc_re * input - sub_re);
            sub_im += sub_weight * (sub_osc_im * input - sub_im);
            // 2 Re(value × conj(oscillator)) re-synthesizes the band.
            let output = sub_re * sub_osc_re + sub_im * sub_osc_im;
            let re = sub_osc_re * sub_rot_re - sub_osc_im * sub_rot_im;
            let im = sub_osc_re * sub_rot_im + sub_osc_im * sub_rot_re;
            sub_osc_re = re;
            sub_osc_im = im;
            *sample = input - scale * output;
        }

        // Rotation error accumulates in f32; keep the oscillators on the unit circle.
        // Magnitudes stay near one, so a plain square root is exact enough.
        for bin in 0..LANES {
            let scale = 1.0
                / (oscillator_re[bin] * oscillator_re[bin]
                    + oscillator_im[bin] * oscillator_im[bin])
                    .sqrt()
                    .max(1.0e-6);
            oscillator_re[bin] *= scale;
            oscillator_im[bin] *= scale;
        }
        let norm = (sub_osc_re * sub_osc_re + sub_osc_im * sub_osc_im)
            .sqrt()
            .max(1.0e-6);
        self.oscillator_re = oscillator_re;
        self.oscillator_im = oscillator_im;
        self.value_re = value_re;
        self.value_im = value_im;
        self.subtract_oscillator = [sub_osc_re / norm, sub_osc_im / norm];
        self.subtract_value = [sub_re, sub_im];
    }

    /// Calibrated amplitudes with the counter-rotating image removed.
    fn amplitudes(&self, output: &mut [f32]) {
        for bin in 0..self.bin_count {
            // The oscillator has already advanced past the last sample.
            let previous = [
                self.oscillator_re[bin] * self.rotation_re[bin]
                    + self.oscillator_im[bin] * self.rotation_im[bin],
                self.oscillator_im[bin] * self.rotation_re[bin]
                    - self.oscillator_re[bin] * self.rotation_im[bin],
            ];
            let phase = [
                previous[0] * previous[0] - previous[1] * previous[1],
                2.0 * previous[0] * previous[1],
            ];
            let response = self.image[bin];
            let image = [
                response[0] * phase[0] - response[1] * phase[1],
                response[0] * phase[1] + response[1] * phase[0],
            ];
            let state = [self.value_re[bin], self.value_im[bin]];
            // state - image × conj(state)
            let corrected = [
                state[0] - (image[0] * state[0] + image[1] * state[1]),
                state[1] - (image[1] * state[0] - image[0] * state[1]),
            ];
            let denominator = (1.0 - (image[0] * image[0] + image[1] * image[1])).max(0.05);
            output[bin] =
                2.0 * corrected[0].hypot(corrected[1]) / denominator * self.calibration[bin];
        }
    }
}

/// One direction of the cascade over the shared grid.
#[derive(Default)]
struct Chain {
    /// In processing order. Stages never decrease along it.
    notes: Vec<Note>,
    decimators: [HalfRateStage; STAGE_COUNT - 1],
    stage_buffers: [Vec<f32>; STAGE_COUNT],
}

/// Notes `lowest..=highest` (semitones from A4) and the grid's first bin.
#[derive(Clone, Copy)]
struct Grid {
    lowest_note: i32,
    highest_note: i32,
    origin: i32,
}

impl Chain {
    /// `ascending` processes the lowest note first. A descending chain may
    /// decimate as it goes; an ascending one must stay at the full rate,
    /// because its residual flows up to notes that need the full band.
    fn build(&mut self, config: &CascadeConfig, grid: Grid, ascending: bool) {
        let rate = config.sample_rate as f64;
        let multirate = !ascending;
        let q_50 = config.q_50_hz as f64;
        let q_10k = config.q_10_khz as f64;
        let amount = (config.subtraction_amount as f64).clamp(0.0, 1.0);
        let sub_q = subtraction_q(config.subtraction_semitones as f64);
        let offsets = sub_bin_offsets(config.bins_per_note);
        let step = UNITS_PER_NOTE / offsets.len() as i32;

        struct Subtraction {
            centre: f64,
            weight: f64,
            rate: f64,
        }
        let order: Vec<i32> = if ascending {
            (grid.lowest_note..=grid.highest_note).collect()
        } else {
            (grid.lowest_note..=grid.highest_note).rev().collect()
        };
        let mut subtractions: Vec<Subtraction> = Vec::with_capacity(order.len());
        self.notes.clear();
        for note in order {
            let top = grid_frequency(note * UNITS_PER_NOTE + offsets[offsets.len() - 1]);
            let stage = if multirate {
                (0..STAGE_COUNT)
                    .rev()
                    .find(|&stage| top <= rate * STAGE_LIMITS[stage])
                    .unwrap_or(0)
            } else {
                0
            };
            let stage_rate = rate / (1u32 << stage) as f64;
            let mut entry = Note {
                stage,
                bin_count: offsets.len(),
                lanes: if offsets.len() > 4 { 8 } else { 4 },
                oscillator_re: [1.0; MAX_BINS_PER_NOTE],
                oscillator_im: [0.0; MAX_BINS_PER_NOTE],
                // Unused lanes keep an identity rotation and zero weight.
                rotation_re: [1.0; MAX_BINS_PER_NOTE],
                rotation_im: [0.0; MAX_BINS_PER_NOTE],
                value_re: [0.0; MAX_BINS_PER_NOTE],
                value_im: [0.0; MAX_BINS_PER_NOTE],
                weight: [0.0; MAX_BINS_PER_NOTE],
                image: [[0.0; 2]; MAX_BINS_PER_NOTE],
                calibration: [0.0; MAX_BINS_PER_NOTE],
                grid_index: ((note * UNITS_PER_NOTE + offsets[0] - grid.origin) / step) as usize,
                subtract_oscillator: [1.0, 0.0],
                subtract_rotation: [0.0; 2],
                subtract_value: [0.0; 2],
                subtract_weight: 0.0,
                subtract_scale: (2.0 * amount) as f32,
            };
            for (bin, &offset) in offsets.iter().enumerate() {
                let frequency = grid_frequency(note * UNITS_PER_NOTE + offset);
                let phase = std::f64::consts::TAU * frequency / stage_rate;
                let weight =
                    input_weight(frequency, measuring_q(frequency, q_50, q_10k), stage_rate);
                entry.rotation_re[bin] = phase.cos() as f32;
                entry.rotation_im[bin] = -phase.sin() as f32;
                entry.weight[bin] = weight as f32;
                entry.image[bin] = image_response(phase, weight);

                // Steady-state gain of everything this bin's input has passed:
                // the subtraction of every earlier note, and the decimators.
                let mut gain = Complex::new(1.0, 0.0);
                for subtraction in &subtractions {
                    let band = band_pass_response(
                        frequency,
                        subtraction.centre,
                        subtraction.weight,
                        subtraction.rate,
                    );
                    gain = gain.mul(Complex::new(1.0 - amount * band.re, -amount * band.im));
                }
                for decimator_stage in 0..stage {
                    gain = gain.mul(half_band_response(
                        frequency,
                        rate / (1u32 << decimator_stage) as f64,
                    ));
                }
                entry.calibration[bin] = (1.0 / gain.abs().max(MIN_CALIBRATED_GAIN)) as f32;
            }
            let centre = grid_frequency(note * UNITS_PER_NOTE);
            let phase = std::f64::consts::TAU * centre / stage_rate;
            let weight = input_weight(centre, sub_q, stage_rate);
            entry.subtract_rotation = [phase.cos() as f32, -phase.sin() as f32];
            entry.subtract_weight = weight as f32;
            subtractions.push(Subtraction {
                centre,
                weight,
                rate: stage_rate,
            });
            self.notes.push(entry);
        }
    }

    fn reset(&mut self) {
        for note in &mut self.notes {
            note.reset();
        }
        for decimator in &mut self.decimators {
            decimator.reset();
        }
    }

    /// Process full-rate samples and write calibrated levels by grid index.
    fn process(&mut self, samples: &[f32], levels: &mut [f32]) {
        let last_stage = self.notes.last().map_or(0, |note| note.stage);
        self.stage_buffers[0].clear();
        self.stage_buffers[0].extend_from_slice(samples);
        let mut note_index = 0;
        for stage in 0..=last_stage {
            let (done, pending) = self.stage_buffers.split_at_mut(stage + 1);
            let buffer = &mut done[stage];
            while note_index < self.notes.len() && self.notes[note_index].stage == stage {
                self.notes[note_index].process(buffer);
                note_index += 1;
            }
            if stage < last_stage {
                let next = &mut pending[0];
                next.clear();
                let decimator = &mut self.decimators[stage];
                next.extend(buffer.iter().filter_map(|&sample| decimator.push(sample)));
            }
        }
        for note in &self.notes {
            let start = note.grid_index;
            note.amplitudes(&mut levels[start..start + note.bin_count]);
        }
    }
}

#[derive(Default)]
pub struct ResonatorCascade {
    config: Option<CascadeConfig>,
    /// One chain per direction; `Both` merges the two with `CascadeCombine`.
    chains: Vec<Chain>,
    scratch: Vec<f32>,
    /// Header followed by one level per grid bin, ascending in frequency.
    output: Vec<f32>,
}

impl ResonatorCascade {
    pub fn requires_reset(&self, config: CascadeConfig) -> bool {
        self.config != Some(config)
    }

    /// Rebuild the grid for `config` and clear all filter state.
    pub fn reset(&mut self, config: CascadeConfig) {
        if self.config != Some(config) {
            self.build(config);
        }
        for chain in &mut self.chains {
            chain.reset();
        }
        self.output[GRID_HEADER..].fill(0.0);
    }

    fn build(&mut self, config: CascadeConfig) {
        let rate = config.sample_rate as f64;
        let lower = (config.min_frequency_hz as f64).max(1.0);
        let upper = (config.max_frequency_hz as f64).min(rate * 0.48).max(lower);
        let top_limit = rate * STAGE_LIMITS[0];
        let offsets = sub_bin_offsets(config.bins_per_note);
        let lowest_note = ((lower / 440.0).log2() * 12.0).floor() as i32 - 1;
        let mut highest_note = ((upper / 440.0).log2() * 12.0).ceil() as i32 + 1;
        while highest_note > lowest_note
            && grid_frequency(highest_note * UNITS_PER_NOTE + offsets[offsets.len() - 1])
                > top_limit
        {
            highest_note -= 1;
        }
        let max_notes = MAX_GRID_BINS / offsets.len();
        let lowest_note = lowest_note.max(highest_note - max_notes as i32 + 1);
        let note_count = (highest_note - lowest_note + 1).max(0) as usize;
        let grid = Grid {
            lowest_note,
            highest_note,
            origin: lowest_note * UNITS_PER_NOTE + offsets[0],
        };

        let directions: &[bool] = match config.direction {
            CascadeDirection::HighToLow => &[false],
            CascadeDirection::LowToHigh => &[true],
            CascadeDirection::Both => &[false, true],
        };
        self.chains.resize_with(directions.len(), Chain::default);
        for (chain, &ascending) in self.chains.iter_mut().zip(directions) {
            chain.build(&config, grid, ascending);
        }

        let bin_count = note_count * offsets.len();
        self.scratch.clear();
        self.scratch.resize(bin_count, 0.0);
        self.output.clear();
        self.output.resize(GRID_HEADER + bin_count, 0.0);
        self.output[0] = grid.origin as f32;
        self.output[1] = bin_count as f32;
        self.output[2] = (UNITS_PER_NOTE as usize / offsets.len()) as f32;
        self.config = Some(config);
    }

    /// Process newly captured samples at the full sample rate.
    pub fn process(&mut self, samples: &[f32]) {
        let (first, rest) = self.chains.split_at_mut(1);
        first[0].process(samples, &mut self.output[GRID_HEADER..]);
        let combine = self
            .config
            .map_or(CascadeCombine::Minimum, |config| config.combine);
        for chain in rest {
            chain.process(samples, &mut self.scratch);
            for (level, &other) in self.output[GRID_HEADER..].iter_mut().zip(&self.scratch) {
                *level = combine.apply(*level, other);
            }
        }
    }

    /// Grid header and calibrated amplitudes, ready to upload.
    pub fn output(&self) -> &[f32] {
        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::{CascadeCombine, CascadeConfig, CascadeDirection, GRID_HEADER, ResonatorCascade};

    const RATE: f32 = 48_000.0;

    fn config() -> CascadeConfig {
        CascadeConfig {
            sample_rate: RATE,
            min_frequency_hz: 20.0,
            max_frequency_hz: 20_000.0,
            q_50_hz: 10.0,
            q_10_khz: 200.0,
            subtraction_semitones: 1.0,
            subtraction_amount: 1.0,
            direction: CascadeDirection::HighToLow,
            bins_per_note: 4,
            combine: CascadeCombine::Minimum,
        }
    }

    fn config_for(direction: CascadeDirection) -> CascadeConfig {
        CascadeConfig {
            direction,
            ..config()
        }
    }

    fn peak_of(levels: &[f32]) -> usize {
        (0..levels.len())
            .max_by(|&a, &b| levels[a].total_cmp(&levels[b]))
            .unwrap()
    }

    fn tone(frequency: f32, seconds: f32) -> Vec<f32> {
        (0..(RATE * seconds) as usize)
            .map(|index| (std::f32::consts::TAU * frequency * index as f32 / RATE).sin())
            .collect()
    }

    /// Run in display-frame-sized blocks and return dB by grid index.
    fn levels_db(cascade: &mut ResonatorCascade, samples: &[f32]) -> Vec<f32> {
        for block in samples.chunks(400) {
            cascade.process(block);
        }
        cascade.output()[GRID_HEADER..]
            .iter()
            .map(|amplitude| 20.0 * amplitude.max(1.0e-9).log10())
            .collect()
    }

    fn index_of(cascade: &ResonatorCascade, frequency: f32) -> usize {
        let [origin, _, step] = cascade.output()[..3] else {
            unreachable!()
        };
        ((96.0 * (frequency / 440.0).log2() - origin) / step).round() as usize
    }

    #[test]
    fn grid_covers_range_at_every_resolution() {
        for bins_per_note in [1, 2, 4, 8] {
            let mut cascade = ResonatorCascade::default();
            cascade.reset(CascadeConfig {
                bins_per_note,
                ..config()
            });
            let output = cascade.output();
            let [origin, count, step] = output[..3] else {
                unreachable!()
            };
            let count = count as usize;
            assert_eq!(step, (8 / bins_per_note) as f32);
            assert_eq!(output.len(), GRID_HEADER + count);
            assert_eq!(count % bins_per_note as usize, 0);
            // A bin sits on every note: A4 is a whole number of steps from the origin.
            assert_eq!((-origin / step).fract(), 0.0);
            let lowest = 440.0 * 2f32.powf(origin / 96.0);
            let highest = 440.0 * 2f32.powf((origin + (count as f32 - 1.0) * step) / 96.0);
            assert!(
                lowest <= 20.0 && highest >= 20_000.0,
                "{bins_per_note}/note: {lowest} .. {highest}"
            );
            assert!(highest < RATE * 0.46);
        }
    }

    #[test]
    fn other_resolutions_keep_tones_on_their_note_with_steep_edges() {
        for bins_per_note in [1, 2, 8] {
            for direction in CascadeDirection::ALL {
                for frequency in [55.0, 220.0, 880.0, 3520.0, 14_080.0] {
                    let mut cascade = ResonatorCascade::default();
                    cascade.reset(CascadeConfig {
                        bins_per_note,
                        direction,
                        ..config()
                    });
                    let levels = levels_db(&mut cascade, &tone(frequency, 2.0));
                    let own = index_of(&cascade, frequency);
                    let semitone = bins_per_note as usize;
                    let label = format!("{bins_per_note}/note {direction:?} {frequency} Hz");
                    let peak = peak_of(&levels);
                    if frequency < 100.0 {
                        // A 55 Hz bin spans about six quarter-tones (twelve
                        // eighth-tones), finer than it can resolve: the note's
                        // bin must be within a dB of the peak and the peak
                        // within half a semitone.
                        assert!(
                            levels[peak] - levels[own] < 1.0 && peak.abs_diff(own) <= semitone / 2,
                            "{label}: peak {peak} ({} dB), own {own} ({} dB)",
                            levels[peak],
                            levels[own]
                        );
                    } else {
                        assert_eq!(peak, own, "{label}");
                    }
                    assert!(levels[own].abs() < 1.0, "{label}: own {} dB", levels[own]);
                    let below = levels[own] - levels[own - semitone];
                    let above = levels[own] - levels[own + semitone];
                    if direction != CascadeDirection::LowToHigh {
                        assert!(below > 30.0, "{label}: a semitone below is {below} dB down");
                    }
                    if direction != CascadeDirection::HighToLow {
                        assert!(above > 30.0, "{label}: a semitone above is {above} dB down");
                    }
                }
            }
        }
    }

    #[test]
    fn tones_stay_on_their_bin_and_drop_sharply_below() {
        for frequency in [55.0, 220.0, 880.0, 3520.0, 14_080.0] {
            let mut cascade = ResonatorCascade::default();
            cascade.reset(config());
            let levels = levels_db(&mut cascade, &tone(frequency, 2.0));
            let own = index_of(&cascade, frequency);
            let peak = (0..levels.len())
                .max_by(|&a, &b| levels[a].total_cmp(&levels[b]))
                .unwrap();
            // At 55 Hz (Q ≈ 11) a bin spans about six quarter-tones, so adjacent
            // sub-bins differ by fractions of a dB; allow the neighbour.
            let tolerance = if frequency < 100.0 { 1 } else { 0 };
            assert!(
                peak.abs_diff(own) <= tolerance,
                "{frequency} Hz peaked at {peak}, expected {own}"
            );
            // Calibration restores unit amplitude within the image ripple.
            assert!(
                levels[own].abs() < 1.0,
                "{frequency} Hz own bin {} dB",
                levels[own]
            );
            // A semitone below has had the tone removed.
            assert!(
                levels[own] - levels[own - 4] > 30.0,
                "{frequency} Hz: own {} dB, a semitone below {} dB",
                levels[own],
                levels[own - 4]
            );
        }
    }

    #[test]
    fn low_to_high_drops_sharply_above_and_both_drops_on_both_sides() {
        for frequency in [55.0, 220.0, 880.0, 3520.0, 14_080.0] {
            let samples = tone(frequency, 2.0);
            let mut upward = ResonatorCascade::default();
            upward.reset(config_for(CascadeDirection::LowToHigh));
            let up = levels_db(&mut upward, &samples);
            let mut both = ResonatorCascade::default();
            both.reset(config_for(CascadeDirection::Both));
            let combined = levels_db(&mut both, &samples);
            let own = index_of(&upward, frequency);

            // At 55 Hz a bin spans about six quarter-tones. The sub-bins sit
            // from -2 to +1 quarter-tones around the note, so going up the
            // lowest one can lead by fractions of a dB.
            let tolerance = if frequency < 100.0 { 2 } else { 0 };
            assert!(peak_of(&up).abs_diff(own) <= tolerance, "{frequency} Hz up");
            assert_eq!(peak_of(&combined), own, "{frequency} Hz both");
            for levels in [&up, &combined] {
                assert!(
                    levels[own].abs() < 1.0,
                    "{frequency} Hz own {} dB",
                    levels[own]
                );
                assert!(
                    levels[own] - levels[own + 4] > 30.0,
                    "{frequency} Hz: own {} dB, a semitone above {} dB",
                    levels[own],
                    levels[own + 4]
                );
            }
            assert!(
                combined[own] - combined[own - 4] > 30.0,
                "{frequency} Hz both: a semitone below {} dB",
                combined[own - 4]
            );
            // Going up, the tail below stays like a plain resonator bank.
            let mut plain = ResonatorCascade::default();
            plain.reset(CascadeConfig {
                subtraction_amount: 0.0,
                ..config()
            });
            let plain = levels_db(&mut plain, &samples);
            assert!(
                (up[own - 4] - plain[own - 4]).abs() < 3.0,
                "{frequency} Hz up: below {} dB, plain bank {} dB",
                up[own - 4],
                plain[own - 4]
            );
        }
    }

    #[test]
    fn both_directions_reveal_a_quiet_note_above_a_loud_one() {
        // A5 at full level with A#5 30 dB quieter, one semitone up.
        let (loud, quiet) = (880.0_f32, 880.0 * 2f32.powf(1.0 / 12.0));
        let samples: Vec<f32> = (0..(RATE * 2.0) as usize)
            .map(|index| {
                let time = index as f32 / RATE;
                (std::f32::consts::TAU * loud * time).sin()
                    + 0.031_6 * (std::f32::consts::TAU * quiet * time).sin()
            })
            .collect();
        let read = |direction| {
            let mut cascade = ResonatorCascade::default();
            cascade.reset(config_for(direction));
            let levels = levels_db(&mut cascade, &samples);
            (
                levels[index_of(&cascade, loud)],
                levels[index_of(&cascade, quiet)],
            )
        };
        let (_, buried) = read(CascadeDirection::HighToLow);
        assert!(
            buried > -20.0,
            "high → low should show A5's tail, got {buried} dB"
        );
        for direction in [CascadeDirection::LowToHigh, CascadeDirection::Both] {
            let (loud_db, quiet_db) = read(direction);
            assert!(loud_db.abs() < 1.0, "{direction:?}: loud note {loud_db} dB");
            assert!(
                (quiet_db + 30.0).abs() < 2.0,
                "{direction:?}: quiet note {quiet_db} dB"
            );
        }
    }

    #[test]
    fn soft_minimum_passes_agreement_and_follows_a_much_lower_reading() {
        let soft = CascadeCombine::SoftMinimum;
        assert!((soft.apply(0.5, 0.5) - 0.5).abs() < 1.0e-6);
        assert_eq!(soft.apply(0.0, 0.0), 0.0);
        assert_eq!(soft.apply(0.0, 0.7), 0.0);
        // Far apart: about sqrt(2) (3 dB) above the lower reading.
        let lower = soft.apply(1.0, 0.001);
        assert!(
            (lower / 0.001 - std::f32::consts::SQRT_2).abs() < 1.0e-3,
            "{lower}"
        );
        assert!((soft.apply(0.3, 0.2) - soft.apply(0.2, 0.3)).abs() < 1.0e-6);
        assert!(soft.apply(0.3, 0.2) <= 0.3 && soft.apply(0.3, 0.2) >= 0.2);
    }

    #[test]
    fn soft_minimum_keeps_steep_edges_and_reads_noise_closer_to_level() {
        for frequency in [220.0, 880.0, 3520.0] {
            let mut cascade = ResonatorCascade::default();
            cascade.reset(CascadeConfig {
                direction: CascadeDirection::Both,
                combine: CascadeCombine::SoftMinimum,
                ..config()
            });
            let levels = levels_db(&mut cascade, &tone(frequency, 2.0));
            let own = index_of(&cascade, frequency);
            assert_eq!(peak_of(&levels), own, "{frequency} Hz");
            assert!(
                levels[own].abs() < 1.0,
                "{frequency} Hz own {} dB",
                levels[own]
            );
            for neighbour in [own - 4, own + 4] {
                assert!(
                    levels[own] - levels[neighbour] > 30.0,
                    "{frequency} Hz: semitone neighbour {} dB",
                    levels[neighbour]
                );
            }
        }

        // White noise: the chains' readings dip independently, so a hard
        // minimum reads low. Compare the mean dB over 200 Hz-8 kHz.
        let mut seed = 0x1234_5678_u32;
        let noise: Vec<f32> = (0..(RATE * 3.0) as usize)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.3464
            })
            .collect();
        let mean_db = |config: CascadeConfig| {
            let mut cascade = ResonatorCascade::default();
            cascade.reset(config);
            let low = index_of(&cascade, 200.0);
            let high = index_of(&cascade, 8000.0);
            let (mut sum, mut count) = (0.0_f64, 0_usize);
            for (frame, block) in noise.chunks(400).enumerate() {
                cascade.process(block);
                if frame >= 120 {
                    for &level in &cascade.output()[GRID_HEADER + low..GRID_HEADER + high] {
                        sum += 20.0 * f64::from(level.max(1.0e-9)).log10();
                        count += 1;
                    }
                }
            }
            sum / count as f64
        };
        let single = 0.5
            * (mean_db(config_for(CascadeDirection::HighToLow))
                + mean_db(config_for(CascadeDirection::LowToHigh)));
        let both = |combine| {
            mean_db(CascadeConfig {
                direction: CascadeDirection::Both,
                combine,
                ..config()
            }) - single
        };
        let (hard, soft) = (
            both(CascadeCombine::Minimum),
            both(CascadeCombine::SoftMinimum),
        );
        assert!(hard < -1.0, "minimum bias {hard:.2} dB");
        assert!(soft > -1.0 && soft < 0.0, "soft minimum bias {soft:.2} dB");
    }

    #[test]
    fn block_size_does_not_change_the_result() {
        let samples = tone(310.0, 0.5);
        for direction in CascadeDirection::ALL {
            let run = |block_size| {
                let mut cascade = ResonatorCascade::default();
                cascade.reset(config_for(direction));
                for block in samples.chunks(block_size) {
                    cascade.process(block);
                }
                cascade.output().to_vec()
            };
            // Display frames carry a few hundred samples; the decimators must
            // stream identically across odd block boundaries.
            for (a, b) in run(400).iter().zip(&run(37)) {
                // Oscillators are renormalized at block ends, so rounding differs.
                assert!((a - b).abs() <= 1.0e-4, "{direction:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn silence_reads_zero_and_reset_clears_state() {
        let mut cascade = ResonatorCascade::default();
        cascade.reset(config());
        cascade.process(&vec![0.0; 4096]);
        assert!(
            cascade.output()[GRID_HEADER..]
                .iter()
                .all(|&level| level == 0.0)
        );
        cascade.process(&tone(1000.0, 0.2));
        assert!(
            cascade.output()[GRID_HEADER..]
                .iter()
                .any(|&level| level > 0.1)
        );
        cascade.reset(config());
        assert!(
            cascade.output()[GRID_HEADER..]
                .iter()
                .all(|&level| level == 0.0)
        );
        assert!(!cascade.requires_reset(config()));
        assert!(cascade.requires_reset(CascadeConfig {
            subtraction_semitones: 0.7,
            ..config()
        }));
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn real_time_cost() {
        let samples = tone(440.0, 10.0);
        // Warm up caches and clocks so the first case is not penalized.
        let mut warm = ResonatorCascade::default();
        warm.reset(config());
        for block in samples[..96_000].chunks(400) {
            warm.process(block);
        }
        for bins_per_note in [4, 8] {
            for direction in CascadeDirection::ALL {
                let mut cascade = ResonatorCascade::default();
                cascade.reset(CascadeConfig {
                    direction,
                    bins_per_note,
                    ..config()
                });
                let started = std::time::Instant::now();
                for block in samples.chunks(400) {
                    cascade.process(block);
                }
                let elapsed = started.elapsed().as_secs_f64();
                println!(
                    "{bins_per_note}/note {direction:?}: 10 s of audio in {:.1} ms ({:.2}% of real time)",
                    elapsed * 1e3,
                    elapsed * 10.0
                );
            }
        }
    }
}
