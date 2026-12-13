struct Params {
    sample_rate: f32,
    elapsed: f32,
    gain: f32,
    bin_count: u32,
    resolution: vec2<f32>,
    axis_focus: vec2<f32>,
    perception: vec4<f32>,
    visual: vec4<f32>,
    capture: vec4<u32>,
    db_scale: vec4<f32>,
    frequency_range: vec4<f32>,
    auditory_0: vec4<f32>,
    auditory_1: vec4<f32>,
    fft_sizes_0: vec4<u32>,
    fft_sizes_1: vec4<u32>,
    fft_decimations_0: vec4<u32>,
    fft_decimations_1: vec4<u32>,
    fft_crossovers: vec4<f32>,
    resonator: vec4<f32>,
    resonator_decay: vec4<f32>,
    resonator_stream: vec4<u32>,
    hybrid: vec4<f32>,
    resonator_stream_extra: vec4<u32>,
}

struct ResonatorState {
    oscillator: vec2<f32>,
    value: vec2<f32>,
    processed_samples: f32,
    last_sample: f32,
    history_cursor: u32,
    history_filled: u32,
    paired_energy: f32,
    history_elapsed: u32,
}

// Keep measurement history after the shared 64-byte-per-bin auxiliary reservation.
// Display lighting occupies the unused tail of this reservation.
struct ResonatorAuxiliary {
    states: array<ResonatorState, 2048>, // 40-byte stride
    reserved: array<vec4<f32>, 3072>,
    history: array<f32>,
}

@group(0) @binding(0) var<storage, read> samples: array<f32>;
@group(0) @binding(1) var<storage, read_write> spectrum: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> quarter_rate_samples: array<f32>;
@group(0) @binding(4) var<storage, read_write> eighth_rate_samples: array<f32>;
@group(0) @binding(5) var<storage, read_write> half_rate_samples: array<f32>;
@group(0) @binding(6) var<storage, read_write> sixteenth_rate_samples: array<f32>;
@group(0) @binding(8) var<storage, read_write> auxiliary: ResonatorAuxiliary;

const PI: f32 = 3.141592653589793;
const MAX_SAMPLE_COUNT: u32 = 16384u;

fn local_db_range(t: f32) -> vec2<f32> {
    return mix(params.db_scale.xz, params.db_scale.yw, smoothstep(0.0, 1.0, t));
}

fn focused_log_frequency_t(display_t: f32) -> f32 {
    if (display_t <= 0.0) { return 0.0; }
    if (display_t >= 1.0) { return 1.0; }
    let origin = clamp(params.axis_focus.y, 0.001, 0.999);
    let exponent = pow(4.0, params.axis_focus.x * 2.0 - 1.0);
    let origin_logit = log(origin / (1.0 - origin));
    let display_logit = log(display_t / (1.0 - display_t));
    let source_logit = origin_logit + (display_logit - origin_logit) / exponent;
    return 1.0 / (1.0 + exp(-source_logit));
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn complex_conjugate(value: vec2<f32>) -> vec2<f32> {
    return vec2(value.x, -value.y);
}

// exp(-x) rounds close to one for low frequencies / high Q. Preserve the
// small input weight instead of subtracting two nearly equal f32 values.
fn one_minus_exp_negative(x: f32) -> f32 {
    if (x < 0.1) {
        return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))));
    }
    return 1.0 - exp(-x);
}

fn measured_phasor(
    state: vec2<f32>,
    oscillator: vec2<f32>,
    rotation: vec2<f32>,
    phase: f32,
    decay_exponent: f32,
    input_weight: f32,
    processed_samples: f32,
) -> vec2<f32> {
    if (params.resonator.z < 0.5) {
        return state;
    }

    // A real tone mixed down to DC also leaves an image at twice the tuned
    // frequency. This is the exact one-pole response at that image frequency.
    // The half-angle form avoids cancellation near DC and needs no epsilon
    // that would incorrectly attenuate the image at high sample rates.
    let damping = 1.0 - input_weight;
    let sine = sin(phase);
    let denominator_real = input_weight + 2.0 * damping * sine * sine;
    let denominator_imag = -damping * sin(2.0 * phase);
    let response = input_weight * vec2(denominator_real, -denominator_imag)
        / (input_weight * input_weight + 4.0 * damping * sine * sine);
    var normalized_response = response;

    // Since reset the filter has a finite exponential window, not an infinite
    // one. Normalize only the image ratio; leave the wanted signal's natural
    // attack gain intact. Once settled, use the cheaper infinite response.
    let age = decay_exponent * processed_samples;
    if (processed_samples > 0.0 && age < 16.0) {
        let remaining = exp(-age);
        let gain = one_minus_exp_negative(age);
        let angle = phase * processed_samples;
        let sine_age = sin(angle);
        let finite_window = vec2(
            gain + 2.0 * remaining * sine_age * sine_age,
            -remaining * sin(2.0 * angle),
        );
        let finite_response = complex_multiply(response, finite_window) / gain;
        // With very few samples phase and amplitude cannot be distinguished
        // reliably. Fade to the finite solution only when it is conditioned.
        let determinant = 1.0 - dot(finite_response, finite_response);
        normalized_response = mix(
            response, finite_response, smoothstep(0.05, 0.2, determinant),
        );
    }
    let previous_oscillator =
        complex_multiply(oscillator, complex_conjugate(rotation));
    let image_phase = complex_multiply(previous_oscillator, previous_oscillator);
    let image = complex_multiply(normalized_response, image_phase);
    let denominator = max(1.0 - dot(image, image), 0.05);
    return (state - complex_multiply(image, complex_conjugate(state))) / denominator;
}

struct ResonatorFilter {
    rotation: vec2<f32>,
    phase: f32,
    decay_exponent: f32,
    input_weight: f32,
}

struct PhasorHistory {
    offset: u32,
    capacity: u32,
    step: u32,
}

fn corrected_history_sample(
    state: ResonatorState, tuning: ResonatorFilter, history: PhasorHistory, steps_back: u32,
) -> vec2<f32> {
    let slot = (state.history_cursor + history.capacity - 1u - steps_back) % history.capacity;
    let offset = history.offset + 2u * slot;
    let value = vec2(auxiliary.history[offset], auxiliary.history[offset + 1u]);
    let lag = f32(state.history_elapsed + steps_back * history.step);
    let angle = tuning.phase * lag;
    let oscillator = complex_multiply(state.oscillator, vec2(cos(angle), sin(angle)));
    return measured_phasor(value, oscillator, tuning.rotation, tuning.phase,
        tuning.decay_exponent, tuning.input_weight, state.processed_samples - lag);
}

fn delayed_phasor(
    state: ResonatorState, tuning: ResonatorFilter, history: PhasorHistory, delay: f32,
) -> vec2<f32> {
    let steps = (delay - f32(state.history_elapsed)) / f32(history.step);
    let low = u32(floor(steps));
    let recent = corrected_history_sample(state, tuning, history, low);
    if (fract(steps) == 0.0) { return recent; }
    let older = corrected_history_sample(state, tuning, history, low + 1u);
    // Remove the counter-rotating image before interpolating. For a settled
    // on-bin tone the corrected phasor is constant, even near Nyquist.
    return mix(recent, older, fract(steps));
}

struct CoherentWindow {
    short_quarters: u32,
    long_quarters: u32,
    long_mix: f32,
}

fn coherent_window(max_quarters: u32, frequency: f32) -> CoherentWindow {
    if (params.resonator.z < 11.5) {
        return CoherentWindow(max_quarters, max_quarters, 0.0);
    }
    let progress = clamp(log2(frequency / 100.0) / log2(10.0), 0.0, 1.0);
    let cycles = mix(1.0, f32(max_quarters / 4u), progress);
    let short_quarters = 4u * u32(floor(cycles));
    let long_quarters = 4u * u32(ceil(cycles));
    return CoherentWindow(short_quarters, long_quarters, fract(cycles));
}

fn coherent_amplitude(
    state: ResonatorState, tuning: ResonatorFilter, history: PhasorHistory,
    quarter_delay: f32, window: CoherentWindow, signed_mix: f32,
) -> f32 {
    let now = measured_phasor(state.value, state.oscillator, tuning.rotation, tuning.phase,
        tuning.decay_exponent, tuning.input_weight, state.processed_samples);
    // Fade in each window only once its oldest interpolated tap is available.
    let oldest_short = f32(window.short_quarters) * quarter_delay;
    let ready = oldest_short + 2.0 * f32(history.step);
    let blend = smoothstep(ready, ready + quarter_delay, state.processed_samples);
    if (window.short_quarters == 2u && params.resonator.z > 5.5) {
        // A half-cycle flips the carrier sign. Subtracting the physical
        // quadratures is equivalent to averaging in the demodulated frame.
        var phasor = now;
        if (blend > 0.0) {
            let oldest = delayed_phasor(state, tuning, history, oldest_short);
            phasor = mix(now, 0.5 * (now + oldest), blend);
        }
        let magnitude = length(phasor);
        if (signed_mix > 0.0) {
            let carrier = complex_multiply(state.oscillator, complex_conjugate(tuning.rotation));
            return mix(magnitude, dot(phasor, carrier), signed_mix);
        }
        return magnitude;
    }
    if (blend <= 0.0) { return length(now); }

    let oldest_long = f32(window.long_quarters) * quarter_delay;
    let ready_long = oldest_long + 2.0 * f32(history.step);
    let long_mix = window.long_mix
        * smoothstep(ready_long, ready_long + quarter_delay, state.processed_samples);
    let last_tap = select(window.short_quarters, window.long_quarters, long_mix > 0.0);
    let orders = vec2(f32(window.short_quarters), f32(window.long_quarters));
    // Generate normalized binomial weights and reuse each delayed reading in both windows.
    var weights = exp2(-orders);
    var short_sum = weights.x * now;
    var long_sum = weights.y * now;
    for (var tap = 1u; tap <= last_tap; tap += 1u) {
        let k = f32(tap);
        weights *= max(orders + vec2(1.0 - k), vec2(0.0)) / k;
        let sample = delayed_phasor(state, tuning, history, k * quarter_delay);
        short_sum += weights.x * sample;
        long_sum += weights.y * sample;
    }

    // The windows have different phase delays. Blend their levels after
    // measuring each coherently so the crossfade cannot cancel the two windows.
    let short_level = length(mix(now, short_sum, blend));
    return mix(short_level, length(long_sum), long_mix);
}

// Coefficients for A² = calibrated (position² + quadrature_velocity²).
// Use the recurrence instead of subtracting adjacent positions near DC.
fn position_velocity_coefficients(rotation: vec2<f32>, input_weight: f32) -> vec3<f32> {
    let damping = 1.0 - input_weight;
    let sine = -rotation.y;
    let cosine = rotation.x;
    let denominator = vec2(input_weight + 2.0 * damping * sine * sine,
        2.0 * damping * sine * cosine);
    let image_response = input_weight * complex_conjugate(denominator)
        / max(dot(denominator, denominator), 0.00000000000000000001);
    let calibration = vec2(1.0, 0.0) + image_response;
    return vec3(input_weight * cosine / max(damping * sine, 0.00000001),
        1.0 / damping, 4.0 / dot(calibration, calibration));
}

fn position_velocity_energy(
    state: vec2<f32>, oscillator: vec2<f32>, rotation: vec2<f32>,
    coefficients: vec3<f32>, sample: f32,
) -> f32 {
    let previous_oscillator = complex_multiply(oscillator, complex_conjugate(rotation));
    let physical = complex_multiply(state, complex_conjugate(previous_oscillator));
    let position = physical.x;
    let velocity_quadrature = coefficients.x * (sample - position) - coefficients.y * physical.y;
    return coefficients.z * dot(vec2(position, velocity_quadrature), vec2(position, velocity_quadrature));
}

fn position_velocity_magnitude(
    state: vec2<f32>, oscillator: vec2<f32>, rotation: vec2<f32>,
    input_weight: f32, sample: f32,
) -> f32 {
    return sqrt(position_velocity_energy(state, oscillator, rotation,
        position_velocity_coefficients(rotation, input_weight), sample));
}

// The CPU half-rate stage (resonator_resampler.rs), centre tap first. Its taps
// are symmetric; a Rust test keeps the two copies equal.
const HALF_RATE_TAPS = array<f32, 8>(0.4502977, 0.30026764, 0.040690497, -0.06076804, -0.020483937, 0.011405306, 0.005392317, -0.0016526317);

// Steady-state gain of the half-rate stages in front of a resonator. Each
// stage is up to 1 dB down at the top of its range; dividing this out keeps a
// tone's level flat across stage boundaries and hybrid crossovers.
fn decimation_gain(frequency: f32, rate_divisor: u32) -> f32 {
    var taps = HALF_RATE_TAPS;
    var gain = 1.0;
    var stage_rate = params.sample_rate;
    var remaining = rate_divisor;
    while (remaining > 1u) {
        let omega = 2.0 * PI * frequency / stage_rate;
        var response = taps[0];
        for (var tap = 1u; tap < 8u; tap++) {
            response += 2.0 * taps[tap] * cos(f32(tap) * omega);
        }
        gain *= abs(response);
        stage_rate *= 0.5;
        remaining /= 2u;
    }
    return max(gain, 0.25);
}

@compute @workgroup_size(64)
fn resonate(@builtin(global_invocation_id) id: vec3<u32>) {
    let bin = id.x;
    if (bin >= params.bin_count) { return; }

    let display_t = f32(bin) / f32(params.bin_count - 1u);
    let frequency_t = focused_log_frequency_t(display_t);
    let lower = params.frequency_range.x;
    let upper = min(params.frequency_range.y, params.sample_rate * 0.48);
    let frequency = lower * pow(upper / lower, frequency_t);
    let db_range = local_db_range(frequency_t);
    let reset = params.capture.z != 0u;
    // Hybrid mode: resonators run up to the top of the crossfade; the FFT
    // mapper supplies everything above and blends inside the crossfade.
    if (params.hybrid.z > 0.5 && frequency > params.hybrid.y) { return; }

    var state = auxiliary.states[bin];
    if (reset) {
        state.oscillator = vec2(1.0, 0.0);
        state.value = vec2(0.0);
        state.processed_samples = 0.0;
        state.last_sample = 0.0;
        state.history_cursor = 0u;
        state.history_filled = 0u;
        state.paired_energy = 0.0;
        state.history_elapsed = 0u;
    }

    var rate_divisor = 1u;
    var new_count = params.resonator_stream.x;
    if (params.capture.w != 0u) {
        if (
            // Select the stage from configuration, even when this frame has
            // no /16 samples. Changing the rate would reinterpret stored state.
            params.resonator_stream_extra.y != 0u
            && frequency <= params.sample_rate * 0.0205
        ) {
            rate_divisor = 16u;
            new_count = params.resonator_stream_extra.x;
        } else if (frequency <= params.sample_rate * 0.041) {
            rate_divisor = 8u;
            new_count = params.resonator_stream.w;
        } else if (frequency <= params.sample_rate * 0.091) {
            rate_divisor = 4u;
            new_count = params.resonator_stream.z;
        } else if (frequency <= params.sample_rate * 0.181) {
            rate_divisor = 2u;
            new_count = params.resonator_stream.y;
        }
    }
    let effective_rate = params.sample_rate / f32(rate_divisor);
    let phase = 2.0 * PI * frequency / effective_rate;
    let rotation = vec2(cos(phase), -sin(phase));
    let q_t = clamp(
        (sqrt(frequency) - sqrt(50.0)) / (sqrt(10000.0) - sqrt(50.0)),
        0.0,
        1.0,
    );
    let q = mix(params.resonator.x, params.resonator.y, q_t);
    let decay_exponent = PI * frequency / (max(q, 0.01) * effective_rate);
    let input_weight = one_minus_exp_negative(decay_exponent);
    let full_rate_start = MAX_SAMPLE_COUNT - min(new_count, MAX_SAMPLE_COUNT);

    let max_quarters = params.resonator_stream_extra.w;
    let coherent_measurement = max_quarters > 0u;
    let show_signed_pulse = frequency < params.resonator.w;
    let pair_measurement = params.resonator.z > 2.5 && !coherent_measurement;
    let position_only = params.resonator.z > 3.5;
    let energy_stride = params.resonator_stream_extra.z;
    let energy_offset = bin * energy_stride;
    let quarter_delay = effective_rate / (4.0 * frequency);
    let window = coherent_window(max_quarters, frequency);
    let oldest_delay = f32(window.long_quarters) * quarter_delay;
    // Keep at least eight samples per quarter-cycle when decimating. A
    // quarter-cycle spans less than 16 stored steps even at high input rates.
    let history_step = max(1u, u32(floor(quarter_delay / 8.0)));
    let phasor_history = PhasorHistory(energy_offset, energy_stride / 2u, history_step);
    let delay_low = u32(floor(quarter_delay));
    let delay_fraction = fract(quarter_delay);
    var energy_coefficients = vec3(0.0);
    if (pair_measurement) { energy_coefficients = position_velocity_coefficients(rotation, input_weight); }

    for (var index = 0u; index < new_count; index++) {
        var sample = samples[full_rate_start + index];
        if (rate_divisor == 2u) {
            sample = half_rate_samples[index];
        } else if (rate_divisor == 4u) {
            sample = quarter_rate_samples[index];
        } else if (rate_divisor == 8u) {
            sample = eighth_rate_samples[index];
        } else if (rate_divisor == 16u) {
            sample = sixteenth_rate_samples[index];
        }
        state.last_sample = sample;
        let mixed = state.oscillator * sample;
        state.value += input_weight * (mixed - state.value);
        state.oscillator = complex_multiply(state.oscillator, rotation);
        if (coherent_measurement) {
            state.history_elapsed += 1u;
            if (state.history_elapsed == history_step) {
                let offset = phasor_history.offset + 2u * state.history_cursor;
                auxiliary.history[offset] = state.value.x;
                auxiliary.history[offset + 1u] = state.value.y;
                state.history_cursor = (state.history_cursor + 1u) % phasor_history.capacity;
                state.history_elapsed = 0u;
            }
        } else if (pair_measurement) {
            var current = 0.0;
            if (position_only) {
                let previous_oscillator = complex_multiply(state.oscillator, complex_conjugate(rotation));
                current = complex_multiply(state.value, complex_conjugate(previous_oscillator)).x;
            } else {
                current = position_velocity_energy(state.value, state.oscillator,
                    rotation, energy_coefficients, sample);
            }
            auxiliary.history[energy_offset + state.history_cursor] = current;
            state.history_filled = min(state.history_filled + 1u, energy_stride);
            var delayed = current;
            if (state.history_filled > delay_low + 1u) {
                let low = (state.history_cursor + energy_stride - delay_low) % energy_stride;
                let high = (low + energy_stride - 1u) % energy_stride;
                delayed = mix(auxiliary.history[energy_offset + low],
                    auxiliary.history[energy_offset + high], delay_fraction);
            }
            if (position_only) {
                // Interpolate displacement first, then square the two positions.
                // For a settled on-center sinusoid they are 90 degrees apart.
                state.paired_energy = energy_coefficients.z * (current * current + delayed * delayed);
            } else {
                state.paired_energy = 0.5 * (current + delayed);
            }
            state.history_cursor = (state.history_cursor + 1u) % energy_stride;
        }
    }
    state.oscillator /= max(length(state.oscillator), 0.000001);

    // Keep enough age for the oldest interpolated tap to reach the settled response.
    let age_limit = 16.0 + select(0.0,
        decay_exponent * (oldest_delay + f32(history_step)), coherent_measurement);
    if (decay_exponent * state.processed_samples < age_limit) {
        state.processed_samples += f32(new_count);
    }
    let previous = spectrum[bin];
    var amplitude = 0.0;
    if (coherent_measurement) {
        let tuning = ResonatorFilter(rotation, phase, decay_exponent, input_weight);
        var signed_mix = 0.0;
        if (show_signed_pulse) {
            // Fade to coherent magnitude before faster pulses alias on screen.
            signed_mix = 1.0 - smoothstep(0.7 * params.resonator.w, params.resonator.w, frequency);
        }
        amplitude = 2.0 * coherent_amplitude(
            state, tuning, phasor_history, quarter_delay, window, signed_mix,
        );
    } else if (pair_measurement) {
        amplitude = sqrt(state.paired_energy);
    } else if (params.resonator.z > 1.5) {
        amplitude = position_velocity_magnitude(
            state.value, state.oscillator, rotation, input_weight, state.last_sample,
        );
    } else {
        let phasor = measured_phasor(
            state.value, state.oscillator, rotation, phase, decay_exponent,
            input_weight, state.processed_samples,
        );
        amplitude = 2.0 * length(phasor);
    }
    amplitude /= decimation_gain(frequency, rate_divisor);
    let db = 20.0 * log2(max(amplitude * params.gain, 0.000001)) / log2(10.0);
    let db_span = max(db_range.y - db_range.x, 0.001);
    let level = clamp((db - db_range.x) / db_span, 0.0, 1.0);
    var measured = level;
    var envelope_state = measured;
    if (!reset && !show_signed_pulse) {
        let elapsed_seconds = f32(params.resonator_stream.x) / params.sample_rate;
        let decay_db_per_second =
            params.resonator_decay.x / max(params.resonator_decay.y, 0.001);
        let decay = decay_db_per_second * elapsed_seconds / db_span;
        // Read the envelope from .z, not the displayed .x: inside a hybrid
        // crossfade .x holds the blend with the FFT.
        if (params.resonator_decay.z < 0.5) {
            measured = max(measured, previous.z - decay);
            envelope_state = measured;
        } else {
            // Show a newly captured peak at full level. The decayed value is
            // retained separately as the starting envelope for the next update.
            measured = max(measured, previous.z);
            envelope_state = max(measured - decay, 0.0);
        }
    }

    // In hybrid mode .w carries the FFT envelope through the crossfade.
    let hybrid_fft_envelope = select(0.0, previous.w, params.hybrid.z > 0.5 && !reset);
    spectrum[bin] = vec4(measured, previous.y, envelope_state, hybrid_fft_envelope);
    if (params.capture.x != 0u) {
        // Keep uncropped levels except where the analyzer's own decay holds a bar up.
        let display_db = select(db, db_range.x + measured * db_span, measured > level);
        spectrum[params.bin_count + bin] = vec4(display_db, frequency_t, 1.0, 1.0);
    }
    auxiliary.states[bin] = state;
}
