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
    hybrid_match_corrections: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> magnitudes: array<f32>;
@group(0) @binding(1) var<storage, read_write> spectrum: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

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

fn fft_size(band: u32) -> u32 {
    if (band < 4u) { return params.fft_sizes_0[band]; }
    return params.fft_sizes_1.x;
}

fn decimation(band: u32) -> u32 {
    if (band < 4u) { return params.fft_decimations_0[band]; }
    return params.fft_decimations_1.x;
}

fn magnitude_offset(band: u32) -> u32 {
    var offset = 0u;
    for (var index = 0u; index < band; index += 1u) {
        offset += fft_size(index) / 2u + 1u;
    }
    return offset;
}

fn magnitude_at(band: u32, frequency: f32) -> f32 {
    let size = fft_size(band);
    let effective_rate = params.sample_rate / f32(decimation(band));
    if (frequency >= effective_rate * 0.5) { return 0.0; }
    let fractional_bin = frequency * f32(size) / effective_rate;
    let lower_bin = min(u32(floor(fractional_bin)), size / 2u);
    let upper_bin = min(lower_bin + 1u, size / 2u);
    let blend = fract(fractional_bin);
    let offset = magnitude_offset(band);
    return mix(magnitudes[offset + lower_bin], magnitudes[offset + upper_bin], blend);
}

fn multirate_magnitude(frequency: f32) -> f32 {
    let band_count = params.fft_sizes_1.y;
    for (var band = 0u; band + 1u < band_count; band += 1u) {
        let crossover = params.fft_crossovers[band];
        let blend_start = crossover * 0.85;
        let blend_end = crossover * 1.15;
        if (frequency < blend_start) {
            return magnitude_at(band, frequency);
        }
        if (frequency < blend_end) {
            return mix(
                magnitude_at(band, frequency),
                magnitude_at(band + 1u, frequency),
                smoothstep(blend_start, blend_end, frequency),
            );
        }
    }
    return magnitude_at(band_count - 1u, frequency);
}

fn magnitude_db(magnitude: f32) -> f32 {
    return 20.0 * log2(max(magnitude * params.gain, 0.000001)) / log2(10.0);
}

@compute @workgroup_size(64)
fn map_fft(@builtin(global_invocation_id) id: vec3<u32>) {
    let bin = id.x;
    if (bin >= params.bin_count) { return; }
    let display_t = f32(bin) / f32(params.bin_count - 1u);
    let frequency_t = focused_log_frequency_t(display_t);
    let lower = params.frequency_range.x;
    let upper = min(params.frequency_range.y, params.sample_rate * 0.48);
    let frequency = lower * pow(upper / lower, frequency_t);
    let db = magnitude_db(multirate_magnitude(frequency));
    let db_range = local_db_range(frequency_t);
    let level = clamp((db - db_range.x) / max(db_range.y - db_range.x, 0.001), 0.0, 1.0);
    let previous = spectrum[bin];
    spectrum[bin] = vec4(level, previous.y, 0.0, 0.0);
    if (params.capture.x != 0u) {
        spectrum[params.bin_count + bin] = vec4(db, frequency_t, 1.0, 1.0);
    }
}

// Hybrid mode. params.hybrid: x, y = crossfade start and end in Hz, w = the
// /2 → /1 FFT split. The resonator pass has already written bins up to y.
@compute @workgroup_size(64)
fn map_hybrid(@builtin(global_invocation_id) id: vec3<u32>) {
    let bin = id.x;
    if (bin >= params.bin_count) { return; }
    let display_t = f32(bin) / f32(params.bin_count - 1u);
    let frequency_t = focused_log_frequency_t(display_t);
    let lower = params.frequency_range.x;
    let upper = min(params.frequency_range.y, params.sample_rate * 0.48);
    let frequency = lower * pow(upper / lower, frequency_t);
    // 0 at the start of the crossfade, 1 at its end. A zero-width crossfade
    // is a hard switch: resonators up to the crossover, FFT above it.
    let crossfade_octaves = log2(max(params.hybrid.y / params.hybrid.x, 1.0));
    let position = log2(frequency / params.hybrid.x) / max(crossfade_octaves, 0.000001);
    if (position <= 0.0) { return; }
    let fft_weight = smoothstep(0.0, 1.0, position);

    let previous = spectrum[bin];
    let fft_band = select(1u, 0u, frequency <= params.hybrid.w);
    let correction_db = select(
        params.hybrid_match_corrections.z,
        params.hybrid_match_corrections.x,
        fft_band == 0u,
    );
    let band_gain = exp2(correction_db / 6.020599913);
    let db_range = local_db_range(frequency_t);
    let db_span = max(db_range.y - db_range.x, 0.001);
    let db = magnitude_db(magnitude_at(fft_band, frequency) * band_gain);
    let level = clamp((db - db_range.x) / db_span, 0.0, 1.0);
    var fft_level = level;

    // The resonators' output envelope, so FFT bars hold and fall at the same
    // rate. Its state lives in .w; .z keeps the resonator's own envelope.
    var fft_envelope = fft_level;
    if (params.capture.z == 0u) {
        let elapsed_seconds = f32(params.resonator_stream.x) / params.sample_rate;
        let decay_db_per_second =
            params.resonator_decay.x / max(params.resonator_decay.y, 0.001);
        let decay = decay_db_per_second * elapsed_seconds / db_span;
        if (params.resonator_decay.z < 0.5) {
            fft_level = max(fft_level, previous.w - decay);
            fft_envelope = fft_level;
        } else {
            fft_level = max(fft_level, previous.w);
            fft_envelope = max(fft_level - decay, 0.0);
        }
    }
    // Inside the crossfade .x is this frame's resonator level.
    let measured = select(mix(previous.x, fft_level, fft_weight), fft_level, fft_weight >= 1.0);
    spectrum[bin] = vec4(measured, previous.y, previous.z, fft_envelope);
    if (params.capture.x != 0u) {
        let index = params.bin_count + bin;
        let fft_db = select(db, db_range.x + fft_level * db_span, fft_level > level);
        var display_db = fft_db;
        if (fft_weight < 1.0) {
            display_db = mix(spectrum[index].x, fft_db, fft_weight);
        }
        spectrum[index] = vec4(display_db, frequency_t, 1.0, 1.0);
    }
}

// Resonator cascade: `magnitudes` holds the CPU grid instead of FFT bins.
// [0] = grid origin in eighth-tones from A4, [1] = bin count, [2] = grid step
// in eighth-tones, then one calibrated amplitude per grid bin, ascending.
const CASCADE_HEADER: u32 = 3u;

fn display_frequency(bin: f32) -> f32 {
    let display_t = bin / f32(params.bin_count - 1u);
    let lower = params.frequency_range.x;
    let upper = min(params.frequency_range.y, params.sample_rate * 0.48);
    return lower * pow(upper / lower, focused_log_frequency_t(display_t));
}

fn cascade_position(frequency: f32) -> f32 {
    return (96.0 * log2(frequency / 440.0) - magnitudes[0]) / max(magnitudes[2], 1.0);
}

@compute @workgroup_size(64)
fn map_cascade(@builtin(global_invocation_id) id: vec3<u32>) {
    let bin = id.x;
    if (bin >= params.bin_count) { return; }
    let count = u32(magnitudes[1]);
    let display_t = f32(bin) / f32(params.bin_count - 1u);
    let frequency_t = focused_log_frequency_t(display_t);
    if (count < 2u) {
        if (params.capture.x != 0u) {
            spectrum[params.bin_count + bin] = vec4(-120.0, frequency_t, 1.0, 1.0);
        }
        return;
    }
    let frequency = display_frequency(f32(bin));
    let position = cascade_position(frequency);

    // A bar covers half the distance to each neighbour, and each grid bin owns
    // half a step either side of its centre. Show the strongest bin whose slice
    // the bar touches: wide bars take the peak of the bins they span, and
    // narrow bars repeat their bin, so a peak never reads low because a bar
    // happens to fall between grid points.
    let previous_position = cascade_position(display_frequency(max(f32(bin) - 1.0, 0.0)));
    let next_position = cascade_position(
        display_frequency(min(f32(bin) + 1.0, f32(params.bin_count - 1u))),
    );
    let half_span = 0.25 * abs(next_position - previous_position);
    let first = u32(clamp(ceil(position - half_span - 0.5), 0.0, f32(count - 1u)));
    let last = u32(clamp(floor(position + half_span + 0.5), 0.0, f32(count - 1u)));
    var amplitude = 0.0;
    for (var index = first; index <= last && index < first + 64u; index += 1u) {
        amplitude = max(amplitude, magnitudes[CASCADE_HEADER + index]);
    }

    // Same output envelope as the GPU resonator bank.
    let db_range = local_db_range(frequency_t);
    let db_span = max(db_range.y - db_range.x, 0.001);
    let db = magnitude_db(amplitude);
    let level = clamp((db - db_range.x) / db_span, 0.0, 1.0);
    var measured = level;
    var envelope_state = measured;
    let previous = spectrum[bin];
    if (params.capture.z == 0u) {
        let elapsed_seconds = f32(params.resonator_stream.x) / params.sample_rate;
        let decay_db_per_second =
            params.resonator_decay.x / max(params.resonator_decay.y, 0.001);
        let decay = decay_db_per_second * elapsed_seconds / db_span;
        if (params.resonator_decay.z < 0.5) {
            measured = max(measured, previous.x - decay);
            envelope_state = measured;
        } else {
            measured = max(measured, previous.z);
            envelope_state = max(measured - decay, 0.0);
        }
    }
    spectrum[bin] = vec4(measured, previous.y, envelope_state, 0.0);
    if (params.capture.x != 0u) {
        let display_db = select(db, db_range.x + measured * db_span, measured > level);
        spectrum[params.bin_count + bin] = vec4(display_db, frequency_t, 1.0, 1.0);
    }
}
