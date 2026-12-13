use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

use crate::{
    hybrid_matcher::{HybridBandMatcher, HybridMatchConfig},
    multirate_fft::{MultirateConfig, MultirateFft, noise_bandwidth_hz},
    resonator_cascade::{
        CascadeCombine, CascadeConfig, CascadeDirection, GRID_HEADER, MAX_GRID_BINS,
        ResonatorCascade,
    },
    resonator_resampler::ResonatorResampler,
};
use visual_audio::audio::{CAPTURE_STALL, CaptureStall, SampleRing};

#[path = "auto_gain.rs"]
mod auto_gain;
use auto_gain::{AutoGain, MAX_CORRECTION_DB};

#[path = "note_ribbon.rs"]
mod note_ribbon;
use note_ribbon::NoteRibbon;

#[path = "static_grid.rs"]
mod static_grid;
use static_grid::StaticGrid;

// Audio block used for streaming analyzer warm-up and output-delay alignment.
pub const SAMPLE_COUNT: usize = 16_384;
const HISTORY_SAMPLE_COUNT: usize = 65_536;
const MAX_BIN_COUNT: u32 = 2048;
const GAMMATONE_WARMUP_SAMPLES: usize = 4096;
const PLOT_HORIZONTAL_MARGIN: f32 = 0.0;
const PLOT_BOTTOM_PADDING: u32 = 32;
const MIN_SURFACE_HISTORY_ROWS: u32 = 64;
const MAX_SURFACE_HISTORY_ROWS: u32 = 2048;
const MIN_SPIRAL_SEGMENTS_PER_TURN: u32 = 96;
const MIN_SPIRAL_BAR_HEIGHT_PERCENT: f32 = 25.0;
const MAX_SPIRAL_BAR_HEIGHT_PERCENT: f32 = 1000.0;
const SPIRAL_DIAMETER_GAP_PERCENT: f32 = 1.0;
const MIN_SMOOTHING_SEMITONES: f32 = 3.0;
const MAX_SMOOTHING_SEMITONES: f32 = 24.0;
const MAX_SPECTRAL_CONTRAST: f32 = 4.0;
const MIN_DB_FLOOR: f32 = -120.0;
const MAX_DB_FLOOR: f32 = -20.0;
const MIN_DB_SPAN: f32 = 1.0;
const MIN_GAIN: f32 = 0.1;
const MAX_GAIN: f32 = 20.0;
const GAIN_READOUT_INTERVAL: Duration = Duration::from_millis(250);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalysisParams {
    sample_rate: f32,
    elapsed: f32,
    gain: f32,
    bin_count: u32,
    resolution: [f32; 2],
    axis_focus: [f32; 2],
    perception: [f32; 4],
    visual: [f32; 4],
    capture: [u32; 4],
    /// Low and high floors, followed by low and high top levels.
    db_scale: [f32; 4],
    frequency_range: [f32; 4],
    auditory_0: [f32; 4],
    auditory_1: [f32; 4],
    fft_sizes_0: [u32; 4],
    fft_sizes_1: [u32; 4],
    fft_decimations_0: [u32; 4],
    fft_decimations_1: [u32; 4],
    fft_crossovers: [f32; 4],
    resonator: [f32; 4],
    resonator_decay: [f32; 4],
    resonator_stream: [u32; 4],
    hybrid: [f32; 4],
    resonator_stream_extra: [u32; 4],
    hybrid_match_corrections: [f32; 4],
    spectral_contrast: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RenderChannelParams {
    channel_index: f32,
    channel_count: f32,
    bottom_mirror: f32,
    stereo_treble_center: f32,
    mirror_baseline_percent: f32,
    mirror_initial_fade_percent: f32,
    mirror_fade_percent: f32,
    axis_labels_overlay: f32,
    axis_label_mode: f32,
    show_frequency_grid: f32,
    bar_depth_pixels: f32,
    peak_depth_brightness_percent: f32,
    volume_stage_count: f32,
    /// PaletteBlend::shader_value().
    palette_blend: f32,
    spiral_octaves_per_turn: f32,
    spiral_top_padding: f32,
    /// Palette segments from shader_palette().
    palette: [[f32; 4]; 2 * PALETTE_SEGMENTS],
    spiral_bar_height_scale: f32,
    spiral_diameters: [f32; 3],
    bar_top_fade: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpiralSegment {
    octaves: [f32; 2],
    bin_edges: [f32; 2],
    bin: u32,
}

#[derive(Clone, Copy, PartialEq)]
struct SpiralLayout {
    bin_count: u32,
    frequency_range: [f32; 2],
    axis_focus: [f32; 2],
    bar_layout: BarLayout,
    ratio: SpiralRatio,
    segments_per_turn: u32,
}

impl SpiralLayout {
    fn segments(self) -> Vec<SpiralSegment> {
        let [lower, upper] = self.frequency_range;
        let span = (upper / lower).log2().max(0.0001);
        let [strength, origin] = self.axis_focus;
        let origin = origin.clamp(0.001, 0.999);
        let origin_logit = (origin / (1.0 - origin)).ln();
        let exponent = 4.0_f32.powf(strength * 2.0 - 1.0);
        let lower_midi = 69.0 + 12.0 * (lower / 440.0).log2();
        let first_midi = (lower_midi - 0.0001).ceil();
        // Match the frequency centers used by the analyzer shaders.
        let bin_octaves = |bin: u32| {
            if self.bar_layout == BarLayout::MusicalNotes {
                return ((first_midi + bin as f32 - lower_midi) / 12.0).clamp(0.0, span);
            }
            if bin == 0 {
                return 0.0;
            }
            if bin + 1 == self.bin_count {
                return span;
            }
            let display = bin as f32 / (self.bin_count - 1) as f32;
            let display_logit = (display / (1.0 - display)).ln();
            let logit = origin_logit + (display_logit - origin_logit) / exponent;
            span / (1.0 + (-logit).exp())
        };

        // Neighboring bars share a midpoint. Subdivide wide bins so their
        // edges track the spiral even with a strong frequency focus.
        let max_step = self.ratio.octaves_per_turn() / self.segments_per_turn as f32;
        let mut segments = Vec::with_capacity(self.bin_count as usize);
        let mut left = 0.0;
        let mut center = bin_octaves(0);
        for bin in 0..self.bin_count {
            let right = if bin + 1 == self.bin_count {
                span
            } else {
                let next = bin_octaves(bin + 1);
                let midpoint = (center + next) * 0.5;
                center = next;
                midpoint
            };
            let width = right - left;
            let steps = (width / max_step).ceil() as u32;
            let mut start = left;
            for step in 1..=steps {
                let end = if step == steps {
                    right
                } else {
                    left + width * (step as f32 / steps as f32)
                };
                segments.push(SpiralSegment {
                    octaves: [start, end],
                    bin_edges: [left, right],
                    bin,
                });
                start = end;
            }
            left = right;
        }
        segments
    }
}

struct SpiralViewport {
    radius: f32,
    top_padding: f32,
}

impl SpiralViewport {
    fn new(size: PhysicalSize<u32>, show_note_ribbon: bool) -> Self {
        let height = size.height as f32;
        let top_padding = if show_note_ribbon {
            (height * 0.28).min(105.0)
        } else {
            0.0
        };
        // Match the centered plot and margin in spiral_vs.
        let radius = (size.width as f32 * 0.5).min((height - top_padding) * 0.5) - 6.0;
        Self {
            radius: radius.max(0.0),
            top_padding,
        }
    }

    fn arc_length(&self, turns: f32, diameters: [f32; 3]) -> f32 {
        // Approximate each half using its mean radius and radial travel.
        let radii = diameters.map(|diameter| self.radius * diameter);
        let half_turn_angle = std::f32::consts::PI * turns;
        radii
            .windows(2)
            .map(|pair| (half_turn_angle * (pair[0] + pair[1]) * 0.5).hypot(pair[1] - pair[0]))
            .sum()
    }

    fn segments_per_turn(&self) -> u32 {
        // Bound the chord error by a quarter of a physical pixel at the rim.
        let segments = (std::f32::consts::PI * (2.0 * self.radius).sqrt()).ceil() as u32;
        segments.max(MIN_SPIRAL_SEGMENTS_PER_TURN)
    }
}

struct SpiralMesh {
    layout: SpiralLayout,
    buffer: wgpu::Buffer,
    segment_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    transparent_background: f32,
    surface_mode: f32,
    surface_camera_height: f32,
    surface_camera_distance: f32,
    surface_camera_fov_degrees: f32,
    surface_camera_target_y: f32,
    surface_reflection_strength_percent: f32,
    surface_reflection_fade_percent: f32,
    surface_history_enabled: f32,
    surface_history_write_row: f32,
    surface_history_valid_rows: f32,
    surface_history_fade_percent: f32,
    surface_history_opacity_percent: f32,
    surface_history_grayscale: f32,
    surface_history_brightness_percent: f32,
    surface_history_contrast_percent: f32,
    peak_trail_enabled: f32,
    peak_trail_delta_seconds: f32,
    peak_trail_fade_seconds: f32,
    peak_trail_movement_percent: f32,
    peak_trail_opacity_percent: f32,
    peak_trail_history_rows: f32,
    peak_trail_capture_current: f32,
    _peak_trail_padding_2: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct VisualizerSettings {
    gain: f32,
    auto_gain: bool,
    channel_mode: ChannelMode,
    stereo_treble_center: bool,
    visualization_delay_ms: f32,
    auto_output_sync: bool,
    min_brightness: f32,
    max_brightness: f32,
    rise_highlight: bool,
    rise_highlight_strength: f32,
    rise_highlight_fade_ms: f32,
    peak_glow_full_scale_db: f32,
    bar_gravity_db_per_second2: f32,
    peak_hold_ms: f32,
    peak_gravity_db_per_second2: f32,
    peak_momentum: bool,
    analysis_method: AnalysisMethod,
    asymmetric_kaiser_beta: f32,
    flanagan_alpha: f32,
    multirate_fft_window: AnalysisWindow,
    multirate_fft_sizes: [u32; 3],
    multirate_fft_decimations: [u32; 3],
    multirate_fft_crossovers_hz: [f32; 2],
    multirate_fft5_window: AnalysisWindow,
    multirate_fft5_sizes: [u32; 5],
    multirate_fft5_decimations: [u32; 5],
    multirate_fft5_crossovers_hz: [f32; 4],
    auditory_erb_bandwidth_scale: f32,
    auditory_compression_percent: f32,
    auditory_filter_order: u32,
    auditory_phase_sharpening_percent: f32,
    auditory_phase_sharpening_10_khz_percent: Option<f32>,
    auditory_tonal_width_percent: f32,
    auditory_tonal_width_10_khz_percent: Option<f32>,
    resonator_q_50_hz: f32,
    resonator_q_10_khz: f32,
    resonator_measurement: ResonatorMeasurement,
    resonator_envelope: ResonatorEnvelope,
    resonator_decay_db: f32,
    resonator_decay_seconds: f32,
    resonator_multirate: bool,
    resonator_five_stage: bool,
    resonator_timestamp_alignment: bool,
    cascade_direction: CascadeDirection,
    cascade_bins_per_note: u32,
    cascade_combine: CascadeCombine,
    cascade_subtraction_semitones: f32,
    cascade_subtraction_percent: f32,
    hybrid_fft_window: AnalysisWindow,
    #[serde(alias = "hybrid_fft_size")]
    hybrid_half_fft_size: u32,
    hybrid_full_fft_size: u32,
    hybrid_crossover_hz: f32,
    hybrid_crossfade_octaves: f32,
    fft_display_divisor: u32,
    hybrid_adaptive_matching: bool,
    hybrid_match_adapt_seconds: f32,
    hybrid_match_max_correction_db: f32,
    render_mode: RenderMode,
    flat_smoothing_semitones: f32,
    flat_spectral_contrast: f32,
    spiral_ratio: SpiralRatio,
    spiral_bass_outside: bool,
    spiral_bar_height_percent: f32,
    spiral_smoothing_semitones: f32,
    spiral_spectral_contrast: f32,
    /// Diameter anchors stored in center-to-rim order.
    spiral_diameter_percent: Option<[f32; 3]>,
    surface_camera_height: f32,
    surface_camera_distance: f32,
    surface_camera_fov_degrees: f32,
    surface_camera_target_y: f32,
    #[serde(default)]
    surface_bar_depth_px: Option<f32>,
    // Retained only to migrate settings saved before fixed-pixel depth.
    surface_bar_depth_percent: f32,
    surface_peak_depth_brightness_percent: f32,
    surface_volume_stage_count: u32,
    surface_reflection_strength_percent: f32,
    surface_reflection_fade_percent: f32,
    surface_history_enabled: bool,
    surface_history_rows: u32,
    surface_history_fade_percent: f32,
    surface_history_opacity_percent: f32,
    surface_history_grayscale: bool,
    surface_history_brightness_percent: f32,
    surface_history_contrast_percent: f32,
    surface_peak_trail_enabled: bool,
    surface_peak_trail_fade_seconds: f32,
    surface_peak_trail_movement_percent: f32,
    surface_peak_trail_opacity_percent: f32,
    surface_peak_trail_capture_interval_frames: u32,
    axis_labels_overlay: bool,
    axis_label_mode: AxisLabelMode,
    show_frequency_grid: bool,
    show_note_ribbon: bool,
    note_ribbon_width_percent: f32,
    note_midrange_only: bool,
    note_fast_response: bool,
    note_smoothing_ms: f32,
    bottom_mirror: bool,
    mirror_baseline_percent: f32,
    mirror_initial_fade_percent: f32,
    mirror_fade_percent: f32,
    bar_layout: BarLayout,
    bar_width_px: f32,
    bar_spacing_px: f32,
    low_db_floor: f32,
    high_db_floor: f32,
    low_db_top: f32,
    high_db_top: f32,
    // Read only to migrate profiles saved with a single top level.
    #[serde(rename = "top_db", skip_serializing)]
    legacy_top_db: Option<f32>,
    bar_top_fade_percent: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    spiral_bar_top_fade_percent: Option<f32>,
    min_frequency_hz: f32,
    max_frequency_hz: f32,
    frequency_focus_strength_percent: f32,
    frequency_focus_origin_percent: f32,
    transparent_background: bool,
    frame_rate_limit: FrameRateLimit,
    spectrum_palette: SpectrumPalette,
    palette_blend: PaletteBlend,
    /// Stops used when the palette is Custom, in any order.
    custom_palette: [ColorStop; PALETTE_STOPS],
    /// Read only to migrate three-color custom palettes; never saved.
    #[serde(skip_serializing)]
    custom_palette_srgb: Option<[[u8; 3]; 3]>,
}

const PALETTE_STOPS: usize = 5;

/// A linear-light color and its position across the frequency axis, in
/// percent from the lowest shown frequency (0) to the highest (100).
type LinearStop = ([f32; 3], f32);

/// One custom palette color, stored as sRGB.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct ColorStop {
    srgb: [u8; 3],
    position_percent: f32,
}

impl ColorStop {
    fn from_linear((color, position_percent): LinearStop) -> Self {
        Self {
            srgb: color.map(egui::ecolor::gamma_u8_from_linear_f32),
            position_percent,
        }
    }

    fn linear(self) -> LinearStop {
        (
            self.srgb.map(egui::ecolor::linear_f32_from_gamma_u8),
            self.position_percent,
        )
    }
}

/// Five stops that draw the same gradient as three colors at 0, 50 and
/// 100 %: the stops at 25 and 75 % are linear midpoints.
fn three_color_stops([low, middle, high]: [[f32; 3]; 3]) -> [LinearStop; PALETTE_STOPS] {
    let midpoint = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
    [
        (low, 0.0),
        (midpoint(low, middle), 25.0),
        (middle, 50.0),
        (midpoint(middle, high), 75.0),
        (high, 100.0),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum SpectrumPalette {
    Default,
    Fire,
    Ocean,
    Sunset,
    Forest,
    Monochrome,
    Custom,
}

impl SpectrumPalette {
    const ALL: [Self; 7] = [
        Self::Default,
        Self::Fire,
        Self::Ocean,
        Self::Sunset,
        Self::Forest,
        Self::Monochrome,
        Self::Custom,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Fire => "Fire",
            Self::Ocean => "Ocean",
            Self::Sunset => "Sunset",
            Self::Forest => "Forest",
            Self::Monochrome => "Monochrome",
            Self::Custom => "Custom",
        }
    }

    /// Stops of a built-in palette; each is a low, middle and high color.
    fn preset_stops(self) -> Option<[LinearStop; PALETTE_STOPS]> {
        let colors = match self {
            Self::Default => [[0.08, 0.40, 1.0], [0.02, 0.95, 0.78], [1.0, 0.20, 0.58]],
            Self::Fire => [[0.80, 0.03, 0.02], [1.0, 0.32, 0.0], [1.0, 0.82, 0.18]],
            Self::Ocean => [[0.02, 0.08, 0.90], [0.0, 0.50, 1.0], [0.30, 1.0, 0.92]],
            Self::Sunset => [[0.42, 0.04, 0.90], [1.0, 0.12, 0.38], [1.0, 0.58, 0.08]],
            Self::Forest => [[0.0, 0.40, 0.16], [0.22, 0.88, 0.08], [0.85, 1.0, 0.14]],
            Self::Monochrome => [[0.68, 0.76, 0.90]; 3],
            Self::Custom => return None,
        };
        Some(three_color_stops(colors))
    }
}

/// How colors change between neighboring stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum PaletteBlend {
    /// Mix linear red, green and blue.
    Rgb,
    /// Mix hue, saturation and lightness of the sRGB colors.
    Hsl,
}

impl PaletteBlend {
    fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Hsl => "Hue, saturation, lightness",
        }
    }

    fn shader_value(self) -> f32 {
        match self {
            Self::Rgb => 0.0,
            Self::Hsl => 1.0,
        }
    }
}

const PALETTE_SEGMENTS: usize = PALETTE_STOPS - 1;

/// Each segment between neighboring stops (in position order) as a start and
/// an end. xyz is linear RGB, or for HSL blending the hue in turns,
/// saturation and lightness; w is the position (0 to 1).
fn shader_palette(settings: &VisualizerSettings) -> [[f32; 4]; 2 * PALETTE_SEGMENTS] {
    let mut stops = settings
        .spectrum_palette
        .preset_stops()
        .unwrap_or_else(|| settings.custom_palette.map(ColorStop::linear));
    // Stable, so stops at the same position keep their order: a hard edge.
    stops.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut segments = [[0.0; 4]; 2 * PALETTE_SEGMENTS];
    for (index, pair) in stops.windows(2).enumerate() {
        let ((start, start_position), (end, end_position)) = (pair[0], pair[1]);
        let (start, end) = match settings.palette_blend {
            PaletteBlend::Rgb => (start, end),
            PaletteBlend::Hsl => hsl_segment(start, end),
        };
        let point =
            |[x, y, z]: [f32; 3], position: f32| [x, y, z, (position / 100.0).clamp(0.0, 1.0)];
        segments[2 * index] = point(start, start_position);
        segments[2 * index + 1] = point(end, end_position);
    }
    segments
}

/// Hue, saturation and lightness for the ends of one segment. A gray end
/// takes the other end's hue, so only saturation and lightness change toward
/// it, and the hue takes the shorter way around the color wheel.
fn hsl_segment(start: [f32; 3], end: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let (start_hue, start_saturation, start_lightness) = hsl_from_srgb(start.map(srgb_from_linear));
    let (end_hue, end_saturation, end_lightness) = hsl_from_srgb(end.map(srgb_from_linear));
    let start_hue = start_hue.or(end_hue).unwrap_or(0.0);
    let mut end_hue = end_hue.unwrap_or(start_hue);
    if end_hue - start_hue > 0.5 {
        end_hue -= 1.0;
    } else if end_hue - start_hue < -0.5 {
        end_hue += 1.0;
    }
    (
        [start_hue, start_saturation, start_lightness],
        [end_hue, end_saturation, end_lightness],
    )
}

fn srgb_from_linear(linear: f32) -> f32 {
    let linear = linear.clamp(0.0, 1.0);
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

/// Matches srgb_to_linear() in visualizer.wgsl.
fn linear_from_srgb(srgb: f32) -> f32 {
    if srgb <= 0.040_45 {
        srgb / 12.92
    } else {
        ((srgb + 0.055) / 1.055).powf(2.4)
    }
}

/// Hue in turns (None for grays, where it has no meaning), saturation and
/// lightness of an sRGB color.
fn hsl_from_srgb([r, g, b]: [f32; 3]) -> (Option<f32>, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let lightness = (max + min) * 0.5;
    let chroma = max - min;
    if chroma < 1e-5 {
        return (None, 0.0, lightness);
    }
    let saturation = (chroma / (1.0 - (2.0 * lightness - 1.0).abs())).min(1.0);
    let sector = if max == r {
        (g - b) / chroma
    } else if max == g {
        (b - r) / chroma + 2.0
    } else {
        (r - g) / chroma + 4.0
    };
    (Some((sector / 6.0).rem_euclid(1.0)), saturation, lightness)
}

/// Matches hsl_to_linear() in visualizer.wgsl.
fn linear_from_hsl([hue, saturation, lightness]: [f32; 3]) -> [f32; 3] {
    let chroma = (1.0 - (2.0 * lightness - 1.0).abs()) * saturation;
    [0.0, 2.0 / 3.0, 1.0 / 3.0].map(|offset: f32| {
        let pure = (((hue + offset).rem_euclid(1.0) * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
        linear_from_srgb(lightness + chroma * (pure - 0.5))
    })
}

/// The shader's palette_color(): blend within the segment containing t, and
/// hold the first and last colors beyond the outermost stops.
fn palette_color(
    segments: &[[f32; 4]; 2 * PALETTE_SEGMENTS],
    blend: PaletteBlend,
    t: f32,
) -> [f32; 3] {
    let mut color = [segments[0][0], segments[0][1], segments[0][2]];
    for pair in segments.chunks_exact(2) {
        let (start, end) = (pair[0], pair[1]);
        if t >= start[3] {
            let span = end[3] - start[3];
            let amount = if span > 0.0 {
                ((t - start[3]) / span).clamp(0.0, 1.0)
            } else {
                1.0
            };
            color = std::array::from_fn(|i| start[i] + (end[i] - start[i]) * amount);
        }
    }
    match blend {
        PaletteBlend::Rgb => color,
        PaletteBlend::Hsl => linear_from_hsl(color),
    }
}

/// A strip showing the palette across the frequency axis, with a tick under
/// each custom stop.
fn palette_preview(ui: &mut egui::Ui, settings: &VisualizerSettings) {
    const SLICES: usize = 96;
    const STRIP_HEIGHT: f32 = 10.0;
    let width = ui.available_width().min(240.0);
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(width, STRIP_HEIGHT + 5.0), egui::Sense::hover());
    let segments = shader_palette(settings);
    let painter = ui.painter_at(rect);
    for slice in 0..SLICES {
        let t = (slice as f32 + 0.5) / SLICES as f32;
        let [r, g, b] = palette_color(&segments, settings.palette_blend, t);
        let left = rect.left() + rect.width() * slice as f32 / SLICES as f32;
        let right = rect.left() + rect.width() * (slice + 1) as f32 / SLICES as f32;
        painter.rect_filled(
            egui::Rect::from_x_y_ranges(left..=right + 0.5, rect.top()..=rect.top() + STRIP_HEIGHT),
            0.0,
            egui::Color32::from(egui::Rgba::from_rgb(r, g, b)),
        );
    }
    if settings.spectrum_palette == SpectrumPalette::Custom {
        let tick = ui.visuals().strong_text_color();
        for stop in settings.custom_palette {
            let x = rect.left() + rect.width() * (stop.position_percent / 100.0).clamp(0.0, 1.0);
            painter.line_segment(
                [
                    egui::pos2(x, rect.top() + STRIP_HEIGHT),
                    egui::pos2(x, rect.bottom()),
                ],
                egui::Stroke::new(1.5, tick),
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum AnalysisMethod {
    MultirateFft,
    MultirateFft5,
    #[serde(alias = "WindowedDft")]
    ResonatorBank,
    HybridResonatorFft,
    AuditoryErb,
    ResonatorCascade,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ChannelMode {
    Mono,
    Left,
    Right,
    StereoMirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum RenderMode {
    Flat,
    Spiral,
    Surface3d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum SpiralRatio {
    Two,
    Four,
    Eight,
}

impl SpiralRatio {
    const ALL: [Self; 3] = [Self::Two, Self::Four, Self::Eight];

    fn label(self) -> &'static str {
        match self {
            Self::Two => "2× (1 octave)",
            Self::Four => "4× (2 octaves)",
            Self::Eight => "8× (3 octaves)",
        }
    }

    fn octaves_per_turn(self) -> f32 {
        match self {
            Self::Two => 1.0,
            Self::Four => 2.0,
            Self::Eight => 3.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum BarLayout {
    FixedPixels,
    MusicalNotes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum FrameRateLimit {
    Display,
    Fps60,
    Fps40,
    Fps30,
}

impl FrameRateLimit {
    const ALL: [Self; 4] = [Self::Display, Self::Fps60, Self::Fps40, Self::Fps30];

    fn label(self) -> &'static str {
        match self {
            Self::Display => "Display refresh",
            Self::Fps60 => "60 fps",
            Self::Fps40 => "40 fps",
            Self::Fps30 => "30 fps",
        }
    }

    fn frames_per_second(self) -> Option<u32> {
        match self {
            Self::Display => None,
            Self::Fps60 => Some(60),
            Self::Fps40 => Some(40),
            Self::Fps30 => Some(30),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum AxisLabelMode {
    Notes,
    Hertz,
}

impl AxisLabelMode {
    fn label(self) -> &'static str {
        match self {
            Self::Notes => "Musical notes",
            Self::Hertz => "Hz",
        }
    }

    fn shader_value(self) -> f32 {
        match self {
            Self::Notes => 0.0,
            Self::Hertz => 1.0,
        }
    }
}

impl RenderMode {
    fn label(self) -> &'static str {
        match self {
            Self::Flat => "Flat",
            Self::Spiral => "Spiral",
            Self::Surface3d => "3D surface",
        }
    }
}

impl BarLayout {
    fn label(self) -> &'static str {
        match self {
            Self::FixedPixels => "Fixed pixels",
            Self::MusicalNotes => "One bar per note",
        }
    }
}

impl ChannelMode {
    fn label(self) -> &'static str {
        match self {
            Self::Mono => "Mono (L + R)",
            Self::Left => "Left",
            Self::Right => "Right",
            Self::StereoMirror => "Stereo mirror (L | R)",
        }
    }

    fn channel_count(self) -> usize {
        match self {
            Self::StereoMirror => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ResonatorEnvelope {
    DecayThenPeak,
    PeakThenDecay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum ResonatorMeasurement {
    RawMagnitude,
    #[serde(alias = "PhaseTracked")]
    ImageRejected,
    PositionVelocity,
    PositionVelocityPi2,
    PositionPi2,
    ThreePointCoherent,
    FivePointCoherent,
    NinePointCoherent,
    ThirteenPointCoherent,
    SeventeenPointCoherent,
    AdaptiveFourCycleCoherent,
    AdaptiveFiveCycleCoherent,
    HalfCycleDifference,
    SignedHalfCycleDifference,
}

impl ResonatorMeasurement {
    fn label(self) -> &'static str {
        match self {
            Self::RawMagnitude => "Raw magnitude",
            Self::ImageRejected => "Phase-corrected magnitude",
            Self::PositionVelocity => "Position + velocity",
            Self::PositionVelocityPi2 => "Position + velocity, π/2 pair",
            Self::PositionPi2 => "Position only, π/2 pair",
            Self::ThreePointCoherent => "Coherent three-point (0, π/2, π)",
            Self::FivePointCoherent => "Coherent five-point (full cycle)",
            Self::NinePointCoherent => "Coherent nine-point (two cycles)",
            Self::ThirteenPointCoherent => "Coherent thirteen-point (three cycles)",
            Self::SeventeenPointCoherent => "Coherent seventeen-point (four cycles)",
            Self::AdaptiveFourCycleCoherent => "Coherent adaptive (1–4 cycles)",
            Self::AdaptiveFiveCycleCoherent => "Coherent adaptive (1–5 cycles)",
            Self::HalfCycleDifference => "Half-cycle difference (0, π)",
            Self::SignedHalfCycleDifference => "Signed half-cycle difference (0, π)",
        }
    }

    fn shader_value(self) -> f32 {
        match self {
            Self::RawMagnitude => 0.0,
            Self::ImageRejected => 1.0,
            Self::PositionVelocity => 2.0,
            Self::PositionVelocityPi2 => 3.0,
            Self::PositionPi2 => 4.0,
            Self::ThreePointCoherent => 5.0,
            Self::HalfCycleDifference => 6.0,
            Self::SignedHalfCycleDifference => 7.0,
            Self::FivePointCoherent => 8.0,
            Self::NinePointCoherent => 9.0,
            Self::ThirteenPointCoherent => 10.0,
            Self::SeventeenPointCoherent => 11.0,
            Self::AdaptiveFourCycleCoherent => 12.0,
            Self::AdaptiveFiveCycleCoherent => 13.0,
        }
    }

    fn max_coherent_quarters(self) -> u32 {
        match self {
            Self::ThreePointCoherent
            | Self::HalfCycleDifference
            | Self::SignedHalfCycleDifference => 2,
            Self::FivePointCoherent => 4,
            Self::NinePointCoherent => 8,
            Self::ThirteenPointCoherent => 12,
            Self::SeventeenPointCoherent | Self::AdaptiveFourCycleCoherent => 16,
            Self::AdaptiveFiveCycleCoherent => 20,
            _ => 0,
        }
    }
}

impl ResonatorEnvelope {
    fn label(self) -> &'static str {
        match self {
            Self::DecayThenPeak => "Decay then peak",
            Self::PeakThenDecay => "Peak then decay",
        }
    }

    fn shader_value(self) -> f32 {
        match self {
            Self::DecayThenPeak => 0.0,
            Self::PeakThenDecay => 1.0,
        }
    }
}

impl AnalysisMethod {
    fn label(self) -> &'static str {
        match self {
            Self::MultirateFft => "Multirate FFT (3-band)",
            Self::MultirateFft5 => "Multirate FFT (5-band)",
            Self::ResonatorBank => "Resonator bank",
            Self::HybridResonatorFft => "Hybrid resonator + FFT",
            Self::AuditoryErb => "Auditory ERB",
            Self::ResonatorCascade => "Resonator cascade (per note)",
        }
    }

    fn is_multirate_fft(self) -> bool {
        matches!(
            self,
            Self::MultirateFft | Self::MultirateFft5 | Self::HybridResonatorFft
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum AnalysisWindow {
    Hann,
    HalfHann,
    HalfBlackman,
    AsymmetricKaiser8,
    Flanagan,
}

impl AnalysisWindow {
    fn label(self) -> &'static str {
        match self {
            Self::Hann => "Hann",
            Self::HalfHann => "Half-Hann",
            Self::HalfBlackman => "Half-Blackman",
            Self::AsymmetricKaiser8 => "Asymmetric Kaiser",
            Self::Flanagan => "Flanagan",
        }
    }

    fn shader_value(self) -> f32 {
        match self {
            Self::Hann => 0.0,
            Self::HalfHann => 1.0,
            Self::HalfBlackman => 2.0,
            Self::AsymmetricKaiser8 => 3.0,
            Self::Flanagan => 4.0,
        }
    }
}

struct UiLayer {
    context: egui::Context,
    state: egui_winit::State,
    renderer: EguiRenderer,
    settings_tab: SettingsTab,
    last_gain_readout: Option<(f32, Instant)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    Analyzer,
    Visual,
}

struct UiFrame {
    paint_jobs: Vec<egui::ClippedPrimitive>,
    textures_delta: egui::TexturesDelta,
    screen: ScreenDescriptor,
}

impl Default for VisualizerSettings {
    fn default() -> Self {
        Self {
            gain: 1.7,
            auto_gain: false,
            channel_mode: ChannelMode::Mono,
            stereo_treble_center: false,
            visualization_delay_ms: 0.0,
            auto_output_sync: true,
            min_brightness: 0.02,
            max_brightness: 5.3,
            rise_highlight: true,
            rise_highlight_strength: 0.35,
            rise_highlight_fade_ms: 160.0,
            peak_glow_full_scale_db: 6.0,
            bar_gravity_db_per_second2: 5000.0,
            peak_hold_ms: 120.0,
            peak_gravity_db_per_second2: 45.0,
            peak_momentum: true,
            analysis_method: AnalysisMethod::HybridResonatorFft,
            asymmetric_kaiser_beta: 8.1,
            flanagan_alpha: 8.0,
            multirate_fft_window: AnalysisWindow::HalfBlackman,
            multirate_fft_sizes: [128, 512, 2048],
            multirate_fft_decimations: [64, 8, 1],
            multirate_fft_crossovers_hz: [230.0, 2200.0],
            multirate_fft5_window: AnalysisWindow::AsymmetricKaiser8,
            multirate_fft5_sizes: [128, 256, 512, 1024, 2048],
            multirate_fft5_decimations: [128, 64, 16, 4, 1],
            multirate_fft5_crossovers_hz: [80.0, 320.0, 1280.0, 5120.0],
            auditory_erb_bandwidth_scale: 0.5,
            auditory_compression_percent: 0.0,
            auditory_filter_order: 4,
            auditory_phase_sharpening_percent: 100.0,
            auditory_phase_sharpening_10_khz_percent: Some(100.0),
            auditory_tonal_width_percent: 85.0,
            auditory_tonal_width_10_khz_percent: Some(8.0),
            resonator_q_50_hz: 10.0,
            resonator_q_10_khz: 200.0,
            resonator_measurement: ResonatorMeasurement::ImageRejected,
            resonator_envelope: ResonatorEnvelope::PeakThenDecay,
            resonator_decay_db: 60.0,
            resonator_decay_seconds: 0.3,
            resonator_multirate: true,
            resonator_five_stage: true,
            resonator_timestamp_alignment: true,
            cascade_direction: CascadeDirection::HighToLow,
            cascade_bins_per_note: 4,
            cascade_combine: CascadeCombine::Minimum,
            cascade_subtraction_semitones: 1.0,
            cascade_subtraction_percent: 100.0,
            hybrid_fft_window: AnalysisWindow::AsymmetricKaiser8,
            hybrid_half_fft_size: 1024,
            hybrid_full_fft_size: 512,
            hybrid_crossover_hz: 4000.0,
            hybrid_crossfade_octaves: 1.0,
            fft_display_divisor: 1,
            hybrid_adaptive_matching: true,
            hybrid_match_adapt_seconds: 1.0,
            hybrid_match_max_correction_db: 12.0,
            render_mode: RenderMode::Flat,
            flat_smoothing_semitones: 12.0,
            flat_spectral_contrast: 1.0,
            spiral_ratio: SpiralRatio::Two,
            spiral_bass_outside: false,
            spiral_bar_height_percent: 100.0,
            spiral_smoothing_semitones: 12.0,
            spiral_spectral_contrast: 1.0,
            spiral_diameter_percent: None,
            surface_camera_height: 1.2,
            surface_camera_distance: 3.0,
            surface_camera_fov_degrees: 50.0,
            surface_camera_target_y: 0.45,
            surface_bar_depth_px: Some(1.0),
            surface_bar_depth_percent: 100.0,
            surface_peak_depth_brightness_percent: 55.0,
            surface_volume_stage_count: 5,
            surface_reflection_strength_percent: 35.0,
            surface_reflection_fade_percent: 100.0,
            surface_history_enabled: false,
            surface_history_rows: 512,
            surface_history_fade_percent: 100.0,
            surface_history_opacity_percent: 100.0,
            surface_history_grayscale: false,
            surface_history_brightness_percent: 100.0,
            surface_history_contrast_percent: 100.0,
            surface_peak_trail_enabled: false,
            surface_peak_trail_fade_seconds: 0.75,
            surface_peak_trail_movement_percent: 100.0,
            surface_peak_trail_opacity_percent: 70.0,
            surface_peak_trail_capture_interval_frames: 1,
            axis_labels_overlay: false,
            axis_label_mode: AxisLabelMode::Hertz,
            show_frequency_grid: true,
            show_note_ribbon: true,
            note_ribbon_width_percent: 76.0,
            note_midrange_only: true,
            note_fast_response: true,
            note_smoothing_ms: 0.0,
            bottom_mirror: true,
            mirror_baseline_percent: 82.0,
            mirror_initial_fade_percent: 43.0,
            mirror_fade_percent: 2000.0,
            bar_layout: BarLayout::FixedPixels,
            bar_width_px: 3.0,
            bar_spacing_px: 0.0,
            low_db_floor: -51.0,
            high_db_floor: -62.0,
            low_db_top: 0.0,
            high_db_top: 0.0,
            legacy_top_db: None,
            bar_top_fade_percent: 45.0,
            spiral_bar_top_fade_percent: None,
            min_frequency_hz: 16.0,
            max_frequency_hz: 22500.0,
            frequency_focus_strength_percent: 59.0,
            frequency_focus_origin_percent: 50.0,
            transparent_background: false,
            frame_rate_limit: FrameRateLimit::Display,
            spectrum_palette: SpectrumPalette::Default,
            palette_blend: PaletteBlend::Rgb,
            custom_palette: SpectrumPalette::Default
                .preset_stops()
                .unwrap()
                .map(ColorStop::from_linear),
            custom_palette_srgb: None,
        }
    }
}

impl VisualizerSettings {
    fn spectral_contrast(&self) -> [f32; 2] {
        match self.render_mode {
            RenderMode::Flat if self.flat_spectral_contrast > 1.0 => {
                [self.flat_smoothing_semitones, self.flat_spectral_contrast]
            }
            RenderMode::Spiral if self.spiral_spectral_contrast > 1.0 => [
                self.spiral_smoothing_semitones,
                self.spiral_spectral_contrast,
            ],
            _ => [0.0, 1.0],
        }
    }

    fn height_contrast(&self) -> [f32; 2] {
        if self.render_mode == RenderMode::Spiral {
            self.spectral_contrast()
        } else {
            [0.0, 1.0]
        }
    }

    fn db_scale(&self) -> [f32; 4] {
        [
            self.low_db_floor,
            self.high_db_floor,
            self.low_db_top,
            self.high_db_top,
        ]
    }

    fn bar_top_fade(&self) -> f32 {
        let percent = if self.render_mode == RenderMode::Spiral {
            self.spiral_bar_top_fade_percent
                .unwrap_or(self.bar_top_fade_percent)
        } else {
            self.bar_top_fade_percent
        };
        percent * 0.01
    }

    fn spiral_turns(&self, sample_rate: f32) -> f32 {
        let upper = self.max_frequency_hz.min(sample_rate * 0.48);
        let octaves = (upper / self.min_frequency_hz).log2().max(0.0001);
        octaves / self.spiral_ratio.octaves_per_turn()
    }

    fn spiral_diameters_percent(&self, turns: f32) -> [f32; 3] {
        self.spiral_diameter_percent.unwrap_or_else(|| {
            let low = 13.0;
            let high = low + (100.0 - low) * turns / (turns + 0.85);
            [low, (low + high) * 0.5, high]
        })
    }

    fn spiral_render_diameters(&self, sample_rate: f32) -> [f32; 3] {
        let mut diameters = self
            .spiral_diameters_percent(self.spiral_turns(sample_rate))
            .map(|diameter| diameter * 0.01);
        if self.spiral_bass_outside {
            diameters.reverse();
        }
        diameters
    }

    fn load(path: &Path) -> Self {
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(error) => {
                eprintln!("could not read settings from {}: {error}", path.display());
                return Self::default();
            }
        };
        match serde_json::from_str::<Self>(&source) {
            Ok(settings) => settings.sanitized(),
            Err(error) => {
                eprintln!("could not parse settings from {}: {error}", path.display());
                Self::default()
            }
        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        let parent = path.parent().context("settings path has no parent")?;
        fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
        let temporary = path.with_extension("json.tmp");
        let json = serde_json::to_string_pretty(self).context("could not serialize settings")?;
        fs::write(&temporary, json)
            .with_context(|| format!("could not write {}", temporary.display()))?;
        fs::rename(&temporary, path)
            .with_context(|| format!("could not replace {}", path.display()))?;
        Ok(())
    }

    fn sanitized(mut self) -> Self {
        let defaults = Self::default();
        self.fft_display_divisor = self.fft_display_divisor.clamp(1, 4);
        self.gain = finite_clamp(self.gain, defaults.gain, MIN_GAIN, MAX_GAIN);
        self.visualization_delay_ms = finite_clamp(
            self.visualization_delay_ms,
            defaults.visualization_delay_ms,
            -1000.0,
            1000.0,
        );
        self.min_brightness = finite_clamp(self.min_brightness, defaults.min_brightness, 0.02, 1.0);
        self.max_brightness = finite_clamp(self.max_brightness, defaults.max_brightness, 1.0, 8.0);
        self.rise_highlight_strength = finite_clamp(
            self.rise_highlight_strength,
            defaults.rise_highlight_strength,
            0.0,
            3.0,
        );
        self.rise_highlight_fade_ms = finite_clamp(
            self.rise_highlight_fade_ms,
            defaults.rise_highlight_fade_ms,
            20.0,
            1000.0,
        );
        self.peak_glow_full_scale_db = finite_clamp(
            self.peak_glow_full_scale_db,
            defaults.peak_glow_full_scale_db,
            0.5,
            30.0,
        );
        self.bar_gravity_db_per_second2 = finite_clamp(
            self.bar_gravity_db_per_second2,
            defaults.bar_gravity_db_per_second2,
            10.0,
            5000.0,
        );
        self.peak_hold_ms = finite_clamp(self.peak_hold_ms, defaults.peak_hold_ms, 0.0, 1000.0);
        self.peak_gravity_db_per_second2 = finite_clamp(
            self.peak_gravity_db_per_second2,
            defaults.peak_gravity_db_per_second2,
            5.0,
            5000.0,
        );
        self.bar_width_px = finite_clamp(self.bar_width_px, defaults.bar_width_px, 1.0, 16.0);
        self.bar_spacing_px = finite_clamp(self.bar_spacing_px, defaults.bar_spacing_px, 0.0, 12.0);
        self.note_ribbon_width_percent = finite_clamp(
            self.note_ribbon_width_percent,
            defaults.note_ribbon_width_percent,
            20.0,
            100.0,
        );
        self.note_smoothing_ms = finite_clamp(
            self.note_smoothing_ms,
            defaults.note_smoothing_ms,
            0.0,
            250.0,
        );
        self.mirror_baseline_percent = finite_clamp(
            self.mirror_baseline_percent,
            defaults.mirror_baseline_percent,
            0.0,
            100.0,
        );
        self.mirror_initial_fade_percent = finite_clamp(
            self.mirror_initial_fade_percent,
            defaults.mirror_initial_fade_percent,
            0.0,
            100.0,
        );
        self.mirror_fade_percent = finite_clamp(
            self.mirror_fade_percent,
            defaults.mirror_fade_percent,
            0.0,
            2000.0,
        );
        self.low_db_floor = finite_clamp(
            self.low_db_floor,
            defaults.low_db_floor,
            MIN_DB_FLOOR,
            MAX_DB_FLOOR,
        );
        self.high_db_floor = finite_clamp(
            self.high_db_floor,
            defaults.high_db_floor,
            MIN_DB_FLOOR,
            MAX_DB_FLOOR,
        );
        let legacy_top = self.legacy_top_db.take();
        self.low_db_top = finite_clamp(
            legacy_top.unwrap_or(self.low_db_top),
            defaults.low_db_top,
            self.low_db_floor + MIN_DB_SPAN,
            0.0,
        );
        self.high_db_top = finite_clamp(
            legacy_top.unwrap_or(self.high_db_top),
            defaults.high_db_top,
            self.high_db_floor + MIN_DB_SPAN,
            0.0,
        );
        self.bar_top_fade_percent = finite_clamp(
            self.bar_top_fade_percent,
            defaults.bar_top_fade_percent,
            0.0,
            99.0,
        );
        self.spiral_bar_top_fade_percent = self
            .spiral_bar_top_fade_percent
            .map(|fade| finite_clamp(fade, self.bar_top_fade_percent, 0.0, 99.0));
        self.spiral_bar_height_percent = finite_clamp(
            self.spiral_bar_height_percent,
            defaults.spiral_bar_height_percent,
            MIN_SPIRAL_BAR_HEIGHT_PERCENT,
            MAX_SPIRAL_BAR_HEIGHT_PERCENT,
        );
        self.flat_smoothing_semitones = finite_clamp(
            self.flat_smoothing_semitones,
            defaults.flat_smoothing_semitones,
            MIN_SMOOTHING_SEMITONES,
            MAX_SMOOTHING_SEMITONES,
        );
        self.flat_spectral_contrast = finite_clamp(
            self.flat_spectral_contrast,
            defaults.flat_spectral_contrast,
            1.0,
            MAX_SPECTRAL_CONTRAST,
        );
        self.spiral_smoothing_semitones = finite_clamp(
            self.spiral_smoothing_semitones,
            defaults.spiral_smoothing_semitones,
            MIN_SMOOTHING_SEMITONES,
            MAX_SMOOTHING_SEMITONES,
        );
        self.spiral_spectral_contrast = finite_clamp(
            self.spiral_spectral_contrast,
            defaults.spiral_spectral_contrast,
            1.0,
            MAX_SPECTRAL_CONTRAST,
        );
        if let Some([low, middle, high]) = self.spiral_diameter_percent {
            let gap = SPIRAL_DIAMETER_GAP_PERCENT;
            let middle = finite_clamp(middle, 50.0, gap, 100.0 - gap);
            let low = finite_clamp(low, 13.0, 0.0, middle - gap);
            let high = finite_clamp(high, 90.0, middle + gap, 100.0);
            self.spiral_diameter_percent = Some([low, middle, high]);
        }
        self.min_frequency_hz = finite_clamp(
            self.min_frequency_hz,
            defaults.min_frequency_hz,
            16.0,
            200.0,
        );
        self.max_frequency_hz = finite_clamp(
            self.max_frequency_hz,
            defaults.max_frequency_hz,
            10_000.0,
            40_000.0,
        );
        self.frequency_focus_strength_percent = finite_clamp(
            self.frequency_focus_strength_percent,
            defaults.frequency_focus_strength_percent,
            0.0,
            100.0,
        );
        self.frequency_focus_origin_percent = finite_clamp(
            self.frequency_focus_origin_percent,
            defaults.frequency_focus_origin_percent,
            0.0,
            100.0,
        );
        self.asymmetric_kaiser_beta = finite_clamp(
            self.asymmetric_kaiser_beta,
            defaults.asymmetric_kaiser_beta,
            0.0,
            16.0,
        );
        self.flanagan_alpha = finite_clamp(self.flanagan_alpha, defaults.flanagan_alpha, 2.0, 24.0);
        for index in 0..3 {
            self.multirate_fft_decimations[index] = self.multirate_fft_decimations[index]
                .clamp(1, 128)
                .next_power_of_two();
            let maximum_size = (HISTORY_SAMPLE_COUNT as u32
                / self.multirate_fft_decimations[index])
                .clamp(32, 8192)
                .next_power_of_two()
                .min(8192);
            self.multirate_fft_sizes[index] = self.multirate_fft_sizes[index]
                .clamp(32, maximum_size)
                .next_power_of_two()
                .min(maximum_size);
        }
        self.multirate_fft_crossovers_hz[0] = finite_clamp(
            self.multirate_fft_crossovers_hz[0],
            defaults.multirate_fft_crossovers_hz[0],
            40.0,
            1000.0,
        );
        self.multirate_fft_crossovers_hz[1] = finite_clamp(
            self.multirate_fft_crossovers_hz[1],
            defaults.multirate_fft_crossovers_hz[1],
            (self.multirate_fft_crossovers_hz[0] * 1.2).max(500.0),
            10_000.0,
        );
        for index in 0..5 {
            self.multirate_fft5_decimations[index] = self.multirate_fft5_decimations[index]
                .clamp(1, 128)
                .next_power_of_two();
            let maximum_size = (HISTORY_SAMPLE_COUNT as u32
                / self.multirate_fft5_decimations[index])
                .clamp(32, 8192)
                .next_power_of_two()
                .min(8192);
            self.multirate_fft5_sizes[index] = self.multirate_fft5_sizes[index]
                .clamp(32, maximum_size)
                .next_power_of_two()
                .min(maximum_size);
        }
        let crossover_limits = [
            (40.0, 400.0),
            (100.0, 1200.0),
            (400.0, 4000.0),
            (1500.0, 10_000.0),
        ];
        for (index, &(base_minimum, maximum)) in crossover_limits.iter().enumerate() {
            let lower = if index == 0 {
                base_minimum
            } else {
                (self.multirate_fft5_crossovers_hz[index - 1] * 1.2).max(base_minimum)
            };
            self.multirate_fft5_crossovers_hz[index] = finite_clamp(
                self.multirate_fft5_crossovers_hz[index],
                defaults.multirate_fft5_crossovers_hz[index],
                lower,
                maximum,
            );
        }
        self.auditory_erb_bandwidth_scale = finite_clamp(
            self.auditory_erb_bandwidth_scale,
            defaults.auditory_erb_bandwidth_scale,
            0.1,
            10.0,
        );
        self.auditory_compression_percent = finite_clamp(
            self.auditory_compression_percent,
            defaults.auditory_compression_percent,
            0.0,
            100.0,
        );
        self.auditory_filter_order = self.auditory_filter_order.clamp(1, 4);
        self.auditory_phase_sharpening_percent = finite_clamp(
            self.auditory_phase_sharpening_percent,
            defaults.auditory_phase_sharpening_percent,
            0.0,
            100.0,
        );
        self.auditory_phase_sharpening_10_khz_percent = Some(finite_clamp(
            self.auditory_phase_sharpening_10_khz_percent
                .unwrap_or(self.auditory_phase_sharpening_percent),
            self.auditory_phase_sharpening_percent,
            0.0,
            100.0,
        ));
        self.auditory_tonal_width_percent = finite_clamp(
            self.auditory_tonal_width_percent,
            defaults.auditory_tonal_width_percent,
            5.0,
            100.0,
        );
        self.auditory_tonal_width_10_khz_percent = Some(finite_clamp(
            self.auditory_tonal_width_10_khz_percent
                .unwrap_or(self.auditory_tonal_width_percent),
            self.auditory_tonal_width_percent,
            5.0,
            100.0,
        ));
        self.resonator_q_50_hz = finite_clamp(
            self.resonator_q_50_hz,
            defaults.resonator_q_50_hz,
            0.5,
            32.0,
        );
        self.resonator_q_10_khz = finite_clamp(
            self.resonator_q_10_khz,
            defaults.resonator_q_10_khz,
            4.0,
            4096.0,
        );
        self.resonator_decay_db = finite_clamp(
            self.resonator_decay_db,
            defaults.resonator_decay_db,
            1.0,
            120.0,
        );
        self.resonator_decay_seconds = finite_clamp(
            self.resonator_decay_seconds,
            defaults.resonator_decay_seconds,
            0.001,
            5.0,
        );
        if !matches!(self.cascade_bins_per_note, 1 | 2 | 4 | 8) {
            self.cascade_bins_per_note = defaults.cascade_bins_per_note;
        }
        self.cascade_subtraction_semitones = finite_clamp(
            self.cascade_subtraction_semitones,
            defaults.cascade_subtraction_semitones,
            0.25,
            3.0,
        );
        self.cascade_subtraction_percent = finite_clamp(
            self.cascade_subtraction_percent,
            defaults.cascade_subtraction_percent,
            0.0,
            100.0,
        );
        self.hybrid_half_fft_size = self
            .hybrid_half_fft_size
            .clamp(128, 4096)
            .next_power_of_two();
        self.hybrid_full_fft_size = self
            .hybrid_full_fft_size
            .clamp(128, 4096)
            .next_power_of_two();
        self.hybrid_crossover_hz = finite_clamp(
            self.hybrid_crossover_hz,
            defaults.hybrid_crossover_hz,
            100.0,
            16_000.0,
        );
        self.hybrid_crossfade_octaves = finite_clamp(
            self.hybrid_crossfade_octaves,
            defaults.hybrid_crossfade_octaves,
            0.0,
            3.0,
        );
        self.hybrid_match_adapt_seconds = finite_clamp(
            self.hybrid_match_adapt_seconds,
            defaults.hybrid_match_adapt_seconds,
            0.01,
            5.0,
        );
        self.hybrid_match_max_correction_db = finite_clamp(
            self.hybrid_match_max_correction_db,
            defaults.hybrid_match_max_correction_db,
            0.0,
            20.0,
        );
        self.surface_camera_height = finite_clamp(
            self.surface_camera_height,
            defaults.surface_camera_height,
            0.25,
            3.0,
        );
        self.surface_camera_distance = finite_clamp(
            self.surface_camera_distance,
            defaults.surface_camera_distance,
            1.25,
            8.0,
        );
        self.surface_camera_fov_degrees = finite_clamp(
            self.surface_camera_fov_degrees,
            defaults.surface_camera_fov_degrees,
            20.0,
            100.0,
        );
        self.surface_camera_target_y = finite_clamp(
            self.surface_camera_target_y,
            defaults.surface_camera_target_y,
            0.0,
            1.0,
        );
        self.surface_bar_depth_percent = finite_clamp(
            self.surface_bar_depth_percent,
            defaults.surface_bar_depth_percent,
            0.0,
            300.0,
        );
        let migrated_depth_px =
            self.bar_width_px.max(1.0) * (self.surface_bar_depth_percent * 0.01).clamp(0.0, 3.0);
        self.surface_bar_depth_px = Some(match self.surface_bar_depth_px {
            Some(depth_px) => finite_clamp(depth_px, 6.0, 0.0, 300.0),
            None => migrated_depth_px,
        });
        self.surface_peak_depth_brightness_percent = finite_clamp(
            self.surface_peak_depth_brightness_percent,
            defaults.surface_peak_depth_brightness_percent,
            0.0,
            100.0,
        );
        self.surface_volume_stage_count = self.surface_volume_stage_count.clamp(3, 8);
        self.surface_reflection_strength_percent = finite_clamp(
            self.surface_reflection_strength_percent,
            defaults.surface_reflection_strength_percent,
            0.0,
            100.0,
        );
        self.surface_reflection_fade_percent = finite_clamp(
            self.surface_reflection_fade_percent,
            defaults.surface_reflection_fade_percent,
            0.0,
            2000.0,
        );
        self.surface_history_rows = self
            .surface_history_rows
            .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS);
        self.surface_history_fade_percent = finite_clamp(
            self.surface_history_fade_percent,
            defaults.surface_history_fade_percent,
            0.0,
            200.0,
        );
        self.surface_history_opacity_percent = finite_clamp(
            self.surface_history_opacity_percent,
            defaults.surface_history_opacity_percent,
            0.0,
            100.0,
        );
        self.surface_history_brightness_percent = finite_clamp(
            self.surface_history_brightness_percent,
            defaults.surface_history_brightness_percent,
            0.0,
            300.0,
        );
        self.surface_history_contrast_percent = finite_clamp(
            self.surface_history_contrast_percent,
            defaults.surface_history_contrast_percent,
            25.0,
            300.0,
        );
        self.surface_peak_trail_fade_seconds = finite_clamp(
            self.surface_peak_trail_fade_seconds,
            defaults.surface_peak_trail_fade_seconds,
            0.05,
            5.0,
        );
        self.surface_peak_trail_movement_percent = finite_clamp(
            self.surface_peak_trail_movement_percent,
            defaults.surface_peak_trail_movement_percent,
            0.0,
            300.0,
        );
        self.surface_peak_trail_opacity_percent = finite_clamp(
            self.surface_peak_trail_opacity_percent,
            defaults.surface_peak_trail_opacity_percent,
            0.0,
            200.0,
        );
        self.surface_peak_trail_capture_interval_frames =
            self.surface_peak_trail_capture_interval_frames.clamp(1, 10);
        if let Some(colors) = self.custom_palette_srgb.take() {
            self.custom_palette = three_color_stops(
                colors.map(|color| color.map(egui::ecolor::linear_f32_from_gamma_u8)),
            )
            .map(ColorStop::from_linear);
        }
        for (stop, default) in self.custom_palette.iter_mut().zip(defaults.custom_palette) {
            stop.position_percent =
                finite_clamp(stop.position_percent, default.position_percent, 0.0, 100.0);
        }
        self
    }
}

fn finite_clamp(value: f32, fallback: f32, minimum: f32, maximum: f32) -> f32 {
    if value.is_finite() {
        value.clamp(minimum, maximum)
    } else {
        fallback
    }
}

fn format_frequency(hz: f32) -> String {
    if hz >= 1000.0 {
        format!("{:.2} kHz", hz / 1000.0)
    } else {
        format!("{hz:.0} Hz")
    }
}

fn settings_path(profile: Option<&str>) -> Option<PathBuf> {
    let file_name = profile
        .map(|profile| format!("settings-{profile}.json"))
        .unwrap_or_else(|| "settings.json".to_owned());
    Some(
        PathBuf::from(std::env::var_os("HOME")?)
            .join("Library/Application Support/VisualAudio")
            .join(file_name),
    )
}

impl UiLayer {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat, window: &Window) -> Self {
        let context = egui::Context::default();
        context.set_visuals(egui::Visuals::dark());
        let state = egui_winit::State::new(
            context.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let renderer = EguiRenderer::new(device, format, RendererOptions::default());
        Self {
            context,
            state,
            renderer,
            settings_tab: SettingsTab::Analyzer,
            last_gain_readout: None,
        }
    }

    fn on_event(&mut self, window: &Window, event: &winit::event::WindowEvent) -> bool {
        self.state.on_window_event(window, event).consumed
    }

    fn begin_frame(
        &mut self,
        window: &Window,
        render_size: PhysicalSize<u32>,
        settings: &mut VisualizerSettings,
        sample_rate: f32,
        output_latency_ms: Option<f32>,
        auto_gain_correction_db: f32,
    ) -> UiFrame {
        let input = self.state.take_egui_input(window);
        let context = self.context.clone();
        let output = context.run(input, |context| {
            draw_settings_panel(
                context,
                settings,
                sample_rate,
                output_latency_ms,
                auto_gain_correction_db,
                &mut self.settings_tab,
            );
        });
        self.last_gain_readout = (settings.auto_gain && self.settings_tab == SettingsTab::Analyzer)
            .then(|| {
                (
                    gain_readout(settings.gain, auto_gain_correction_db),
                    Instant::now(),
                )
            });
        self.state
            .handle_platform_output(window, output.platform_output);
        let pixels_per_point = output.pixels_per_point;
        UiFrame {
            paint_jobs: self.context.tessellate(output.shapes, pixels_per_point),
            textures_delta: output.textures_delta,
            screen: ScreenDescriptor {
                size_in_pixels: [render_size.width, render_size.height],
                pixels_per_point,
            },
        }
    }
}

fn visual_delay_ms(settings: &VisualizerSettings, output_latency_ms: Option<f32>) -> f32 {
    let automatic = if settings.auto_output_sync {
        output_latency_ms.unwrap_or(0.0)
    } else {
        0.0
    };
    (automatic + settings.visualization_delay_ms).clamp(0.0, 1000.0)
}

fn adjusted_gain(manual_gain: f32, correction_db: f32) -> f32 {
    (manual_gain * 10.0f32.powf(correction_db / 20.0)).clamp(MIN_GAIN, MAX_GAIN)
}

fn gain_readout(manual_gain: f32, correction_db: f32) -> f32 {
    (adjusted_gain(manual_gain, correction_db) * 100.0).round() / 100.0
}

/// How long the newest captured audio has been silent, and how many frames
/// have been drawn since. A gap with no samples counts as silence once it
/// outlasts `CAPTURE_STALL` (the same point where silence is appended);
/// shorter gaps fall between audio callbacks and keep the current state.
#[derive(Debug)]
struct SilenceTracker {
    since: Option<Instant>,
    frames: u32,
    last_audio: Instant,
}

impl SilenceTracker {
    fn new(now: Instant) -> Self {
        Self {
            since: None,
            frames: 0,
            last_audio: now,
        }
    }

    /// `peak` is the newest samples' absolute peak, or `None` if none arrived.
    fn observe(&mut self, peak: Option<f32>, threshold: f32, now: Instant) {
        let silent = match peak {
            Some(peak) => {
                self.last_audio = now;
                peak < threshold
            }
            None if now.duration_since(self.last_audio) >= CAPTURE_STALL => true,
            None => return,
        };
        if !silent {
            self.since = None;
        } else if self.since.is_none() {
            self.since = Some(now);
            self.frames = 0;
        }
    }

    fn count_frame(&mut self) {
        if self.since.is_some() {
            self.frames = self.frames.saturating_add(1);
        }
    }

    fn restart(&mut self, now: Instant) {
        if self.since.is_some() {
            self.since = Some(now);
            self.frames = 0;
        }
    }

    fn settled(&self, frames: u32, seconds: f32, now: Instant) -> bool {
        self.since.is_some_and(|since| {
            self.frames >= frames && now.duration_since(since).as_secs_f32() >= seconds
        })
    }
}

/// Peak sample amplitude below which no bar can rise above the lowest dB
/// floor. The 30 dB margin covers analyzer magnitudes above the sample peak.
fn silence_threshold(settings: &VisualizerSettings) -> f32 {
    let floor_db = settings.low_db_floor.min(settings.high_db_floor);
    let [_, contrast] = settings.height_contrast();
    // The magnitude-to-dB conversion bottoms out at -120 dB, so that is the
    // lowest possible baseline and gives the largest possible contrast boost.
    let minimum_analyzer_db = -120.0;
    let quiet_db = minimum_analyzer_db + (floor_db - minimum_analyzer_db) / contrast;
    // Keep checking while any permitted boost could still make audio visible.
    let gain = if settings.auto_gain {
        adjusted_gain(settings.gain, MAX_CORRECTION_DB)
    } else {
        settings.gain
    };
    10f32.powf((quiet_db - 30.0) / 20.0) / gain
}

/// Seconds after the newest audio falls silent until the display has settled.
/// Includes the visual delay, because the display lags the newest samples.
fn idle_settle_seconds(settings: &VisualizerSettings, output_latency_ms: Option<f32>) -> f32 {
    let span_db = (settings.low_db_top - settings.low_db_floor)
        .max(settings.high_db_top - settings.high_db_floor);
    // Resonator envelopes release at a fixed dB rate; bars then fall under gravity.
    let bars = span_db * settings.resonator_decay_seconds / settings.resonator_decay_db.max(0.001)
        + (2.0 * span_db / settings.bar_gravity_db_per_second2.max(0.001)).sqrt();
    // With momentum, a peak can first coast to the top, hold, then fall the span.
    let peak_fall = (2.0 * span_db / settings.peak_gravity_db_per_second2.max(0.001)).sqrt();
    let peaks =
        settings.peak_hold_ms * 0.001 + peak_fall * if settings.peak_momentum { 2.0 } else { 1.0 };
    // Exponential fades are invisible after seven time constants.
    let highlights = 7.0 * settings.rise_highlight_fade_ms * 0.001;
    let notes = 7.0 * settings.note_smoothing_ms.max(80.0) * 0.001;
    let trails =
        if settings.render_mode == RenderMode::Surface3d && settings.surface_peak_trail_enabled {
            7.0 * settings.surface_peak_trail_fade_seconds
        } else {
            0.0
        };
    visual_delay_ms(settings, output_latency_ms) * 0.001
        + (bars + peaks).max(highlights).max(notes).max(trails)
        + 0.25
}

/// Frames that must be drawn during silence before idling: the 3D history
/// advances one row per frame, so it needs every row to scroll through.
fn idle_settle_frames(settings: &VisualizerSettings) -> u32 {
    if settings.render_mode == RenderMode::Surface3d && settings.surface_history_enabled {
        settings
            .surface_history_rows
            .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS)
            + 2
    } else {
        2
    }
}

fn hybrid_band_summary(ui: &mut egui::Ui, settings: &VisualizerSettings, sample_rate: f32) {
    let bands = hybrid_bands(settings, sample_rate);
    if bands.crossfade_high_hz / bands.crossfade_low_hz < 1.001 {
        ui.small(format!(
            "Resonators up to {}, FFT above it, with no crossfade.",
            format_frequency(bands.crossover_hz),
        ));
    } else {
        ui.small(format!(
            "Resonators alone below {}, crossfaded into the FFT up to {}, FFT alone above.",
            format_frequency(bands.crossfade_low_hz),
            format_frequency(bands.crossfade_high_hz),
        ));
    }
    ui.small(if bands.crossfade_low_hz < bands.fft_split_hz {
        format!(
            "The FFT uses its /2 band below {} and its /1 band above.",
            format_frequency(bands.fft_split_hz),
        )
    } else {
        "The FFT range is above the /2 band, so only the /1 FFT is shown.".to_owned()
    });
    ui.small(
        "Resonators resolve low notes better; the FFT keeps up with fast high-frequency detail. Both use the resonator output decay, so their bars fall alike.",
    );
}

fn hybrid_matching_summary(ui: &mut egui::Ui, settings: &VisualizerSettings, sample_rate: f32) {
    let bands = hybrid_bands(settings, sample_rate);
    let config = hybrid_match_config(settings, sample_rate);
    let brighter = |db: f32| if db >= 0.0 { "brighter" } else { "dimmer" };
    ui.small(
        "Tones read the same level on both sides of each seam. Noise does not: the side with the wider noise bandwidth reads it brighter.",
    );
    ui.small(format!(
        "At {} the resonators read noise {:.1} dB {} than the {} FFT.",
        format_frequency(bands.crossover_hz),
        config.noise_offsets_db[0].abs(),
        brighter(config.noise_offsets_db[0]),
        if config.first_band == 0 { "/2" } else { "/1" },
    ));
    if config.chained {
        let matching_size = settings.hybrid_half_fft_size * 2;
        ui.small(format!(
            "At {} the /2 FFT reads noise {:.1} dB {} than the /1 FFT.{}",
            format_frequency(bands.fft_split_hz),
            config.noise_offsets_db[1].abs(),
            brighter(config.noise_offsets_db[1]),
            if settings.hybrid_full_fft_size != matching_size && matching_size <= 4096 {
                format!(" A {matching_size}-sample /1 FFT would match it, with a longer window.")
            } else {
                String::new()
            },
        ));
    }
    ui.small(if settings.hybrid_adaptive_matching {
        "Each FFT band moves toward matching noise by the noise-like share of the energy near its seam: hi-hats and cymbals pull it fully, sustained notes not at all."
    } else {
        "Off: FFT bands keep the tone calibration."
    });
}

fn fft_cadence_control(ui: &mut egui::Ui, settings: &mut VisualizerSettings) {
    egui::ComboBox::from_label("FFT update rate")
        .selected_text(match settings.fft_display_divisor {
            2 => "½× display",
            3 => "⅓× display",
            4 => "¼× display",
            _ => "1× display",
        })
        .show_ui(ui, |ui| {
            for (divisor, label) in [
                (1, "1× display"),
                (2, "½× display"),
                (3, "⅓× display"),
                (4, "¼× display"),
            ] {
                ui.selectable_value(&mut settings.fft_display_divisor, divisor, label);
            }
        });
    ui.small("Updates FFT every selected number of visual frames; bars and peaks still animate every frame.");
}

fn spectral_contrast_controls(
    ui: &mut egui::Ui,
    smoothing_semitones: &mut f32,
    contrast: &mut f32,
    tooltip: &str,
) {
    ui.label("Spectral contrast");
    ui.add(
        egui::Slider::new(
            smoothing_semitones,
            MIN_SMOOTHING_SEMITONES..=MAX_SMOOTHING_SEMITONES,
        )
        .step_by(1.0)
        .suffix(" semitones")
        .text("Smoothing width"),
    );
    ui.add(
        egui::Slider::new(contrast, 1.0..=MAX_SPECTRAL_CONTRAST)
            .step_by(0.25)
            .suffix("×")
            .text("Contrast multiplier"),
    )
    .on_hover_text(tooltip);
}

fn draw_settings_panel(
    context: &egui::Context,
    settings: &mut VisualizerSettings,
    sample_rate: f32,
    output_latency_ms: Option<f32>,
    auto_gain_correction_db: f32,
    settings_tab: &mut SettingsTab,
) {
    egui::CentralPanel::default().show(context, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(settings_tab, SettingsTab::Analyzer, "Analyzer");
            ui.selectable_value(settings_tab, SettingsTab::Visual, "UI");
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.label("Changes apply immediately on the GPU.");
                match *settings_tab {
                    SettingsTab::Analyzer => {
                ui.add(
                    egui::Slider::new(&mut settings.gain, MIN_GAIN..=MAX_GAIN)
                        .logarithmic(true)
                        .text("Gain"),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut settings.auto_gain, "Auto Gain")
                        .on_hover_text("Adjusts visual gain as the audio level changes. The Gain slider sets the base level.");
                    if settings.auto_gain {
                        let gain = gain_readout(settings.gain, auto_gain_correction_db);
                        ui.label(format!("Effective gain {gain:.2}×"));
                    }
                });
                egui::ComboBox::from_label("Channels")
                    .selected_text(settings.channel_mode.label())
                    .show_ui(ui, |ui| {
                        for mode in [
                            ChannelMode::Mono,
                            ChannelMode::Left,
                            ChannelMode::Right,
                            ChannelMode::StereoMirror,
                        ] {
                            ui.selectable_value(&mut settings.channel_mode, mode, mode.label());
                        }
                });
                if settings.channel_mode == ChannelMode::StereoMirror
                    && settings.render_mode != RenderMode::Spiral
                {
                    ui.checkbox(
                        &mut settings.stereo_treble_center,
                        "Treble at center",
                    );
                    if settings.stereo_treble_center {
                        ui.small("Left: bass ← treble  |  treble → bass :Right");
                    } else {
                        ui.small("Left: treble ← bass  |  bass → treble :Right");
                    }
                }
                egui::ComboBox::from_label("Analysis method")
                    .selected_text(settings.analysis_method.label())
                    .show_ui(ui, |ui| {
                        for method in [
                            AnalysisMethod::MultirateFft,
                            AnalysisMethod::MultirateFft5,
                            AnalysisMethod::ResonatorBank,
                            AnalysisMethod::HybridResonatorFft,
                            AnalysisMethod::ResonatorCascade,
                            AnalysisMethod::AuditoryErb,
                        ] {
                            ui.selectable_value(
                                &mut settings.analysis_method,
                                method,
                                method.label(),
                            );
                        }
                    });
                if matches!(
                    settings.analysis_method,
                    AnalysisMethod::ResonatorBank
                        | AnalysisMethod::HybridResonatorFft
                        | AnalysisMethod::ResonatorCascade
                ) {
                    let cascade = settings.analysis_method == AnalysisMethod::ResonatorCascade;
                    ui.collapsing("Resonator tuning", |ui| {
                        ui.add(
                            egui::Slider::new(&mut settings.resonator_q_50_hz, 0.5..=32.0)
                                .logarithmic(true)
                                .text("Q at 50 Hz"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.resonator_q_10_khz, 4.0..=4096.0)
                                .logarithmic(true)
                                .text("Q at 10 kHz"),
                        );
                        ui.small("Q transitions smoothly in square-root frequency.");
                        if cascade {
                            ui.separator();
                            egui::ComboBox::from_label("Cascade direction")
                                .selected_text(settings.cascade_direction.label())
                                .show_ui(ui, |ui| {
                                    for direction in CascadeDirection::ALL {
                                        ui.selectable_value(
                                            &mut settings.cascade_direction,
                                            direction,
                                            direction.label(),
                                        );
                                    }
                                });
                            ui.small(match settings.cascade_direction {
                                CascadeDirection::HighToLow => {
                                    "Highest note first: each tone gets a steep edge below it, revealing quieter notes just under louder ones. Lower notes run at /2 … /16 rates."
                                }
                                CascadeDirection::LowToHigh => {
                                    "Lowest note first: each tone gets a steep edge above it, revealing quieter notes just over louder ones, such as a melody over bass. Runs at the full rate."
                                }
                                CascadeDirection::Both => {
                                    "Runs both chains and shows the lower reading per bin: steep edges on both sides, and attack leakage from either chain is hidden by the other. About five times the CPU of high → low."
                                }
                            });
                            if settings.cascade_direction == CascadeDirection::Both {
                                egui::ComboBox::from_label("Combine")
                                    .selected_text(settings.cascade_combine.label())
                                    .show_ui(ui, |ui| {
                                        for combine in CascadeCombine::ALL {
                                            ui.selectable_value(
                                                &mut settings.cascade_combine,
                                                combine,
                                                combine.label(),
                                            );
                                        }
                                    });
                                ui.small(match settings.cascade_combine {
                                    CascadeCombine::Minimum => {
                                        "Shows the lower of the two readings: the deepest edges. Noise-like sound such as cymbals or reverb reads about 1.6 dB low and flickers slightly more, because the chains' readings dip independently."
                                    }
                                    CascadeCombine::SoftMinimum => {
                                        "Equal readings pass unchanged; a much lower one wins with 3 dB to spare. Edges are 3 dB shallower, and noise-like sound reads about 0.5 dB low with less flicker than either chain alone."
                                    }
                                });
                            }
                            ui.horizontal(|ui| {
                                ui.label("Bins per note");
                                for bins in [1, 2, 4, 8] {
                                    ui.selectable_value(
                                        &mut settings.cascade_bins_per_note,
                                        bins,
                                        bins.to_string(),
                                    );
                                }
                            });
                            ui.small(
                                "Analysis grid resolution: 1 = semitones, 2 = half-semitones, 4 = quarter-tones, 8 = eighth-tones. Every grid has a bin on each note. 8 costs about 20% more CPU than 4, but below about 100 Hz the resonators are too wide to resolve eighth-tones. Coarser grids leave gaps where Q is high: an off-pitch treble tone can read well below its true level.",
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.cascade_subtraction_semitones,
                                    0.25..=3.0,
                                )
                                .suffix(" st")
                                .text("Subtraction bandwidth"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.cascade_subtraction_percent,
                                    0.0..=100.0,
                                )
                                .suffix("%")
                                .text("Subtraction amount"),
                            );
                            ui.small(
                                "Fixed note grid tuned to A4 = 440 Hz. Each note measures its bins, then subtracts a resonator centred on the note before the rest passes to the next note. Levels are calibrated for the cascade's steady-state loss.",
                            );
                            ui.small(
                                "Wider subtraction removes off-pitch tones more completely, but above about 1.5 st bass peaks drift toward the direction of travel. 0% matches a plain resonator bank on the same grid.",
                            );
                        }
                        if !cascade {
                            egui::ComboBox::from_label("Level measurement")
                                .selected_text(settings.resonator_measurement.label())
                                .show_ui(ui, |ui| {
                                    for measurement in [
                                        ResonatorMeasurement::RawMagnitude,
                                        ResonatorMeasurement::ImageRejected,
                                        ResonatorMeasurement::PositionVelocity,
                                        ResonatorMeasurement::PositionVelocityPi2,
                                        ResonatorMeasurement::PositionPi2,
                                        ResonatorMeasurement::ThreePointCoherent,
                                        ResonatorMeasurement::FivePointCoherent,
                                        ResonatorMeasurement::NinePointCoherent,
                                        ResonatorMeasurement::ThirteenPointCoherent,
                                        ResonatorMeasurement::SeventeenPointCoherent,
                                        ResonatorMeasurement::AdaptiveFourCycleCoherent,
                                        ResonatorMeasurement::AdaptiveFiveCycleCoherent,
                                        ResonatorMeasurement::HalfCycleDifference,
                                        ResonatorMeasurement::SignedHalfCycleDifference,
                                    ] {
                                        ui.selectable_value(
                                            &mut settings.resonator_measurement,
                                            measurement,
                                            measurement.label(),
                                        );
                                    }
                                });
                            ui.small(
                                "Phase-corrected magnitude removes the counter-rotating image, accounts for filter startup, and preserves the natural attack without an extra sample buffer.",
                            );
                            if settings.resonator_measurement == ResonatorMeasurement::PositionVelocity {
                                ui.small("Measures position and discrete velocity together to estimate amplitude before position reaches its peak. No peak hold or lookahead; transient response can differ from phase-corrected magnitude.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::PositionVelocityPi2 {
                                ui.small("Averages position/velocity energy now and one quarter-cycle earlier. Reduces phase-related ripple; the delayed energy can soften attacks and lengthen the tail, especially in bass.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::PositionPi2 {
                                ui.small("Uses position now and one quarter-cycle earlier: sqrt(x_now² + x_delayed²), with gain calibration. No velocity measurement. The delayed position can soften attacks and extend tails.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::ThreePointCoherent {
                                ui.small("Combines phase-aligned readings now, a quarter-cycle ago, and a half-cycle ago. This reduces some off-frequency leakage and can soften attacks, especially in bass. Q still controls separation of nearby tones.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::FivePointCoherent {
                                ui.small("Combines five phase-aligned readings one quarter-cycle apart. Gives stronger rejection at the same offsets as three-point, with a full cycle of history that can soften bass attacks and extend tails.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::NinePointCoherent {
                                ui.small("Combines nine phase-aligned readings one quarter-cycle apart. The two-cycle window increases off-frequency rejection and can soften bass attacks.");
                            }
                            if matches!(
                                settings.resonator_measurement,
                                ResonatorMeasurement::ThirteenPointCoherent | ResonatorMeasurement::SeventeenPointCoherent
                            ) {
                                ui.small("Uses quarter-cycle spacing across the full window. Longer windows reject more off-frequency leakage and can soften bass attacks.");
                            }
                            if matches!(
                                settings.resonator_measurement,
                                ResonatorMeasurement::AdaptiveFourCycleCoherent | ResonatorMeasurement::AdaptiveFiveCycleCoherent
                            ) {
                                ui.small("Uses one cycle through 100 Hz, then blends into longer windows up to 1 kHz. Above 1 kHz it uses the selected maximum cycle count.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::HalfCycleDifference {
                                ui.small("Compares now with half a cycle ago in both quadratures. Steady on-bin tones stay stable through zero crossings. It can reject tones an octave above the bin and can soften bass attacks.");
                            }
                            if settings.resonator_measurement == ResonatorMeasurement::SignedHalfCycleDifference {
                                ui.small("Shows the signed half-cycle difference as bass pulses, then fades to steady magnitude before the display can alias faster pulses. Bars in the pulse range bypass output decay and bar gravity.");
                            }
                            ui.checkbox(
                                &mut settings.resonator_multirate,
                                "Multirate resonator optimization",
                            );
                            ui.small(
                                "Uses anti-aliased /2, /4, and /8 audio rates below 8, 4, and 1.8 kHz.",
                            );
                            if settings.resonator_multirate {
                                ui.checkbox(
                                    &mut settings.resonator_five_stage,
                                    "Add fifth /16 stage",
                                );
                                ui.checkbox(
                                    &mut settings.resonator_timestamp_alignment,
                                    "Align multirate timestamps",
                                );
                            }
                            ui.small(
                                "The optional /16 stage handles frequencies below about 0.9 kHz.",
                            );
                            ui.small(
                                "Alignment adds about 1.11 ms in 4-stage mode or 2.38 ms in 5-stage mode.",
                            );
                        }
                        ui.separator();
                        egui::ComboBox::from_label("Output envelope")
                            .selected_text(settings.resonator_envelope.label())
                            .show_ui(ui, |ui| {
                                for envelope in [
                                    ResonatorEnvelope::DecayThenPeak,
                                    ResonatorEnvelope::PeakThenDecay,
                                ] {
                                    ui.selectable_value(
                                        &mut settings.resonator_envelope,
                                        envelope,
                                        envelope.label(),
                                    );
                                }
                            });
                        ui.small(match settings.resonator_envelope {
                            ResonatorEnvelope::DecayThenPeak => {
                                "current = max(|resonator|, decay(previous))"
                            }
                            ResonatorEnvelope::PeakThenDecay => {
                                "show max(|resonator|, previous); decay its next state"
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut settings.resonator_decay_db, 1.0..=120.0)
                                .suffix(" dB")
                                .text("Output decay amount"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.resonator_decay_seconds,
                                0.001..=5.0,
                            )
                            .logarithmic(true)
                            .suffix(" s")
                            .text("Output decay time"),
                        );
                        ui.small(format!(
                            "Equivalent to {:.1} dB/s. Bar gravity is applied afterward.{}",
                            settings.resonator_decay_db / settings.resonator_decay_seconds,
                            if settings.analysis_method == AnalysisMethod::HybridResonatorFft {
                                " Hybrid mode applies it to the FFT bands too."
                            } else {
                                ""
                            },
                        ));
                    });
                }
                if settings.analysis_method == AnalysisMethod::HybridResonatorFft {
                    ui.collapsing("Hybrid crossover", |ui| {
                        ui.add(
                            egui::Slider::new(&mut settings.hybrid_crossover_hz, 100.0..=16_000.0)
                                .logarithmic(true)
                                .fixed_decimals(0)
                                .suffix(" Hz")
                                .text("Resonator → FFT crossover"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.hybrid_crossfade_octaves, 0.0..=3.0)
                                .step_by(0.05)
                                .suffix(" oct")
                                .text("Crossfade width"),
                        );
                        hybrid_band_summary(ui, settings, sample_rate);
                    });
                    ui.collapsing("Hybrid FFT tuning", |ui| {
                        egui::ComboBox::from_label("High-frequency FFT window")
                            .selected_text(settings.hybrid_fft_window.label())
                            .show_ui(ui, |ui| {
                                for window in [
                                    AnalysisWindow::Hann,
                                    AnalysisWindow::HalfHann,
                                    AnalysisWindow::HalfBlackman,
                                    AnalysisWindow::AsymmetricKaiser8,
                                    AnalysisWindow::Flanagan,
                                ] {
                                    ui.selectable_value(
                                        &mut settings.hybrid_fft_window,
                                        window,
                                        window.label(),
                                    );
                                }
                            });
                        if settings.hybrid_fft_window == AnalysisWindow::AsymmetricKaiser8 {
                            ui.add(egui::Slider::new(&mut settings.asymmetric_kaiser_beta, 0.0..=16.0)
                                .step_by(0.1).text("Kaiser β"));
                        } else if settings.hybrid_fft_window == AnalysisWindow::Flanagan {
                            ui.add(egui::Slider::new(&mut settings.flanagan_alpha, 2.0..=24.0)
                                .step_by(0.1).text("Flanagan α"));
                        }
                        egui::ComboBox::from_label("/2 FFT size")
                            .selected_text(format!("{} samples", settings.hybrid_half_fft_size))
                            .show_ui(ui, |ui| {
                                for size in [128, 256, 512, 1024, 2048, 4096] {
                                    ui.selectable_value(
                                        &mut settings.hybrid_half_fft_size,
                                        size,
                                        format!("{size} samples"),
                                    );
                                }
                            });
                        egui::ComboBox::from_label("/1 FFT size")
                            .selected_text(format!("{} samples", settings.hybrid_full_fft_size))
                            .show_ui(ui, |ui| {
                                for size in [128, 256, 512, 1024, 2048, 4096] {
                                    ui.selectable_value(
                                        &mut settings.hybrid_full_fft_size,
                                        size,
                                        format!("{size} samples"),
                                    );
                                }
                            });
                        ui.collapsing("Adaptive FFT level matching", |ui| {
                            ui.checkbox(
                                &mut settings.hybrid_adaptive_matching,
                                "Match noise across the seams",
                            );
                            if settings.hybrid_adaptive_matching {
                                ui.add(
                                    egui::Slider::new(
                                        &mut settings.hybrid_match_adapt_seconds,
                                        0.01..=5.0,
                                    )
                                    .logarithmic(true)
                                    .suffix(" s")
                                    .text("Adapt time"),
                                );
                                ui.add(
                                    egui::Slider::new(
                                        &mut settings.hybrid_match_max_correction_db,
                                        0.0..=20.0,
                                    )
                                    .suffix(" dB")
                                    .text("Maximum correction"),
                                );
                            }
                            hybrid_matching_summary(ui, settings, sample_rate);
                        });
                        fft_cadence_control(ui, settings);
                    });
                }
                if settings.analysis_method == AnalysisMethod::AuditoryErb {
                    ui.collapsing("Auditory ERB tuning", |ui| {
                        ui.add(
                            egui::Slider::new(
                                &mut settings.auditory_erb_bandwidth_scale,
                                0.1..=10.0,
                            )
                            .logarithmic(true)
                            .suffix("× ERB")
                            .text("Ear bandwidth"),
                        );
                        ui.small(
                            "1× follows human critical bandwidth. Lower is sharper and slower; higher is smoother and faster.",
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.auditory_compression_percent,
                                0.0..=100.0,
                            )
                            .suffix("%")
                            .text("Cochlear compression"),
                        );
                        ui.small(
                            "Raises quieter energy within each auditory band, similar to the ear's compressive response.",
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.auditory_filter_order, 1..=4)
                                .text("Filter order"),
                        );
                        ui.small(
                            "Order 1 is fastest; order 4 is the standard smooth gammatone response.",
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.auditory_phase_sharpening_percent,
                                0.0..=100.0,
                            )
                            .suffix("%")
                            .text("Phase sharpening at 50 Hz"),
                        );
                        let phase_sharpening_50_hz =
                            settings.auditory_phase_sharpening_percent;
                        ui.add(
                            egui::Slider::new(
                                settings
                                    .auditory_phase_sharpening_10_khz_percent
                                    .get_or_insert(phase_sharpening_50_hz),
                                0.0..=100.0,
                            )
                            .suffix("%")
                            .text("Phase sharpening at 10 kHz"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.auditory_tonal_width_percent,
                                5.0..=100.0,
                            )
                            .suffix("% ERB")
                            .text("Tonal width at 50 Hz"),
                        );
                        let tonal_width_50_hz = settings.auditory_tonal_width_percent;
                        ui.add(
                            egui::Slider::new(
                                settings
                                    .auditory_tonal_width_10_khz_percent
                                    .get_or_insert(tonal_width_50_hz),
                                5.0..=100.0,
                            )
                            .suffix("% ERB")
                            .text("Tonal width at 10 kHz"),
                        );
                        ui.small(
                            "Both values transition smoothly in log frequency. Stable tonal phase is narrowed; incoherent noise keeps its auditory bandwidth.",
                        );
                    });
                }
                if settings.analysis_method == AnalysisMethod::MultirateFft {
                    ui.collapsing("Multirate FFT tuning", |ui| {
                        egui::ComboBox::from_label("FFT window")
                            .selected_text(settings.multirate_fft_window.label())
                            .show_ui(ui, |ui| {
                                for window in [
                                    AnalysisWindow::Hann,
                                    AnalysisWindow::HalfHann,
                                    AnalysisWindow::HalfBlackman,
                                    AnalysisWindow::AsymmetricKaiser8,
                                    AnalysisWindow::Flanagan,
                                ] {
                                    ui.selectable_value(
                                        &mut settings.multirate_fft_window,
                                        window,
                                        window.label(),
                                    );
                                }
                            });
                        if settings.multirate_fft_window == AnalysisWindow::AsymmetricKaiser8 {
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.asymmetric_kaiser_beta,
                                    0.0..=16.0,
                                )
                                .step_by(0.1)
                                .text("Kaiser β"),
                            );
                        } else if settings.multirate_fft_window == AnalysisWindow::Flanagan {
                            ui.add(
                                egui::Slider::new(&mut settings.flanagan_alpha, 2.0..=24.0)
                                    .step_by(0.1)
                                    .text("Flanagan α"),
                            );
                        }
                        fft_cadence_control(ui, settings);
                        ui.add(
                            egui::Slider::new(
                                &mut settings.multirate_fft_crossovers_hz[0],
                                40.0..=1000.0,
                            )
                            .logarithmic(true)
                            .suffix(" Hz")
                            .text("Bass crossover"),
                        );
                        let minimum_mid =
                            (settings.multirate_fft_crossovers_hz[0] * 1.2).max(500.0);
                        ui.add(
                            egui::Slider::new(
                                &mut settings.multirate_fft_crossovers_hz[1],
                                minimum_mid..=10_000.0,
                            )
                            .logarithmic(true)
                            .suffix(" Hz")
                            .text("High crossover"),
                        );
                        ui.separator();
                        for (index, name) in ["Bass", "Mid", "High"].into_iter().enumerate() {
                            ui.label(name);
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt(("fft decimation", index))
                                    .selected_text(format!(
                                        "÷{}",
                                        settings.multirate_fft_decimations[index]
                                    ))
                                    .show_ui(ui, |ui| {
                                        for factor in [1, 2, 4, 8, 16, 32, 64, 128] {
                                            ui.selectable_value(
                                                &mut settings.multirate_fft_decimations[index],
                                                factor,
                                                format!("÷{factor}"),
                                            );
                                        }
                                    });
                                let maximum_size =
                                    (HISTORY_SAMPLE_COUNT as u32
                                        / settings.multirate_fft_decimations[index])
                                        .clamp(32, 8192);
                                egui::ComboBox::from_id_salt(("fft size", index))
                                    .selected_text(format!(
                                        "{} samples",
                                        settings.multirate_fft_sizes[index]
                                    ))
                                    .show_ui(ui, |ui| {
                                        for size in [
                                            32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                                        ] {
                                            if size <= maximum_size {
                                                ui.selectable_value(
                                                    &mut settings.multirate_fft_sizes[index],
                                                    size,
                                                    size.to_string(),
                                                );
                                            }
                                        }
                                    });
                                settings.multirate_fft_sizes[index] =
                                    settings.multirate_fft_sizes[index].min(maximum_size);
                            });
                            let effective_rate =
                                sample_rate / settings.multirate_fft_decimations[index] as f32;
                            let fft_size = settings.multirate_fft_sizes[index] as f32;
                            ui.small(format!(
                                "{:.1} ms history, {:.2} Hz bins, {:.1} kHz Nyquist",
                                fft_size / effective_rate * 1000.0,
                                effective_rate / fft_size,
                                effective_rate * 0.0005,
                            ));
                        }
                        ui.small(
                            "Decimation reduces FFT work but keeps the selected real-time history. Invalid crossover/Nyquist combinations fade to zero.",
                        );
                    });
                }
                if settings.analysis_method == AnalysisMethod::MultirateFft5 {
                    ui.collapsing("5-band Multirate FFT tuning", |ui| {
                        egui::ComboBox::from_label("FFT window")
                            .selected_text(settings.multirate_fft5_window.label())
                            .show_ui(ui, |ui| {
                                for window in [
                                    AnalysisWindow::Hann,
                                    AnalysisWindow::HalfHann,
                                    AnalysisWindow::HalfBlackman,
                                    AnalysisWindow::AsymmetricKaiser8,
                                    AnalysisWindow::Flanagan,
                                ] {
                                    ui.selectable_value(
                                        &mut settings.multirate_fft5_window,
                                        window,
                                        window.label(),
                                    );
                                }
                            });
                        if settings.multirate_fft5_window == AnalysisWindow::AsymmetricKaiser8 {
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.asymmetric_kaiser_beta,
                                    0.0..=16.0,
                                )
                                .step_by(0.1)
                                .text("Kaiser β"),
                            );
                        } else if settings.multirate_fft5_window == AnalysisWindow::Flanagan {
                            ui.add(
                                egui::Slider::new(&mut settings.flanagan_alpha, 2.0..=24.0)
                                    .step_by(0.1)
                                    .text("Flanagan α"),
                            );
                        }
                        fft_cadence_control(ui, settings);
                        let crossover_labels = [
                            "Sub-bass crossover",
                            "Bass crossover",
                            "Mid crossover",
                            "Presence crossover",
                        ];
                        let crossover_limits = [
                            (40.0, 400.0),
                            (100.0, 1200.0),
                            (400.0, 4000.0),
                            (1500.0, 10_000.0),
                        ];
                        for (index, &(base_minimum, maximum)) in
                            crossover_limits.iter().enumerate()
                        {
                            let minimum = if index == 0 {
                                base_minimum
                            } else {
                                (settings.multirate_fft5_crossovers_hz[index - 1] * 1.2)
                                    .max(base_minimum)
                            };
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.multirate_fft5_crossovers_hz[index],
                                    minimum..=maximum,
                                )
                                .logarithmic(true)
                                .suffix(" Hz")
                                .text(crossover_labels[index]),
                            );
                        }
                        ui.separator();
                        for (index, name) in
                            ["Sub-bass", "Bass", "Low-mid", "High-mid", "High"]
                                .into_iter()
                                .enumerate()
                        {
                            ui.label(name);
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt(("fft5 decimation", index))
                                    .selected_text(format!(
                                        "÷{}",
                                        settings.multirate_fft5_decimations[index]
                                    ))
                                    .show_ui(ui, |ui| {
                                        for factor in [1, 2, 4, 8, 16, 32, 64, 128] {
                                            ui.selectable_value(
                                                &mut settings.multirate_fft5_decimations[index],
                                                factor,
                                                format!("÷{factor}"),
                                            );
                                        }
                                    });
                                let maximum_size = (HISTORY_SAMPLE_COUNT as u32
                                    / settings.multirate_fft5_decimations[index])
                                    .clamp(32, 8192);
                                egui::ComboBox::from_id_salt(("fft5 size", index))
                                    .selected_text(format!(
                                        "{} samples",
                                        settings.multirate_fft5_sizes[index]
                                    ))
                                    .show_ui(ui, |ui| {
                                        for size in
                                            [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
                                        {
                                            if size <= maximum_size {
                                                ui.selectable_value(
                                                    &mut settings.multirate_fft5_sizes[index],
                                                    size,
                                                    size.to_string(),
                                                );
                                            }
                                        }
                                    });
                                settings.multirate_fft5_sizes[index] =
                                    settings.multirate_fft5_sizes[index].min(maximum_size);
                            });
                            let effective_rate =
                                sample_rate / settings.multirate_fft5_decimations[index] as f32;
                            let fft_size = settings.multirate_fft5_sizes[index] as f32;
                            ui.small(format!(
                                "{:.1} ms history, {:.2} Hz bins, {:.1} kHz Nyquist",
                                fft_size / effective_rate * 1000.0,
                                effective_rate / fft_size,
                                effective_rate * 0.0005,
                            ));
                        }
                        ui.small(
                            "Five independently decimated FFTs crossfade smoothly between adjacent frequency ranges.",
                        );
                    });
                }
                    }
                    SettingsTab::Visual => {
                egui::ComboBox::from_label("Render mode")
                    .selected_text(settings.render_mode.label())
                    .show_ui(ui, |ui| {
                        for mode in [RenderMode::Flat, RenderMode::Spiral, RenderMode::Surface3d] {
                            ui.selectable_value(&mut settings.render_mode, mode, mode.label());
                        }
                    });
                let spiral_mode = settings.render_mode == RenderMode::Spiral;
                if spiral_mode {
                    egui::ComboBox::from_label("Frequency per turn")
                        .selected_text(settings.spiral_ratio.label())
                        .show_ui(ui, |ui| {
                            for ratio in SpiralRatio::ALL {
                                ui.selectable_value(&mut settings.spiral_ratio, ratio, ratio.label());
                            }
                        });
                    ui.checkbox(&mut settings.spiral_bass_outside, "Bass outside");
                    ui.add(
                        egui::Slider::new(
                            &mut settings.spiral_bar_height_percent,
                            MIN_SPIRAL_BAR_HEIGHT_PERCENT..=MAX_SPIRAL_BAR_HEIGHT_PERCENT,
                        )
                        .step_by(1.0)
                        .suffix("%")
                        .text("Bar height scale"),
                    );
                    spectral_contrast_controls(
                        ui,
                        &mut settings.spiral_smoothing_semitones,
                        &mut settings.spiral_spectral_contrast,
                        "Larger values lift peaks and deepen dips around the smooth baseline. 1× gives the original spectrum.",
                    );
                    ui.label("Spiral diameter")
                        .on_hover_text("Percent of the largest diameter that fits in the window");
                    let mut diameters = settings.spiral_diameters_percent(settings.spiral_turns(sample_rate));
                    let gap = SPIRAL_DIAMETER_GAP_PERCENT;
                    for (band, label) in ["Low diameter", "Middle diameter", "High diameter"]
                        .into_iter()
                        .enumerate()
                    {
                        let anchor = if settings.spiral_bass_outside { 2 - band } else { band };
                        let min = if anchor == 0 { 0.0 } else { diameters[anchor - 1] + gap };
                        let max = if anchor == 2 { 100.0 } else { diameters[anchor + 1] - gap };
                        if ui.add(
                            egui::Slider::new(&mut diameters[anchor], min..=max)
                                .suffix("%")
                                .text(label),
                        ).changed() {
                            settings.spiral_diameter_percent = Some(diameters);
                        }
                    }
                    if settings.spiral_diameter_percent.is_some()
                        && ui.small_button("Reset diameters").clicked()
                    {
                        settings.spiral_diameter_percent = None;
                    }
                    ui.small("A4 (440 Hz) sits at 12 o’clock.");
                    if settings.channel_mode == ChannelMode::StereoMirror {
                        ui.small("Left and right channel bars sit side by side along the spiral.");
                    }
                } else if settings.render_mode == RenderMode::Flat {
                    spectral_contrast_controls(
                        ui,
                        &mut settings.flat_smoothing_semitones,
                        &mut settings.flat_spectral_contrast,
                        "Brightens bars above their local baseline and dims bars below it. Bar and peak heights stay the same. 1× bypasses the effect.",
                    );
                }
                ui.separator();
                ui.checkbox(&mut settings.auto_output_sync, "Auto sync to audio output");
                ui.add(
                    egui::Slider::new(&mut settings.visualization_delay_ms, -1000.0..=1000.0)
                        .step_by(1.0)
                        .suffix(" ms")
                        .text("Sync adjustment"),
                );
                let automatic = if settings.auto_output_sync { output_latency_ms } else { None };
                ui.small(match automatic {
                    Some(ms) => format!("Output latency estimate: {ms:.0} ms"),
                    None if settings.auto_output_sync => "Output latency unavailable; using manual adjustment.".to_owned(),
                    None => "Automatic output sync is off.".to_owned(),
                });
                ui.small(format!("Applied visual delay: {:.0} ms", visual_delay_ms(settings, output_latency_ms)));
                ui.small("Increase adjustment if visuals lead the sound; decrease if they lag.");
                ui.separator();
                ui.label("Frequency range");
                ui.add(
                    egui::Slider::new(&mut settings.min_frequency_hz, 16.0..=200.0)
                        .logarithmic(true)
                        .step_by(1.0)
                        .suffix(" Hz")
                        .text("Lowest frequency"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.max_frequency_hz, 10_000.0..=40_000.0)
                        .logarithmic(true)
                        .step_by(100.0)
                        .custom_formatter(|value, _| format!("{:.1} kHz", value / 1000.0))
                        .text("Highest frequency"),
                );
                let effective_max = settings.max_frequency_hz.min(sample_rate * 0.48);
                ui.small(format!(
                    "Effective maximum: {:.1} kHz (limited by the {:.1} kHz input sample rate).",
                    effective_max / 1000.0,
                    sample_rate / 1000.0,
                ));
                if settings.bar_layout == BarLayout::FixedPixels {
                    ui.add(
                    egui::Slider::new(
                        &mut settings.frequency_focus_strength_percent,
                        0.0..=100.0,
                    )
                    .step_by(1.0)
                    .suffix("%")
                    .text("Focus strength"),
                    );
                }
                if settings.bar_layout == BarLayout::FixedPixels {
                    ui.add(
                    egui::Slider::new(
                        &mut settings.frequency_focus_origin_percent,
                        0.0..=100.0,
                    )
                    .step_by(1.0)
                    .suffix("%")
                    .text("Focus origin"),
                    );
                }
                let origin_t = settings.frequency_focus_origin_percent * 0.01;
                let origin_hz = settings.min_frequency_hz
                    * (effective_max / settings.min_frequency_hz).powf(origin_t);
                if settings.bar_layout == BarLayout::MusicalNotes {
                    ui.small("Frequency focus is disabled because every semitone has equal width.");
                } else {
                    ui.small(format!(
                        "50% strength is unchanged. The current origin is {}.",
                        format_frequency(origin_hz),
                    ));
                }
                ui.separator();
                ui.label("dB crop and rescale");
                let max_low_floor = MAX_DB_FLOOR.min(settings.low_db_top - MIN_DB_SPAN);
                let max_high_floor = MAX_DB_FLOOR.min(settings.high_db_top - MIN_DB_SPAN);
                ui.add(
                    egui::Slider::new(&mut settings.low_db_floor, MIN_DB_FLOOR..=max_low_floor)
                        .suffix(" dB")
                        .text("Low-frequency floor"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.high_db_floor, MIN_DB_FLOOR..=max_high_floor)
                        .suffix(" dB")
                        .text("High-frequency floor"),
                );
                let min_low_top = settings.low_db_floor + MIN_DB_SPAN;
                let min_high_top = settings.high_db_floor + MIN_DB_SPAN;
                ui.add(
                    egui::Slider::new(&mut settings.low_db_top, min_low_top..=0.0)
                        .suffix(" dB")
                        .text("Low-frequency top"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.high_db_top, min_high_top..=0.0)
                        .suffix(" dB")
                        .text("High-frequency top"),
                );
                ui.small("Floors and tops change smoothly across the logarithmic frequency range. Bars reach full height at their local top level.");
                ui.separator();
                ui.label("Frequency axis");
                ui.checkbox(&mut settings.show_note_ribbon, "Show note activity at top");
                if settings.show_note_ribbon {
                    ui.checkbox(&mut settings.note_fast_response, "Fast note response");
                    ui.small("Uses short audio windows for quick note changes; close low notes may be less precise.");
                    ui.add(
                        egui::Slider::new(&mut settings.note_smoothing_ms, 0.0..=250.0)
                            .step_by(1.0)
                            .suffix(" ms")
                            .text("Note smoothing"),
                    );
                    ui.small("0 ms keeps the snappy look. Higher values soften glow and label transitions.");
                    ui.checkbox(&mut settings.note_midrange_only, "Midrange notes only (200 Hz–2 kHz)");
                    ui.add(
                        egui::Slider::new(&mut settings.note_ribbon_width_percent, 20.0..=100.0)
                            .step_by(1.0)
                            .suffix("%")
                            .text("Note ribbon width"),
                    );
                }
                ui.small("C–B combines octaves and channels; the strongest note glows brighter. Harmonics also contribute.");
                if spiral_mode {
                    ui.checkbox(&mut settings.show_frequency_grid, "Show spiral guide");
                } else {
                    egui::ComboBox::from_label("Labels")
                        .selected_text(settings.axis_label_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in [AxisLabelMode::Notes, AxisLabelMode::Hertz] {
                                ui.selectable_value(&mut settings.axis_label_mode, mode, mode.label());
                            }
                        });
                    ui.checkbox(&mut settings.axis_labels_overlay, "Overlay labels on visual");
                    ui.checkbox(&mut settings.show_frequency_grid, "Show frequency grid");
                    ui.small(if settings.axis_labels_overlay {
                        "Bars extend behind the frequency labels."
                    } else {
                        "Space is reserved below the bars for frequency labels."
                    });
                }
                ui.separator();
                ui.label("Bar appearance");
                egui::ComboBox::from_label("Colors")
                    .selected_text(settings.spectrum_palette.label())
                    .show_ui(ui, |ui| {
                        for palette in SpectrumPalette::ALL {
                            ui.selectable_value(
                                &mut settings.spectrum_palette,
                                palette,
                                palette.label(),
                            );
                        }
                    });
                egui::ComboBox::from_label("Blend")
                    .selected_text(settings.palette_blend.label())
                    .show_ui(ui, |ui| {
                        for blend in [PaletteBlend::Rgb, PaletteBlend::Hsl] {
                            ui.selectable_value(&mut settings.palette_blend, blend, blend.label());
                        }
                    });
                if settings.palette_blend == PaletteBlend::Hsl {
                    ui.small(
                        "Hue takes the shorter way around the color wheel; toward white, gray, \
                         or black only saturation and lightness change.",
                    );
                }
                if settings.spectrum_palette == SpectrumPalette::Custom {
                    egui::Grid::new("custom palette stops")
                        .num_columns(2)
                        .show(ui, |ui| {
                            for stop in &mut settings.custom_palette {
                                ui.color_edit_button_srgb(&mut stop.srgb);
                                ui.add(
                                    egui::Slider::new(&mut stop.position_percent, 0.0..=100.0)
                                        .step_by(1.0)
                                        .suffix(" %"),
                                );
                                ui.end_row();
                            }
                        });
                }
                palette_preview(ui, settings);
                if settings.spectrum_palette == SpectrumPalette::Custom {
                    ui.small(
                        "0 % is the lowest frequency shown and 100 % the highest. Colors blend \
                         between neighboring stops; stops at the same position make a hard edge.",
                    );
                } else if let Some(stops) = settings.spectrum_palette.preset_stops()
                    && ui
                        .small_button("Copy to Custom")
                        .on_hover_text("Replace the custom stops with this palette to edit it")
                        .clicked()
                {
                    settings.custom_palette = stops.map(ColorStop::from_linear);
                    settings.spectrum_palette = SpectrumPalette::Custom;
                }
                if settings.render_mode == RenderMode::Surface3d {
                    ui.add(
                        egui::Slider::new(&mut settings.surface_camera_height, 0.25..=3.0)
                            .step_by(0.01)
                            .text("Camera Y position"),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.surface_camera_distance,
                            1.25..=8.0,
                        )
                        .step_by(0.05)
                        .text("Camera distance"),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.surface_camera_fov_degrees,
                            20.0..=100.0,
                        )
                        .step_by(1.0)
                        .suffix("°")
                        .text("Field of view"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.surface_camera_target_y, 0.0..=1.0)
                            .step_by(0.01)
                            .text("Camera Y anchor"),
                    );
                    let depth_px = settings.surface_bar_depth_px.get_or_insert(6.0);
                    ui.add(
                        egui::Slider::new(depth_px, 0.0..=300.0)
                            .step_by(0.5)
                            .suffix(" px")
                            .text("3D bar depth"),
                    );
                    if settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0 {
                    ui.add(
                        egui::Slider::new(&mut settings.surface_volume_stage_count, 3..=8)
                            .text("3D volume stages"),
                    );
                    ui.small(
                        "Each stage is twice as far forward as the previous one; the final stage reaches full depth.",
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.surface_peak_depth_brightness_percent,
                            0.0..=100.0,
                        )
                        .step_by(1.0)
                        .suffix("%")
                        .text("Peak depth brightness"),
                    );
                    ui.small(
                        "0% hides rear peak markers; the front peak remains fully visible.",
                    );
                    ui.small(format!(
                        "Camera ({:.2}, {:.2}, {:.2}) looks at (0.00, {:.2}, 0.00).",
                        0.0,
                        settings.surface_camera_height,
                        settings.surface_camera_distance,
                        settings.surface_camera_target_y,
                    ));
                    }
                    ui.add(
                        egui::Slider::new(
                            &mut settings.surface_reflection_strength_percent,
                            0.0..=100.0,
                        )
                        .step_by(1.0)
                        .suffix("%")
                        .text("Surface reflection"),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.surface_reflection_fade_percent,
                            0.0..=2000.0,
                        )
                        .step_by(1.0)
                        .suffix("%")
                        .text("Reflection fade strength"),
                    );
                    ui.separator();
                    ui.checkbox(
                        &mut settings.surface_history_enabled,
                        "Rendered spectrum history",
                    );
                    if settings.surface_history_enabled {
                        egui::ComboBox::from_label("Maximum history")
                            .selected_text(format!("{} rows", settings.surface_history_rows))
                            .show_ui(ui, |ui| {
                                for rows in [64, 128, 256, 512, 1024, 2048] {
                                    ui.selectable_value(
                                        &mut settings.surface_history_rows,
                                        rows,
                                        format!("{rows} rows"),
                                    );
                                }
                            });
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_history_fade_percent,
                                0.0..=200.0,
                            )
                            .step_by(0.1)
                            .suffix("%")
                            .text("History fade strength"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_history_opacity_percent,
                                0.0..=100.0,
                            )
                            .step_by(1.0)
                            .suffix("%")
                            .text("History opacity"),
                        );
                        ui.checkbox(
                            &mut settings.surface_history_grayscale,
                            "Grayscale history",
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_history_brightness_percent,
                                0.0..=300.0,
                            )
                            .step_by(1.0)
                            .suffix("%")
                            .text("History brightness"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_history_contrast_percent,
                                25.0..=300.0,
                            )
                            .step_by(1.0)
                            .suffix("%")
                            .text("History contrast"),
                        );
                    }
                    ui.small(
                        "Captures the rendered bar baseline into a circular GPU texture once per visual frame. 100% fade leaves 1% brightness at the oldest edge.",
                    );
                    ui.separator();
                    ui.checkbox(
                        &mut settings.surface_peak_trail_enabled,
                        "Peak moving trail",
                    );
                    if settings.surface_peak_trail_enabled {
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_peak_trail_fade_seconds,
                                0.05..=5.0,
                            )
                            .logarithmic(true)
                            .suffix(" s")
                            .text("Trail fade time"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_peak_trail_movement_percent,
                                0.0..=300.0,
                            )
                            .step_by(1.0)
                            .suffix("%")
                            .text("Trail movement"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_peak_trail_opacity_percent,
                                0.0..=200.0,
                            )
                            .step_by(1.0)
                            .suffix("%")
                            .text("Trail opacity"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut settings.surface_peak_trail_capture_interval_frames,
                                1..=10,
                            )
                            .text("Capture every N frames"),
                        );
                    }
                    ui.small(
                        "Transforms the previous peak image toward the viewer, fades it by elapsed time, then overlays the newest peak.",
                    );
                    ui.small(
                        "The live spectrum, history floor, and reflection share one perspective camera.",
                    );
                }
                ui.checkbox(
                    &mut settings.transparent_background,
                    "Transparent background",
                );
                ui.small("Converts rendered light into window transparency.");
                egui::ComboBox::from_label("Frame rate limit")
                    .selected_text(settings.frame_rate_limit.label())
                    .show_ui(ui, |ui| {
                        for limit in FrameRateLimit::ALL {
                            ui.selectable_value(
                                &mut settings.frame_rate_limit,
                                limit,
                                limit.label(),
                            );
                        }
                    });
                ui.small("Lower rates use less CPU here and in macOS WindowServer.");
                if settings.render_mode == RenderMode::Flat {
                    ui.checkbox(&mut settings.bottom_mirror, "Bottom mirror");
                }
                if settings.render_mode == RenderMode::Flat && settings.bottom_mirror {
                    ui.add(
                        egui::Slider::new(&mut settings.mirror_baseline_percent, 0.0..=100.0)
                            .step_by(1.0)
                            .suffix("%")
                            .text("Mirror baseline"),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.mirror_initial_fade_percent,
                            0.0..=100.0,
                        )
                        .step_by(1.0)
                        .suffix("%")
                        .text("Reflection initial fade"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.mirror_fade_percent, 0.0..=2000.0)
                            .step_by(1.0)
                            .suffix("%")
                            .text("Reflection fade strength"),
                    );
                    }
                if settings.render_mode == RenderMode::Flat {
                    ui.small(
                        "The reflection matches the original height and fades exponentially from its initial brightness.",
                    );
                }
                egui::ComboBox::from_label("Bar layout")
                    .selected_text(settings.bar_layout.label())
                    .show_ui(ui, |ui| {
                        for mode in [BarLayout::FixedPixels, BarLayout::MusicalNotes] {
                            ui.selectable_value(&mut settings.bar_layout, mode, mode.label());
                        }
                    });
                if settings.bar_layout == BarLayout::FixedPixels {
                    let width_label = if spiral_mode {
                        "Bar width target"
                    } else {
                        "Fixed bar width"
                    };
                    ui.add(
                        egui::Slider::new(&mut settings.bar_width_px, 1.0..=16.0)
                            .suffix(" px")
                            .text(width_label),
                    );
                }
                if !spiral_mode {
                    ui.add(
                        egui::Slider::new(&mut settings.bar_spacing_px, 0.0..=12.0)
                            .step_by(0.1)
                            .suffix(" px")
                            .text("Bar spacing"),
                    );
                }
                let fade = if spiral_mode {
                    let mut override_fade = settings.spiral_bar_top_fade_percent.is_some();
                    if ui.checkbox(&mut override_fade, "Override bar top fade")
                        .on_hover_text("Use a separate bar top fade in Spiral.")
                        .changed()
                    {
                        settings.spiral_bar_top_fade_percent =
                            override_fade.then_some(settings.bar_top_fade_percent);
                    }
                    settings.spiral_bar_top_fade_percent.as_mut()
                } else {
                    Some(&mut settings.bar_top_fade_percent)
                };
                if let Some(fade) = fade {
                    ui.add(egui::Slider::new(fade, 0.0..=99.0)
                        .step_by(1.0)
                        .suffix("%")
                        .text("Bar top fade"));
                }
                if settings.bar_layout == BarLayout::MusicalNotes {
                    ui.small(
                        "Each chromatic semitone is one bar (A4 = 440 Hz); one octave has 12 bars.",
                    );
                } else if spiral_mode {
                    ui.small("The spiral’s visible length determines the number of frequency bars.");
                } else {
                    ui.small("The number of frequency bars follows the available window width.");
                }
                ui.add(
                    egui::Slider::new(&mut settings.min_brightness, 0.02..=1.0)
                        .text("Minimum brightness"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.max_brightness, 1.0..=8.0)
                        .text("Maximum brightness"),
                );
                ui.small("Bar light maps from the local dB floor to 0 dB.");
                ui.checkbox(&mut settings.rise_highlight, "Highlight fast rises");
                if settings.rise_highlight {
                    ui.add(
                        egui::Slider::new(&mut settings.rise_highlight_strength, 0.0..=3.0)
                            .text(if spiral_mode { "Bar glow strength" } else { "Peak glow strength" }),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.rise_highlight_fade_ms, 20.0..=1000.0)
                            .logarithmic(true)
                            .suffix(" ms")
                            .text(if spiral_mode { "Highlight fade" } else { "Peak highlight fade" }),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.peak_glow_full_scale_db, 0.5..=30.0)
                            .logarithmic(true)
                            .suffix(" dB")
                            .text("Full glow rise"),
                    );
                }
                if !spiral_mode {
                    ui.small(
                        "Peak and bar glow follow the same dB rise. Bar glow fades about 3× faster to preserve detail.",
                    );
                }
                ui.add(
                    egui::Slider::new(&mut settings.bar_gravity_db_per_second2, 10.0..=5000.0)
                        .logarithmic(true)
                        .suffix(" dB/s²")
                        .text("Bar gravity"),
                );
                ui.small("Bars rise instantly, have zero hold, then accelerate downward.");
                if !spiral_mode {
                    ui.add(
                        egui::Slider::new(&mut settings.peak_hold_ms, 0.0..=1000.0)
                            .suffix(" ms")
                            .text("Peak hold"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.peak_gravity_db_per_second2, 5.0..=5000.0)
                            .logarithmic(true)
                            .suffix(" dB/s²")
                            .text("Peak gravity"),
                    );
                    ui.checkbox(&mut settings.peak_momentum, "Peak momentum");
                    ui.small(
                        "Peak keeps a little upward velocity, pauses at its apex, then falls under gravity.",
                    );
                }
                ui.separator();
                    }
                }
                ui.separator();
                if ui.button("Reset defaults").clicked() {
                    *settings = VisualizerSettings::default();
                }
                ui.small(
                    "Press H or right-click the visualizer to show this window. Up/Down adjust gain.",
                );
            });
    });
}

pub struct GpuState {
    surface: wgpu::Surface<'static>,
    controls_surface: wgpu::Surface<'static>,
    compute_pipeline_layout: wgpu::PipelineLayout,
    render_pipeline_layout: wgpu::PipelineLayout,
    composite_pipeline_layout: wgpu::PipelineLayout,
    peak_feedback_pipeline_layout: wgpu::PipelineLayout,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    controls_config: wgpu::SurfaceConfiguration,
    size: PhysicalSize<u32>,
    controls_size: PhysicalSize<u32>,
    pending_size: Option<PhysicalSize<u32>>,
    last_surface_configure: Instant,
    resonator_pipeline: Option<wgpu::ComputePipeline>,
    gammatone_pipeline: Option<wgpu::ComputePipeline>,
    multirate_fft_pipeline: Option<wgpu::ComputePipeline>,
    hybrid_fft_pipeline: Option<wgpu::ComputePipeline>,
    cascade_pipeline: Option<wgpu::ComputePipeline>,
    compose_display_pipeline: wgpu::ComputePipeline,
    static_grid: StaticGrid,
    axis_overlay_pipeline: Option<wgpu::RenderPipeline>,
    note_ribbon: Option<NoteRibbon>,
    glow_pipeline: wgpu::RenderPipeline,
    render_pipeline: wgpu::RenderPipeline,
    spiral_pipeline: Option<wgpu::RenderPipeline>,
    spiral_mesh: Option<SpiralMesh>,
    prism_pipeline: Option<wgpu::RenderPipeline>,
    peak_glow_pipeline: wgpu::RenderPipeline,
    peak_pipeline: wgpu::RenderPipeline,
    peak_volume_pipeline: Option<wgpu::RenderPipeline>,
    peak_feedback_pipeline: Option<wgpu::RenderPipeline>,
    peak_feedback_bind_group_layout: wgpu::BindGroupLayout,
    peak_feedback_bind_groups: [wgpu::BindGroup; 2],
    peak_trail_sampler: wgpu::Sampler,
    composite_pipeline: Option<wgpu::RenderPipeline>,
    composite_bind_group_layout: wgpu::BindGroupLayout,
    composite_bind_groups: [wgpu::BindGroup; 2],
    composite_params_buffer: wgpu::Buffer,
    visual_texture: wgpu::Texture,
    visual_view: wgpu::TextureView,
    surface_history_texture: wgpu::Texture,
    _surface_history_view: wgpu::TextureView,
    surface_history_rows: u32,
    surface_history_write_row: u32,
    surface_history_valid_rows: u32,
    _peak_source_texture: wgpu::Texture,
    peak_source_view: wgpu::TextureView,
    _peak_trail_textures: [wgpu::Texture; 2],
    peak_trail_views: [wgpu::TextureView; 2],
    peak_trail_previous_index: usize,
    peak_trail_was_enabled: bool,
    peak_trail_capture_frame: u32,
    analyzers: Vec<AnalyzerChannel>,
    compute_bind_group_layout: wgpu::BindGroupLayout,
    render_bind_group_layout: wgpu::BindGroupLayout,
    resource_mode: ResourceMode,
    target_features: (bool, bool, bool),
    left_history: Vec<f32>,
    right_history: Vec<f32>,
    // Follows capture: an output device or format change restarts the
    // history, and `resource_mode` then rebuilds the analyzers.
    sample_rate: f32,
    capture_stall: CaptureStall,
    started: Instant,
    output_latency_ms: Option<f32>,
    last_frame: Instant,
    display_frame_interval: f32,
    last_bin_count: u32,
    last_db_range: [f32; 4],
    last_height_contrast: [f32; 2],
    last_frequency_mapping: [f32; 4],
    last_analysis_method: AnalysisMethod,
    last_channel_mode: ChannelMode,
    last_delay_samples: usize,
    last_resonator_q: [f32; 2],
    last_resonator_measurement: ResonatorMeasurement,
    last_resonator_envelope: ResonatorEnvelope,
    last_resonator_multirate: bool,
    last_resonator_five_stage: bool,
    last_resonator_timestamp_alignment: bool,
    last_hybrid_adaptive_matching: bool,
    last_hybrid_bands: HybridBands,
    last_auditory_filter_order: u32,
    last_auditory_display_settings: [f32; 6],
    last_multirate_crossovers: [f32; 4],
    last_peak_momentum: bool,
    resonator_needs_reset: bool,
    // Samples were drained without analysis (hidden window); streaming
    // analyzers must restart from the contiguous history.
    audio_gap: bool,
    // Idle mode: once the newest audio has been silent long enough for every
    // decay to finish, the settled frame stays on screen and redraws pause.
    silence: SilenceTracker,
    auto_gain: AutoGain,
    settings_path: PathBuf,
    settings: VisualizerSettings,
    settings_dirty: bool,
    settings_save_deadline: Option<Instant>,
    ui: UiLayer,
}

struct AnalyzerChannel {
    compute_bind_group: wgpu::BindGroup,
    fft_compute_bind_group: wgpu::BindGroup,
    render_bind_group: wgpu::BindGroup,
    sample_buffer: wgpu::Buffer,
    fft_magnitude_buffer: wgpu::Buffer,
    spectrum_buffer: wgpu::Buffer,
    resonator_half_buffer: wgpu::Buffer,
    resonator_quarter_buffer: wgpu::Buffer,
    resonator_eighth_buffer: wgpu::Buffer,
    resonator_sixteenth_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    render_channel_buffer: wgpu::Buffer,
    multirate_fft: MultirateFft,
    hybrid_band_matcher: HybridBandMatcher,
    fft_match_elapsed: f32,
    resonator_resampler: ResonatorResampler,
    resonator_cascade: ResonatorCascade,
    audio_history: Vec<f32>,
    samples: Vec<f32>,
}

impl GpuState {
    pub async fn new(
        window: Arc<Window>,
        controls_window: Arc<Window>,
        sample_rate: u32,
        profile: Option<&str>,
    ) -> Result<Self> {
        let size = window.inner_size();
        let controls_size = controls_window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(Arc::clone(&window))
            .context("could not create the GPU window surface")?;
        let controls_surface = instance
            .create_surface(Arc::clone(&controls_window))
            .context("could not create the controls GPU surface")?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .context("no compatible GPU adapter found")?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("visual-audio device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .context("could not create a GPU device")?;

        let caps = surface.get_capabilities(&adapter);
        let controls_caps = controls_surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb() && controls_caps.formats.contains(format))
            .unwrap_or(caps.formats[0]);
        // FIFO's drawable wait paces frames to the display refresh (the event
        // loop relies on it). Metal offers no Mailbox mode in any case.
        let present_mode = wgpu::PresentMode::Fifo;
        let alpha_mode = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PostMultiplied)
        {
            wgpu::CompositeAlphaMode::PostMultiplied
        } else {
            caps.alpha_modes[0]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            // At most one queued frame (two drawables on Metal): if frames are
            // produced faster than the display, a full queue adds one refresh
            // of latency rather than two. Frames take well under a millisecond.
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);
        let controls_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: controls_size.width.max(1),
            height: controls_size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: controls_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        controls_surface.configure(&device, &controls_config);

        let history_sample_count = history_sample_count(sample_rate);
        let settings_path =
            settings_path(profile).context("could not find the macOS home directory")?;
        let settings = VisualizerSettings::load(&settings_path);
        let initial_bin_count = display_bin_count(&settings, size, sample_rate as f32);
        let initial_params = analysis_params(
            &settings,
            [sample_rate as f32, 0.0, 0.0],
            initial_bin_count,
            true,
            ([0; 5], true),
            [0.0; 4],
            size,
        );
        let (compute_bind_group_layout, render_bind_group_layout) = analyzer_layouts(&device);
        let analyzers = (0..settings.channel_mode.channel_count())
            .map(|index| {
                create_analyzer_channel(
                    &device,
                    &compute_bind_group_layout,
                    &render_bind_group_layout,
                    &initial_params,
                    history_sample_count,
                    index,
                    settings.channel_mode.channel_count() as f32,
                    &settings,
                )
            })
            .collect();
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("analysis pipeline layout"),
                bind_group_layouts: &[&compute_bind_group_layout],
                push_constant_ranges: &[],
            });
        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("visualizer pipeline layout"),
                bind_group_layouts: &[&render_bind_group_layout],
                push_constant_ranges: &[],
            });

        let compute_shader = device.create_shader_module(wgpu::include_wgsl!("analysis.wgsl"));

        let compose_display_pipeline = compute_pipeline(
            &device,
            &compute_pipeline_layout,
            &compute_shader,
            "spectrum display composition",
            "compose_display",
        );

        let render_shader = device.create_shader_module(wgpu::include_wgsl!("visualizer.wgsl"));
        let static_grid =
            StaticGrid::new(&device, &render_bind_group_layout, &render_shader, format);

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spectrum renderer"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let glow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spectrum additive glow"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("glow_vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("glow_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let peak_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("per-bin peak indicators"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("peak_vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("peak_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let peak_glow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("peak indicator onset glow"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("peak_glow_vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("peak_glow_fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let composite_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("visual compositor bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("visual compositor pipeline layout"),
                bind_group_layouts: &[&composite_bind_group_layout],
                push_constant_ranges: &[],
            });

        let peak_feedback_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("peak feedback bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let peak_feedback_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("peak feedback pipeline layout"),
                bind_group_layouts: &[&peak_feedback_bind_group_layout],
                push_constant_ranges: &[],
            });

        let composite_params_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("visual compositor parameters"),
                contents: bytemuck::bytes_of(&CompositeParams {
                    transparent_background: if settings.transparent_background {
                        1.0
                    } else {
                        0.0
                    },
                    surface_mode: if settings.render_mode == RenderMode::Surface3d {
                        1.0
                    } else {
                        0.0
                    },
                    surface_camera_height: settings.surface_camera_height,
                    surface_camera_distance: settings.surface_camera_distance,
                    surface_camera_fov_degrees: settings.surface_camera_fov_degrees,
                    surface_camera_target_y: settings.surface_camera_target_y,
                    surface_reflection_strength_percent: settings
                        .surface_reflection_strength_percent,
                    surface_reflection_fade_percent: settings.surface_reflection_fade_percent,
                    surface_history_enabled: 0.0,
                    surface_history_write_row: 0.0,
                    surface_history_valid_rows: 0.0,
                    surface_history_fade_percent: settings.surface_history_fade_percent,
                    surface_history_opacity_percent: settings.surface_history_opacity_percent,
                    surface_history_grayscale: if settings.surface_history_grayscale {
                        1.0
                    } else {
                        0.0
                    },
                    surface_history_brightness_percent: settings.surface_history_brightness_percent,
                    surface_history_contrast_percent: settings.surface_history_contrast_percent,
                    peak_trail_enabled: 0.0,
                    peak_trail_delta_seconds: 0.0,
                    peak_trail_fade_seconds: settings.surface_peak_trail_fade_seconds,
                    peak_trail_movement_percent: settings.surface_peak_trail_movement_percent,
                    peak_trail_opacity_percent: settings.surface_peak_trail_opacity_percent,
                    peak_trail_history_rows: settings
                        .surface_history_rows
                        .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS)
                        as f32,
                    peak_trail_capture_current: 0.0,
                    _peak_trail_padding_2: 0.0,
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let peak_trail_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("peak trail linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let initial_surface_history_rows = settings
            .surface_history_rows
            .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS);
        let (
            peak_source_texture,
            peak_source_view,
            peak_trail_textures,
            peak_trail_views,
            peak_feedback_bind_groups,
        ) = create_peak_trail_targets(
            &device,
            &peak_feedback_bind_group_layout,
            &composite_params_buffer,
            &peak_trail_sampler,
            format,
            target_size(size, visual_target_features(&settings).2),
        );
        let (
            visual_texture,
            visual_view,
            surface_history_texture,
            surface_history_view,
            composite_bind_groups,
        ) = create_visual_targets(
            &device,
            &composite_bind_group_layout,
            &composite_params_buffer,
            format,
            target_size(size, visual_target_features(&settings).0),
            initial_surface_history_rows,
            visual_target_features(&settings).1,
            &peak_trail_views,
        );
        let ui = UiLayer::new(&device, format, controls_window.as_ref());

        Ok(Self {
            surface,
            controls_surface,
            compute_pipeline_layout,
            render_pipeline_layout,
            composite_pipeline_layout,
            peak_feedback_pipeline_layout,
            device,
            queue,
            config,
            controls_config,
            size,
            controls_size,
            pending_size: None,
            last_surface_configure: Instant::now(),
            resonator_pipeline: None,
            gammatone_pipeline: None,
            multirate_fft_pipeline: None,
            hybrid_fft_pipeline: None,
            cascade_pipeline: None,
            compose_display_pipeline,
            static_grid,
            axis_overlay_pipeline: None,
            note_ribbon: None,
            glow_pipeline,
            render_pipeline,
            spiral_pipeline: None,
            spiral_mesh: None,
            prism_pipeline: None,
            peak_glow_pipeline,
            peak_pipeline,
            peak_volume_pipeline: None,
            peak_feedback_pipeline: None,
            peak_feedback_bind_group_layout,
            peak_feedback_bind_groups,
            peak_trail_sampler,
            composite_pipeline: None,
            composite_bind_group_layout,
            composite_bind_groups,
            composite_params_buffer,
            visual_texture,
            visual_view,
            surface_history_texture,
            _surface_history_view: surface_history_view,
            surface_history_rows: initial_surface_history_rows,
            surface_history_write_row: 0,
            surface_history_valid_rows: 0,
            _peak_source_texture: peak_source_texture,
            peak_source_view,
            _peak_trail_textures: peak_trail_textures,
            peak_trail_views,
            peak_trail_previous_index: 0,
            peak_trail_was_enabled: false,
            peak_trail_capture_frame: 0,
            analyzers,
            compute_bind_group_layout,
            render_bind_group_layout,
            resource_mode: resource_mode(&settings, sample_rate as f32),
            target_features: visual_target_features(&settings),
            left_history: vec![0.0; history_sample_count],
            right_history: vec![0.0; history_sample_count],
            sample_rate: sample_rate as f32,
            capture_stall: CaptureStall::new(Instant::now()),
            output_latency_ms: None,
            started: Instant::now(),
            last_frame: Instant::now(),
            display_frame_interval: 1.0 / 60.0,
            last_bin_count: initial_bin_count,
            last_db_range: settings.db_scale(),
            last_height_contrast: settings.height_contrast(),
            last_frequency_mapping: [
                settings.min_frequency_hz,
                settings.max_frequency_hz,
                settings.frequency_focus_strength_percent,
                settings.frequency_focus_origin_percent,
            ],
            last_analysis_method: settings.analysis_method,
            last_channel_mode: settings.channel_mode,
            last_delay_samples: 0,
            last_resonator_q: [settings.resonator_q_50_hz, settings.resonator_q_10_khz],
            last_resonator_measurement: settings.resonator_measurement,
            last_resonator_envelope: settings.resonator_envelope,
            last_resonator_multirate: settings.resonator_multirate,
            last_resonator_five_stage: settings.resonator_five_stage,
            last_resonator_timestamp_alignment: settings.resonator_timestamp_alignment,
            last_hybrid_adaptive_matching: settings.hybrid_adaptive_matching,
            last_hybrid_bands: hybrid_bands(&settings, sample_rate as f32),
            last_auditory_filter_order: settings.auditory_filter_order,
            last_auditory_display_settings: [
                settings.auditory_erb_bandwidth_scale,
                settings.auditory_compression_percent,
                settings.auditory_phase_sharpening_percent,
                settings
                    .auditory_phase_sharpening_10_khz_percent
                    .unwrap_or(settings.auditory_phase_sharpening_percent),
                settings.auditory_tonal_width_percent,
                settings
                    .auditory_tonal_width_10_khz_percent
                    .unwrap_or(settings.auditory_tonal_width_percent),
            ],
            last_multirate_crossovers: multirate_crossovers(&settings),
            last_peak_momentum: settings.peak_momentum,
            resonator_needs_reset: true,
            audio_gap: false,
            silence: SilenceTracker::new(Instant::now()),
            auto_gain: AutoGain::default(),
            settings_path,
            settings,
            settings_dirty: false,
            settings_save_deadline: None,
            ui,
        })
    }

    pub fn is_spiral(&self) -> bool {
        self.settings.render_mode == RenderMode::Spiral
    }

    pub fn resize_visualizer(&mut self, size: PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.pending_size = Some(size);
            self.note_activity();
        }
    }

    pub fn resize_controls(&mut self, size: PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.controls_size = size;
            self.controls_config.width = size.width;
            self.controls_config.height = size.height;
            self.controls_surface
                .configure(&self.device, &self.controls_config);
        }
    }

    fn apply_pending_resize(&mut self) {
        if self.last_surface_configure.elapsed() < std::time::Duration::from_millis(50) {
            return;
        }
        if let Some(size) = self.pending_size.take() {
            self.size = size;
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
            self.recreate_visual_targets();
            self.last_surface_configure = Instant::now();
        }
    }

    fn prepare_resources(&mut self) {
        let resource_mode = resource_mode(&self.settings, self.sample_rate);
        let count = self.settings.channel_mode.channel_count();
        if self.resource_mode != resource_mode {
            self.analyzers.clear();
            self.note_ribbon = None;
            self.resource_mode = resource_mode;
            self.resonator_needs_reset = true;
        }
        if self.analyzers.len() != count {
            self.note_ribbon = None;
        }
        self.analyzers.truncate(count);
        while self.analyzers.len() < count {
            let params = analysis_params(
                &self.settings,
                [self.sample_rate, 0.0, 0.0],
                display_bin_count(&self.settings, self.size, self.sample_rate),
                true,
                ([0; 5], true),
                [0.0; 4],
                self.size,
            );
            self.analyzers.push(create_analyzer_channel(
                &self.device,
                &self.compute_bind_group_layout,
                &self.render_bind_group_layout,
                &params,
                self.left_history.len(),
                self.analyzers.len(),
                count as f32,
                &self.settings,
            ));
            self.resonator_needs_reset = true;
        }
        if self.settings.show_note_ribbon {
            if self.note_ribbon.is_none() {
                self.note_ribbon = Some(NoteRibbon::new(
                    &self.device,
                    &self.queue,
                    self.config.format,
                    &self.analyzers[0].params_buffer,
                    &self.analyzers[0].spectrum_buffer,
                    &self.analyzers[count - 1].spectrum_buffer,
                ));
            }
            self.note_ribbon.as_mut().unwrap().configure(
                &self.queue,
                self.settings.note_ribbon_width_percent,
                self.settings.note_midrange_only,
                self.settings.note_fast_response,
            );
            self.note_ribbon
                .as_mut()
                .unwrap()
                .set_smoothing(&self.queue, self.settings.note_smoothing_ms);
        } else {
            self.note_ribbon = None;
        }
        if matches!(
            self.settings.analysis_method,
            AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft
        ) {
            if self.resonator_pipeline.is_none() {
                self.resonator_pipeline = Some(build_resonator_pipeline(
                    &self.device,
                    &self.compute_pipeline_layout,
                ));
            }
        } else {
            self.resonator_pipeline = None;
        }
        if self.settings.analysis_method == AnalysisMethod::AuditoryErb {
            if self.gammatone_pipeline.is_none() {
                self.gammatone_pipeline = Some(build_gammatone_pipeline(
                    &self.device,
                    &self.compute_pipeline_layout,
                ));
            }
        } else {
            self.gammatone_pipeline = None;
        }
        if matches!(
            self.settings.analysis_method,
            AnalysisMethod::MultirateFft | AnalysisMethod::MultirateFft5
        ) {
            if self.multirate_fft_pipeline.is_none() {
                self.multirate_fft_pipeline = Some(build_multirate_fft_pipeline(
                    &self.device,
                    &self.compute_pipeline_layout,
                ));
            }
        } else {
            self.multirate_fft_pipeline = None;
        }
        if self.settings.analysis_method == AnalysisMethod::HybridResonatorFft {
            if self.hybrid_fft_pipeline.is_none() {
                self.hybrid_fft_pipeline = Some(build_hybrid_fft_pipeline(
                    &self.device,
                    &self.compute_pipeline_layout,
                ));
            }
        } else {
            self.hybrid_fft_pipeline = None;
        }
        if self.settings.analysis_method == AnalysisMethod::ResonatorCascade {
            if self.cascade_pipeline.is_none() {
                self.cascade_pipeline = Some(build_cascade_pipeline(
                    &self.device,
                    &self.compute_pipeline_layout,
                ));
            }
        } else {
            self.cascade_pipeline = None;
        }
        if self.settings.axis_labels_overlay && self.settings.render_mode != RenderMode::Spiral {
            if self.axis_overlay_pipeline.is_none() {
                self.axis_overlay_pipeline = Some(build_axis_overlay_pipeline(
                    &self.device,
                    &self.render_pipeline_layout,
                    self.config.format,
                ));
            }
        } else {
            self.axis_overlay_pipeline = None;
        }
        if self.settings.render_mode == RenderMode::Spiral && self.spiral_pipeline.is_none() {
            self.spiral_pipeline = Some(build_spiral_pipeline(
                &self.device,
                &self.render_pipeline_layout,
                self.config.format,
            ));
        }
        if self.settings.render_mode == RenderMode::Surface3d
            && self.settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0
        {
            if self.prism_pipeline.is_none() {
                self.prism_pipeline = Some(build_prism_pipeline(
                    &self.device,
                    &self.render_pipeline_layout,
                    self.config.format,
                ));
            }
        } else {
            self.prism_pipeline = None;
        }
        if self.settings.render_mode == RenderMode::Surface3d
            && self.settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0
        {
            if self.peak_volume_pipeline.is_none() {
                self.peak_volume_pipeline = Some(build_peak_volume_pipeline(
                    &self.device,
                    &self.render_pipeline_layout,
                    self.config.format,
                ));
            }
        } else {
            self.peak_volume_pipeline = None;
        }
        if visual_target_features(&self.settings).0 {
            if self.composite_pipeline.is_none() {
                self.composite_pipeline = Some(build_composite_pipeline(
                    &self.device,
                    &self.composite_pipeline_layout,
                    self.config.format,
                ));
            }
        } else {
            self.composite_pipeline = None;
        }
        if visual_target_features(&self.settings).2 {
            if self.peak_feedback_pipeline.is_none() {
                self.peak_feedback_pipeline = Some(build_peak_feedback_pipeline(
                    &self.device,
                    &self.peak_feedback_pipeline_layout,
                    self.config.format,
                ));
            }
        } else {
            self.peak_feedback_pipeline = None;
        }
    }

    fn recreate_visual_targets(&mut self) {
        let desired_history_rows = self
            .settings
            .surface_history_rows
            .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS);
        let (
            peak_source_texture,
            peak_source_view,
            peak_trail_textures,
            peak_trail_views,
            peak_feedback_bind_groups,
        ) = create_peak_trail_targets(
            &self.device,
            &self.peak_feedback_bind_group_layout,
            &self.composite_params_buffer,
            &self.peak_trail_sampler,
            self.config.format,
            target_size(self.size, visual_target_features(&self.settings).2),
        );
        let (
            visual_texture,
            visual_view,
            surface_history_texture,
            surface_history_view,
            composite_bind_groups,
        ) = create_visual_targets(
            &self.device,
            &self.composite_bind_group_layout,
            &self.composite_params_buffer,
            self.config.format,
            target_size(self.size, visual_target_features(&self.settings).0),
            desired_history_rows,
            visual_target_features(&self.settings).1,
            &peak_trail_views,
        );
        self.target_features = visual_target_features(&self.settings);
        self.visual_texture = visual_texture;
        self.visual_view = visual_view;
        self.surface_history_texture = surface_history_texture;
        self._surface_history_view = surface_history_view;
        self.composite_bind_groups = composite_bind_groups;
        self.surface_history_rows = desired_history_rows;
        self.surface_history_write_row = 0;
        self.surface_history_valid_rows = 0;
        self._peak_source_texture = peak_source_texture;
        self.peak_source_view = peak_source_view;
        self._peak_trail_textures = peak_trail_textures;
        self.peak_trail_views = peak_trail_views;
        self.peak_feedback_bind_groups = peak_feedback_bind_groups;
        self.peak_trail_previous_index = 0;
        self.peak_trail_was_enabled = false;
        self.peak_trail_capture_frame = 0;
    }

    fn apply_surface_history_size(&mut self) {
        let desired_history_rows = self
            .settings
            .surface_history_rows
            .clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS);
        if self.target_features != visual_target_features(&self.settings)
            || (visual_target_features(&self.settings).1
                && desired_history_rows != self.surface_history_rows)
        {
            self.recreate_visual_targets();
        }
    }

    /// Drain audio while no frames are drawn (hidden window or idle mode) so the
    /// capture ring cannot fill. The samples join the shared history at the
    /// current capture rate, with silence for a capture stall, so the next
    /// frame analyzes current audio; silence tracking continues.
    pub fn drain_undrawn_audio(&mut self, ring: &SampleRing) {
        self.save_settings_if_due();
        self.follow_sample_rate(ring);
        let drained = self.drain_audio(ring);
        if drained > 0 {
            self.audio_gap = true;
        }
        let (delay_samples, _) = self.analysis_delay();
        self.observe_audio(drained, delay_samples);
    }

    /// The chosen frame rate, or `None` to follow the display refresh.
    pub fn frame_rate_limit(&self) -> Option<u32> {
        self.settings.frame_rate_limit.frames_per_second()
    }

    /// True once the newest audio has been silent long enough for every bar,
    /// peak, glow and trail to settle, so the frame on screen stays correct.
    pub fn idle_ready(&self) -> bool {
        self.silence.settled(
            idle_settle_frames(&self.settings),
            idle_settle_seconds(&self.settings, self.output_latency_ms),
            Instant::now(),
        )
    }

    /// Restart the settle period after a visible change during silence (a
    /// setting, resize or newly revealed window), so it is drawn before idling.
    pub fn note_activity(&mut self) {
        self.silence.restart(Instant::now());
    }

    fn analysis_delay(&self) -> (usize, usize) {
        let delay = (visual_delay_ms(&self.settings, self.output_latency_ms) * self.sample_rate
            / 1000.0)
            .round() as usize;
        let resonator_alignment = if matches!(
            self.settings.analysis_method,
            AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft
        ) && self.settings.resonator_multirate
            && self.settings.resonator_timestamp_alignment
        {
            if self.settings.resonator_five_stage {
                105
            } else {
                49
            }
        } else {
            0
        };
        let max_delay = self
            .left_history
            .len()
            .saturating_sub(SAMPLE_COUNT + resonator_alignment);
        (delay.min(max_delay), resonator_alignment)
    }

    fn observe_audio(&mut self, drained: usize, delay_samples: usize) {
        if self.settings.auto_gain {
            let end = self.left_history.len() - delay_samples;
            let start = end.saturating_sub(drained);
            self.auto_gain.observe(
                self.settings.channel_mode,
                delay_samples,
                self.sample_rate,
                &self.left_history[start..end],
                &self.right_history[start..end],
            );
        }
        let peak = (drained > 0).then(|| {
            let start = self.left_history.len() - drained.min(self.left_history.len());
            self.left_history[start..]
                .iter()
                .chain(&self.right_history[start..])
                .fold(0.0f32, |peak, sample| peak.max(sample.abs()))
        });
        self.silence
            .observe(peak, silence_threshold(&self.settings), Instant::now());
    }

    /// Follow a capture sample-rate change (a new output device or format).
    /// The history restarts empty at the new rate; analyzers, the note ribbon
    /// and every rate-derived setting are rebuilt by `prepare_resources`,
    /// because the rate is part of `resource_mode`.
    fn follow_sample_rate(&mut self, ring: &SampleRing) {
        let Some(sample_rate) = ring.take_sample_rate_change() else {
            return;
        };
        // Queued samples from the previous rate were discarded.
        self.audio_gap = true;
        if sample_rate == 0 || sample_rate as f32 == self.sample_rate {
            return;
        }
        self.sample_rate = sample_rate as f32;
        let count = history_sample_count(sample_rate);
        self.left_history = vec![0.0; count];
        self.right_history = vec![0.0; count];
        self.capture_stall = CaptureStall::new(Instant::now());
        self.auto_gain = AutoGain::default();
        // The frequency layout depends on the rate (its Nyquist cap), so an
        // idle display draws again until it settles at the new rate.
        self.note_activity();
    }

    /// Append newly captured samples to the history and return how many are
    /// new. A capture stall adds silence, so levels decay instead of freezing.
    fn drain_audio(&mut self, ring: &SampleRing) -> usize {
        let drained = ring.drain_latest(&mut self.left_history, &mut self.right_history);
        let history_len = self.left_history.len();
        let already_silent = self.capture_stall.filled() >= history_len as u64;
        let silent = self
            .capture_stall
            .silent_samples(drained, Instant::now(), self.sample_rate);
        if silent > 0 && !already_silent {
            append_silence(&mut self.left_history, silent);
            append_silence(&mut self.right_history, silent);
        }
        (drained + silent).min(history_len)
    }

    pub fn adjust_gain(&mut self, multiplier: f32) {
        self.settings.gain = (self.settings.gain * multiplier).clamp(MIN_GAIN, MAX_GAIN);
        self.mark_settings_dirty();
        eprintln!("visual gain: {:.2}x", self.settings.gain);
    }

    fn mark_settings_dirty(&mut self) {
        self.note_activity();
        self.settings_dirty = true;
        self.settings_save_deadline = Some(Instant::now() + Duration::from_millis(300));
    }

    fn save_settings_if_due(&mut self) {
        if !self.settings_dirty
            || self
                .settings_save_deadline
                .is_some_and(|deadline| Instant::now() < deadline)
        {
            return;
        }
        match self.settings.save(&self.settings_path) {
            Ok(()) => {
                self.settings_dirty = false;
                self.settings_save_deadline = None;
            }
            Err(error) => {
                eprintln!("could not save visualizer settings: {error:#}");
                self.settings_save_deadline = Some(Instant::now() + Duration::from_secs(5));
            }
        }
    }

    pub fn handle_controls_event(
        &mut self,
        window: &Window,
        event: &winit::event::WindowEvent,
    ) -> bool {
        self.ui.on_event(window, event)
    }

    pub fn render_visualizer(
        &mut self,
        ring: &SampleRing,
        output_latency_ms: Option<f32>,
    ) -> Result<(), wgpu::SurfaceError> {
        self.output_latency_ms = output_latency_ms;
        self.follow_sample_rate(ring);
        self.save_settings_if_due();
        self.apply_pending_resize();
        self.apply_surface_history_size();
        self.prepare_resources();
        // Waiting for a drawable paces frames to the display (FIFO on Metal).
        // Wait before reading audio so the analyzed samples are as recent as
        // possible when this frame is presented, rather than aging during the wait.
        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let now = Instant::now();
        let frame_delta = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        // Average out frame jitter so the pulse range does not jump between bins.
        self.display_frame_interval +=
            (frame_delta - self.display_frame_interval) * (4.0 * frame_delta).min(1.0);
        let drained_sample_count = self.drain_audio(ring);
        let (delay_samples, resonator_alignment_delay) = self.analysis_delay();
        self.observe_audio(drained_sample_count, delay_samples);
        self.silence.count_frame();
        let effective_gain = if self.settings.auto_gain {
            adjusted_gain(self.settings.gain, self.auto_gain.correction_db())
        } else {
            self.settings.gain
        };
        let active_channel_count = self.settings.channel_mode.channel_count();
        let channel_mode = self.settings.channel_mode;
        if channel_mode == ChannelMode::Mono {
            for ((output, left), right) in self.analyzers[0]
                .audio_history
                .iter_mut()
                .zip(&self.left_history)
                .zip(&self.right_history)
            {
                *output = (*left + *right) * 0.5;
            }
        }
        let end = self.left_history.len() - delay_samples;
        for (channel_index, analyzer) in self.analyzers[..active_channel_count]
            .iter_mut()
            .enumerate()
        {
            let history = channel_history(
                channel_mode,
                channel_index,
                &analyzer.audio_history,
                &self.left_history,
                &self.right_history,
            );
            analyzer
                .samples
                .copy_from_slice(&history[end - SAMPLE_COUNT..end]);
        }
        let bin_count = display_bin_count(&self.settings, self.size, self.sample_rate);
        let db_range = self.settings.db_scale();
        let db_range_changed = db_range != self.last_db_range;
        let height_contrast = self.settings.height_contrast();
        let frequency_mapping = [
            self.settings.min_frequency_hz,
            self.settings.max_frequency_hz,
            self.settings.frequency_focus_strength_percent,
            if self.settings.bar_layout == BarLayout::MusicalNotes {
                -self.settings.frequency_focus_origin_percent
            } else {
                self.settings.frequency_focus_origin_percent
            },
        ];
        let mapping_changed =
            bin_count != self.last_bin_count || frequency_mapping != self.last_frequency_mapping;
        let method_changed = self.settings.analysis_method != self.last_analysis_method;
        let channel_mode_changed = self.settings.channel_mode != self.last_channel_mode;
        // An unanalyzed gap breaks streaming state just like a delay change.
        let delay_changed =
            delay_samples != self.last_delay_samples || std::mem::take(&mut self.audio_gap);
        if let Some(ribbon) = &mut self.note_ribbon {
            ribbon.update_audio(
                &self.queue,
                [
                    &self.analyzers[0].samples,
                    &self.analyzers[active_channel_count - 1].samples,
                ],
                drained_sample_count,
                self.sample_rate,
                effective_gain,
                [
                    self.settings.min_frequency_hz,
                    self.settings.max_frequency_hz,
                ],
                delay_changed || channel_mode_changed,
            );
        }
        let fft_config = multirate_config(&self.settings);
        let multirate_fft_needs_reset = self.settings.analysis_method.is_multirate_fft()
            && (self.analyzers[..active_channel_count]
                .iter()
                .any(|analyzer| analyzer.multirate_fft.requires_reset(fft_config))
                || method_changed
                || channel_mode_changed
                || delay_changed
                || (self.settings.analysis_method == AnalysisMethod::HybridResonatorFft
                    && (self.settings.resonator_five_stage != self.last_resonator_five_stage
                        || self.settings.resonator_timestamp_alignment
                            != self.last_resonator_timestamp_alignment)));
        let resonator_q = [
            self.settings.resonator_q_50_hz,
            self.settings.resonator_q_10_khz,
        ];
        let resonator_q_changed = resonator_q != self.last_resonator_q;
        let resonator_measurement_changed =
            self.settings.resonator_measurement != self.last_resonator_measurement;
        let resonator_envelope_changed =
            self.settings.resonator_envelope != self.last_resonator_envelope;
        let resonator_multirate_changed =
            self.settings.resonator_multirate != self.last_resonator_multirate;
        let resonator_five_stage_changed =
            self.settings.resonator_five_stage != self.last_resonator_five_stage;
        let resonator_timestamp_alignment_changed =
            self.settings.resonator_timestamp_alignment != self.last_resonator_timestamp_alignment;
        let hybrid_adaptive_matching_changed =
            self.settings.hybrid_adaptive_matching != self.last_hybrid_adaptive_matching;
        // Bins that join the resonator range need fresh resonator state.
        let current_hybrid_bands = hybrid_bands(&self.settings, self.sample_rate);
        let hybrid_bands_changed = self.settings.analysis_method
            == AnalysisMethod::HybridResonatorFft
            && current_hybrid_bands != self.last_hybrid_bands;
        let auditory_filter_order_changed =
            self.settings.auditory_filter_order != self.last_auditory_filter_order;
        let auditory_display_settings = [
            self.settings.auditory_erb_bandwidth_scale,
            self.settings.auditory_compression_percent,
            self.settings.auditory_phase_sharpening_percent,
            self.settings
                .auditory_phase_sharpening_10_khz_percent
                .unwrap_or(self.settings.auditory_phase_sharpening_percent),
            self.settings.auditory_tonal_width_percent,
            self.settings
                .auditory_tonal_width_10_khz_percent
                .unwrap_or(self.settings.auditory_tonal_width_percent),
        ];
        let auditory_display_changed =
            auditory_display_settings != self.last_auditory_display_settings;
        let current_multirate_crossovers = multirate_crossovers(&self.settings);
        let multirate_crossovers_changed =
            current_multirate_crossovers != self.last_multirate_crossovers;
        let reset_envelopes = mapping_changed
            || db_range_changed
            || height_contrast != self.last_height_contrast
            || method_changed
            || channel_mode_changed
            || delay_changed
            || resonator_q_changed
            || resonator_measurement_changed
            || resonator_envelope_changed
            || resonator_multirate_changed
            || resonator_five_stage_changed
            || resonator_timestamp_alignment_changed
            || hybrid_adaptive_matching_changed
            || hybrid_bands_changed
            || auditory_filter_order_changed
            || auditory_display_changed
            || multirate_fft_needs_reset
            || multirate_crossovers_changed
            || self.settings.peak_momentum != self.last_peak_momentum;
        let reset_resonators = self.resonator_needs_reset
            || mapping_changed
            || method_changed
            || channel_mode_changed
            || delay_changed
            || resonator_q_changed
            || resonator_measurement_changed
            || resonator_envelope_changed
            || resonator_multirate_changed
            || resonator_five_stage_changed
            || resonator_timestamp_alignment_changed
            || hybrid_bands_changed
            || auditory_filter_order_changed;
        let resonator_sample_count = if reset_resonators {
            if self.settings.analysis_method == AnalysisMethod::AuditoryErb {
                GAMMATONE_WARMUP_SAMPLES
            } else {
                SAMPLE_COUNT
            }
        } else {
            drained_sample_count.min(SAMPLE_COUNT)
        } as u32;
        self.last_bin_count = bin_count;
        self.last_db_range = db_range;
        self.last_height_contrast = height_contrast;
        self.last_frequency_mapping = frequency_mapping;
        self.last_analysis_method = self.settings.analysis_method;
        self.last_channel_mode = self.settings.channel_mode;
        self.last_delay_samples = delay_samples;
        self.last_resonator_q = resonator_q;
        self.last_resonator_measurement = self.settings.resonator_measurement;
        self.last_resonator_envelope = self.settings.resonator_envelope;
        self.last_resonator_multirate = self.settings.resonator_multirate;
        self.last_resonator_five_stage = self.settings.resonator_five_stage;
        self.last_resonator_timestamp_alignment = self.settings.resonator_timestamp_alignment;
        self.last_hybrid_adaptive_matching = self.settings.hybrid_adaptive_matching;
        self.last_hybrid_bands = current_hybrid_bands;
        self.last_auditory_filter_order = self.settings.auditory_filter_order;
        self.last_auditory_display_settings = auditory_display_settings;
        self.last_multirate_crossovers = current_multirate_crossovers;
        self.last_peak_momentum = self.settings.peak_momentum;

        let aligned_end = end - resonator_alignment_delay;
        let hybrid_match_config = hybrid_match_config(&self.settings, self.sample_rate);
        let mut stream_counts_per_channel = [[resonator_sample_count, 0, 0, 0, 0]; 2];
        for (channel_index, analyzer) in self.analyzers[..active_channel_count]
            .iter_mut()
            .enumerate()
        {
            let history = channel_history(
                channel_mode,
                channel_index,
                &analyzer.audio_history,
                &self.left_history,
                &self.right_history,
            );
            let uploaded_samples = &history[aligned_end - SAMPLE_COUNT..aligned_end];
            if self.settings.analysis_method == AnalysisMethod::HybridResonatorFft
                && self.settings.hybrid_adaptive_matching
            {
                if reset_resonators
                    || multirate_fft_needs_reset
                    || analyzer
                        .hybrid_band_matcher
                        .requires_reset(hybrid_match_config)
                {
                    analyzer.hybrid_band_matcher.reset(hybrid_match_config);
                }
            } else {
                analyzer.hybrid_band_matcher.clear();
            }

            analyzer.fft_match_elapsed += frame_delta;
            if self.settings.analysis_method.is_multirate_fft() {
                let fft_end = if self.settings.analysis_method == AnalysisMethod::HybridResonatorFft
                {
                    aligned_end
                } else {
                    end
                };
                if multirate_fft_needs_reset {
                    analyzer
                        .multirate_fft
                        .reset(fft_config, &history[..fft_end]);
                } else {
                    let new_count = drained_sample_count.min(fft_end);
                    analyzer
                        .multirate_fft
                        .ingest(&history[fft_end - new_count..fft_end]);
                }
                if let Some(magnitudes) = analyzer
                    .multirate_fft
                    .analyze_if_due(multirate_fft_needs_reset, self.settings.fft_display_divisor)
                {
                    if self.settings.analysis_method == AnalysisMethod::HybridResonatorFft
                        && self.settings.hybrid_adaptive_matching
                    {
                        analyzer.hybrid_band_matcher.update(
                            magnitudes,
                            fft_config,
                            self.sample_rate,
                            analyzer.fft_match_elapsed,
                        );
                    }
                    analyzer.fft_match_elapsed = 0.0;
                    self.queue.write_buffer(
                        &analyzer.fft_magnitude_buffer,
                        0,
                        bytemuck::cast_slice(magnitudes),
                    );
                }
            }
            if matches!(
                self.settings.analysis_method,
                AnalysisMethod::ResonatorBank
                    | AnalysisMethod::HybridResonatorFft
                    | AnalysisMethod::AuditoryErb
            ) {
                // Streaming shaders read only this suffix. A reset already
                // expands the count to the full analyzer warm-up window.
                upload_audio_samples(
                    &self.queue,
                    &analyzer.sample_buffer,
                    uploaded_samples,
                    resonator_sample_count as usize,
                );
            }

            let resonator_stream_counts = &mut stream_counts_per_channel[channel_index];
            if matches!(
                self.settings.analysis_method,
                AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft
            ) && self.settings.resonator_multirate
            {
                let new_count = resonator_sample_count as usize;
                analyzer.resonator_resampler.process(
                    &analyzer.samples[SAMPLE_COUNT - new_count..],
                    reset_resonators,
                    self.settings.resonator_five_stage,
                    self.settings.resonator_timestamp_alignment,
                );
                let streams = analyzer.resonator_resampler.streams();
                resonator_stream_counts[1] = streams[0].len() as u32;
                resonator_stream_counts[2] = streams[1].len() as u32;
                resonator_stream_counts[3] = streams[2].len() as u32;
                resonator_stream_counts[4] = streams[3].len() as u32;
                for (stream, buffer) in streams.iter().zip([
                    &analyzer.resonator_half_buffer,
                    &analyzer.resonator_quarter_buffer,
                    &analyzer.resonator_eighth_buffer,
                    &analyzer.resonator_sixteenth_buffer,
                ]) {
                    if !stream.is_empty() {
                        self.queue
                            .write_buffer(buffer, 0, bytemuck::cast_slice(stream));
                    }
                }
            }
            if self.settings.analysis_method == AnalysisMethod::ResonatorCascade {
                let config = cascade_config(&self.settings, self.sample_rate);
                let new_count =
                    if reset_resonators || analyzer.resonator_cascade.requires_reset(config) {
                        analyzer.resonator_cascade.reset(config);
                        SAMPLE_COUNT
                    } else {
                        resonator_sample_count as usize
                    };
                analyzer
                    .resonator_cascade
                    .process(&analyzer.samples[SAMPLE_COUNT - new_count..]);
                self.queue.write_buffer(
                    &analyzer.fft_magnitude_buffer,
                    0,
                    bytemuck::cast_slice(analyzer.resonator_cascade.output()),
                );
            }
        }
        let mut corrections = [[0.0; 4]; 2];
        for (output, analyzer) in corrections
            .iter_mut()
            .zip(&self.analyzers[..active_channel_count])
        {
            *output = analyzer.hybrid_band_matcher.corrections_db();
        }
        if active_channel_count == 2 && self.settings.hybrid_adaptive_matching {
            let (left, right) = corrections.split_at_mut(1);
            for (left_band, right_band) in left[0].iter_mut().zip(&mut right[0]) {
                let shared = (*left_band + *right_band) * 0.5;
                *left_band = shared;
                *right_band = shared;
            }
        }
        let spiral_mode = self.settings.render_mode == RenderMode::Spiral;
        let spiral_viewport = SpiralViewport::new(self.size, self.settings.show_note_ribbon);
        let mut spiral_diameters = [0.0; 3];
        if spiral_mode {
            spiral_diameters = self.settings.spiral_render_diameters(self.sample_rate);
            let layout = SpiralLayout {
                bin_count,
                frequency_range: [
                    self.settings.min_frequency_hz,
                    self.settings.max_frequency_hz.min(self.sample_rate * 0.48),
                ],
                axis_focus: [
                    self.settings.frequency_focus_strength_percent * 0.01,
                    self.settings.frequency_focus_origin_percent * 0.01,
                ],
                bar_layout: self.settings.bar_layout,
                ratio: self.settings.spiral_ratio,
                segments_per_turn: spiral_viewport.segments_per_turn(),
            };
            if self
                .spiral_mesh
                .as_ref()
                .is_none_or(|mesh| mesh.layout != layout)
            {
                let segments = layout.segments();
                let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spiral frequency segments"),
                    contents: bytemuck::cast_slice(&segments),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                self.spiral_mesh = Some(SpiralMesh {
                    layout,
                    buffer,
                    segment_count: segments.len() as u32,
                });
            }
        }
        let direct_bar_end_hz = signed_pulse_end_hz(
            &self.settings,
            current_hybrid_bands.crossfade_low_hz,
            self.display_frame_interval,
        );
        for channel_index in 0..active_channel_count {
            let analyzer = &self.analyzers[channel_index];
            let mut params = analysis_params(
                &self.settings,
                [
                    self.sample_rate,
                    self.started.elapsed().as_secs_f32(),
                    frame_delta,
                ],
                bin_count,
                reset_envelopes,
                (stream_counts_per_channel[channel_index], reset_resonators),
                corrections[channel_index],
                self.size,
            );
            params.gain = effective_gain;
            params.resonator[3] = direct_bar_end_hz;
            self.queue
                .write_buffer(&analyzer.params_buffer, 0, bytemuck::bytes_of(&params));
            self.queue.write_buffer(
                &analyzer.render_channel_buffer,
                0,
                bytemuck::bytes_of(&RenderChannelParams {
                    channel_index: channel_index as f32,
                    channel_count: active_channel_count as f32,
                    bottom_mirror: if self.settings.render_mode == RenderMode::Flat
                        && self.settings.bottom_mirror
                    {
                        1.0
                    } else {
                        0.0
                    },
                    stereo_treble_center: if self.settings.stereo_treble_center {
                        1.0
                    } else {
                        0.0
                    },
                    mirror_baseline_percent: self.settings.mirror_baseline_percent,
                    mirror_initial_fade_percent: self.settings.mirror_initial_fade_percent,
                    mirror_fade_percent: self.settings.mirror_fade_percent,
                    axis_labels_overlay: if self.settings.axis_labels_overlay {
                        1.0
                    } else {
                        0.0
                    },
                    axis_label_mode: self.settings.axis_label_mode.shader_value(),
                    show_frequency_grid: if self.settings.show_frequency_grid {
                        1.0
                    } else {
                        0.0
                    },
                    bar_depth_pixels: if self.settings.render_mode == RenderMode::Surface3d {
                        self.settings.surface_bar_depth_px.unwrap_or(0.0)
                    } else {
                        0.0
                    },
                    peak_depth_brightness_percent: self
                        .settings
                        .surface_peak_depth_brightness_percent,
                    volume_stage_count: self.settings.surface_volume_stage_count as f32,
                    palette_blend: self.settings.palette_blend.shader_value(),
                    spiral_octaves_per_turn: self.settings.spiral_ratio.octaves_per_turn(),
                    spiral_top_padding: spiral_viewport.top_padding,
                    palette: shader_palette(&self.settings),
                    spiral_bar_height_scale: self.settings.spiral_bar_height_percent * 0.01,
                    spiral_diameters,
                    bar_top_fade: self.settings.bar_top_fade(),
                    _padding: [0.0; 3],
                }),
            );
        }
        let transparent_background = self.settings.transparent_background;
        let surface_mode = self.settings.render_mode == RenderMode::Surface3d;
        let peak_trail_enabled = surface_mode && self.settings.surface_peak_trail_enabled;
        let peak_trail_input_index = self.peak_trail_previous_index;
        let peak_trail_output_index = 1 - peak_trail_input_index;
        let reset_peak_trail = peak_trail_enabled && !self.peak_trail_was_enabled;
        let peak_trail_capture_interval = self
            .settings
            .surface_peak_trail_capture_interval_frames
            .clamp(1, 10);
        let peak_trail_capture_current = peak_trail_enabled
            && (reset_peak_trail
                || self
                    .peak_trail_capture_frame
                    .is_multiple_of(peak_trail_capture_interval));
        let surface_history_enabled = surface_mode && self.settings.surface_history_enabled;
        let surface_history_destination_row = if surface_history_enabled {
            let destination_row = self.surface_history_write_row;
            self.surface_history_write_row =
                (self.surface_history_write_row + 1) % self.surface_history_rows;
            self.surface_history_valid_rows =
                (self.surface_history_valid_rows + 1).min(self.surface_history_rows);
            Some(destination_row)
        } else {
            self.surface_history_write_row = 0;
            self.surface_history_valid_rows = 0;
            None
        };
        self.queue.write_buffer(
            &self.composite_params_buffer,
            0,
            bytemuck::bytes_of(&CompositeParams {
                transparent_background: if transparent_background { 1.0 } else { 0.0 },
                surface_mode: if surface_mode { 1.0 } else { 0.0 },
                surface_camera_height: self.settings.surface_camera_height,
                surface_camera_distance: self.settings.surface_camera_distance,
                surface_camera_fov_degrees: self.settings.surface_camera_fov_degrees,
                surface_camera_target_y: self.settings.surface_camera_target_y,
                surface_reflection_strength_percent: self
                    .settings
                    .surface_reflection_strength_percent,
                surface_reflection_fade_percent: self.settings.surface_reflection_fade_percent,
                surface_history_enabled: if surface_history_enabled { 1.0 } else { 0.0 },
                surface_history_write_row: self.surface_history_write_row as f32,
                surface_history_valid_rows: self.surface_history_valid_rows as f32,
                surface_history_fade_percent: self.settings.surface_history_fade_percent,
                surface_history_opacity_percent: self.settings.surface_history_opacity_percent,
                surface_history_grayscale: if self.settings.surface_history_grayscale {
                    1.0
                } else {
                    0.0
                },
                surface_history_brightness_percent: self
                    .settings
                    .surface_history_brightness_percent,
                surface_history_contrast_percent: self.settings.surface_history_contrast_percent,
                peak_trail_enabled: if peak_trail_enabled { 1.0 } else { 0.0 },
                peak_trail_delta_seconds: frame_delta,
                peak_trail_fade_seconds: self.settings.surface_peak_trail_fade_seconds,
                peak_trail_movement_percent: self.settings.surface_peak_trail_movement_percent,
                peak_trail_opacity_percent: self.settings.surface_peak_trail_opacity_percent,
                peak_trail_history_rows: self.surface_history_rows as f32,
                peak_trail_capture_current: if peak_trail_capture_current { 1.0 } else { 0.0 },
                _peak_trail_padding_2: 0.0,
            }),
        );
        let use_visual_target = transparent_background || surface_mode;
        let visual_target = if use_visual_target {
            &self.visual_view
        } else {
            &view
        };
        let visual_clear = if use_visual_target {
            wgpu::Color::TRANSPARENT
        } else {
            wgpu::Color::BLACK
        };
        let flat_bottom_mirror =
            self.settings.render_mode == RenderMode::Flat && self.settings.bottom_mirror;
        let rendered_bin_count = bin_count * if flat_bottom_mirror { 2 } else { 1 };
        let volume_vertex_count =
            if surface_mode && self.settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0 {
                self.settings.surface_volume_stage_count.clamp(3, 8) * 6
            } else {
                6
            };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("visual-audio frame"),
            });
        if db_range_changed {
            // The saved analyzer envelopes are normalized to the old range.
            for analyzer in &self.analyzers[..active_channel_count] {
                encoder.clear_buffer(&analyzer.spectrum_buffer, 0, None);
            }
        }
        if !spiral_mode {
            self.static_grid.prepare(
                &self.device,
                &mut encoder,
                &self.analyzers[0].render_bind_group,
                self.size,
                &self.settings,
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GPU spectrum analysis"),
                timestamp_writes: None,
            });
            for analyzer in &self.analyzers[..active_channel_count] {
                match self.settings.analysis_method {
                    AnalysisMethod::ResonatorBank => {
                        pass.set_bind_group(0, &analyzer.compute_bind_group, &[]);
                        pass.set_pipeline(
                            self.resonator_pipeline.as_ref().expect("active pipeline"),
                        );
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    }
                    AnalysisMethod::HybridResonatorFft => {
                        pass.set_bind_group(0, &analyzer.compute_bind_group, &[]);
                        pass.set_pipeline(
                            self.resonator_pipeline.as_ref().expect("active pipeline"),
                        );
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                        pass.set_bind_group(0, &analyzer.fft_compute_bind_group, &[]);
                        pass.set_pipeline(
                            self.hybrid_fft_pipeline.as_ref().expect("active pipeline"),
                        );
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    }
                    AnalysisMethod::AuditoryErb => {
                        pass.set_bind_group(0, &analyzer.compute_bind_group, &[]);
                        pass.set_pipeline(
                            self.gammatone_pipeline.as_ref().expect("active pipeline"),
                        );
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    }
                    AnalysisMethod::ResonatorCascade => {
                        pass.set_bind_group(0, &analyzer.fft_compute_bind_group, &[]);
                        pass.set_pipeline(self.cascade_pipeline.as_ref().expect("active pipeline"));
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    }
                    AnalysisMethod::MultirateFft | AnalysisMethod::MultirateFft5 => {
                        pass.set_bind_group(0, &analyzer.fft_compute_bind_group, &[]);
                        pass.set_pipeline(
                            self.multirate_fft_pipeline
                                .as_ref()
                                .expect("active pipeline"),
                        );
                        pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    }
                }
                pass.set_pipeline(&self.compose_display_pipeline);
                pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
            }
            if matches!(
                self.settings.analysis_method,
                AnalysisMethod::ResonatorBank
                    | AnalysisMethod::HybridResonatorFft
                    | AnalysisMethod::AuditoryErb
                    | AnalysisMethod::ResonatorCascade
            ) {
                self.resonator_needs_reset = false;
            }
        }
        if let Some(ribbon) = &self.note_ribbon {
            ribbon.analyze(&mut encoder);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spectrum visualization"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: visual_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(visual_clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if spiral_mode {
                let mesh = self.spiral_mesh.as_ref().expect("active spiral mesh");
                pass.set_pipeline(self.spiral_pipeline.as_ref().expect("active pipeline"));
                pass.set_vertex_buffer(0, mesh.buffer.slice(..));
                if self.settings.show_frequency_grid {
                    pass.set_bind_group(0, &self.analyzers[0].render_bind_group, &[]);
                    pass.draw(0..6, 0..mesh.segment_count);
                }
                for analyzer in &self.analyzers[..active_channel_count] {
                    pass.set_bind_group(0, &analyzer.render_bind_group, &[]);
                    pass.draw(6..12, 0..mesh.segment_count);
                }
            } else {
                self.static_grid
                    .draw(&mut pass, &self.analyzers[0].render_bind_group);
                for analyzer in &self.analyzers[..active_channel_count] {
                    pass.set_pipeline(&self.glow_pipeline);
                    pass.set_bind_group(0, &analyzer.render_bind_group, &[]);
                    pass.draw(0..6, 0..rendered_bin_count);
                    if surface_mode && self.settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0 {
                        pass.set_pipeline(self.prism_pipeline.as_ref().expect("active pipeline"));
                        pass.draw(0..volume_vertex_count, 0..rendered_bin_count);
                    } else {
                        pass.set_pipeline(&self.render_pipeline);
                        pass.draw(0..6, 0..rendered_bin_count);
                    }
                    pass.set_pipeline(&self.peak_glow_pipeline);
                    pass.draw(0..6, 0..rendered_bin_count);
                    if surface_mode && self.settings.surface_bar_depth_px.unwrap_or(0.0) > 0.0 {
                        pass.set_pipeline(self.peak_volume_pipeline.as_ref().expect("active pipeline"));
                        pass.draw(0..volume_vertex_count, 0..rendered_bin_count);
                    } else {
                        pass.set_pipeline(&self.peak_pipeline);
                        pass.draw(0..6, 0..rendered_bin_count);
                    }
                }
            }
            if let Some(pipeline) = &self.axis_overlay_pipeline {
                // The overlay font occupies only these ten physical pixel rows.
                // Scissoring also avoids launching fragments elsewhere.
                let label_y = self.size.height.saturating_sub(14);
                pass.set_scissor_rect(
                    0,
                    label_y,
                    self.size.width,
                    10.min(self.size.height - label_y),
                );
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.analyzers[0].render_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            if !use_visual_target {
                if let Some(ribbon) = &self.note_ribbon {
                    // The flat opaque view needs no composition afterwards.
                    // Draw its final overlay here to avoid another attachment
                    // store/load and render pass. Axis labels leave a scissor.
                    pass.set_scissor_rect(0, 0, self.size.width, self.size.height);
                    ribbon.draw(&mut pass);
                }
            }
        }
        if peak_trail_enabled {
            if reset_peak_trail {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear previous peak feedback"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.peak_trail_views[peak_trail_input_index],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            if peak_trail_capture_current {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("current peak isolation"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.peak_source_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                for analyzer in &self.analyzers[..active_channel_count] {
                    pass.set_bind_group(0, &analyzer.render_bind_group, &[]);
                    pass.set_pipeline(&self.peak_glow_pipeline);
                    pass.draw(0..6, 0..rendered_bin_count);
                    // Capture one peak face only. The temporal feedback pass
                    // creates the depth trail; capturing the dyadic volume
                    // here would apply the depth fan twice.
                    pass.set_pipeline(&self.peak_pipeline);
                    pass.draw(0..6, 0..rendered_bin_count);
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("moving peak temporal feedback"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.peak_trail_views[peak_trail_output_index],
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(
                    self.peak_feedback_pipeline
                        .as_ref()
                        .expect("active pipeline"),
                );
                pass.set_bind_group(
                    0,
                    &self.peak_feedback_bind_groups[peak_trail_input_index],
                    &[],
                );
                pass.draw(0..3, 0..1);
            }
        }
        if let Some(destination_row) = surface_history_destination_row {
            let bottom_padding = if self.settings.axis_labels_overlay {
                0
            } else {
                PLOT_BOTTOM_PADDING
            };
            let baseline_row = self
                .config
                .height
                .saturating_sub(bottom_padding.saturating_add(1));
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.visual_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: baseline_row,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.surface_history_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: destination_row,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.config.width,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        if use_visual_target {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("visual surface composition"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(self.composite_pipeline.as_ref().expect("active pipeline"));
            pass.set_bind_group(0, &self.composite_bind_groups[peak_trail_input_index], &[]);
            pass.draw(0..3, 0..1);
        }
        if use_visual_target {
            if let Some(ribbon) = &self.note_ribbon {
                ribbon.render(&mut encoder, &view);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        frame.present();
        if peak_trail_enabled {
            self.peak_trail_previous_index = peak_trail_output_index;
            self.peak_trail_capture_frame =
                (self.peak_trail_capture_frame + 1) % peak_trail_capture_interval;
        } else {
            self.peak_trail_capture_frame = 0;
        }
        self.peak_trail_was_enabled = peak_trail_enabled;
        Ok(())
    }

    pub fn needs_controls_gain_refresh(&self) -> bool {
        self.ui
            .last_gain_readout
            .is_some_and(|(last_gain, last_frame)| {
                last_frame.elapsed() >= GAIN_READOUT_INTERVAL
                    && last_gain != gain_readout(self.settings.gain, self.auto_gain.correction_db())
            })
    }

    pub fn render_controls(&mut self, window: &Window) -> Result<(), wgpu::SurfaceError> {
        let settings_before = self.settings.clone();
        let ui_frame = self.ui.begin_frame(
            window,
            self.controls_size,
            &mut self.settings,
            self.sample_rate,
            self.output_latency_ms,
            self.auto_gain.correction_db(),
        );
        if self.settings.auto_gain != settings_before.auto_gain
            || self.settings.channel_mode != settings_before.channel_mode
        {
            self.auto_gain = AutoGain::default();
        }
        if self.settings != settings_before {
            self.mark_settings_dirty();
        }
        let frame = self.controls_surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("visual-audio controls frame"),
            });
        for (id, delta) in &ui_frame.textures_delta.set {
            self.ui
                .renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let user_commands = self.ui.renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &ui_frame.paint_jobs,
            &ui_frame.screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("detached visualizer controls"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.008,
                            g: 0.012,
                            b: 0.025,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.ui.renderer.render(
                &mut pass.forget_lifetime(),
                &ui_frame.paint_jobs,
                &ui_frame.screen,
            );
        }
        self.queue
            .submit(user_commands.into_iter().chain(Some(encoder.finish())));
        frame.present();
        for id in &ui_frame.textures_delta.free {
            self.ui.renderer.free_texture(id);
        }
        Ok(())
    }
}

impl Drop for GpuState {
    fn drop(&mut self) {
        if self.settings_dirty
            && let Err(error) = self.settings.save(&self.settings_path)
        {
            eprintln!("could not save visualizer settings during shutdown: {error:#}");
        }
    }
}

fn storage_entry(
    binding: u32,
    read_only: bool,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn visual_target_features(settings: &VisualizerSettings) -> (bool, bool, bool) {
    let surface = settings.render_mode == RenderMode::Surface3d;
    (
        surface || settings.transparent_background,
        surface && settings.surface_history_enabled,
        surface && settings.surface_peak_trail_enabled,
    )
}

fn target_size(size: PhysicalSize<u32>, enabled: bool) -> PhysicalSize<u32> {
    if enabled {
        size
    } else {
        PhysicalSize::new(1, 1)
    }
}

fn create_visual_targets(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    composite_params_buffer: &wgpu::Buffer,
    format: wgpu::TextureFormat,
    size: PhysicalSize<u32>,
    history_rows: u32,
    history_enabled: bool,
    peak_trail_views: &[wgpu::TextureView; 2],
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::BindGroup; 2],
) {
    let visual_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("opaque visualizer render target"),
        size: wgpu::Extent3d {
            width: size.width.max(1),
            height: size.height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let visual_view = visual_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let surface_history_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rendered spectrum history ring"),
        size: wgpu::Extent3d {
            width: if history_enabled {
                size.width.max(1)
            } else {
                1
            },
            height: if history_enabled {
                history_rows.clamp(MIN_SURFACE_HISTORY_ROWS, MAX_SURFACE_HISTORY_ROWS)
            } else {
                1
            },
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let surface_history_view =
        surface_history_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let peak_trail_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("composite peak trail linear sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });
    let bind_groups = std::array::from_fn(|index| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visual compositor bind group"),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&visual_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: composite_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&surface_history_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&peak_trail_views[index]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&peak_trail_sampler),
                },
            ],
        })
    });
    (
        visual_texture,
        visual_view,
        surface_history_texture,
        surface_history_view,
        bind_groups,
    )
}

fn create_peak_trail_targets(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    composite_params_buffer: &wgpu::Buffer,
    peak_trail_sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    size: PhysicalSize<u32>,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::Texture; 2],
    [wgpu::TextureView; 2],
    [wgpu::BindGroup; 2],
) {
    let descriptor = |label| wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.width.max(1),
            height: size.height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };
    let peak_source_texture = device.create_texture(&descriptor("current peak render target"));
    let peak_source_view = peak_source_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let peak_trail_textures = [
        device.create_texture(&descriptor("peak feedback A")),
        device.create_texture(&descriptor("peak feedback B")),
    ];
    let peak_trail_views = peak_trail_textures
        .each_ref()
        .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
    let bind_groups = std::array::from_fn(|index| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("peak feedback bind group"),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&peak_trail_views[index]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&peak_source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: composite_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(peak_trail_sampler),
                },
            ],
        })
    });
    (
        peak_source_texture,
        peak_source_view,
        peak_trail_textures,
        peak_trail_views,
        bind_groups,
    )
}

fn signed_pulse_end_hz(
    settings: &VisualizerSettings,
    hybrid_crossfade_low_hz: f32,
    frame_interval: f32,
) -> f32 {
    if settings.resonator_measurement != ResonatorMeasurement::SignedHalfCycleDifference {
        return 0.0;
    }
    let resonator_end_hz = match settings.analysis_method {
        AnalysisMethod::ResonatorBank => f32::INFINITY,
        AnalysisMethod::HybridResonatorFft => hybrid_crossfade_low_hz,
        _ => return 0.0,
    };
    let frame_interval = if frame_interval > 0.0 {
        frame_interval
    } else {
        1.0 / 60.0
    };
    let limited_interval = settings
        .frame_rate_limit
        .frames_per_second()
        .map_or(frame_interval, |fps| 1.0 / fps as f32);
    resonator_end_hz.min(0.5 / frame_interval.max(limited_interval))
}

fn analysis_params(
    settings: &VisualizerSettings,
    timing: [f32; 3],
    bin_count: u32,
    reset_envelopes: bool,
    resonator_runtime: ([u32; 5], bool),
    hybrid_match_corrections: [f32; 4],
    size: PhysicalSize<u32>,
) -> AnalysisParams {
    let (resonator_stream, reset_resonators) = resonator_runtime;
    let fft_config = multirate_config(settings);
    let fft_crossovers = multirate_crossovers(settings);
    let bands = hybrid_bands(settings, timing[0]);
    let [smoothing_width, contrast] = settings.spectral_contrast();
    let contrast_target = if contrast <= 1.0 {
        0
    } else if settings.render_mode == RenderMode::Flat {
        2 // Brightness only
    } else {
        1 // Spectrum height
    };
    AnalysisParams {
        sample_rate: timing[0],
        elapsed: timing[1],
        gain: settings.gain,
        bin_count,
        resolution: [size.width as f32, size.height as f32],
        axis_focus: [
            settings.frequency_focus_strength_percent * 0.01,
            settings.frequency_focus_origin_percent * 0.01,
        ],
        perception: [
            if settings.bar_layout == BarLayout::MusicalNotes {
                1.0
            } else {
                0.0
            },
            if reset_envelopes { 1.0 } else { 0.0 },
            settings.bar_gravity_db_per_second2,
            timing[2],
        ],
        visual: [
            settings.min_brightness,
            settings.max_brightness,
            if settings.peak_momentum {
                -settings.peak_gravity_db_per_second2
            } else {
                settings.peak_gravity_db_per_second2
            },
            settings.peak_hold_ms * 0.001,
        ],
        capture: [
            contrast_target,
            resonator_stream[0],
            u32::from(reset_resonators),
            u32::from(settings.resonator_multirate),
        ],
        db_scale: settings.db_scale(),
        frequency_range: [
            settings.min_frequency_hz,
            settings.max_frequency_hz,
            settings.bar_spacing_px,
            if settings.rise_highlight {
                settings.rise_highlight_strength
            } else {
                0.0
            },
        ],
        auditory_0: [
            settings.auditory_erb_bandwidth_scale,
            settings.auditory_compression_percent * 0.01,
            settings.auditory_filter_order as f32,
            settings.auditory_phase_sharpening_percent * 0.01,
        ],
        auditory_1: [
            settings.auditory_tonal_width_percent * 0.01,
            settings
                .auditory_phase_sharpening_10_khz_percent
                .unwrap_or(settings.auditory_phase_sharpening_percent)
                * 0.01,
            settings
                .auditory_tonal_width_10_khz_percent
                .unwrap_or(settings.auditory_tonal_width_percent)
                * 0.01,
            settings.rise_highlight_fade_ms * 0.001,
        ],
        fft_sizes_0: [
            fft_config.fft_sizes[0] as u32,
            fft_config.fft_sizes[1] as u32,
            fft_config.fft_sizes[2] as u32,
            fft_config.fft_sizes[3] as u32,
        ],
        fft_sizes_1: [
            fft_config.fft_sizes[4] as u32,
            fft_config.band_count as u32,
            0,
            0,
        ],
        fft_decimations_0: [
            fft_config.decimations[0] as u32,
            fft_config.decimations[1] as u32,
            fft_config.decimations[2] as u32,
            fft_config.decimations[3] as u32,
        ],
        fft_decimations_1: [fft_config.decimations[4] as u32, 0, 0, 0],
        fft_crossovers,
        resonator: [
            settings.resonator_q_50_hz,
            settings.resonator_q_10_khz,
            settings.resonator_measurement.shader_value(),
            signed_pulse_end_hz(settings, bands.crossfade_low_hz, timing[2]),
        ],
        resonator_decay: [
            settings.resonator_decay_db,
            settings.resonator_decay_seconds,
            settings.resonator_envelope.shader_value(),
            settings.peak_glow_full_scale_db,
        ],
        resonator_stream: resonator_stream[..4].try_into().unwrap(),
        hybrid: [
            bands.crossfade_low_hz,
            bands.crossfade_high_hz,
            if settings.analysis_method == AnalysisMethod::HybridResonatorFft {
                1.0
            } else {
                0.0
            },
            bands.fft_split_hz,
        ],
        resonator_stream_extra: [
            resonator_stream[4],
            u32::from(settings.resonator_five_stage),
            resonator_history_stride(settings, timing[0]) as u32,
            settings.resonator_measurement.max_coherent_quarters(),
        ],
        hybrid_match_corrections,
        spectral_contrast: [smoothing_width, contrast, 0.0, 0.0],
    }
}

fn cascade_config(settings: &VisualizerSettings, sample_rate: f32) -> CascadeConfig {
    CascadeConfig {
        sample_rate,
        min_frequency_hz: settings.min_frequency_hz,
        max_frequency_hz: settings.max_frequency_hz,
        q_50_hz: settings.resonator_q_50_hz,
        q_10_khz: settings.resonator_q_10_khz,
        subtraction_semitones: settings.cascade_subtraction_semitones,
        subtraction_amount: settings.cascade_subtraction_percent * 0.01,
        direction: settings.cascade_direction,
        bins_per_note: settings.cascade_bins_per_note,
        combine: settings.cascade_combine,
    }
}

/// Where hybrid mode hands over between analyzers, in Hz.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HybridBands {
    /// Resonators alone below this; the FFT fades in above it.
    crossfade_low_hz: f32,
    crossover_hz: f32,
    /// The FFT alone above this.
    crossfade_high_hz: f32,
    /// The FFT reads the /2 band below this and the /1 band above it. The /2
    /// decimation filter is 1.5 dB down here, which compensation divides out.
    fft_split_hz: f32,
}

fn hybrid_bands(settings: &VisualizerSettings, sample_rate: f32) -> HybridBands {
    let crossover_hz = settings.hybrid_crossover_hz.min(sample_rate * 0.45);
    let half_width = 2_f32.powf(settings.hybrid_crossfade_octaves * 0.5);
    HybridBands {
        crossfade_low_hz: crossover_hz / half_width,
        crossover_hz,
        crossfade_high_hz: crossover_hz * half_width,
        fft_split_hz: sample_rate * 0.181,
    }
}

/// Q of the display resonator at `frequency`; matches resonator.wgsl.
fn resonator_q(settings: &VisualizerSettings, frequency: f32) -> f32 {
    let t =
        ((frequency.sqrt() - 50_f32.sqrt()) / (10_000_f32.sqrt() - 50_f32.sqrt())).clamp(0.0, 1.0);
    settings.resonator_q_50_hz + (settings.resonator_q_10_khz - settings.resonator_q_50_hz) * t
}

fn hybrid_match_config(settings: &VisualizerSettings, sample_rate: f32) -> HybridMatchConfig {
    let bands = hybrid_bands(settings, sample_rate);
    let fft_config = hybrid_fft_config(settings);
    let first_band = usize::from(bands.crossover_hz > bands.fft_split_hz);
    let display_top = settings.max_frequency_hz.min(sample_rate * 0.48);
    let chained = first_band == 0 && display_top > bands.fft_split_hz;
    // A one-pole resonator's noise bandwidth is π/2 times its -3 dB width f/Q.
    let resonator_bandwidth = std::f32::consts::FRAC_PI_2 * bands.crossover_hz
        / resonator_q(settings, bands.crossover_hz).max(0.01);
    let fft_bandwidths = [0, 1].map(|band| noise_bandwidth_hz(&fft_config, band, sample_rate));
    let semitones = |frequency: f32, count: f32| frequency * 2_f32.powf(count / 12.0);
    // Measure across the crossfade, and at least four semitones either side
    // of a hard switch, inside the FFT band shown there. Wide regions keep a
    // lone tone's window leakage out of the median.
    let (band_low, band_high) = if first_band == 0 {
        (0.0, bands.fft_split_hz)
    } else {
        (bands.fft_split_hz, sample_rate * 0.48)
    };
    let seam_region = [
        bands
            .crossfade_low_hz
            .min(semitones(bands.crossover_hz, -4.0))
            .max(band_low),
        bands
            .crossfade_high_hz
            .max(semitones(bands.crossover_hz, 4.0))
            .min(band_high),
    ];
    let split_region = [
        semitones(bands.fft_split_hz, -4.0),
        semitones(bands.fft_split_hz, 4.0),
    ];
    HybridMatchConfig {
        first_band,
        chained,
        noise_offsets_db: [
            10.0 * (resonator_bandwidth / fft_bandwidths[first_band]).log10(),
            10.0 * (fft_bandwidths[0] / fft_bandwidths[1]).log10(),
        ],
        regions_hz: [seam_region, split_region],
        adapt_seconds: settings.hybrid_match_adapt_seconds,
        max_correction_db: settings.hybrid_match_max_correction_db,
    }
}

fn hybrid_fft_config(settings: &VisualizerSettings) -> MultirateConfig {
    MultirateConfig {
        band_count: 2,
        fft_sizes: [
            settings.hybrid_half_fft_size as usize,
            settings.hybrid_full_fft_size as usize,
            0,
            0,
            0,
        ],
        decimations: [2, 1, 1, 1, 1],
        window_kind: settings.hybrid_fft_window.shader_value() as u32,
        kaiser_beta: settings.asymmetric_kaiser_beta,
        flanagan_alpha: settings.flanagan_alpha,
        compensate_decimation: true,
    }
}

fn multirate_config(settings: &VisualizerSettings) -> MultirateConfig {
    if settings.analysis_method == AnalysisMethod::HybridResonatorFft {
        hybrid_fft_config(settings)
    } else if settings.analysis_method == AnalysisMethod::MultirateFft5 {
        MultirateConfig {
            band_count: 5,
            fft_sizes: settings.multirate_fft5_sizes.map(|value| value as usize),
            decimations: settings
                .multirate_fft5_decimations
                .map(|value| value as usize),
            window_kind: settings.multirate_fft5_window.shader_value() as u32,
            kaiser_beta: settings.asymmetric_kaiser_beta,
            flanagan_alpha: settings.flanagan_alpha,
            compensate_decimation: false,
        }
    } else {
        MultirateConfig {
            band_count: 3,
            fft_sizes: [
                settings.multirate_fft_sizes[0] as usize,
                settings.multirate_fft_sizes[1] as usize,
                settings.multirate_fft_sizes[2] as usize,
                0,
                0,
            ],
            decimations: [
                settings.multirate_fft_decimations[0] as usize,
                settings.multirate_fft_decimations[1] as usize,
                settings.multirate_fft_decimations[2] as usize,
                1,
                1,
            ],
            window_kind: settings.multirate_fft_window.shader_value() as u32,
            kaiser_beta: settings.asymmetric_kaiser_beta,
            flanagan_alpha: settings.flanagan_alpha,
            compensate_decimation: false,
        }
    }
}

fn resonator_history_stride(settings: &VisualizerSettings, sample_rate: f32) -> usize {
    if !matches!(
        settings.analysis_method,
        AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft
    ) {
        return 0;
    }
    let quarters = settings.resonator_measurement.max_coherent_quarters() as usize;
    if quarters > 0 {
        // Two floats per phasor, up to 16 entries per quarter-cycle, plus interpolation.
        return 2 * (16 * quarters + 2);
    }
    if !matches!(
        settings.resonator_measurement,
        ResonatorMeasurement::PositionVelocityPi2 | ResonatorMeasurement::PositionPi2
    ) {
        return 0;
    }
    let frequency = settings.min_frequency_hz.max(16.0);
    let divisor = if !settings.resonator_multirate {
        1.0
    } else if settings.resonator_five_stage && frequency <= sample_rate * 0.0205 {
        16.0
    } else if frequency <= sample_rate * 0.041 {
        8.0
    } else if frequency <= sample_rate * 0.091 {
        4.0
    } else if frequency <= sample_rate * 0.181 {
        2.0
    } else {
        1.0
    };
    (sample_rate / (4.0 * frequency * divisor)).ceil() as usize + 2
}

/// Everything the analyzer buffers are sized from; a change rebuilds them.
type ResourceMode = (AnalysisMethod, bool, bool, usize, usize, u32);

fn resource_mode(settings: &VisualizerSettings, sample_rate: f32) -> ResourceMode {
    (
        settings.analysis_method,
        settings.resonator_multirate,
        settings.resonator_five_stage,
        fft_magnitude_count(settings),
        resonator_history_stride(settings, sample_rate),
        sample_rate as u32,
    )
}

/// Shared capture history: at least one second beyond the analyzer block, so
/// the output delay (up to one second) always has samples behind it.
/// The audio one output channel analyzes. Only a mono mix needs its own buffer.
fn channel_history<'a>(
    mode: ChannelMode,
    channel_index: usize,
    mono_mix: &'a [f32],
    left: &'a [f32],
    right: &'a [f32],
) -> &'a [f32] {
    match mode {
        ChannelMode::Mono => mono_mix,
        ChannelMode::Left => left,
        ChannelMode::Right => right,
        ChannelMode::StereoMirror if channel_index == 0 => left,
        ChannelMode::StereoMirror => right,
    }
}

fn history_sample_count(sample_rate: u32) -> usize {
    HISTORY_SAMPLE_COUNT.max(SAMPLE_COUNT + sample_rate as usize)
}

/// Shift `count` zero samples into the end of a history.
fn append_silence(history: &mut [f32], count: usize) {
    let count = count.min(history.len());
    history.copy_within(count.., 0);
    let start = history.len() - count;
    history[start..].fill(0.0);
}

fn fft_magnitude_count(settings: &VisualizerSettings) -> usize {
    if settings.analysis_method == AnalysisMethod::ResonatorCascade {
        // The CPU cascade uploads its grid header and levels here.
        return GRID_HEADER + MAX_GRID_BINS;
    }
    if !settings.analysis_method.is_multirate_fft() {
        return 1;
    }
    let config = multirate_config(settings);
    config.fft_sizes[..config.band_count]
        .iter()
        .map(|size| size / 2 + 1)
        .sum()
}

fn multirate_crossovers(settings: &VisualizerSettings) -> [f32; 4] {
    if settings.analysis_method == AnalysisMethod::HybridResonatorFft {
        [0.0; 4]
    } else if settings.analysis_method == AnalysisMethod::MultirateFft5 {
        settings.multirate_fft5_crossovers_hz
    } else {
        [
            settings.multirate_fft_crossovers_hz[0],
            settings.multirate_fft_crossovers_hz[1],
            0.0,
            0.0,
        ]
    }
}

fn display_bin_count(
    settings: &VisualizerSettings,
    size: PhysicalSize<u32>,
    sample_rate: f32,
) -> u32 {
    if settings.bar_layout == BarLayout::MusicalNotes {
        let lower_midi = 69.0 + 12.0 * (settings.min_frequency_hz / 440.0).log2();
        let effective_upper = settings.max_frequency_hz.min(sample_rate * 0.48);
        let upper_midi = 69.0 + 12.0 * (effective_upper / 440.0).log2();
        let first_midi = (lower_midi - 1.0e-4).ceil();
        return (upper_midi - first_midi)
            .ceil()
            .clamp(1.0, MAX_BIN_COUNT as f32) as u32;
    }
    let (plot_length, bar_pitch) = if settings.render_mode == RenderMode::Spiral {
        let turns = settings.spiral_turns(sample_rate);
        let diameters = settings.spiral_diameters_percent(turns).map(|diameter| diameter * 0.01);
        let viewport = SpiralViewport::new(size, settings.show_note_ribbon);
        (viewport.arc_length(turns, diameters), settings.bar_width_px)
    } else {
        (
            (size.width as f32 - PLOT_HORIZONTAL_MARGIN).max(1.0),
            settings.bar_width_px + settings.bar_spacing_px,
        )
    };
    (plot_length / settings.channel_mode.channel_count() as f32 / bar_pitch)
        .floor()
        .clamp(32.0, MAX_BIN_COUNT as f32) as u32
}

fn analyzer_layouts(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::BindGroupLayout) {
    let compute_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("audio compute layout"),
            entries: &[
                storage_entry(0, true, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false, wgpu::ShaderStages::COMPUTE),
                uniform_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_entry(3, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(4, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(5, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(6, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(7, false, wgpu::ShaderStages::COMPUTE),
                storage_entry(8, false, wgpu::ShaderStages::COMPUTE),
            ],
        });
    let render_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("audio render layout"),
            entries: &[
                storage_entry(7, true, wgpu::ShaderStages::VERTEX),
                storage_entry(8, true, wgpu::ShaderStages::VERTEX),
                uniform_entry(2, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                uniform_entry(9, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
            ],
        });
    (compute_bind_group_layout, render_bind_group_layout)
}

fn create_analyzer_channel(
    device: &wgpu::Device,
    compute_layout: &wgpu::BindGroupLayout,
    render_layout: &wgpu::BindGroupLayout,
    initial_params: &AnalysisParams,
    history_sample_count: usize,
    channel_index: usize,
    channel_count: f32,
    settings: &VisualizerSettings,
) -> AnalyzerChannel {
    let prefix = format!("channel {channel_index}");
    let uses_resampler = matches!(
        settings.analysis_method,
        AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft
    ) && settings.resonator_multirate;
    let stream_size = |size| if uses_resampler { size } else { 1 };
    let uses_samples = !matches!(
        settings.analysis_method,
        AnalysisMethod::MultirateFft
            | AnalysisMethod::MultirateFft5
            | AnalysisMethod::ResonatorCascade
    );

    let sample_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{prefix} audio samples")),
        size: ((if uses_samples { SAMPLE_COUNT } else { 1 }) * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let fft_magnitude_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{prefix} FFT magnitudes")),
        size: ((fft_magnitude_count(settings)) * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let spectrum_buffer = storage_buffer(
        device,
        &format!("{prefix} spectrum bins"),
        // The active bins are followed by pre-crop dB data for spectral contrast.
        MAX_BIN_COUNT as u64 * 8,
    );
    let display_spectrum_buffer = storage_buffer(
        device,
        &format!("{prefix} display spectrum bins"),
        MAX_BIN_COUNT as u64 * 4,
    );
    let resonator_half_buffer =
        storage_buffer(device, &format!("{prefix} /2 samples"), stream_size(8192));
    let resonator_quarter_buffer =
        storage_buffer(device, &format!("{prefix} /4 samples"), stream_size(4096));
    let resonator_eighth_buffer =
        storage_buffer(device, &format!("{prefix} /8 samples"), stream_size(2048));
    let resonator_sixteenth_buffer = storage_buffer(
        device,
        &format!("{prefix} /16 samples"),
        if uses_resampler && settings.resonator_five_stage {
            1024
        } else {
            1
        },
    );
    let resonator_state_buffer = storage_buffer(
        device,
        &format!("{prefix} analysis auxiliary state"),
        MAX_BIN_COUNT as u64 * 16
            + (resonator_history_stride(settings, initial_params.sample_rate) as u64
                * MAX_BIN_COUNT as u64)
                .max(4),
    );
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{prefix} analysis parameters")),
        contents: bytemuck::bytes_of(initial_params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let render_channel_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{prefix} render channel parameters")),
        contents: bytemuck::bytes_of(&RenderChannelParams {
            channel_index: channel_index as f32,
            channel_count,
            bottom_mirror: 0.0,
            stereo_treble_center: 0.0,
            mirror_baseline_percent: 50.0,
            mirror_initial_fade_percent: 0.0,
            mirror_fade_percent: 0.0,
            axis_labels_overlay: 0.0,
            axis_label_mode: 0.0,
            show_frequency_grid: 1.0,
            bar_depth_pixels: 0.0,
            peak_depth_brightness_percent: 0.0,
            volume_stage_count: 3.0,
            palette_blend: settings.palette_blend.shader_value(),
            spiral_octaves_per_turn: settings.spiral_ratio.octaves_per_turn(),
            spiral_top_padding: 0.0,
            palette: shader_palette(settings),
            spiral_bar_height_scale: settings.spiral_bar_height_percent * 0.01,
            spiral_diameters: settings.spiral_render_diameters(initial_params.sample_rate),
            bar_top_fade: settings.bar_top_fade(),
            _padding: [0.0; 3],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let compute_resources = [
        &spectrum_buffer,
        &params_buffer,
        &resonator_quarter_buffer,
        &resonator_eighth_buffer,
        &resonator_half_buffer,
        &resonator_sixteenth_buffer,
        &display_spectrum_buffer,
        &resonator_state_buffer,
    ];
    let compute_bind_group = create_compute_channel_bind_group(
        device,
        compute_layout,
        &format!("{prefix} compute bindings"),
        &sample_buffer,
        compute_resources,
    );
    let fft_compute_bind_group = create_compute_channel_bind_group(
        device,
        compute_layout,
        &format!("{prefix} FFT compute bindings"),
        &fft_magnitude_buffer,
        compute_resources,
    );
    let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{prefix} render bindings")),
        layout: render_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 7,
                resource: display_spectrum_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: resonator_state_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: render_channel_buffer.as_entire_binding(),
            },
        ],
    });

    AnalyzerChannel {
        compute_bind_group,
        fft_compute_bind_group,
        render_bind_group,
        sample_buffer,
        fft_magnitude_buffer,
        spectrum_buffer,
        resonator_half_buffer,
        resonator_quarter_buffer,
        resonator_eighth_buffer,
        resonator_sixteenth_buffer,
        params_buffer,
        render_channel_buffer,
        multirate_fft: MultirateFft::default(),
        hybrid_band_matcher: HybridBandMatcher::default(),
        fft_match_elapsed: 0.0,
        resonator_resampler: ResonatorResampler::default(),
        resonator_cascade: ResonatorCascade::default(),
        audio_history: vec![0.0; history_sample_count],
        samples: vec![0.0; SAMPLE_COUNT],
    }
}

fn create_compute_channel_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    input: &wgpu::Buffer,
    resources: [&wgpu::Buffer; 8],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: resources[0].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: resources[1].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: resources[2].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: resources[3].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: resources[4].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: resources[5].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: resources[6].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: resources[7].as_entire_binding(),
            },
        ],
    })
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn upload_audio_samples(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    samples: &[f32],
    new_count: usize,
) {
    if new_count > 0 {
        let start = samples.len() - new_count;
        queue.write_buffer(
            buffer,
            (start * std::mem::size_of::<f32>()) as u64,
            bytemuck::cast_slice(&samples[start..]),
        );
    }
}

fn storage_buffer(device: &wgpu::Device, label: &str, samples: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: samples * std::mem::size_of::<f32>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn build_resonator_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("resonator.wgsl"));
    compute_pipeline(device, layout, &shader, "resonator_pipeline", "resonate")
}

fn build_gammatone_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("gammatone.wgsl"));
    compute_pipeline(device, layout, &shader, "gammatone_pipeline", "analyze_erb")
}

fn build_multirate_fft_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("multirate_fft.wgsl"));
    compute_pipeline(device, layout, &shader, "multirate_fft_pipeline", "map_fft")
}

fn build_hybrid_fft_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("multirate_fft.wgsl"));
    compute_pipeline(device, layout, &shader, "hybrid_fft_pipeline", "map_hybrid")
}

fn build_cascade_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("multirate_fft.wgsl"));
    compute_pipeline(device, layout, &shader, "cascade_pipeline", "map_cascade")
}

fn build_axis_overlay_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("visualizer.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("frequency axis label overlay"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("grid_vs"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("axis_overlay_fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_spiral_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("visualizer.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("spiral spectrum"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("spiral_vs"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SpiralSegment>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32],
            }],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("spiral_fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_prism_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("visualizer.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dyadic layered spectrum volume"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("prism_vs"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("prism_fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_peak_volume_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("visualizer.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dyadic layered peak indicators"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("peak_volume_vs"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("peak_fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_composite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("composite.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("luminance-to-alpha compositor"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn build_peak_feedback_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("peak_feedback.wgsl"));
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("moving peak temporal feedback"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::PhysicalSize;

    #[test]
    fn removed_settings_migrate_without_losing_active_settings() {
        let old = r#"{"analysis_method":"WindowedDft","gain":2.4,"bottom_mirror":true,
            "temporal_smoothing":true,"frequency_smoothing_strength_percent":90.0,
            "resonator_stage_count":2,"resonator_transient_assist_percent":70.0,
            "hybrid_half_fft_gain_db":9.0,"fft_sync_to_display":false,
            "hybrid_analysis_rate_hz":60.0}"#;
        let settings = serde_json::from_str::<VisualizerSettings>(old)
            .unwrap()
            .sanitized();
        assert_eq!(settings.analysis_method, AnalysisMethod::ResonatorBank);
        assert_eq!(settings.gain, 2.4);
        assert!(settings.bottom_mirror);
        assert_eq!(settings.fft_display_divisor, 1);
        let saved = serde_json::to_value(&settings).unwrap();
        for field in [
            "temporal_smoothing",
            "frequency_smoothing_strength_percent",
            "resonator_stage_count",
            "resonator_transient_assist_percent",
            "hybrid_half_fft_gain_db",
            "fft_sync_to_display",
            "hybrid_analysis_rate_hz",
        ] {
            assert!(saved.get(field).is_none(), "obsolete field {field}");
        }
        let invalid = VisualizerSettings {
            fft_display_divisor: 99,
            ..settings
        };
        assert_eq!(invalid.sanitized().fft_display_divisor, 4);
    }

    #[test]
    fn db_tops_migrate_and_stay_above_their_own_floors() {
        let saved = r#"{"low_db_floor":-60,"high_db_floor":-40}"#;
        let settings = serde_json::from_str::<VisualizerSettings>(saved)
            .unwrap()
            .sanitized();
        assert_eq!(settings.db_scale(), [-60.0, -40.0, 0.0, 0.0]);
        let legacy = r#"{"low_db_floor":-60,"high_db_floor":-40,"top_db":-10}"#;
        let mut settings = serde_json::from_str::<VisualizerSettings>(legacy)
            .unwrap()
            .sanitized();
        assert_eq!(settings.db_scale(), [-60.0, -40.0, -10.0, -10.0]);
        settings.low_db_top = -50.0;
        settings.high_db_top = -5.0;
        let saved = serde_json::to_string(&settings).unwrap();
        assert!(!saved.contains("\"top_db\""));
        let mut settings = serde_json::from_str::<VisualizerSettings>(&saved)
            .unwrap()
            .sanitized();
        let params = analysis_params(
            &settings,
            [48_000.0, 0.0, 0.0],
            32,
            false,
            ([0; 5], false),
            [0.0; 4],
            PhysicalSize::new(320, 180),
        );
        assert_eq!(params.db_scale, [-60.0, -40.0, -50.0, -5.0]);
        settings.low_db_top = -80.0;
        settings.high_db_top = -50.0;
        assert_eq!(
            settings.sanitized().db_scale(),
            [-60.0, -40.0, -59.0, -39.0]
        );
    }

    #[test]
    fn spectral_contrast_settings_are_saved_separately_for_flat_and_spiral() {
        let legacy = r#"{"spiral_smoothing_semitones":24.0,"spiral_spectral_contrast":2.25}"#;
        let mut settings = serde_json::from_str::<VisualizerSettings>(legacy)
            .unwrap()
            .sanitized();
        assert_eq!(settings.flat_smoothing_semitones, 12.0);
        assert_eq!(settings.spectral_contrast(), [0.0, 1.0]);
        let original_threshold = silence_threshold(&settings);
        settings.render_mode = RenderMode::Spiral;
        assert_eq!(settings.spectral_contrast(), [24.0, 2.25]);
        assert!(silence_threshold(&settings) < original_threshold);

        settings.render_mode = RenderMode::Flat;
        settings.flat_smoothing_semitones = 2.0;
        settings.flat_spectral_contrast = 5.0;
        let saved = serde_json::to_string(&settings).unwrap();
        let mut restored = serde_json::from_str::<VisualizerSettings>(&saved)
            .unwrap()
            .sanitized();
        assert_eq!(restored.spectral_contrast(), [3.0, 4.0]);
        assert_eq!(restored.height_contrast(), [0.0, 1.0]);
        assert_eq!(silence_threshold(&restored), original_threshold);
        restored.render_mode = RenderMode::Spiral;
        assert_eq!(restored.spectral_contrast(), [24.0, 2.25]);
        restored.render_mode = RenderMode::Surface3d;
        assert_eq!(restored.spectral_contrast(), [0.0, 1.0]);
        assert_eq!(silence_threshold(&restored), original_threshold);
    }

    #[test]
    fn history_is_allocated_only_for_resonator_measurements_that_use_it() {
        let mut settings = VisualizerSettings::default();
        assert_eq!(resonator_history_stride(&settings, 48000.0), 0);
        settings.resonator_measurement = ResonatorMeasurement::PositionVelocityPi2;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 49);
        settings.resonator_measurement = ResonatorMeasurement::PositionPi2;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 49);
        settings.resonator_multirate = false;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 752);
        settings.resonator_measurement = ResonatorMeasurement::ThreePointCoherent;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 68);
        assert_eq!(resonator_history_stride(&settings, 384000.0), 68);
        settings.resonator_measurement = ResonatorMeasurement::HalfCycleDifference;
        assert_eq!(resonator_history_stride(&settings, 384000.0), 68);
        settings.resonator_measurement = ResonatorMeasurement::SignedHalfCycleDifference;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 68);
        settings.resonator_measurement = ResonatorMeasurement::FivePointCoherent;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 132);
        assert_eq!(resonator_history_stride(&settings, 384000.0), 132);
        settings.resonator_measurement = ResonatorMeasurement::NinePointCoherent;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 260);
        assert_eq!(resonator_history_stride(&settings, 384000.0), 260);
        for (measurement, stride) in [
            (ResonatorMeasurement::ThirteenPointCoherent, 388),
            (ResonatorMeasurement::SeventeenPointCoherent, 516),
            (ResonatorMeasurement::AdaptiveFourCycleCoherent, 516),
            (ResonatorMeasurement::AdaptiveFiveCycleCoherent, 644),
        ] {
            settings.resonator_measurement = measurement;
            assert_eq!(resonator_history_stride(&settings, 48000.0), stride);
            assert_eq!(resonator_history_stride(&settings, 384000.0), stride);
        }
        settings.analysis_method = AnalysisMethod::MultirateFft;
        assert_eq!(resonator_history_stride(&settings, 48000.0), 0);
    }

    #[test]
    fn signed_pulses_stop_at_half_the_effective_display_rate() {
        let mut settings = VisualizerSettings {
            resonator_measurement: ResonatorMeasurement::SignedHalfCycleDifference,
            ..VisualizerSettings::default()
        };
        assert!((signed_pulse_end_hz(&settings, 800.0, 1.0 / 60.0) - 30.0).abs() < 0.001);
        assert!((signed_pulse_end_hz(&settings, 800.0, 1.0 / 120.0) - 60.0).abs() < 0.001);
        settings.frame_rate_limit = FrameRateLimit::Fps40;
        assert_eq!(signed_pulse_end_hz(&settings, 800.0, 1.0 / 120.0), 20.0);
        assert_eq!(signed_pulse_end_hz(&settings, 18.0, 1.0 / 120.0), 18.0);
        settings.analysis_method = AnalysisMethod::ResonatorBank;
        settings.frame_rate_limit = FrameRateLimit::Display;
        settings.max_frequency_hz = 20.0;
        assert!((signed_pulse_end_hz(&settings, 0.0, 1.0 / 60.0) - 30.0).abs() < 0.001);
        settings.analysis_method = AnalysisMethod::MultirateFft;
        assert_eq!(signed_pulse_end_hz(&settings, 800.0, 1.0 / 120.0), 0.0);
    }

    #[test]
    fn visual_resources_follow_enabled_effects() {
        let mut settings = VisualizerSettings::default();
        assert_eq!(visual_target_features(&settings), (false, false, false));
        settings.surface_history_enabled = true;
        settings.surface_peak_trail_enabled = true;
        assert_eq!(visual_target_features(&settings), (false, false, false));
        settings.transparent_background = true;
        assert_eq!(visual_target_features(&settings), (true, false, false));
        settings.render_mode = RenderMode::Surface3d;
        assert_eq!(visual_target_features(&settings), (true, true, true));
        assert_eq!(
            target_size(PhysicalSize::new(1920, 1080), false),
            PhysicalSize::new(1, 1)
        );
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_cascade_mapping_places_tone_on_its_bar() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap();
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let (compute_layout, _) = analyzer_layouts(&device);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
            let pipeline = build_cascade_pipeline(&device, &pipeline_layout);
            let rate = 48_000.0;
            let tone_hz = 880.0_f32; // A5, on a grid note
            let settings = VisualizerSettings {
                analysis_method: AnalysisMethod::ResonatorCascade,
                gain: 1.0,
                min_frequency_hz: 40.0,
                max_frequency_hz: 16_000.0,
                low_db_floor: -100.0,
                high_db_floor: -100.0,
                // 50% focus is a plain logarithmic axis.
                frequency_focus_strength_percent: 50.0,
                ..VisualizerSettings::default()
            };
            let samples: Vec<f32> = (0..(rate * 1.5) as usize)
                .map(|index| 0.5 * (std::f32::consts::TAU * tone_hz * index as f32 / rate).sin())
                .collect();
            // Coarse bars take the grid's peak; dense bars interpolate it.
            for (bins_per_note, bin_count) in [1, 2, 4, 8]
                .into_iter()
                .flat_map(|bins| [120_u32, 1500].map(|bars| (bins, bars)))
            {
                let settings = VisualizerSettings {
                    cascade_bins_per_note: bins_per_note,
                    ..settings.clone()
                };
                let mut cascade = ResonatorCascade::default();
                cascade.reset(cascade_config(&settings, rate));
                for block in samples.chunks(400) {
                    cascade.process(block);
                }
                let params = analysis_params(
                    &settings,
                    [rate, 0.0, 1.0 / 60.0],
                    bin_count,
                    true,
                    ([0; 5], true),
                    [0.0; 4],
                    PhysicalSize::new(1600, 400),
                );
                // The production spectrum buffer is not copyable, so bind a
                // readable one in the same layout.
                let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage,
                        mapped_at_creation: false,
                    })
                };
                let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let size = bin_count as u64 * 16;
                let magnitudes =
                    buffer("grid", ((GRID_HEADER + MAX_GRID_BINS) * 4) as u64, storage);
                let spectrum = buffer("bars", size, storage | wgpu::BufferUsages::COPY_SRC);
                let uniform = buffer(
                    "params",
                    std::mem::size_of::<AnalysisParams>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                );
                let unused: Vec<wgpu::Buffer> =
                    (0..6).map(|_| buffer("unused", 16, storage)).collect();
                let bindings = create_compute_channel_bind_group(
                    &device,
                    &compute_layout,
                    "cascade test",
                    &magnitudes,
                    [
                        &spectrum, &uniform, &unused[0], &unused[1], &unused[2], &unused[3],
                        &unused[4], &unused[5],
                    ],
                );
                queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
                queue.write_buffer(&magnitudes, 0, bytemuck::cast_slice(cascade.output()));
                let readback = buffer(
                    "readback",
                    size,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                }
                encoder.copy_buffer_to_buffer(&spectrum, 0, &readback, 0, size);
                queue.submit([encoder.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let mapped = readback.slice(..).get_mapped_range();
                let bars: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                // Level 0..1 spans -100..0 dB.
                let db = |bar: usize| bars[bar][0] * 100.0 - 100.0;
                let bar_of = |frequency: f32| {
                    ((frequency / 40.0).ln() / (16_000.0_f32 / 40.0).ln() * (bin_count - 1) as f32)
                        .round() as usize
                };
                let peak = (0..bin_count as usize)
                    .max_by(|&a, &b| bars[a][0].total_cmp(&bars[b][0]))
                    .unwrap();
                // Narrow bars repeat their grid bin, so the peak can be a
                // plateau; the bar at the tone must be on it.
                let expected = bar_of(tone_hz);
                let label = format!("{bins_per_note}/note, {bin_count} bars");
                assert!(
                    db(peak) - db(expected) < 0.01,
                    "{label}: bar at the tone {} dB, peak {} dB at {peak}",
                    db(expected),
                    db(peak)
                );
                assert!(
                    (db(peak) + 6.02).abs() < 1.0,
                    "{label}: peak {} dB",
                    db(peak)
                );
                let below = bar_of(tone_hz * 2f32.powf(-2.0 / 12.0));
                assert!(
                    db(peak) - db(below) > 30.0,
                    "{bins_per_note}/note, {bin_count} bars: peak {} dB, two semitones below {} dB",
                    db(peak),
                    db(below)
                );
                drop(mapped);
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let error = device.pop_error_scope().await;
            assert!(error.is_none(), "GPU validation failed: {error:?}");
        });
    }

    /// Normalized bar heights for steady tones through the hybrid pipeline.
    fn gpu_hybrid_tone_heights(settings: &VisualizerSettings, tones_hz: &[f32]) -> Vec<f32> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap();
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let (compute_layout, _) = analyzer_layouts(&device);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
            let resonator = build_resonator_pipeline(&device, &pipeline_layout);
            let hybrid = build_hybrid_fft_pipeline(&device, &pipeline_layout);
            let rate = 48_000.0_f32;
            let bin_count = 800_u32;
            let size = PhysicalSize::new(1600, 400);
            let fft_config = multirate_config(settings);
            let buffer = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            let floats = |count: usize| (count * 4) as u64;
            let samples_buffer = buffer("samples", floats(SAMPLE_COUNT), storage);
            let magnitudes_buffer =
                buffer("magnitudes", floats(fft_magnitude_count(settings)), storage);
            let spectrum = buffer(
                "bars",
                bin_count as u64 * 16,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let uniform = buffer(
                "params",
                std::mem::size_of::<AnalysisParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let streams: Vec<wgpu::Buffer> = (0..4)
                .map(|_| buffer("stream", floats(SAMPLE_COUNT), storage))
                .collect();
            let display = buffer("display", MAX_BIN_COUNT as u64 * 16, storage);
            let auxiliary = buffer("auxiliary", MAX_BIN_COUNT as u64 * 64 + 16, storage);
            // Bindings 3..6 are the /4, /8, /2 and /16 streams.
            let resources = [
                &spectrum,
                &uniform,
                &streams[1],
                &streams[2],
                &streams[0],
                &streams[3],
                &display,
                &auxiliary,
            ];
            let resonator_group = create_compute_channel_bind_group(
                &device,
                &compute_layout,
                "resonator",
                &samples_buffer,
                resources,
            );
            let fft_group = create_compute_channel_bind_group(
                &device,
                &compute_layout,
                "fft",
                &magnitudes_buffer,
                resources,
            );

            let audio: Vec<f32> = (0..(rate * 0.8) as usize)
                .map(|index| {
                    tones_hz
                        .iter()
                        .map(|frequency| {
                            0.5 / tones_hz.len() as f32
                                * (std::f32::consts::TAU * frequency * index as f32 / rate).sin()
                        })
                        .sum::<f32>()
                        * tones_hz.len() as f32
                })
                .collect();
            let mut history = vec![0.0_f32; SAMPLE_COUNT];
            let mut resampler = ResonatorResampler::default();
            let mut fft = MultirateFft::default();
            fft.reset(fft_config, &[]);
            let mut start = 0;
            let mut first = true;
            while start < audio.len() {
                let count = if first { SAMPLE_COUNT } else { 800 };
                let block = &audio[start..(start + count).min(audio.len())];
                start += block.len();
                history.copy_within(block.len().., 0);
                let tail = history.len() - block.len();
                history[tail..].copy_from_slice(block);
                resampler.process(block, first, settings.resonator_five_stage, false);
                let produced = resampler.streams();
                for (stream, buffer) in produced.iter().zip(&streams) {
                    if !stream.is_empty() {
                        queue.write_buffer(buffer, 0, bytemuck::cast_slice(stream));
                    }
                }
                queue.write_buffer(&samples_buffer, 0, bytemuck::cast_slice(&history));
                fft.ingest(block);
                let magnitudes = fft.analyze_if_due(first, 1).unwrap();
                queue.write_buffer(&magnitudes_buffer, 0, bytemuck::cast_slice(magnitudes));
                let counts = [
                    block.len() as u32,
                    produced[0].len() as u32,
                    produced[1].len() as u32,
                    produced[2].len() as u32,
                    produced[3].len() as u32,
                ];
                let params = analysis_params(
                    settings,
                    [rate, 0.0, block.len() as f32 / rate],
                    bin_count,
                    first,
                    (counts, first),
                    [0.0; 4],
                    size,
                );
                queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&resonator);
                    pass.set_bind_group(0, &resonator_group, &[]);
                    pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                    pass.set_pipeline(&hybrid);
                    pass.set_bind_group(0, &fft_group, &[]);
                    pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                }
                queue.submit([encoder.finish()]);
                first = false;
            }
            let readback = buffer(
                "readback",
                bin_count as u64 * 16,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&spectrum, 0, &readback, 0, bin_count as u64 * 16);
            queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let mapped = readback.slice(..).get_mapped_range();
            let bars: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let heights = tones_hz
                .iter()
                .map(|&frequency| bars[hybrid_test_bar(frequency, bin_count)][0])
                .collect();
            drop(mapped);
            let error = device.pop_error_scope().await;
            assert!(error.is_none(), "GPU validation failed: {error:?}");
            heights
        })
    }

    /// Nearest bar on the test's plain 40 Hz – 16 kHz logarithmic axis.
    fn hybrid_test_bar(frequency: f32, bin_count: u32) -> usize {
        ((frequency / 40.0).ln() / (16_000.0_f32 / 40.0).ln() * (bin_count - 1) as f32).round()
            as usize
    }

    /// The frequency of that bar, so test tones sit exactly on a bar.
    fn on_bar(frequency: f32) -> f32 {
        let bar = hybrid_test_bar(frequency, 800);
        40.0 * (16_000.0_f32 / 40.0).powf(bar as f32 / 799.0)
    }

    fn hybrid_test_settings() -> VisualizerSettings {
        VisualizerSettings {
            analysis_method: AnalysisMethod::HybridResonatorFft,
            gain: 1.0,
            min_frequency_hz: 40.0,
            max_frequency_hz: 16_000.0,
            low_db_floor: -100.0,
            high_db_floor: -100.0,
            frequency_focus_strength_percent: 50.0,
            resonator_timestamp_alignment: false,
            hybrid_adaptive_matching: false,
            ..VisualizerSettings::default()
        }
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_hybrid_crossfade_keeps_tone_levels() {
        // Resonators alone below 1 kHz, crossfaded to 4 kHz, FFT above.
        let settings = VisualizerSettings {
            hybrid_crossover_hz: 2000.0,
            hybrid_crossfade_octaves: 2.0,
            ..hybrid_test_settings()
        };
        for frequency in [700.0, 1300.0, 2000.0, 3000.0, 5000.0, 9500.0] {
            let tone = on_bar(frequency);
            let level = gpu_hybrid_tone_heights(&settings, &[tone])[0] * 100.0 - 100.0;
            // FFT bins read up to 1.6 dB low between bins with this window.
            assert!(
                (-7.8..=-5.6).contains(&level),
                "{tone:.0} Hz reads {level:.2} dB"
            );
        }
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_db_tops_stretch_and_cap_bar_heights_by_frequency() {
        let mut settings = VisualizerSettings {
            gain: 0.5,
            hybrid_crossover_hz: 2000.0,
            hybrid_crossfade_octaves: 2.0,
            ..hybrid_test_settings()
        };
        let tones = [on_bar(700.0), on_bar(5000.0)];
        let original = gpu_hybrid_tone_heights(&settings, &tones);
        settings.low_db_top = -16.0;
        settings.high_db_top = -3.0;
        let cropped = gpu_hybrid_tone_heights(&settings, &tones);
        for ((height, taller), tone) in original.into_iter().zip(cropped).zip(tones) {
            let t = hybrid_test_bar(tone, 800) as f32 / 799.0;
            let top_db = -16.0 + 13.0 * t * t * (3.0 - 2.0 * t);
            assert!(height < taller && taller < 1.0);
            assert!((taller - height * 100.0 / (100.0 + top_db)).abs() < 0.001);
        }
        settings.gain = 1.0;
        let heights = gpu_hybrid_tone_heights(&settings, &tones);
        assert_eq!(heights[0], 1.0);
        assert!(heights[1] < 1.0);
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_spectral_contrast_uses_the_log_frequency_axis_for_height_and_light() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
            let (layout, _) = analyzer_layouts(&device);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                bind_group_layouts: &[&layout],
                ..Default::default()
            });
            let shader = device.create_shader_module(wgpu::include_wgsl!("analysis.wgsl"));
            let pipeline = compute_pipeline(
                &device,
                &pipeline_layout,
                &shader,
                "spectral contrast",
                "compose_display",
            );
            let mut settings = VisualizerSettings {
                flat_smoothing_semitones: 3.0,
                spiral_smoothing_semitones: 24.0,
                spiral_spectral_contrast: 2.25,
                min_frequency_hz: 40.0,
                max_frequency_hz: 10_240.0,
                low_db_floor: -60.0,
                high_db_floor: -60.0,
                low_db_top: -10.0,
                high_db_top: -10.0,
                ..Default::default()
            };
            let bin_count = 129;
            let source: Vec<[f32; 4]> = (0..bin_count)
                .map(|bin| {
                    let t = (bin as f32 / (bin_count - 1) as f32).powi(2);
                    let db = match bin {
                        27 => -54.0,
                        64 => -31.0,
                        104 => -64.0,
                        90.. => -86.0,
                        _ => -40.0,
                    };
                    [db, t, 1.0, 1.0]
                })
                .collect();
            let crop = |db: f32| ((db + 60.0) / 50.0).clamp(0.0, 1.0);
            let bins: Vec<[f32; 4]> = source
                .iter()
                .map(|point| [crop(point[0]), 0.0, 0.0, 0.0])
                .chain(source.iter().copied())
                .collect();
            let spectrum = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&bins),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let buffer = |size, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let size = bin_count as u64 * 16;
            let uniform = buffer(
                std::mem::size_of::<AnalysisParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let display = buffer(
                size,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let readback = buffer(
                size * 2,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
            let auxiliary = buffer(
                u64::from(MAX_BIN_COUNT) * 64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let unused_read = storage_buffer(&device, "unused input", 4);
            let unused_write = storage_buffer(&device, "unused scratch", 4);
            let group = create_compute_channel_bind_group(
                &device,
                &layout,
                "contrast test",
                &unused_read,
                [
                    &spectrum,
                    &uniform,
                    &unused_write,
                    &unused_write,
                    &unused_write,
                    &unused_write,
                    &display,
                    &auxiliary,
                ],
            );
            for (mode, width, multiplier) in [
                (RenderMode::Flat, 3.0, 2.5),
                (RenderMode::Flat, 3.0, 1.0),
                (RenderMode::Spiral, 24.0, 2.25),
                (RenderMode::Surface3d, 12.0, 1.0),
            ] {
                settings.render_mode = mode;
                if mode == RenderMode::Flat {
                    settings.flat_spectral_contrast = multiplier;
                }
                let params = analysis_params(
                    &settings,
                    [48_000.0, 0.0, 0.0],
                    bin_count,
                    true,
                    ([0; 5], true),
                    [0.0; 4],
                    PhysicalSize::new(640, 480),
                );
                queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(bin_count.div_ceil(64), 1, 1);
                }
                encoder.copy_buffer_to_buffer(&display, 0, &readback, 0, size);
                let lighting_offset = u64::from(MAX_BIN_COUNT) * 3 * 16;
                encoder.copy_buffer_to_buffer(&auxiliary, lighting_offset, &readback, size, size);
                queue.submit([encoder.finish()]);
                let (send, receive) = std::sync::mpsc::channel();
                readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        send.send(result).unwrap();
                    });
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                receive.recv().unwrap().unwrap();
                let mapped = readback.slice(..).get_mapped_range();
                let results: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                let (bars, lighting) = results.split_at(bin_count as usize);
                for (bin, point) in source.iter().enumerate() {
                    let sigma = width / (2.354_82 * 96.0);
                    let (mut weighted, mut weights) = (0.0, 0.0);
                    for (i, sample) in source.iter().enumerate() {
                        let left = (sample[1] + source[i.saturating_sub(1)][1]) * 0.5;
                        let right = (sample[1] + source[(i + 1).min(source.len() - 1)][1]) * 0.5;
                        let extent = (right.min(point[1] + 3.0 * sigma)
                            - left.max(point[1] - 3.0 * sigma))
                        .max(0.0);
                        let distance = (sample[1] - point[1]) / sigma;
                        let weight = extent * (-0.5 * distance * distance).exp();
                        weighted += weight * sample[0];
                        weights += weight;
                    }
                    let contrasted =
                        crop(point[0] + (multiplier - 1.0) * (point[0] - weighted / weights));
                    let raw = crop(point[0]);
                    let (height, brightness_delta) = match mode {
                        RenderMode::Flat => (raw, contrasted - raw),
                        RenderMode::Spiral => (contrasted, 0.0),
                        RenderMode::Surface3d => (raw, 0.0),
                    };
                    assert!(
                        (bars[bin][0] - height).abs() < 0.0001
                            && (bars[bin][2] - height).abs() < 0.0001,
                        "{mode:?}, bar and peak height at bin {bin}, width {width}"
                    );
                    assert!(
                        (lighting[bin][0] - brightness_delta).abs() < 0.0001,
                        "{mode:?}, brightness at bin {bin}, width {width}"
                    );
                }
                if mode == RenderMode::Spiral {
                    assert!(
                        bars[104][0] > 0.0,
                        "height contrast should reveal a peak below the floor"
                    );
                }
                drop(mapped);
                readback.unmap();
            }
        });
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_resonators_stay_flat_at_the_top_of_each_rate_stage() {
        // Resonators up to 10 kHz, so each stage's top edge is a resonator bar.
        let settings = VisualizerSettings {
            hybrid_crossover_hz: 10_000.0,
            hybrid_crossfade_octaves: 0.0,
            ..hybrid_test_settings()
        };
        // Just below the /8, /4 and /2 stage limits at 48 kHz, where each
        // stage's half-band filters are 1 to 2 dB down.
        for limit in [0.041, 0.091, 0.181] {
            let mut tone = on_bar(48_000.0 * limit);
            if tone > 48_000.0 * limit {
                tone = 40.0
                    * (16_000.0_f32 / 40.0).powf((hybrid_test_bar(tone, 800) - 1) as f32 / 799.0);
            }
            let level = gpu_hybrid_tone_heights(&settings, &[tone])[0] * 100.0 - 100.0;
            assert!(
                (level + 6.02).abs() < 0.3,
                "{tone:.0} Hz reads {level:.2} dB"
            );
        }
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_analyzers_validate_with_lazy_buffers() {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap();
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let (compute_layout, render_layout) = analyzer_layouts(&device);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
            let render_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[&render_layout],
                    push_constant_ranges: &[],
                });
            let shader = device.create_shader_module(wgpu::include_wgsl!("analysis.wgsl"));
            let compose = compute_pipeline(
                &device,
                &pipeline_layout,
                &shader,
                "compose",
                "compose_display",
            );
            // Capture follows output changes, so analyzers are rebuilt at each rate.
            for (sample_rate, method) in [44_100, 48_000, 96_000].into_iter().flat_map(|rate| {
                [
                    AnalysisMethod::ResonatorBank,
                    AnalysisMethod::HybridResonatorFft,
                    AnalysisMethod::MultirateFft,
                    AnalysisMethod::MultirateFft5,
                    AnalysisMethod::AuditoryErb,
                    AnalysisMethod::ResonatorCascade,
                ]
                .map(|method| (rate, method))
            }) {
                for multirate in [false, true] {
                    for five_stage in [false, true] {
                        let settings = VisualizerSettings {
                            analysis_method: method,
                            render_mode: RenderMode::Spiral,
                            spiral_spectral_contrast: 2.0,
                            resonator_multirate: multirate,
                            resonator_measurement: if five_stage && multirate {
                                ResonatorMeasurement::PositionVelocityPi2
                            } else if five_stage {
                                ResonatorMeasurement::PositionPi2
                            } else {
                                ResonatorMeasurement::ImageRejected
                            },
                            resonator_five_stage: five_stage,
                            ..VisualizerSettings::default()
                        };
                        let params = analysis_params(
                            &settings,
                            [sample_rate as f32, 0.0, 1.0 / 60.0],
                            16,
                            true,
                            ([0; 5], true),
                            [0.0; 4],
                            PhysicalSize::new(320, 180),
                        );
                        let analyzer = create_analyzer_channel(
                            &device,
                            &compute_layout,
                            &render_layout,
                            &params,
                            history_sample_count(sample_rate),
                            0,
                            1.0,
                            &settings,
                        );
                        assert_eq!(
                            analyzer.fft_magnitude_buffer.size() > 4,
                            method.is_multirate_fft() || method == AnalysisMethod::ResonatorCascade
                        );
                        assert_eq!(
                            analyzer.resonator_half_buffer.size() > 4,
                            multirate
                                && matches!(
                                    method,
                                    AnalysisMethod::ResonatorBank
                                        | AnalysisMethod::HybridResonatorFft
                                )
                        );
                        let pipeline = match method {
                            AnalysisMethod::ResonatorBank | AnalysisMethod::HybridResonatorFft => {
                                build_resonator_pipeline(&device, &pipeline_layout)
                            }
                            AnalysisMethod::AuditoryErb => {
                                build_gammatone_pipeline(&device, &pipeline_layout)
                            }
                            AnalysisMethod::ResonatorCascade => {
                                build_cascade_pipeline(&device, &pipeline_layout)
                            }
                            _ => build_multirate_fft_pipeline(&device, &pipeline_layout),
                        };
                        let hybrid = (method == AnalysisMethod::HybridResonatorFft)
                            .then(|| build_hybrid_fft_pipeline(&device, &pipeline_layout));
                        let mut encoder = device.create_command_encoder(&Default::default());
                        {
                            let mut pass = encoder.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(
                                0,
                                if matches!(
                                    method,
                                    AnalysisMethod::MultirateFft
                                        | AnalysisMethod::MultirateFft5
                                        | AnalysisMethod::ResonatorCascade
                                ) {
                                    &analyzer.fft_compute_bind_group
                                } else {
                                    &analyzer.compute_bind_group
                                },
                                &[],
                            );
                            pass.dispatch_workgroups(1, 1, 1);
                            if let Some(hybrid) = &hybrid {
                                pass.set_pipeline(hybrid);
                                pass.set_bind_group(0, &analyzer.fft_compute_bind_group, &[]);
                                pass.dispatch_workgroups(1, 1, 1);
                            }
                            pass.set_pipeline(&compose);
                            pass.set_bind_group(0, &analyzer.compute_bind_group, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                        queue.submit([encoder.finish()]);
                    }
                }
            }
            let format = wgpu::TextureFormat::Bgra8UnormSrgb;
            let _ = build_prism_pipeline(&device, &render_pipeline_layout, format);
            let _ = build_peak_volume_pipeline(&device, &render_pipeline_layout, format);
            let _ = build_axis_overlay_pipeline(&device, &render_pipeline_layout, format);
            let _ = build_spiral_pipeline(&device, &render_pipeline_layout, format);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let error = device.pop_error_scope().await;
            assert!(error.is_none(), "GPU validation failed: {error:?}");
        });
    }

    #[test]
    fn analyzer_resources_follow_the_capture_sample_rate() {
        let settings = VisualizerSettings::default();
        assert_ne!(
            resource_mode(&settings, 44_100.0),
            resource_mode(&settings, 48_000.0)
        );
        assert_eq!(
            resource_mode(&settings, 48_000.0),
            resource_mode(&settings, 48_000.0)
        );
        assert_eq!(history_sample_count(44_100), HISTORY_SAMPLE_COUNT);
        assert_eq!(history_sample_count(48_000), HISTORY_SAMPLE_COUNT);
        for rate in [8_000, 16_000, 44_100, 48_000, 88_200, 96_000, 192_000] {
            // The full one-second output delay stays available at every rate.
            assert!(history_sample_count(rate) >= SAMPLE_COUNT + rate as usize);
        }
    }

    #[test]
    fn appended_silence_shifts_the_history() {
        let mut history = [1.0, 2.0, 3.0, 4.0];
        append_silence(&mut history, 1);
        assert_eq!(history, [2.0, 3.0, 4.0, 0.0]);
        append_silence(&mut history, 0);
        assert_eq!(history, [2.0, 3.0, 4.0, 0.0]);
        append_silence(&mut history, 10);
        assert_eq!(history, [0.0; 4]);
    }

    #[test]
    fn settings_json_round_trip() {
        let expected = VisualizerSettings::default();
        let json = serde_json::to_string(&expected).unwrap();
        let actual: VisualizerSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(actual, expected);

        let old: VisualizerSettings = serde_json::from_str(r#"{"render_mode":"Surface3d"}"#).unwrap();
        assert_eq!(old.render_mode, RenderMode::Surface3d);
        assert_eq!(old.spiral_ratio, SpiralRatio::Two);
        assert!(!old.spiral_bass_outside);
        assert_eq!(old.spiral_bar_height_percent, 100.0);
        assert_eq!(old.spiral_diameter_percent, None);

        for ratio in SpiralRatio::ALL {
            let settings = VisualizerSettings {
                render_mode: RenderMode::Spiral,
                spiral_ratio: ratio,
                resonator_measurement: ResonatorMeasurement::NinePointCoherent,
                spiral_bass_outside: true,
                spiral_bar_height_percent: 1000.0,
                spiral_diameter_percent: Some([25.0, 50.0, 75.0]),
                ..VisualizerSettings::default()
            };
            let json = serde_json::to_string(&settings).unwrap();
            let restored: VisualizerSettings = serde_json::from_str(&json).unwrap();
            assert_eq!(restored, settings);
            let sanitized = restored.sanitized();
            assert_eq!(sanitized.spiral_bar_height_percent, 1000.0);
            assert_eq!(sanitized.spiral_diameter_percent, Some([25.0, 50.0, 75.0]));
            assert_eq!(sanitized.spiral_render_diameters(48_000.0), [0.75, 0.5, 0.25]);
        }
        let oversized = VisualizerSettings {
            spiral_bar_height_percent: 1500.0,
            spiral_diameter_percent: Some([99.0, 40.0, 15.0]),
            ..VisualizerSettings::default()
        };
        let sanitized = oversized.sanitized();
        assert_eq!(sanitized.spiral_bar_height_percent, 1000.0);
        assert_eq!(sanitized.spiral_diameter_percent, Some([39.0, 40.0, 41.0]));
    }

    #[test]
    fn spiral_bar_top_fade_inherits_the_shared_setting_until_overridden() {
        let saved = r#"{"render_mode":"Spiral","bar_top_fade_percent":25.0}"#;
        let mut settings = serde_json::from_str::<VisualizerSettings>(saved)
            .unwrap()
            .sanitized();
        assert_eq!(settings.spiral_bar_top_fade_percent, None);
        assert_eq!(settings.bar_top_fade(), 0.25);

        settings.spiral_bar_top_fade_percent = Some(0.0);
        let saved = serde_json::to_string(&settings).unwrap();
        let mut settings = serde_json::from_str::<VisualizerSettings>(&saved)
            .unwrap()
            .sanitized();
        assert_eq!(settings.bar_top_fade(), 0.0);
        for mode in [RenderMode::Flat, RenderMode::Surface3d] {
            settings.render_mode = mode;
            assert_eq!(settings.bar_top_fade(), 0.25);
        }

        settings.render_mode = RenderMode::Spiral;
        settings.spiral_bar_top_fade_percent = Some(120.0);
        assert_eq!(settings.sanitized().spiral_bar_top_fade_percent, Some(99.0));
    }

    fn assert_color_near(actual: [f32; 3], expected: [f32; 3], tolerance: f32, at: f32) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= tolerance,
                "at {at}: {actual:?} vs {expected:?}"
            );
        }
    }

    #[test]
    fn default_palette_draws_the_original_three_color_gradient() {
        // Settings saved before the palette option keep the original colors.
        let old: VisualizerSettings = serde_json::from_str(r#"{"gain":2.0}"#).unwrap();
        assert_eq!(old.spectrum_palette, SpectrumPalette::Default);
        let stops = shader_palette(&old);
        let (low, middle, high) = ([0.08, 0.40, 1.0], [0.02, 0.95, 0.78], [1.0, 0.20, 0.58]);
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        };
        for step in 0..=200 {
            let t = step as f32 / 200.0;
            let original = mix(
                mix(low, middle, (t * 2.0).min(1.0)),
                high,
                (t * 2.0 - 1.0).max(0.0),
            );
            assert_color_near(
                palette_color(&stops, PaletteBlend::Rgb, t),
                original,
                1e-6,
                t,
            );
        }
        // Custom starts from the same stops, within 8-bit sRGB rounding.
        let custom = VisualizerSettings {
            spectrum_palette: SpectrumPalette::Custom,
            ..old
        };
        for (custom, default) in shader_palette(&custom)
            .iter()
            .flatten()
            .zip(stops.iter().flatten())
        {
            assert!((custom - default).abs() < 0.005, "{custom} vs {default}");
        }
        for palette in SpectrumPalette::ALL {
            assert_eq!(
                palette.preset_stops().is_none(),
                palette == SpectrumPalette::Custom
            );
        }
    }

    #[test]
    fn three_color_custom_palettes_migrate_to_stops() {
        let saved = r#"{"spectrum_palette":"Custom",
            "custom_palette_srgb":[[255,0,0],[157,217,153],[0,209,255]]}"#;
        let settings = serde_json::from_str::<VisualizerSettings>(saved)
            .unwrap()
            .sanitized();
        assert_eq!(settings.spectrum_palette, SpectrumPalette::Custom);
        assert_eq!(settings.custom_palette_srgb, None);
        let stops = settings.custom_palette;
        assert_eq!(
            stops.map(|stop| stop.position_percent),
            [0.0, 25.0, 50.0, 75.0, 100.0]
        );
        assert_eq!(
            [stops[0].srgb, stops[2].srgb, stops[4].srgb],
            [[255, 0, 0], [157, 217, 153], [0, 209, 255]]
        );
        let json = serde_json::to_value(&settings).unwrap();
        assert!(json.get("custom_palette_srgb").is_none());
        assert_eq!(
            json["custom_palette"][2]["srgb"],
            serde_json::json!([157, 217, 153])
        );
        assert_eq!(json["custom_palette"][2]["position_percent"], 50.0);
        let reloaded: VisualizerSettings = serde_json::from_value(json).unwrap();
        assert_eq!(reloaded.sanitized(), settings);
    }

    #[test]
    fn custom_stops_blend_in_position_order() {
        let stop = |srgb, position_percent| ColorStop {
            srgb,
            position_percent,
        };
        let (red, green, blue, white) = ([255, 0, 0], [0, 255, 0], [0, 0, 255], [255; 3]);
        let settings = VisualizerSettings {
            spectrum_palette: SpectrumPalette::Custom,
            // Out of order; green and white share 50 % for a hard edge, and
            // the two blue stops at 0 % hold blue at the low end.
            custom_palette: [
                stop(red, 100.0),
                stop(green, 50.0),
                stop(blue, 0.0),
                stop(white, 50.0),
                stop(blue, 0.0),
            ],
            ..Default::default()
        };
        let stops = shader_palette(&settings);
        assert_eq!(
            stops.map(|point| point[3]),
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0]
        );
        for (t, expected) in [
            (0.0, [0.0, 0.0, 1.0]),
            (0.25, [0.0, 0.5, 0.5]),
            (0.4999, [0.0, 0.9998, 0.0002]),
            (0.5, [1.0, 1.0, 1.0]),
            (0.75, [1.0, 0.5, 0.5]),
            (1.0, [1.0, 0.0, 0.0]),
        ] {
            assert_color_near(
                palette_color(&stops, PaletteBlend::Rgb, t),
                expected,
                1e-4,
                t,
            );
        }
        // Colors hold beyond the outermost stops.
        let inset = VisualizerSettings {
            custom_palette: [
                stop(blue, 20.0),
                stop(blue, 20.0),
                stop(green, 50.0),
                stop(red, 80.0),
                stop(red, 80.0),
            ],
            ..settings
        };
        let stops = shader_palette(&inset);
        assert_color_near(
            palette_color(&stops, PaletteBlend::Rgb, 0.1),
            [0.0, 0.0, 1.0],
            0.0,
            0.1,
        );
        assert_color_near(
            palette_color(&stops, PaletteBlend::Rgb, 0.35),
            [0.0, 0.5, 0.5],
            1e-6,
            0.35,
        );
        assert_color_near(
            palette_color(&stops, PaletteBlend::Rgb, 0.9),
            [1.0, 0.0, 0.0],
            0.0,
            0.9,
        );
    }

    #[test]
    fn hsl_blend_follows_the_color_wheel() {
        let stop = |srgb, position_percent| ColorStop {
            srgb,
            position_percent,
        };
        let custom = |stops| VisualizerSettings {
            spectrum_palette: SpectrumPalette::Custom,
            palette_blend: PaletteBlend::Hsl,
            custom_palette: stops,
            ..Default::default()
        };
        let color_at = |settings: &VisualizerSettings, t: f32| {
            palette_color(&shader_palette(settings), settings.palette_blend, t)
        };
        let (red, blue, white) = ([255, 0, 0], [0, 0, 255], [255; 3]);
        // Red to blue passes through full magenta, not dark purple.
        let red_blue = custom([
            stop(red, 0.0),
            stop(red, 0.0),
            stop(red, 0.0),
            stop(blue, 100.0),
            stop(blue, 100.0),
        ]);
        assert_color_near(color_at(&red_blue, 0.0), [1.0, 0.0, 0.0], 1e-6, 0.0);
        assert_color_near(color_at(&red_blue, 0.5), [1.0, 0.0, 1.0], 1e-6, 0.5);
        assert_color_near(color_at(&red_blue, 1.0), [0.0, 0.0, 1.0], 1e-6, 1.0);
        let rgb = VisualizerSettings {
            palette_blend: PaletteBlend::Rgb,
            ..red_blue.clone()
        };
        assert_color_near(color_at(&rgb, 0.5), [0.5, 0.0, 0.5], 1e-6, 0.5);
        // Magenta-pink (330 degrees) to orange (30 degrees) wraps through red,
        // not through green and blue.
        let wrap = custom([
            stop([255, 0, 128], 0.0),
            stop([255, 0, 128], 0.0),
            stop([255, 0, 128], 0.0),
            stop([255, 128, 0], 100.0),
            stop([255, 128, 0], 100.0),
        ]);
        assert_color_near(color_at(&wrap, 0.5), [1.0, 0.0, 0.0], 1e-6, 0.5);
        // Toward white the hue stays red: a light red midway.
        let red_white = custom([
            stop(red, 0.0),
            stop(red, 0.0),
            stop(red, 0.0),
            stop(white, 100.0),
            stop(white, 100.0),
        ]);
        let [r, g, b] = color_at(&red_white, 0.5);
        let expected = [0.875, 0.625, 0.625].map(linear_from_srgb);
        assert_color_near([r, g, b], expected, 1e-6, 0.5);
        // HSL round-trips every preset stop, so stops keep their colors.
        for palette in SpectrumPalette::ALL {
            let Some(stops) = palette.preset_stops() else {
                continue;
            };
            for (color, _) in stops {
                let (hue, saturation, lightness) = hsl_from_srgb(color.map(srgb_from_linear));
                let back = linear_from_hsl([hue.unwrap_or(0.0), saturation, lightness]);
                assert_color_near(back, color, 2e-5, 0.0);
            }
        }
        let json = serde_json::to_value(&red_white).unwrap();
        assert_eq!(json["palette_blend"], "Hsl");
        let old: VisualizerSettings = serde_json::from_str(r#"{"gain":2.0}"#).unwrap();
        assert_eq!(old.palette_blend, PaletteBlend::Rgb);
    }

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn gpu_palette_matches_the_preview() {
        const SAMPLES: usize = 257;
        let source = format!(
            "{}\n{}",
            include_str!("visualizer.wgsl"),
            r#"
@group(0) @binding(20) var<storage, read_write> probe: array<vec4<f32>>;

@compute @workgroup_size(64)
fn probe_palette(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = arrayLength(&probe);
    if (id.x >= count) {
        return;
    }
    probe[id.x] = vec4(palette_color(f32(id.x) / f32(count - 1u)), 1.0);
}
"#
        );
        let stop = |srgb, position_percent| ColorStop {
            srgb,
            position_percent,
        };
        let custom = VisualizerSettings {
            spectrum_palette: SpectrumPalette::Custom,
            // Out of order, with a gray stop, a hard edge at 60 % and a hue
            // wrap through red.
            custom_palette: [
                stop([255, 0, 128], 100.0),
                stop([20, 40, 230], 10.0),
                stop([128, 128, 128], 35.0),
                stop([255, 200, 0], 60.0),
                stop([0, 220, 90], 60.0),
            ],
            ..Default::default()
        };
        let mut cases = Vec::new();
        for blend in [PaletteBlend::Rgb, PaletteBlend::Hsl] {
            for palette in SpectrumPalette::ALL {
                cases.push(VisualizerSettings {
                    spectrum_palette: palette,
                    palette_blend: blend,
                    ..custom.clone()
                });
            }
        }
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("palette probe"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("palette probe"),
                layout: None,
                module: &module,
                entry_point: Some("probe_palette"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let size = (SAMPLES * std::mem::size_of::<[f32; 4]>()) as u64;
            let mut largest_error = 0.0_f32;
            for settings in &cases {
                let channel = RenderChannelParams {
                    palette_blend: settings.palette_blend.shader_value(),
                    palette: shader_palette(settings),
                    ..bytemuck::Zeroable::zeroed()
                };
                let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: std::mem::size_of::<RenderChannelParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&channel));
                let output = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 20,
                            resource: output.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups((SAMPLES as u32).div_ceil(64), 1, 1);
                }
                encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
                queue.submit([encoder.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let mapped = readback.slice(..).get_mapped_range();
                let gpu: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                let segments = shader_palette(settings);
                for (index, [r, g, b, _]) in gpu.iter().copied().enumerate() {
                    let t = index as f32 / (SAMPLES - 1) as f32;
                    let cpu = palette_color(&segments, settings.palette_blend, t);
                    for (gpu, cpu) in [r, g, b].into_iter().zip(cpu) {
                        largest_error = largest_error.max((gpu - cpu).abs());
                    }
                    assert_color_near([r, g, b], cpu, 1e-4, t);
                }
            }
            eprintln!(
                "Palette: {} cases x {SAMPLES} samples; largest GPU-CPU difference {largest_error:.2e}.",
                cases.len()
            );
        });
    }

    #[test]
    fn custom_stop_positions_are_clamped() {
        let mut settings = VisualizerSettings::default();
        settings.custom_palette[0].position_percent = -20.0;
        settings.custom_palette[1].position_percent = f32::NAN;
        settings.custom_palette[4].position_percent = 150.0;
        let positions = settings
            .sanitized()
            .custom_palette
            .map(|stop| stop.position_percent);
        assert_eq!(positions, [0.0, 25.0, 50.0, 75.0, 100.0]);
    }

    #[test]
    fn output_sync_combines_reported_latency_and_signed_adjustment() {
        let mut settings = VisualizerSettings::default();
        assert_eq!(visual_delay_ms(&settings, Some(240.0)), 240.0);
        settings.visualization_delay_ms = -40.0;
        assert_eq!(visual_delay_ms(&settings, Some(240.0)), 200.0);
        assert_eq!(visual_delay_ms(&settings, Some(10.0)), 0.0);
        settings.visualization_delay_ms = 900.0;
        assert_eq!(visual_delay_ms(&settings, Some(240.0)), 1000.0);
        settings.auto_output_sync = false;
        assert_eq!(visual_delay_ms(&settings, Some(240.0)), 900.0);
        settings.auto_output_sync = true;
        assert_eq!(visual_delay_ms(&settings, None), 900.0);
    }

    #[test]
    fn silence_threshold_keeps_quiet_audio_below_every_floor() {
        let mut settings = VisualizerSettings::default();
        let threshold = silence_threshold(&settings);
        // 30 dB below the lowest floor (-62 dB) after the visual gain.
        let threshold_db = 20.0 * (threshold * settings.gain).log10();
        assert!((threshold_db - -92.0).abs() < 0.001, "{threshold_db}");
        assert!(0.0 < threshold, "digital silence must count as silent");
        assert!(0.001 > threshold, "-60 dBFS audio must keep drawing");
        settings.gain = 20.0;
        assert!(silence_threshold(&settings) < threshold);
        settings.low_db_floor = -120.0;
        let deepest_db = 20.0 * (silence_threshold(&settings) * 20.0).log10();
        assert!((deepest_db - -150.0).abs() < 0.001, "{deepest_db}");
    }

    #[test]
    fn auto_gain_persists_its_toggle_and_leaves_existing_profiles_in_manual_mode() {
        let mut settings: VisualizerSettings = serde_json::from_str(r#"{"gain":2.0}"#).unwrap();
        assert!(!settings.auto_gain);
        let manual_threshold = silence_threshold(&settings);
        settings.auto_gain = true;
        let saved = serde_json::to_string(&settings).unwrap();
        let loaded: VisualizerSettings = serde_json::from_str(&saved).unwrap();
        assert!(loaded.auto_gain);
        assert_eq!(loaded.gain, 2.0);
        assert!(silence_threshold(&loaded) < manual_threshold);
    }

    #[test]
    fn idle_settle_time_covers_every_default_decay() {
        let mut settings = VisualizerSettings::default();
        // Peaks: 120 ms hold + momentum (rise and fall) over the 62 dB span at
        // 45 dB/s². Bars: 62 dB at 60 dB per 0.3 s, then a 5000 dB/s² fall.
        let peak_fall = (2.0f32 * 62.0 / 45.0).sqrt();
        let expected =
            0.12 + 2.0 * peak_fall + 62.0 * 0.3 / 60.0 + (2.0f32 * 62.0 / 5000.0).sqrt() + 0.25;
        let settle = idle_settle_seconds(&settings, None);
        assert!((settle - expected).abs() < 0.001, "{settle} vs {expected}");
        assert!((idle_settle_seconds(&settings, Some(200.0)) - settle - 0.2).abs() < 0.001);
        settings.peak_momentum = false;
        let without_momentum = idle_settle_seconds(&settings, None);
        assert!((settle - without_momentum - peak_fall).abs() < 0.001);
        settings.render_mode = RenderMode::Surface3d;
        settings.surface_peak_trail_enabled = true;
        settings.surface_peak_trail_fade_seconds = 5.0;
        assert!(idle_settle_seconds(&settings, None) >= 35.0);
    }

    #[test]
    fn silence_tracker_treats_stopped_capture_as_silence_but_not_callback_gaps() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let threshold = 0.001;
        let mut silence = SilenceTracker::new(start);
        silence.observe(Some(0.5), threshold, at(0));
        // Frames between audio callbacks bring no samples while music plays.
        silence.observe(None, threshold, at(100));
        assert!(silence.since.is_none());
        // Capture delivers nothing at all while no app plays audio.
        silence.observe(None, threshold, at(250));
        assert_eq!(silence.since, Some(at(250)));
        // Staying silent keeps the original start; frames are counted.
        silence.observe(Some(0.0), threshold, at(300));
        silence.count_frame();
        silence.count_frame();
        assert_eq!(silence.since, Some(at(250)));
        assert!(silence.settled(2, 1.0, at(1250)));
        assert!(
            !silence.settled(3, 1.0, at(1250)),
            "needs enough drawn frames"
        );
        assert!(
            !silence.settled(2, 1.0, at(1249)),
            "needs the full settle time"
        );
        // A visible change restarts the settle period and the frame count.
        silence.restart(at(2000));
        assert_eq!((silence.since, silence.frames), (Some(at(2000)), 0));
        // Audio at or above the threshold ends silence immediately.
        silence.observe(Some(threshold), threshold, at(2100));
        assert!(silence.since.is_none());
        silence.restart(at(2200));
        assert!(silence.since.is_none(), "restart must not start silence");
        silence.count_frame();
        assert_eq!(silence.frames, 0);
    }

    #[test]
    fn each_channel_mode_analyzes_its_own_audio() {
        let (mono, left, right) = ([0.5], [1.0], [2.0]);
        let level = |mode, channel| channel_history(mode, channel, &mono, &left, &right)[0];
        assert_eq!(level(ChannelMode::Mono, 0), 0.5);
        assert_eq!(level(ChannelMode::Left, 0), 1.0);
        assert_eq!(level(ChannelMode::Right, 0), 2.0);
        assert_eq!(level(ChannelMode::StereoMirror, 0), 1.0);
        assert_eq!(level(ChannelMode::StereoMirror, 1), 2.0);
    }

    #[test]
    fn settings_saved_before_the_frame_rate_limit_follow_the_display() {
        let settings: VisualizerSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(settings.frame_rate_limit, FrameRateLimit::Display);
        assert_eq!(settings.frame_rate_limit.frames_per_second(), None);
    }

    #[test]
    fn idle_settle_frames_wait_for_surface_history() {
        let mut settings = VisualizerSettings::default();
        assert_eq!(idle_settle_frames(&settings), 2);
        settings.render_mode = RenderMode::Surface3d;
        assert_eq!(idle_settle_frames(&settings), 2);
        settings.surface_history_enabled = true;
        settings.surface_history_rows = 512;
        assert_eq!(idle_settle_frames(&settings), 514);
    }

    #[test]
    fn existing_settings_enable_output_sync_without_losing_manual_delay() {
        let settings: VisualizerSettings =
            serde_json::from_str(r#"{"visualization_delay_ms":150.0}"#).unwrap();
        assert!(settings.auto_output_sync);
        assert_eq!(visual_delay_ms(&settings, Some(100.0)), 250.0);
    }

    #[test]
    fn legacy_hybrid_fft_size_migrates_to_half_rate_stage() {
        let actual: VisualizerSettings =
            serde_json::from_str(r#"{"hybrid_fft_size":1024}"#).unwrap();
        assert_eq!(actual.hybrid_half_fft_size, 1024);
        assert_eq!(actual.hybrid_full_fft_size, 512);
    }

    #[test]
    fn percentage_bar_depth_migrates_to_fixed_pixels() {
        let actual: VisualizerSettings =
            serde_json::from_str(r#"{"bar_width_px":6.0,"surface_bar_depth_percent":200.0}"#)
                .unwrap();
        let actual = actual.sanitized();
        assert_eq!(actual.surface_bar_depth_px, Some(12.0));
    }

    #[test]
    fn musical_note_layout_has_twelve_bars_per_octave() {
        let settings = VisualizerSettings {
            bar_layout: BarLayout::MusicalNotes,
            min_frequency_hz: 130.812_79, // C3
            max_frequency_hz: 261.625_58, // C4, exclusive
            ..VisualizerSettings::default()
        };
        assert_eq!(
            display_bin_count(&settings, PhysicalSize::new(1600, 900), 48_000.0),
            12
        );
    }

    #[test]
    fn spiral_segments_cover_the_frequency_range_without_gaps() {
        for ratio in SpiralRatio::ALL {
            for (bar_layout, axis_focus) in [
                (BarLayout::MusicalNotes, [0.50, 0.50]),
                (BarLayout::FixedPixels, [0.00, 0.00]),
                (BarLayout::FixedPixels, [0.59, 0.50]),
                (BarLayout::FixedPixels, [1.00, 1.00]),
            ] {
                let segments = SpiralLayout {
                    bin_count: 97,
                    frequency_range: [27.5, 7040.0],
                    axis_focus,
                    bar_layout,
                    ratio,
                    segments_per_turn: MIN_SPIRAL_SEGMENTS_PER_TURN,
                }
                .segments();
                assert_eq!(segments.first().unwrap().octaves[0], 0.0);
                assert_eq!(segments.last().unwrap().octaves[1], 8.0);
                for pair in segments.windows(2) {
                    assert_eq!(pair[0].octaves[1], pair[1].octaves[0]);
                    assert!(pair[0].bin <= pair[1].bin);
                }
                for segment in segments {
                    let [start, end] = segment.octaves;
                    assert!(end > start && end - start <= ratio.octaves_per_turn() / 96.0 + 1e-6);
                }
            }
        }
    }

    #[test]
    fn spiral_resolution_follows_its_visible_length() {
        let mut settings = VisualizerSettings {
            render_mode: RenderMode::Spiral,
            bar_width_px: 12.0,
            show_note_ribbon: false,
            ..VisualizerSettings::default()
        };
        let count = |settings: &VisualizerSettings, width, height| {
            display_bin_count(settings, PhysicalSize::new(width, height), 48_000.0)
        };
        let short = count(&settings, 480, 250);
        assert_eq!(count(&settings, 960, 250), short);
        assert!(count(&settings, 480, 400) > short);

        settings.spiral_ratio = SpiralRatio::Eight;
        assert!(count(&settings, 480, 250) < short);
        let automatic = count(&settings, 480, 250);
        settings.spiral_diameter_percent = Some([5.0, 15.0, 35.0]);
        let custom = count(&settings, 480, 250);
        assert!(custom < automatic);
        settings.spiral_bass_outside = true;
        assert_eq!(count(&settings, 480, 250), custom);

        settings.bar_layout = BarLayout::MusicalNotes;
        let notes = count(&settings, 480, 250);
        settings.spiral_ratio = SpiralRatio::Two;
        assert_eq!(count(&settings, 960, 480), notes);

        let large = SpiralViewport::new(PhysicalSize::new(3840, 3840), false);
        let segments = large.segments_per_turn() as f64;
        let chord_error = f64::from(large.radius) * (1.0 - (std::f64::consts::PI / segments).cos());
        assert!(chord_error <= 0.25);
    }

    #[test]
    fn resonator_shader_divides_out_the_cpu_half_rate_taps() {
        let source = include_str!("resonator.wgsl");
        let start = source
            .find("const HALF_RATE_TAPS = array<f32, 8>(")
            .unwrap();
        let list = &source[start..];
        let list = &list[list.find(">(").unwrap() + 2..list.find(");").unwrap()];
        let shader: Vec<f32> = list
            .split(',')
            .map(|tap| tap.trim().parse().unwrap())
            .collect();
        let taps = crate::resonator_resampler::HALF_RATE_TAPS;
        let centre = taps.len() / 2;
        assert_eq!(shader.len(), centre + 1);
        for (offset, tap) in shader.iter().enumerate() {
            assert_eq!(*tap, taps[centre + offset], "tap {offset}");
            assert_eq!(*tap, taps[centre - offset], "tap -{offset}");
        }
    }

    #[test]
    fn hybrid_bands_follow_the_crossover_and_crossfade() {
        let mut settings = VisualizerSettings::default();
        let bands = hybrid_bands(&settings, 44_100.0);
        assert_eq!(bands.crossover_hz, 4000.0);
        assert!((bands.crossfade_low_hz - 2828.4).abs() < 0.1);
        assert!((bands.crossfade_high_hz - 5656.9).abs() < 0.1);
        assert!((bands.fft_split_hz - 7982.1).abs() < 0.1);

        // Defaults: resonators read noise about 1.5 dB brighter than the /2
        // FFT, and the 512-sample /1 FFT reads it 6 dB brighter than the
        // 1024-sample /2 FFT, which has a quarter of its bandwidth.
        let config = hybrid_match_config(&settings, 44_100.0);
        assert_eq!((config.first_band, config.chained), (0, true));
        assert!(
            (config.noise_offsets_db[0] - 1.45).abs() < 0.2,
            "{config:?}"
        );
        assert!(
            (config.noise_offsets_db[1] + 6.02).abs() < 0.05,
            "{config:?}"
        );
        settings.hybrid_full_fft_size = 2048;
        let config = hybrid_match_config(&settings, 44_100.0);
        assert!(config.noise_offsets_db[1].abs() < 0.05, "{config:?}");

        settings.hybrid_crossfade_octaves = 0.0;
        settings.hybrid_crossover_hz = 10_000.0;
        let bands = hybrid_bands(&settings, 44_100.0);
        assert_eq!(bands.crossfade_low_hz, bands.crossfade_high_hz);
        let config = hybrid_match_config(&settings, 44_100.0);
        assert_eq!((config.first_band, config.chained), (1, false));
        // A crossover above the usable range is held below Nyquist.
        settings.hybrid_crossover_hz = 16_000.0;
        assert_eq!(
            hybrid_bands(&settings, 22_050.0).crossover_hz,
            22_050.0 * 0.45
        );
    }

    #[test]
    fn hybrid_crossover_settings_load_and_clamp() {
        let old = serde_json::from_str::<VisualizerSettings>(r#"{"hybrid_full_fft_size":1024}"#)
            .unwrap()
            .sanitized();
        assert_eq!(old.hybrid_crossover_hz, 4000.0);
        assert_eq!(old.hybrid_crossfade_octaves, 1.0);
        let wild = VisualizerSettings {
            hybrid_crossover_hz: 5.0,
            hybrid_crossfade_octaves: f32::NAN,
            ..VisualizerSettings::default()
        }
        .sanitized();
        assert_eq!(wild.hybrid_crossover_hz, 100.0);
        assert_eq!(wild.hybrid_crossfade_octaves, 1.0);
    }

    #[test]
    fn wgsl_shaders_parse() {
        for (name, source) in [
            ("analysis.wgsl", include_str!("analysis.wgsl")),
            ("resonator.wgsl", include_str!("resonator.wgsl")),
            ("gammatone.wgsl", include_str!("gammatone.wgsl")),
            ("multirate_fft.wgsl", include_str!("multirate_fft.wgsl")),
            ("visualizer.wgsl", include_str!("visualizer.wgsl")),
            ("composite.wgsl", include_str!("composite.wgsl")),
            ("peak_feedback.wgsl", include_str!("peak_feedback.wgsl")),
            ("note_activity.wgsl", include_str!("note_activity.wgsl")),
            ("note_ribbon.wgsl", include_str!("note_ribbon.wgsl")),
        ] {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name} failed to parse: {error}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name} failed validation: {error}"));
        }
    }
}

#[cfg(test)]
#[path = "resonator_measurement_tests.rs"]
mod resonator_measurement_tests;

#[cfg(test)]
#[path = "gpu_performance_tests.rs"]
mod gpu_performance_tests;
