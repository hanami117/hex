//! One click-through recording surface. AppKit shapes a changed partial once.
//! The compositor reveals and scrolls that mask without queueing characters,
//! touching the recognizer, or asking AppKit to relayout every frame.

use super::{DotFrame, Frame, Hud, Layout, Target, bytes, clear_pass};
use rune::compose::DeviceKey;

pub(super) const HEIGHT: f32 = 28.0;
const MIN_WIDTH: f32 = 48.0;
#[cfg(target_os = "macos")]
pub(super) const MAX_WIDTH: f32 = 315.0;
/// Inside Linux's 304 pt HUD window (`WINDOW`), with room for the glow.
#[cfg(not(target_os = "macos"))]
pub(super) const MAX_WIDTH: f32 = 280.0;
const PADDING: f32 = 26.0;
const MASK: wgpu::Extent3d = wgpu::Extent3d {
    width: 1024,
    height: 64,
    depth_or_array_layers: 1,
};
const DENSITY: f32 = 2.0;
const END: f32 = MASK.width as f32 / DENSITY - 4.0;
// The texture must always hold the visible text plus the incoming run.
const MAX_PENDING: f32 = 152.0;
const _: () = assert!(END > MAX_WIDTH + MAX_PENDING);

#[derive(Default)]
pub(super) struct Pill {
    gpu: Option<Gpu>,
    line: String,
    painted: String,
    dirty: bool,
    motion: Motion,
}

#[derive(Default)]
struct Motion {
    clock: f32,
    level: f32,
    advance: f32,
    pending: f32,
    velocity: f32,
    speed_limit: f32,
    rest: f32,
}

impl Motion {
    fn change(&mut self, advance: f32, removed: f32) {
        // Preserve the position of the retained text, including when a bounded
        // partial drops characters from the beginning. A revised or shortened
        // ending supersedes any motion that would reveal obsolete words.
        let delta = advance + removed - self.advance;
        self.pending = (self.pending + delta).clamp(0.0, MAX_PENDING.min(advance));
        // The pill opens in a short burst. Once open, words travel at a
        // reading pace, accelerating only to catch up with a large batch.
        self.speed_limit = if self.advance == 0.0 {
            270.0
        } else {
            (self.pending * 1.9).max(145.0)
        };
        self.advance = advance;
        if self.pending == 0.0 {
            self.velocity = 0.0;
        }
        self.rest = 0.0;
    }

    fn step(&mut self, dt: f32, level: f32, reduce: bool) {
        if reduce {
            self.pending = 0.0;
            self.velocity = 0.0;
            self.level = 0.35;
            self.rest = 1.0;
            return;
        }
        let dt = dt.clamp(0.0, 0.1);
        self.clock += dt;
        // The meter already smooths the attack. Let the light linger briefly
        // through the gaps between syllables, independently of text updates.
        self.level = (level * 1.9)
            .clamp(0.0, 1.0)
            .max(self.level * (-dt / 0.19).exp());
        if self.pending == 0.0 {
            self.rest += dt;
            return;
        }
        let speed = (self.pending * 6.8).min(self.speed_limit);
        self.velocity += (speed - self.velocity) * (1.0 - (-dt / 0.055).exp());
        self.pending -= self.velocity * dt;
        if self.pending < 0.15 {
            self.pending = 0.0;
            self.velocity = 0.0;
        }
    }

    fn width(&self) -> f32 {
        (self.advance - self.pending + PADDING).clamp(MIN_WIDTH, MAX_WIDTH)
    }
}

pub(super) fn render(f: &mut Frame<'_, Hud>, drawn: &DotFrame, layout: Layout, target: Target) {
    let key = f.device_key();
    let tick = Tick {
        dt: f.dt as f32,
        pose: drawn.pose,
        reduce: f.rt.reduced_motion(),
        layout,
        target,
    };
    let pill = &mut f.rt.state.pill;
    pill.prewarm(key, f.device, f.format);
    pill.draw(f.queue, f.encoder, f.target, tick);
}

struct Tick {
    dt: f32,
    pose: super::dot_scope::Pose,
    reduce: bool,
    layout: Layout,
    target: Target,
}

impl Pill {
    #[cfg(test)]
    pub(super) fn line(&self) -> &str {
        &self.line
    }

    pub(super) fn reset(&mut self) {
        self.line.clear();
        self.painted.clear();
        self.dirty = false;
        self.motion = Motion::default();
    }

    pub(super) fn set_text(&mut self, text: &str) {
        // Never retain an entire long recording. Keep the newest suffix even
        // if one update spans more words than the pill can show.
        let text = &text[text
            .ceil_char_boundary(text.len().saturating_sub(super::blood_route::PREVIEW_BYTES))..];
        let text = text.trim();
        if self.line == text {
            return;
        }
        if text.is_empty() {
            self.reset();
            return;
        }
        self.line.clear();
        self.line.extend(
            text.chars()
                .map(|c| if c.is_whitespace() { ' ' } else { c }),
        );
        self.dirty = true;
    }

    pub(super) fn prewarm(
        &mut self,
        key: DeviceKey,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) {
        if self
            .gpu
            .as_ref()
            .is_none_or(|gpu| gpu.key != key || gpu.format != format)
        {
            self.gpu = Some(Gpu::new(key, device, format));
            self.dirty = !self.line.is_empty();
        }
    }

    fn draw(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        tick: Tick,
    ) {
        let gpu = self.gpu.as_mut().expect("pill prepared for this device");
        if self.dirty {
            self.dirty = false;
            let prefix = removed_prefix(&self.painted, &self.line);
            if let Some((advance, removed)) = upload(queue, &gpu.mask, &self.line, prefix) {
                self.motion.change(advance, removed);
                self.painted.clone_from(&self.line);
            } else {
                // Never reuse a previous recording's glyphs on allocation failure.
                self.motion = Motion::default();
                self.painted.clear();
            }
        }
        let motion = &mut self.motion;
        motion.step(tick.dt, tick.pose.level, tick.reduce);
        let [_, _, width, height] = tick.target.viewport;
        let [cx, cy] = tick.layout.center;
        let scale = tick.target.scale;
        let failed = tick.pose.fail > 0.5;
        let uniforms = [
            [
                width * 0.5 + cx * scale,
                height * 0.5 + cy * scale,
                scale * tick.layout.fit,
                if failed { MIN_WIDTH } else { motion.width() },
            ],
            [motion.level, motion.clock, tick.pose.cool, tick.pose.fail],
            [
                motion.advance,
                motion.pending,
                motion.rest,
                f32::from(tick.reduce),
            ],
            [DENSITY, END, HEIGHT * 0.5, PADDING * 0.5],
        ];
        queue.write_buffer(&gpu.uniform, 0, bytes(&uniforms));
        let mut pass = clear_pass(encoder, view);
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, &gpu.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Once the bounded suffix rolls forward its overall width barely changes.
/// Measure its discarded prefix so the remaining letters still slide left.
fn removed_prefix<'a>(before: &'a str, after: &str) -> &'a str {
    let min_overlap = 32;
    if before.len() < min_overlap || after.len() < min_overlap || after.starts_with(before) {
        return "";
    }
    let key = &after[..after.ceil_char_boundary(min_overlap)];
    before.find(key).map_or("", |start| &before[..start])
}

/// Right-align the newest end of one line in a fixed mask, letting AppKit
/// handle kerning, script shaping and fallback fonts. The shader scrolls the
/// mask, so even a subpixel-wide motion needs no new texture.
#[cfg(target_os = "macos")]
fn upload(
    queue: &wgpu::Queue,
    mask: &wgpu::Texture,
    text: &str,
    prefix: &str,
) -> Option<(f32, f32)> {
    use objc2::{AnyThread, runtime::AnyObject};
    use objc2_app_kit::{
        NSBitmapImageRep, NSDeviceRGBColorSpace, NSFont, NSFontAttributeName, NSGraphicsContext,
        NSKernAttributeName, NSStringDrawing,
    };
    use objc2_foundation::{NSDictionary, NSNumber, NSPoint, NSString};

    let stride = MASK.width * 4;
    let len = (stride * MASK.height) as usize;
    // The 2× mask keeps matching letter widths as the pill moves between
    // displays. One third of a pixel of tracking leaves room for refraction.
    let font = NSFont::systemFontOfSize(24.0);
    let tracking = NSNumber::numberWithDouble(0.36);
    let line = NSString::from_str(text);
    // SAFETY: The attribute keys correspond to NSFont and NSNumber, respectively.
    let attrs = NSDictionary::<NSString, AnyObject>::from_slices(
        &unsafe { [NSFontAttributeName, NSKernAttributeName] },
        &[&font, &tracking],
    );
    // SAFETY: Both strings are measured with the same typed font attribute.
    let size = unsafe { line.sizeWithAttributes(Some(&attrs)) };
    let removed = if prefix.is_empty() {
        0.0
    } else {
        unsafe { NSString::from_str(prefix).sizeWithAttributes(Some(&attrs)) }.width
    };
    // SAFETY: Null planes ask AppKit to own the bitmap for the lifetime of the
    // graphics context, including any references in the autorelease pool.
    let rep = unsafe {
        NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
            NSBitmapImageRep::alloc(), std::ptr::null_mut(), MASK.width as isize,
            MASK.height as isize, 8, 4, true, false, NSDeviceRGBColorSpace, stride as isize, 32,
        )?
    };
    let data = std::ptr::NonNull::new(rep.bitmapData())?;
    if rep.bytesPerRow() != stride as isize {
        return None;
    }
    // SAFETY: One four-channel 8-bit plane of exactly stride × height bytes.
    unsafe { data.as_ptr().write_bytes(0, len) };
    let context = NSGraphicsContext::graphicsContextWithBitmapImageRep(&rep)?;
    let origin = NSPoint::new(
        (f64::from(END * DENSITY) - size.width).round(),
        ((f64::from(MASK.height) - size.height) * 0.5).round(),
    );
    NSGraphicsContext::saveGraphicsState_class();
    NSGraphicsContext::setCurrentContext(Some(&context));
    // SAFETY: Same font dictionary as the measurement above.
    unsafe { line.drawAtPoint_withAttributes(origin, Some(&attrs)) };
    NSGraphicsContext::restoreGraphicsState_class();
    drop(context);
    // SAFETY: The bitmap is initialized and retained by rep through the upload.
    // No graphics context is drawing to it after restoring the previous one.
    let pixels = unsafe { std::slice::from_raw_parts(data.as_ptr(), len) };
    queue.write_texture(
        mask.as_image_copy(),
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: None,
        },
        MASK,
    );
    Some((
        size.width.round() as f32 / DENSITY,
        removed.round() as f32 / DENSITY,
    ))
}

/// Linux has no AppKit: rasterize the line with fontconfig's sans-serif face
/// through ab_glyph, into the same right-aligned mask and with AppKit's
/// metrics (a 24 px em on the 2× mask, 0.36 px of tracking per character).
/// Kerning comes from the font's `kern` table; there is no complex-script
/// shaping or font fallback, so a glyph the face lacks draws as its notdef.
#[cfg(target_os = "linux")]
fn upload(
    queue: &wgpu::Queue,
    mask: &wgpu::Texture,
    text: &str,
    prefix: &str,
) -> Option<(f32, f32)> {
    use ab_glyph::{Font, ScaleFont, point};

    const TRACKING: f32 = 0.36;
    let font = linux_font::face()?;
    let scale = ab_glyph::PxScale::from(24.0 * font.height_unscaled() / font.units_per_em()?);
    let scaled = font.as_scaled(scale);
    let measure = |s: &str| {
        let mut width = 0.0;
        let mut previous = None;
        for c in s.chars() {
            let id = scaled.glyph_id(c);
            if let Some(previous) = previous {
                width += scaled.kern(previous, id);
            }
            width += scaled.h_advance(id) + TRACKING;
            previous = Some(id);
        }
        width
    };
    let width = measure(text);
    let removed = if prefix.is_empty() {
        0.0
    } else {
        measure(prefix)
    };

    let stride = (MASK.width * 4) as usize;
    let (columns, rows) = (MASK.width as i32, MASK.height as i32);
    let mut pixels = vec![0u8; stride * MASK.height as usize];
    // AppKit centers the line's box (ascent to descent plus leading) in the mask.
    let line_height = scaled.ascent() - scaled.descent() + scaled.line_gap();
    let baseline = ((MASK.height as f32 - line_height) * 0.5).round() + scaled.ascent();
    let mut x = (END * DENSITY - width).round();
    let mut previous = None;
    for c in text.chars() {
        let id = scaled.glyph_id(c);
        if let Some(previous) = previous {
            x += scaled.kern(previous, id);
        }
        let glyph = id.with_scale_and_position(scale, point(x, baseline));
        if let Some(outline) = font.outline_glyph(glyph) {
            let bounds = outline.px_bounds();
            outline.draw(|gx, gy, coverage| {
                let px = bounds.min.x as i32 + gx as i32;
                let py = bounds.min.y as i32 + gy as i32;
                if (0..columns).contains(&px) && (0..rows).contains(&py) {
                    let i = py as usize * stride + px as usize * 4;
                    // The shader reads only alpha; white keeps the texels sane.
                    pixels[i..i + 3].fill(255);
                    let alpha = (coverage.clamp(0.0, 1.0) * 255.0).round() as u8;
                    pixels[i + 3] = pixels[i + 3].max(alpha);
                }
            });
        }
        x += scaled.h_advance(id) + TRACKING;
        previous = Some(id);
    }
    queue.write_texture(
        mask.as_image_copy(),
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride as u32),
            rows_per_image: None,
        },
        MASK,
    );
    Some((width.round() / DENSITY, removed.round() / DENSITY))
}

#[cfg(target_os = "linux")]
mod linux_font {
    use std::sync::OnceLock;

    use ab_glyph::FontVec;

    /// The face that stands in for AppKit's system font: fontconfig's
    /// sans-serif at medium weight, else a common face; loaded once.
    pub(super) fn face() -> Option<&'static FontVec> {
        static FACE: OnceLock<Option<FontVec>> = OnceLock::new();
        FACE.get_or_init(load).as_ref()
    }

    fn load() -> Option<FontVec> {
        let mut candidates = Vec::new();
        if let Some(matched) = crate::desktop::background_process::command("fc-match")
            .args(["-f", "%{file}\n%{index}", "sans-serif:weight=medium"])
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
        {
            let mut lines = matched.lines();
            if let Some(file) = lines.next().filter(|file| !file.is_empty()) {
                let index = lines
                    .next()
                    .and_then(|i| i.trim().parse().ok())
                    .unwrap_or(0);
                candidates.push((file.to_owned(), index));
            }
        }
        for file in [
            "/usr/share/fonts/noto/NotoSans-Medium.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            candidates.push((file.to_owned(), 0));
        }
        let face = candidates.into_iter().find_map(|(file, index)| {
            let data = std::fs::read(&file).ok()?;
            FontVec::try_from_vec_and_index(data, index).ok()
        });
        if face.is_none() {
            tracing::warn!("live dictation pill: no font could be loaded; it shows no words");
        }
        face
    }
}

struct Gpu {
    key: DeviceKey,
    format: wgpu::TextureFormat,
    mask: wgpu::Texture,
    uniform: wgpu::Buffer,
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl Gpu {
    fn new(key: DeviceKey, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let label = Some("live dictation pill");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("blood.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("linear_target", f64::from(format.is_srgb()))],
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let mask = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: MASK,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = mask.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            key,
            format,
            mask,
            uniform,
            pipeline,
            bind,
        }
    }
}

// These drive macOS' window placement and Dot scope tuning.
#[cfg(all(test, target_os = "macos"))]
mod tests;

#[cfg(test)]
mod motion_tests {
    use super::*;

    #[test]
    fn shape_starts_compact_and_lands_without_overshooting() {
        let mut motion = Motion::default();
        assert_eq!(motion.width(), MIN_WIDTH);
        motion.change(80.0, 0.0);
        for frame in 0..60 {
            let previous = motion.width();
            motion.step(1.0 / 60.0, 0.45, false);
            assert!((previous..=106.0).contains(&motion.width()));
            if frame == 15 {
                assert!((80.0..88.0).contains(&motion.width()));
            }
        }
        assert_eq!(motion.width(), 106.0);
        assert_eq!(motion.pending, 0.0);
    }

    #[test]
    fn bounded_suffix_scrolls_even_when_the_line_stays_the_same_width() {
        let before = "Discarded: a stretch of text that stays on the screen";
        let after = "a stretch of text that stays on the screen plus more";
        assert_eq!(removed_prefix(before, after), "Discarded: ");
        let mut motion = Motion::default();
        motion.change(800.0, 0.0);
        assert_eq!(motion.pending, MAX_PENDING);
        motion.step(0.0, 0.0, true);
        motion.change(800.0, 45.0);
        assert_eq!(motion.pending, 45.0);
        for _ in 0..90 {
            motion.step(1.0 / 60.0, 0.0, false);
            assert_eq!(motion.width(), MAX_WIDTH);
        }
        assert_eq!(motion.pending, 0.0);
    }

    #[test]
    fn revisions_and_reduced_motion_cannot_leave_hidden_words_queued() {
        let mut motion = Motion::default();
        motion.change(110.0, 0.0);
        motion.step(0.0, 1.0, true);
        assert_eq!(motion.width(), 136.0);
        assert_eq!(motion.pending, 0.0);
        motion.change(151.0, 0.0);
        motion.change(88.0, 0.0);
        assert_eq!(motion.pending, 0.0);
        assert_eq!(motion.width(), 114.0);
    }
}
