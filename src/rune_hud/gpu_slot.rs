//! Linux and Windows release the HUD's GPU resources while hidden.
#[cfg(target_os = "linux")]
use super::blood;
use super::{
    DotFrame, Frame, Hud, HudCompositor, Layout, PAINTER_IDLE, Painter, Target, paint, painter,
};
use std::sync::{Arc, Mutex};

/// What the HUD draws with, shared so it can be let go of while the HUD is
/// hidden (#1431).
#[derive(Default)]
pub(super) struct GpuSlot {
    #[cfg(target_os = "linux")]
    pill: Option<blood::Gpu>,
    pub(super) painter: Option<(rune::compose::DeviceKey, Painter)>,
    /// Bumped by every frame the painter draws, so a release thread drops it
    /// only when the HUD drew nothing since it started.
    pub(super) generation: u64,
    /// The generation a release thread already waits on.
    releasing: Option<u64>,
}

impl HudCompositor {
    /// Writes and draws the frame's dots; the lock keeps a pending release
    /// from dropping either painter mid-frame.
    pub(super) fn draw(
        &self,
        f: &mut Frame<'_, Hud>,
        drawn: &DotFrame,
        layout: Layout,
        target: Target,
    ) {
        let mut gpu = self.gpu.lock().unwrap_or_else(|error| error.into_inner());
        gpu.generation = gpu.generation.wrapping_add(1);
        #[cfg(target_os = "linux")]
        if f.rt.state.route_pill() {
            blood::render(f, drawn, layout, target, &mut gpu.pill);
            return;
        }
        let painter = painter(&mut gpu.painter, f);
        paint(painter, f, drawn, layout, target);
    }
}

/// Lets go of the painter, and with its buffers, bind group and pipeline the
/// GPU device they hold (#1431): Windows and Linux keep it for `PAINTER_IDLE`
/// hidden, so the device frees once Rune's parked device also goes and a burst
/// of dictations within that time reuses one painter. Both the compositor when
/// the HUD stops drawing and a hide Rune never draws again call it.
pub(super) fn release_painter(gpu: &Arc<Mutex<GpuSlot>>) {
    let mut slot = gpu.lock().unwrap_or_else(|error| error.into_inner());
    let generation = slot.generation;
    let empty = slot.painter.is_none();
    #[cfg(target_os = "linux")]
    let empty = empty && slot.pill.is_none();
    if empty || slot.releasing == Some(generation) {
        return;
    }
    slot.releasing = Some(generation);
    drop(slot);
    let slot = gpu.clone();
    let _ = std::thread::Builder::new()
        .name("hud-release".into())
        .spawn(move || {
            std::thread::sleep(PAINTER_IDLE);
            let mut slot = slot.lock().unwrap_or_else(|error| error.into_inner());
            slot.release_if_idle(generation);
        });
}

impl GpuSlot {
    fn release_if_idle(&mut self, generation: u64) {
        if self.generation == generation {
            self.painter = None;
            #[cfg(target_os = "linux")]
            {
                self.pill = None;
            }
        }
        if self.releasing == Some(generation) {
            self.releasing = None;
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn linux_live_pill_goldens_and_idle_release() {
    use crate::app_settings::{IndicatorPosition, LabsSettings};
    use crate::rune_hud::{HudEvent, WINDOW, hover_lock, tests::hud};
    use crate::rune_ui::offscreen;
    use rune::compose::Compositor;
    use rune::render::Gpu;

    let Ok(gpu) = Gpu::try_new(Gpu::instance(), None) else {
        assert!(std::env::var_os("HEX_UPDATE_GOLDENS").is_none());
        return;
    };
    crate::labs::apply(&LabsSettings {
        live_text: true,
        ..Default::default()
    });
    let (w, h) = ((WINDOW.0 * 2.0) as u32, (WINDOW.1 * 2.0) as u32);
    let target = offscreen::target(&gpu.device, w, h);
    let mut ui = offscreen::renderer(&gpu.device);
    for (edge, dark, name, text) in [
        (
            IndicatorPosition::Top,
            true,
            "live-pill-short",
            "Un caffè, grazie",
        ),
        (
            IndicatorPosition::Bottom,
            false,
            "live-pill-long",
            "I found a note on my way to the café today about the day the river froze",
        ),
    ] {
        let mut state = hud(true);
        state.position = edge;
        state.handle(HudEvent::Started);
        let mut compositor = HudCompositor {
            gpu: state.gpu.clone(),
            animating: state.animating.clone(),
        };
        let mut rt = rune::Runtime::new(state, hover_lock::view, WINDOW, rune::Env::new(dark, 2.0));
        rt.set_transparent(true);
        rt.set_srgb_blend(true);
        rt.set_system_reduced_motion(true);
        // Draw the meter, then publish words on the route it opened.
        for words in ["", text] {
            rt.update(|hud, _| hud.preview_words(words));
            rt.frame(1.0 / 60.0);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            compositor.render(&mut Frame {
                device: &gpu.device,
                queue: &gpu.queue,
                encoder: &mut encoder,
                target: &target.view,
                format: offscreen::format(),
                size: (w, h),
                dt: 1.0 / 60.0,
                update_ms: 0.0,
                rt: &mut rt,
                ui: &mut ui,
            });
            target.copy(&mut encoder);
            gpu.queue.submit([encoder.finish()]);
            let pixels = target.read(&gpu.device);
            if !words.is_empty() {
                assert_eq!(rt.state.pill.line(), text);
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/golden")
                    .join(format!("{name}.png"));
                offscreen::compare_golden(name, &path, w, h, &pixels).unwrap();
            }
        }
        rt.update(|hud, _| hud.hide());
        let mut slot = compositor.gpu.lock().unwrap();
        let generation = slot.releasing.expect("pill-only hide schedules release");
        assert!(slot.painter.is_none());
        slot.release_if_idle(generation - 1);
        assert!(
            slot.pill.is_some(),
            "a stale timer must leave the pill alone"
        );
        slot.release_if_idle(generation);
        assert!(slot.pill.is_none());
    }
    crate::labs::apply(&LabsSettings::default());
}
