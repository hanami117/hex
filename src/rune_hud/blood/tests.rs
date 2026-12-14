//! Silent 60 Hz replay through the same HUD events, Rune view and compositor
//! as a live capture. Only the source of words and levels is synthetic.
use crate::app_settings::{IndicatorPosition, LabsSettings};
use crate::rune_hud::{
    Hud, HudCompositor, HudPresence, WINDOW, blood_route::preview_suffix, hover_lock,
    hud_placement, tests::hud,
};
use rune::compose::{Compositor, Frame};
use rune::render::{Gpu, OFFSCREEN_FORMAT, Offscreen, Renderer, write_png};

fn place(hud: &mut Hud) {
    let frame = hud_placement::Rect {
        width: 960.,
        height: 540.,
        ..Default::default()
    };
    let screen = hud_placement::Screen {
        frame,
        visible: frame,
        ..Default::default()
    };
    let mut content = hud_placement::Content {
        window: (f64::from(WINDOW.0), f64::from(WINDOW.1)),
        plate: (296., 26.),
        island_spread: 0.,
    };
    let gap = hud.place_pill(&mut content, 0.);
    let placed = hud_placement::place(hud.model.tuning().placement, &screen, content, true, gap);
    assert_eq!(hud_placement::plate_span(&placed, content), (77., 49.));
    assert_eq!(placed.top_left.0 + content.window.0 / 2., 480.);
    hud.layout = placed.layout;
}

fn feed(hud: &mut Hud, n: u32) {
    use crate::dictation::indicator::DictationIndicatorEvent::*;
    let words = match n {
        95 => Some(("", "I found a note")),
        167 => Some(("I found a note", " on my way")),
        198 => Some(("I found a note on my way", " to the café")),
        227 => Some(("I found a note on my way to the café", " today")),
        271 => Some((
            "I found a note on my way to the café today",
            " about the day",
        )),
        304 => Some((
            "I found a note on my way to the café today about the day",
            " the river rose",
        )),
        344 => Some((
            "I found a note on my way to the café today about the day",
            " the river froze",
        )),
        402 => Some(("New", " recording")),
        _ => None,
    };
    match n {
        0 | 399 | 401 | 404 => {
            // A headless overlay has no window handle to show it.
            hud.set_presence(HudPresence::shown());
            hud.handle(Started);
            if n == 0 {
                hud.handle(Holding(true));
            }
        }
        395 => {
            hud.handle(Holding(false));
            hud.handle(Finishing);
        }
        396 => hud.handle(Submitted { job_id: 1 }),
        397 => hud.handle(Processing { job_id: 1 }),
        398 => hud.handle(JobCompleted { job_id: 1 }),
        400 => hud.handle(Cancelled),
        403 => hud.handle(Submitted { job_id: 2 }),
        405 => hud.handle(JobCompleted { job_id: 2 }),
        407 => hud.handle(Failed { message: None }),
        _ => {}
    }
    if hud.is_shown() {
        place(hud);
    }
    if let Some((stable, tentative)) = words {
        hud.preview_words(&preview_suffix(stable, tentative));
    }
    if n < 395 {
        let average = match n {
            10..=85 | 127..=225 | 249..=347 => 0.04 + 0.02 * (n as f32 * 0.36).sin(),
            _ => 0.0,
        };
        hud.handle(Meter {
            average,
            peak: 2.0 * average,
        });
    }
}

#[test]
fn live_pill_scene() {
    let out = std::env::var_os("HEX_BLOOD_FRAMES").map(std::path::PathBuf::from);
    if let Some(dir) = &out {
        assert!(
            dir.canonicalize()
                .unwrap()
                .starts_with(env!("CARGO_MANIFEST_DIR"))
        );
    }
    let Ok(gpu) = Gpu::try_new(Gpu::instance(), None) else {
        assert!(out.is_none(), "capturing the pill requires a GPU");
        return;
    };
    crate::labs::apply(&LabsSettings {
        live_text: true,
        ..Default::default()
    });
    crate::rune_hud::dot_scope::set_lab(Default::default());
    let mut state = hud(true);
    state.position = IndicatorPosition::Bottom;
    let mut compositor = HudCompositor {
        gpu: None,
        animating: state.animating.clone(),
    };
    let mut rt = rune::Runtime::new(state, hover_lock::view, WINDOW, rune::Env::new(true, 2.0));
    rt.set_transparent(true);
    let mut ui = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let (w, h) = ((WINDOW.0 * 2.0) as u32, (WINDOW.1 * 2.0) as u32);
    let target = Offscreen::new(&gpu.device, w, h);
    for n in 0..=407 {
        if n == 401 {
            rt.set_system_reduced_motion(true);
        }
        rt.update(|hud, _| feed(hud, n));
        rt.frame(1.0 / 60.0);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        compositor.render(&mut Frame {
            device: &gpu.device,
            queue: &gpu.queue,
            encoder: &mut encoder,
            target: &target.view,
            format: OFFSCREEN_FORMAT,
            size: (w, h),
            dt: 1.0 / 60.0,
            update_ms: 0.0,
            rt: &mut rt,
            ui: &mut ui,
        });
        let inspect = out.is_some() || matches!(n, 0 | 94 | 155 | 391 | 395..=407);
        if inspect {
            target.copy(&mut encoder);
        }
        gpu.queue.submit([encoder.finish()]);
        if !inspect {
            continue;
        }
        let pixels = target.read(&gpu.device);
        if let Some(dir) = &out {
            write_png(&dir.join(format!("{n:04}.png")), w, h, &pixels).unwrap();
        }
        let (rgba, _) = pixels.as_chunks::<4>();
        let body = rgba.iter().filter(|p| p[3] > 96).count();
        let ink = rgba.iter().filter(|p| p[1] > 90).count();
        let status = rt.state.model.status();
        match n {
            0 | 94 | 399 | 401 | 404..=406 => {
                assert_eq!(status, Some("Recording"));
                assert!(rt.state.pill.line().is_empty(), "stale words on frame {n}");
                assert!(
                    (4400..5000).contains(&body) && ink > 50,
                    "expected the compact meter at {n}, got {body} pixels, {ink} lit"
                );
            }
            155 | 402 => assert!(
                ink > 120 && (4000..19000).contains(&body),
                "short phrase at {n}"
            ),
            391 => assert!(ink > 700 && (33000..36000).contains(&body), "overflow"),
            395..=397 | 403 => {
                assert_eq!(status, Some("Transcribing"));
                assert!(ink > 120 && !rt.state.pill.line().is_empty());
                if n != 403 {
                    assert!((33000..36000).contains(&body), "lost the full pill at {n}");
                }
            }
            398 | 400 => assert!(status.is_none() && body == 0 && !rt.state.model.active()),
            407 => assert_eq!(status, Some("Failed")),
            _ => {}
        }
    }
    crate::labs::apply(&LabsSettings::default());
}
