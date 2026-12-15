//! Route each live preview to one surface. The recording thread only reads
//! the route and posts a bounded suffix. Rune owns the text and its motion.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "macos")]
use super::{Frame, blood, dot_scope, hud_placement};
use super::{Hud, HudSender, IndicatorPosition};
use crate::transcription::engine::Partial;

/// Odd generations route previews to this pill. Closing a route invalidates
/// updates still queued for the previous recording.
#[derive(Clone, Default)]
pub(super) struct Route(Arc<AtomicU64>);

impl Route {
    fn generation(&self) -> Option<u64> {
        let n = self.0.load(Ordering::Acquire);
        (n & 1 != 0).then_some(n)
    }

    /// Only the HUD thread changes the route.
    fn set(&self, active: bool) {
        let generation = self.0.load(Ordering::Acquire);
        if (generation & 1 != 0) != active {
            self.0.store(generation.wrapping_add(1), Ordering::Release);
        }
    }
}

pub(super) const PREVIEW_BYTES: usize = 768;

pub(super) fn preview_suffix(stable: &str, tentative: &str) -> String {
    fn tail(s: &str, limit: usize) -> &str {
        &s[s.ceil_char_boundary(s.len().saturating_sub(limit))..]
    }
    // The model supplies any separator, including for languages without spaces.
    let prefix = tail(stable, PREVIEW_BYTES.saturating_sub(tentative.len()));
    [prefix, tail(tentative, PREVIEW_BYTES)].concat()
}

/// The scrolling mask reveals from the right. Keep the existing bidirectional
/// plate for RTL text, clearing a prior left-to-right hypothesis in the pill.
fn inline_text(partial: &Partial) -> Option<String> {
    if crate::rune_ui::live_text::is_right_to_left(&partial.stable, &partial.tentative) {
        return None;
    }
    let text = preview_suffix(&partial.stable, &partial.tentative);
    #[cfg(target_os = "linux")]
    if !super::blood::supports(&text) {
        return None;
    }
    Some(text)
}

impl HudSender {
    pub(crate) fn route_words(&self, partial: &Partial) -> bool {
        let Some(generation) = self.inline.generation() else {
            return false;
        };
        let text = inline_text(partial);
        let handled = text.is_some();
        self.overlay.update_if(move |hud, _| {
            hud.accept_preview(generation, text.as_deref().unwrap_or_default());
            // The active compositor reads the line directly every frame.
            false
        });
        handled
    }
}

fn enabled(position: IndicatorPosition) -> bool {
    // macOS keeps the pill for the bottom edge, where it grows out of the
    // Dock's side. Linux centers the HUD on either edge, so both take it.
    #[cfg(target_os = "macos")]
    let edge = position == IndicatorPosition::Bottom;
    #[cfg(not(target_os = "macos"))]
    let edge = matches!(position, IndicatorPosition::Top | IndicatorPosition::Bottom);
    edge && crate::labs::live_text()
        && !crate::labs::classic_indicator()
        && !crate::labs::liquid_glass_hud()
        && !crate::labs::notch_indicator()
        && !crate::labs::indicator_follows_mouse()
}

#[cfg(target_os = "macos")]
pub(super) fn prewarm(f: &mut Frame<'_, Hud>) {
    // Rune's hidden prewarm precedes the HUD's first real placement.
    if !f.rt.state.model.active() && enabled(crate::app_settings::indicator_position()) {
        let key = f.device_key();
        let hud = &mut f.rt.state;
        hud.pill.prewarm(&mut hud.pill_gpu, key, f.device, f.format);
    }
}

impl Hud {
    pub(super) fn pill_layout(&self) -> bool {
        // Only macOS' Dot scope has a placement (the pill replaces the dots
        // drawn below the notch); Linux always draws its dots in the plate.
        #[cfg(target_os = "macos")]
        let below = self.model.tuning().placement == dot_scope::Placement::Below;
        #[cfg(not(target_os = "macos"))]
        let below = true;
        self.is_shown() && !self.model.is_demo() && below && enabled(self.position)
    }

    /// macOS routes during placement. Linux routes before drawing each frame.
    /// Keep routing through key-up so late words never flash on the plate.
    pub(super) fn route_pill(&mut self) -> bool {
        if !self.pill_layout() {
            if self.inline.generation().is_some() {
                self.reset_pill();
            }
            return false;
        }
        self.inline.set(true);
        true
    }

    pub(super) fn recording_pill(&self) -> bool {
        (self.model.is_holding() || self.model.is_hands_free()) && self.pill_layout()
    }

    pub(super) fn reset_pill(&mut self) {
        self.inline.set(false);
        self.pill.reset();
    }

    pub(super) fn preview_words(&mut self, words: &str) {
        if self.recording_pill() {
            self.pill.set_text(words);
        }
    }

    fn accept_preview(&mut self, generation: u64, words: &str) {
        if self.inline.generation() == Some(generation) {
            self.preview_words(words);
        }
    }

    /// Keep the last preview and the same surface through processing.
    /// Dismissal or a new recording clears it.
    #[cfg(target_os = "macos")]
    pub(super) fn place_pill(&mut self, content: &mut hud_placement::Content, dock: f64) -> f64 {
        if !self.route_pill() {
            return crate::labs::hud_bottom_gap();
        }
        content.plate = (f64::from(blood::MAX_WIDTH), f64::from(blood::HEIGHT));
        if crate::labs::hud_height() {
            return crate::labs::hud_bottom_gap();
        }
        // With no height override, target the clip's 63 pt from the display
        // edge while staying above the Dock and inside the visible frame.
        (63.0 - content.plate.1 / 2.0 - dock).max(hud_placement::BOTTOM_OFFSET)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_settings::LabsSettings;
    #[cfg(target_os = "macos")]
    use crate::rune_hud::WINDOW;
    use crate::rune_hud::{HudEvent, tests::hud};

    #[test]
    fn suffix_preserves_spacing_and_unicode() {
        assert_eq!(preview_suffix("Café", " au lait"), "Café au lait");
        assert_eq!(preview_suffix("今", "日"), "今日");
        let long = "漢".repeat(PREVIEW_BYTES);
        for (stable, tentative) in [(long.as_str(), " now!"), ("old", long.as_str())] {
            let tail = preview_suffix(stable, tentative);
            assert!(tail.len() <= PREVIEW_BYTES && tail.len() >= PREVIEW_BYTES - 2);
            assert!(format!("{stable}{tentative}").ends_with(&tail));
        }
    }

    #[cfg(target_os = "macos")]
    fn content() -> hud_placement::Content {
        hud_placement::Content {
            window: (WINDOW.0.into(), WINDOW.1.into()),
            plate: (296.0, 26.0),
            island_spread: 0.0,
        }
    }

    #[test]
    fn inline_previews_end_without_waiting_and_never_cross_recordings() {
        let _reset = crate::rune_hud::tests::ResetHudLabs;
        crate::labs::apply(&LabsSettings {
            live_text: true,
            ..Default::default()
        });
        let mut state = hud(true);
        state.position = IndicatorPosition::Bottom;
        let route = state.inline.clone();
        assert_eq!(route.generation(), None);
        state.handle(HudEvent::Started);
        state.route_pill();
        let first = route.generation().unwrap();
        assert!(state.recording_pill());
        state.accept_preview(first, "previous");
        assert_eq!(state.pill.line(), "previous");
        for partial in [
            Partial::default(),
            Partial {
                stable: String::new(),
                tentative: "שלום".into(),
            },
        ] {
            let text = inline_text(&partial);
            assert_eq!(text.is_none(), !partial.tentative.is_empty());
            state.accept_preview(first, text.as_deref().unwrap_or_default());
            assert!(state.pill.line().is_empty());
            state.accept_preview(first, "previous");
        }
        state.handle(HudEvent::Holding(true));
        state.route_pill();
        assert_eq!(route.generation(), Some(first));
        state.handle(HudEvent::Finishing);
        state.route_pill();
        assert!(!state.recording_pill());
        assert_eq!(route.generation(), Some(first));
        state.accept_preview(first, "late");
        assert_eq!(state.pill.line(), "previous");
        state.handle(HudEvent::Submitted { job_id: 1 });
        state.handle(HudEvent::Started);
        state.route_pill();
        assert_ne!(route.generation().unwrap(), first);
        state.accept_preview(route.generation().unwrap(), "new");
        state.accept_preview(first, "previous");
        assert_eq!(state.pill.line(), "new");
        state.handle(HudEvent::JobCompleted { job_id: 1 });
        assert!(state.recording_pill());
        state.handle(HudEvent::DemoVoice);
        state.route_pill();
        assert!(!state.recording_pill());
        assert_eq!(route.generation(), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_routes_both_edges_and_clears_on_hide_or_switch() {
        let _reset = crate::rune_hud::tests::ResetHudLabs;
        let mut labs = LabsSettings {
            live_text: true,
            ..Default::default()
        };
        crate::labs::apply(&labs);
        for edge in [IndicatorPosition::Top, IndicatorPosition::Bottom] {
            let mut state = hud(true);
            state.position = edge;
            state.handle(HudEvent::Started);
            assert!(state.route_pill());
            let first = state.inline.generation().unwrap();
            state.accept_preview(first, "Caffè");
            assert_eq!(state.pill.line(), "Caffè");
            state.position = IndicatorPosition::Hidden;
            assert!(!state.route_pill());
            assert_eq!(state.inline.generation(), None);
            assert!(state.pill.line().is_empty());
            state.position = edge;
            assert!(state.route_pill());
            state.accept_preview(first, "stale");
            assert!(state.pill.line().is_empty());
            state.hide();
            assert!(!state.route_pill());
            assert_eq!(state.inline.generation(), None);
        }
        let mut state = hud(true);
        state.handle(HudEvent::Started);
        assert!(state.route_pill());
        labs.classic_indicator = true;
        crate::labs::apply(&labs);
        assert!(!state.route_pill());
        assert_eq!(state.inline.generation(), None);
        crate::labs::apply(&LabsSettings::default());
        assert!(!state.route_pill());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_routes_missing_glyphs_to_the_shaped_plate() {
        let words = |text: &str| {
            inline_text(&Partial {
                tentative: text.into(),
                ..Default::default()
            })
        };
        assert_eq!(
            words("Caffè κόσμος світ").as_deref(),
            Some("Caffè κόσμος світ")
        );
        assert_eq!(words("今日"), None);
        assert_eq!(words("Cafe\u{301}"), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bottom_only_respects_alternate_huds_dock_and_height_override() {
        let _reset = crate::rune_hud::tests::ResetHudLabs;
        let mut labs = LabsSettings {
            live_text: true,
            ..Default::default()
        };
        crate::labs::apply(&labs);
        let mut state = hud(true);
        state.handle(HudEvent::Started);
        assert!(!state.recording_pill());
        state.position = IndicatorPosition::Bottom;
        assert_eq!(state.place_pill(&mut content(), 0.0), 49.0);
        assert_eq!(state.place_pill(&mut content(), 12.0), 37.0);
        assert_eq!(state.place_pill(&mut content(), 70.0), 24.0);
        labs.hud_height = true;
        labs.hud_bottom_gap = 8;
        crate::labs::apply(&labs);
        assert_eq!(state.place_pill(&mut content(), 70.0), 8.0);
        for alternate in [
            LabsSettings {
                classic_indicator: true,
                ..labs.clone()
            },
            LabsSettings {
                liquid_glass_hud: true,
                ..labs.clone()
            },
            LabsSettings {
                notch_indicator: true,
                ..labs.clone()
            },
            LabsSettings {
                indicator_follows_mouse: true,
                ..labs
            },
            LabsSettings::default(),
        ] {
            crate::labs::apply(&alternate);
            assert!(!state.recording_pill());
            state.route_pill();
            assert_eq!(state.inline.generation(), None);
        }
    }
}
