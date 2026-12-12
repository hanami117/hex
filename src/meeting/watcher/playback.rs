//! A playing browser is evidence of playback, never on its own of a call.
use super::{
    BrowserWatch, MeetingCandidate, MeetingDetector, MeetingSource, candidate_from_microphone,
};
use crate::dictation::context::ContextSnapshot;
use crate::labs::{Feature, feature_on};
use crate::meeting::audio_source::{SourceEntry, playing_apps};
use crate::microphone_activity::ActiveMicrophoneApplication;
use std::time::{Duration, Instant};

pub(super) fn enabled(source: MeetingSource) -> bool {
    match source {
        MeetingSource::Media => feature_on(Feature::MediaNotes),
        MeetingSource::LongDictation => feature_on(Feature::LongDictation),
        _ => true,
    }
}

#[derive(Default)]
pub(super) struct Playback {
    last: Option<Instant>,
    entries: Vec<SourceEntry>,
    browser: Option<BrowserWatch>,
    scan: Option<std::thread::JoinHandle<Vec<SourceEntry>>>,
}

impl Playback {
    // Listing sources may wait for an audio server. Keep at most one scan
    // in flight, and never hold up Stop or a microphone detection for it.
    fn refresh(&mut self) {
        if self.scan.as_ref().is_some_and(|scan| scan.is_finished()) {
            self.entries = self.scan.take().unwrap().join().unwrap_or_default();
            self.last = Some(Instant::now());
        }
        if self
            .last
            .is_some_and(|time| time.elapsed() > Duration::from_secs(2))
        {
            self.entries.clear();
        }
        if self.scan.is_none()
            && self
                .last
                .is_none_or(|time| time.elapsed() >= Duration::from_millis(750))
        {
            self.scan = Some(std::thread::spawn(playing_apps));
        }
    }

    pub(super) fn candidate(
        &mut self,
        microphones: &[(i32, String)],
        detector: &mut MeetingDetector,
    ) -> Option<MeetingCandidate> {
        let calls = feature_on(Feature::MutedCalls);
        let media = feature_on(Feature::MediaNotes);
        if !calls && !media {
            return None;
        }
        self.refresh();
        let mut offer = None;
        for entry in &self.entries {
            let app = ActiveMicrophoneApplication {
                pid: 0,
                bundle_id: entry.id.clone(),
                name: entry.name.clone(),
            };
            let id = app.canonical_bundle_id().unwrap_or(&entry.id);
            if detector.is_application_snoozed(id) {
                detector.keep_snooze_alive();
                continue;
            }
            if microphones
                .iter()
                .any(|(_, bundle)| bundle == id || bundle == &entry.id)
            {
                continue;
            }
            let context = if app.is_browser() {
                self.browser
                    .get_or_insert_with(BrowserWatch::live)
                    .recording_context(&app)
            } else {
                ContextSnapshot::default()
            };
            if let Some(call) = muted_call(&app, &context) {
                if calls {
                    return Some(call);
                }
                continue;
            }
            if media && (app.is_browser() || !app.is_supported_meeting_app()) && offer.is_none() {
                offer = Some(media_candidate(entry, &context));
            }
        }
        offer
    }
}

// Require a meeting code or a client route. A generic browser tab, or a
// Teams notification while reading chat, must never start capture.
fn muted_call(
    app: &ActiveMicrophoneApplication,
    context: &ContextSnapshot,
) -> Option<MeetingCandidate> {
    let call = candidate_from_microphone(app, context)?;
    let supported = match call.source {
        MeetingSource::GoogleMeet => call.call.is_some(),
        MeetingSource::Zoom | MeetingSource::FaceTime => true,
        MeetingSource::Teams if app.is_browser() => {
            context.browser_url.as_ref().is_some_and(|url| {
                url.path().starts_with("/l/meetup-join/") || url.path().starts_with("/meet/")
            })
        }
        _ => false,
    };
    supported.then_some(call)
}

fn media_candidate(entry: &SourceEntry, context: &ContextSnapshot) -> MeetingCandidate {
    // Audio is app-wide. Only suggest a tab title on a known playback page.
    // Keep the app as identity so changing tabs cannot repeat the offer.
    let youtube = context.browser_url.as_ref().is_some_and(|url| {
        url.host_str()
            .is_some_and(|host| host == "youtube.com" || host.ends_with(".youtube.com"))
            && (url.path() == "/watch"
                || url.path().starts_with("/shorts/")
                || url.path().starts_with("/live/"))
    });
    let title = context
        .window_title
        .as_deref()
        .map(str::trim)
        .filter(|title| youtube && !title.is_empty())
        .unwrap_or(&entry.name);
    let mut candidate =
        crate::meeting::detection::candidate(MeetingSource::Media, &entry.id, title);
    candidate.application = Some(entry.id.clone());
    candidate.application_name = Some(entry.name.clone());
    candidate.named = true;
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_settings::MeetingPolicy;

    #[test]
    fn a_playing_video_and_a_muted_meet_in_the_same_browser() {
        let app = ActiveMicrophoneApplication {
            pid: 1,
            bundle_id: "com.google.Chrome".into(),
            name: "Google Chrome".into(),
        };
        let mut page = ContextSnapshot {
            application: Some(app.name.clone()),
            browser_url: Some("https://www.youtube.com/watch?v=example".parse().unwrap()),
            window_title: Some("A lecture - YouTube".into()),
            ..Default::default()
        };
        assert!(muted_call(&app, &page).is_none());
        let entry = SourceEntry {
            id: app.bundle_id.clone(),
            name: app.name.clone(),
        };
        let video = media_candidate(&entry, &page);
        assert_eq!(video.offer_title(), "A lecture - YouTube");
        page.browser_url = Some("https://meet.google.com/abc-defg-hij".parse().unwrap());
        let call = muted_call(&app, &page).unwrap();
        assert_eq!(call.source, MeetingSource::GoogleMeet);
        assert_eq!(
            call.policy(&[], MeetingPolicy::AlwaysRecord),
            MeetingPolicy::AlwaysRecord
        );
        assert_ne!(video.key, call.key);
    }

    #[test]
    fn playback_never_inherits_automatic_recording() {
        let candidate = media_candidate(
            &SourceEntry {
                id: "browser".into(),
                name: "Browser".into(),
            },
            &ContextSnapshot::default(),
        );
        assert_eq!(
            candidate.policy(&[], MeetingPolicy::AlwaysRecord),
            MeetingPolicy::Ask
        );
        assert!(!candidate.can_always_record());
        assert!(
            matches!(candidate.recording_start().tracks, crate::meeting::RecordingTracks::Playback {id, ..} if id == "browser")
        );
    }
}
