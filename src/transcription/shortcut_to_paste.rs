//! Isolated macOS tap-to-start, tap-to-stop (`Toggle`) shortcut-to-visible-paste
//! benchmark harness.
//!
//! Runs on the macOS main thread with a disposable, off-screen `NSWindow` +
//! `NSTextView` (`NSApplicationActivationPolicy::Accessory`, zero focus stealing)
//! and a dedicated `NSPasteboard::pasteboardWithUniqueName()` (real `pboard` IPC,
//! zero mutation of the user's `generalPasteboard` or clipboard history).
//!
//! Drives Hex's real pipeline:
//! - AppKit `NSEvent` local monitor receiving posted `FlagsChanged` (Right Option)
//!   -> real `DictationHotkey::process` (`Toggle` mode)
//! - real `DictationAudio` backed by `HEX_AUDIO_FIXTURE` (10 ms paced chunks)
//! - real `DictationCapture::release_tail` + `finish_with_tail` + speech check
//! - real queued `TranscriptionEngine` + `PauseChunks` + `WarmTranscriber`
//! - real `prepare_transcript` + `dictation_profiles().process_cancellable(...)`
//!   (including `clean_up_what_i_say` Core ML tagger) + `with_smart_spacing`
//! - real `capture_clipboard` + `write_clipboard_text(..., true)` + `LOCAL_GAP`
//!   `Cmd+V` AppKit `NSEvent` -> `NSTextView::readSelectionFromPasteboard:` ->
//!   `NSTextViewDelegate::textDidChange:` + layout/display -> `restore_clipboard`.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::io::{BufWriter, Write};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use block2::RcBlock;
use color_eyre::eyre::{Result, eyre};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObjectProtocol, ProtocolObject};
use objc2::{ClassType, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSEvent, NSEventMask,
    NSEventModifierFlags, NSEventType, NSPasteboard, NSTextDelegate, NSTextView,
    NSTextViewDelegate, NSWindow, NSWindowStyleMask,
};
use objc2_foundation::{
    NSActivityOptions, NSDate, NSDefaultRunLoopMode, NSNotification, NSObject, NSPoint,
    NSProcessInfo, NSRect, NSSize, NSString,
};
use serde_json::json;

use crate::app_settings::{AppSettings, OPTION_KEY_MASK, RIGHT_OPTION_MASK};
use crate::audio::CaptureInstant;
use crate::audio::recording_environment::RecordingEnvironmentController;
use crate::dictation::audio::{DictationAudio, FinishTail, ListenerQueues};
use crate::dictation::context::ContextSnapshot;
use crate::dictation::indicator::DictationIndicatorEvent;
use crate::dictation::modes::output::{PreparedTranscript, prepare_transcript};
use crate::dictation::processor::Source;
use crate::dictation::{Finish, POST_RELEASE_TAIL};
use crate::parakeet::TranscriptionTarget;
use crate::paste::{
    ClipboardSnapshot, capture_clipboard, pacing::LOCAL_GAP, restore_clipboard, with_smart_spacing,
    write_clipboard_text,
};
use crate::suppression::{DictationHotkey, HotkeyAction, InputEvent, PendingInputEvents};
use crate::transcription::WarmTranscriber;
use crate::transcription::engine::TranscriptionEngine;

const RIGHT_OPTION_KEY_CODE: u16 = 61;
const COMMAND_KEY_CODE: u16 = 55;
const V_KEY_CODE: u16 = 9;
const RIGHT_OPTION_FLAGS: u64 = OPTION_KEY_MASK | RIGHT_OPTION_MASK;
const SUBTYPE_CLEAR: i16 = 1;
const SUBTYPE_QUIT: i16 = 2;

pub struct Config {
    pub lead_ms: u64,
    pub start_before_speech_ms: u64,
    pub speech_start_ms: u64,
    pub speech_end_ms: u64,
    pub gap_ms: u64,
    pub warmups: usize,
    pub runs: usize,
    pub preload: bool,
    pub release_mic_idle: bool,
}

struct DelegateIvars {
    changed: Rc<Cell<bool>>,
}

define_class!(
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[ivars = DelegateIvars]
    struct TextViewObserver;

    unsafe impl NSObjectProtocol for TextViewObserver {}

    unsafe impl NSTextDelegate for TextViewObserver {
        #[unsafe(method(textDidChange:))]
        fn text_did_change(&self, _notification: &NSNotification) {
            self.ivars().changed.set(true);
        }
    }

    unsafe impl NSTextViewDelegate for TextViewObserver {}
);

impl TextViewObserver {
    fn new(mtm: MainThreadMarker, changed: Rc<Cell<bool>>) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(DelegateIvars { changed });
        unsafe { msg_send![super(this), init] }
    }
}

#[derive(Debug)]
enum MainObservation {
    Start {
        t_start_key: Instant,
        t_start_feedback: Instant,
        start_at: CaptureInstant,
    },
    Stop {
        t_stop_key: Instant,
        stop_at: CaptureInstant,
        tail: FinishTail,
    },
    Pasted {
        t_visible_insert: Instant,
        inserted: String,
        text_did_change: bool,
        restore_ok: bool,
    },
    Cleared,
}

fn elapsed_ms(since: Instant, until: Instant) -> f64 {
    until.saturating_duration_since(since).as_secs_f64() * 1_000.0
}

fn post_flags_event(window_number: isize, key_code: u16, flags: u64) {
    unsafe {
        let ts = NSProcessInfo::processInfo().systemUptime();
        let empty = NSString::from_str("");
        let ev: Option<Retained<NSEvent>> = msg_send![
            NSEvent::class(),
            keyEventWithType: NSEventType::FlagsChanged,
            location: NSPoint::new(0.0, 0.0),
            modifierFlags: NSEventModifierFlags(flags as usize),
            timestamp: ts,
            windowNumber: window_number,
            context: std::ptr::null::<c_void>(),
            characters: &*empty,
            charactersIgnoringModifiers: &*empty,
            isARepeat: false,
            keyCode: key_code
        ];
        if let Some(ev) = ev {
            let app: *mut AnyObject = msg_send![NSApplication::class(), sharedApplication];
            let _: () = msg_send![app, postEvent: &*ev, atStart: false];
        }
    }
}

fn post_key_event(window_number: isize, down: bool, key_code: u16, chars: &str, flags: u64) {
    unsafe {
        let ts = NSProcessInfo::processInfo().systemUptime();
        let s = NSString::from_str(chars);
        let ev_type = if down {
            NSEventType::KeyDown
        } else {
            NSEventType::KeyUp
        };
        let ev: Option<Retained<NSEvent>> = msg_send![
            NSEvent::class(),
            keyEventWithType: ev_type,
            location: NSPoint::new(0.0, 0.0),
            modifierFlags: NSEventModifierFlags(flags as usize),
            timestamp: ts,
            windowNumber: window_number,
            context: std::ptr::null::<c_void>(),
            characters: &*s,
            charactersIgnoringModifiers: &*s,
            isARepeat: false,
            keyCode: key_code
        ];
        if let Some(ev) = ev {
            let app: *mut AnyObject = msg_send![NSApplication::class(), sharedApplication];
            let _: () = msg_send![app, postEvent: &*ev, atStart: false];
        }
    }
}

fn post_app_defined(window_number: isize, subtype: i16) {
    unsafe {
        let ts = NSProcessInfo::processInfo().systemUptime();
        let ev: Option<Retained<NSEvent>> = msg_send![
            NSEvent::class(),
            otherEventWithType: NSEventType::ApplicationDefined,
            location: NSPoint::new(0.0, 0.0),
            modifierFlags: NSEventModifierFlags::empty(),
            timestamp: ts,
            windowNumber: window_number,
            context: std::ptr::null::<c_void>(),
            subtype: subtype,
            data1: 0isize,
            data2: 0isize
        ];
        if let Some(ev) = ev {
            let app: *mut AnyObject = msg_send![NSApplication::class(), sharedApplication];
            let _: () = msg_send![app, postEvent: &*ev, atStart: false];
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn stats(values: &[f64]) -> serde_json::Value {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let median = if s.is_empty() {
        0.0
    } else if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0
    };
    json!({
        "n": s.len(),
        "min_ms": s.first().copied().unwrap_or(0.0),
        "median_ms": median,
        "p95_ms": percentile(&s, 0.95),
        "max_ms": s.last().copied().unwrap_or(0.0),
    })
}

pub fn run(config: Config) -> Result<()> {
    // Hard isolation safety guard: never touch live profile or live microphone.
    let support_dir = std::env::var_os("HEX_APPLICATION_SUPPORT_DIR")
        .ok_or_else(|| eyre!("HEX_APPLICATION_SUPPORT_DIR must be set to an isolated temp dir"))?;
    let support_str = support_dir.to_string_lossy();
    if support_str.contains("/Library/Application Support/hex") {
        return Err(eyre!(
            "refusing to run against live Hex profile: {support_str}"
        ));
    }
    if std::env::var_os("HEX_AUDIO_FIXTURE").is_none() {
        return Err(eyre!("HEX_AUDIO_FIXTURE must be set to a fixture WAV"));
    }

    let mtm = MainThreadMarker::new()
        .ok_or_else(|| eyre!("benchmark-shortcut-to-paste must run on the macOS main thread"))?;

    AppSettings::load()?;
    let (_, selection) = crate::app_settings::transcription_selection();
    let cohere_fast = crate::labs::feature_on(crate::labs::Feature::CohereFast);
    let clean_up_enabled = crate::app_settings::clean_up_what_i_say();
    let toggle_enabled = crate::app_settings::shortcut_toggle();

    // Initialize off-screen disposable AppKit target (never steals focus).
    // Opt out of App Nap identically to real Hex (`suppression/tap.rs:628`).
    let app_nap_activity = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
        NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
        &NSString::from_str("Hex shortcut-to-paste isolated benchmark"),
    );
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    app.finishLaunching();

    let win_rect = NSRect::new(
        NSPoint::new(-20_000.0, -20_000.0),
        NSSize::new(480.0, 240.0),
    );
    let window = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            mtm.alloc::<NSWindow>(),
            win_rect,
            NSWindowStyleMask::Borderless,
            NSBackingStoreType::Buffered,
            false,
        )
    };
    let tv_rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(480.0, 240.0));
    let text_view = NSTextView::initWithFrame(mtm.alloc::<NSTextView>(), tv_rect);
    text_view.setEditable(true);
    text_view.setSelectable(true);
    text_view.setRichText(false);
    let text_changed = Rc::new(Cell::new(false));
    let delegate = TextViewObserver::new(mtm, text_changed.clone());
    text_view.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    window.setContentView(Some(&text_view));
    window.orderBack(None);
    let window_number = window.windowNumber();

    // Dedicated private pasteboard (real pboard IPC, 100% isolated from generalPasteboard).
    let private_pb = NSPasteboard::pasteboardWithUniqueName();
    let pb_name = private_pb.name().to_string();
    write_clipboard_text(&private_pb, "prior clipboard sentinel", false)?;

    let pending_restore: Arc<Mutex<Option<ClipboardSnapshot>>> = Arc::new(Mutex::new(None));
    let (obs_tx, obs_rx) = mpsc::channel::<MainObservation>();
    let (hud_tx, hud_rx) = mpsc::channel::<(DictationIndicatorEvent, Instant)>();

    // Real Hex DictationHotkey in Toggle mode (Right Option).
    let mut hotkey = DictationHotkey::new(
        CaptureInstant::now(),
        crate::app_settings::double_tap_lock(),
        crate::app_settings::dictation_hotkey(),
    );
    hotkey.set_toggle(toggle_enabled);
    hotkey.set_double_tap_only(crate::app_settings::double_tap_only());
    let hotkey = Rc::new(RefCell::new(hotkey));

    // Install real AppKit local NSEvent monitor for FlagsChanged + KeyDown.
    let monitor_hotkey = hotkey.clone();
    let monitor_obs_tx = obs_tx.clone();
    let monitor_hud_tx = hud_tx.clone();
    let monitor_tv = text_view.clone();
    let monitor_pb = private_pb.clone();
    let monitor_changed = text_changed.clone();
    let monitor_restore = pending_restore.clone();

    let block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        let ev = unsafe { event.as_ref() };
        let ev_type = ev.r#type();
        let key_code = ev.keyCode();
        let flags = ev.modifierFlags().0 as u64;

        if ev_type == NSEventType::FlagsChanged && key_code == RIGHT_OPTION_KEY_CODE {
            let now = Instant::now();
            let capture_at = CaptureInstant::now();
            let action = monitor_hotkey
                .borrow_mut()
                .process(InputEvent::Flags(flags), capture_at);
            match action {
                Some(HotkeyAction::Start) => {
                    let _ = monitor_hud_tx.send((DictationIndicatorEvent::Started, Instant::now()));
                    let t_start_feedback = Instant::now();
                    let _ = monitor_obs_tx.send(MainObservation::Start {
                        t_start_key: now,
                        t_start_feedback,
                        start_at: capture_at,
                    });
                }
                Some(HotkeyAction::Finish | HotkeyAction::FinishNow) => {
                    let _ =
                        monitor_hud_tx.send((DictationIndicatorEvent::Finishing, Instant::now()));
                    let _ = monitor_obs_tx.send(MainObservation::Stop {
                        t_stop_key: now,
                        stop_at: capture_at,
                        tail: if action == Some(HotkeyAction::FinishNow) {
                            FinishTail::Immediate
                        } else {
                            FinishTail::After(POST_RELEASE_TAIL)
                        },
                    });
                }
                _ => {}
            }
            return std::ptr::null_mut();
        }

        if ev_type == NSEventType::KeyDown
            && key_code == V_KEY_CODE
            && (flags & (NSEventModifierFlags::Command.0 as u64)) != 0
        {
            monitor_changed.set(false);
            unsafe {
                let _: bool = msg_send![&*monitor_tv, readSelectionFromPasteboard: &*monitor_pb];
                if let (Some(lm), Some(tc)) =
                    (monitor_tv.layoutManager(), monitor_tv.textContainer())
                {
                    lm.ensureLayoutForTextContainer(&tc);
                }
                monitor_tv.displayIfNeeded();
            }
            let inserted = monitor_tv.string().to_string();
            let t_visible_insert = Instant::now();
            let did_change = monitor_changed.get();
            let restore_ok = if let Some(snap) = monitor_restore
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                restore_clipboard(&monitor_pb, &snap).is_ok()
            } else {
                true
            };
            let _ = monitor_obs_tx.send(MainObservation::Pasted {
                t_visible_insert,
                inserted,
                text_did_change: did_change,
                restore_ok,
            });
            return std::ptr::null_mut();
        }

        event.as_ptr()
    });

    let _monitor = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(
            NSEventMask::FlagsChanged | NSEventMask::KeyDown,
            &block,
        )
    };

    // Spawn driver thread that runs real Hex audio, inference, cleanup, and paste pacing.
    let worker_restore = pending_restore.clone();
    let driver_handle = thread::Builder::new()
        .name("stp-driver".into())
        .spawn(move || -> Result<()> {
            let stdout = std::io::stdout();
            let mut out = BufWriter::new(stdout.lock());

            let startup_begin = Instant::now();
            let engine = Arc::new(TranscriptionEngine::start(WarmTranscriber::default())?);
            let model_load_done = Arc::new(AtomicBool::new(false));
            let model_load_ms = Arc::new(Mutex::new(0.0_f64));

            {
                let done = model_load_done.clone();
                let load_ms = model_load_ms.clone();
                engine.run(move |model| {
                    // Match real Hex (`parakeet.rs:299`): user-interactive QoS on inference thread.
                    crate::parakeet::prioritize_inference_thread();
                    let started = Instant::now();
                    match WarmTranscriber::load() {
                        Ok(loaded) => *model = loaded,
                        Err(err) => eprintln!("model load failed: {err}"),
                    }
                    *load_ms.lock().unwrap() = elapsed_ms(started, Instant::now());
                    done.store(true, Ordering::Release);
                })?;
            }
            crate::dictation::cleanup::prepare();

            if config.preload {
                while !model_load_done.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(5));
                }
                // Wait briefly for cleanup tagger background load if enabled.
                if clean_up_enabled {
                    let wait_deadline = Instant::now() + Duration::from_secs(10);
                    while !crate::dictation::cleanup::will_punctuate(true, &selection.language)
                        && Instant::now() < wait_deadline
                    {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
            }
            let preload_wait_ms = elapsed_ms(startup_begin, Instant::now());

            let env_controller = RecordingEnvironmentController::start();
            let worker_pb = NSPasteboard::pasteboardWithName(&NSString::from_str(&pb_name));
            let total_trials = config.warmups + config.runs;

            let mut stop_to_paste_vals = Vec::new();
            let mut start_to_feedback_vals = Vec::new();
            let mut start_to_first_sample_vals = Vec::new();
            let mut start_to_paste_minus_speech_vals = Vec::new();
            let mut audio_finalize_vals = Vec::new();
            let mut speech_check_vals = Vec::new();
            let mut inference_vals = Vec::new();
            let mut cleanup_vals = Vec::new();
            let mut clipboard_vals = Vec::new();
            let mut os_paste_vals = Vec::new();
            let mut exact_matches = 0usize;
            let mut reference_text: Option<String> = None;

            writeln!(
                out,
                "{}",
                json!({
                    "type": "config",
                    "model": selection.model.as_str(),
                    "language": selection.language,
                    "toggle_mode": toggle_enabled,
                    "toggle_stop_immediately": crate::labs::toggle_stop_immediately(),
                    "cohere_fast": cohere_fast,
                    "clean_up_what_i_say": clean_up_enabled,
                    "release_mic_idle": config.release_mic_idle,
                    "preload": config.preload,
                    "preload_wait_ms": preload_wait_ms,
                    "model_load_ms": *model_load_ms.lock().unwrap(),
                    "lead_ms": config.lead_ms,
                    "start_before_speech_ms": config.start_before_speech_ms,
                    "speech_start_ms": config.speech_start_ms,
                    "speech_end_ms": config.speech_end_ms,
                    "gap_ms": config.gap_ms,
                    "warmups": config.warmups,
                    "runs": config.runs,
                    "event_mode": "injected_appkit_nsevent_in_process",
                    "audio_mode": "fixture_10ms_realtime_replay",
                    "clipboard_mode": "private_unique_nspasteboard_real_pboard_ipc",
                })
            )?;
            out.flush()?;

            for trial in 0..total_trials {
                let is_warmup = trial < config.warmups;

                // Clear disposable text field before each trial.
                post_app_defined(window_number, SUBTYPE_CLEAR);
                match obs_rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(MainObservation::Cleared) => {}
                    other => return Err(eyre!("expected Cleared, got {other:?}")),
                }
                while hud_rx.try_recv().is_ok() {}

                // Open fresh real DictationAudio backed by HEX_AUDIO_FIXTURE.
                let opening = Instant::now();
                let dictation_audio = DictationAudio::open(
                    None,
                    0,
                    None,
                    env_controller.clone(),
                    ListenerQueues {
                        pending_input: PendingInputEvents::default(),
                        wake: Default::default(),
                    },
                    config.release_mic_idle,
                    Some(engine.clone()),
                )?;

                // Fixture decoding is synchronous and precedes playback. Starting
                // the clock before open can stop a long WAV mid-word.
                let opened_at = Instant::now();
                if !config.release_mic_idle {
                    // Warm mic: let leading silence establish pre-roll timeline.
                    let start_wait = config
                        .lead_ms
                        .saturating_sub(config.start_before_speech_ms);
                    let target = opened_at + Duration::from_millis(start_wait);
                    if let Some(rem) = target.checked_duration_since(Instant::now()) {
                        thread::sleep(rem);
                    }
                } else {
                    // Cold mic: wait a tiny beat so stream stays closed until start press.
                    thread::sleep(Duration::from_millis(20));
                }

                // 1. Tap-to-start: post real AppKit FlagsChanged Right Option down.
                post_flags_event(window_number, RIGHT_OPTION_KEY_CODE, RIGHT_OPTION_FLAGS);
                let (t_start_key, t_start_feedback, start_at) =
                    match obs_rx.recv_timeout(Duration::from_secs(5))? {
                        MainObservation::Start {
                            t_start_key,
                            t_start_feedback,
                            start_at,
                        } => (t_start_key, t_start_feedback, start_at),
                        other => return Err(eyre!("expected Start observation, got {other:?}")),
                    };

                // Start real capture immediately on HotkeyAction::Start.
                let accepted = dictation_audio.start(start_at)?;
                if !accepted {
                    return Err(eyre!("dictation_audio.start returned false"));
                }
                // Wait for first accepted mic sample after start_at.
                let first_sample_deadline = Instant::now() + Duration::from_secs(5);
                while dictation_audio.captured_through() <= start_at
                    && Instant::now() < first_sample_deadline
                {
                    thread::sleep(Duration::from_millis(1));
                }
                let t_first_audio = Instant::now();

                // Background tasks Hex starts on HotkeyAction::Start:
                crate::dictation::cleanup::prepare();
                let eager_change_count = worker_pb.changeCount();
                let eager_snapshot = capture_clipboard(&worker_pb).ok();

                // Release start tap after 40 ms -> Toggle mode locks hands-free.
                let tap_up_at = t_start_key + Duration::from_millis(40);
                if let Some(rem) = tap_up_at.checked_duration_since(Instant::now()) {
                    thread::sleep(rem);
                }
                post_flags_event(window_number, RIGHT_OPTION_KEY_CODE, 0);

                // Play speech in real time, polling become_intentional every 10 ms
                // just like src/recognition.rs:1015 so PauseChunks streams live.
                let stop_target = if !config.release_mic_idle {
                    opened_at
                        + Duration::from_millis(config.lead_ms + config.speech_end_ms + config.gap_ms)
                } else {
                    t_first_audio
                        + Duration::from_millis(config.lead_ms + config.speech_end_ms + config.gap_ms)
                };
                while Instant::now() < stop_target {
                    let boundary = dictation_audio.captured_through();
                    if boundary > start_at {
                        let _ = dictation_audio.become_intentional(boundary);
                    }
                    let rem = stop_target.saturating_duration_since(Instant::now());
                    thread::sleep(rem.min(Duration::from_millis(10)));
                }

                // 2. Tap-to-stop: post real AppKit FlagsChanged Right Option down.
                post_flags_event(window_number, RIGHT_OPTION_KEY_CODE, RIGHT_OPTION_FLAGS);
                let (t_stop_key, stop_at, tail) = match obs_rx.recv_timeout(Duration::from_secs(5))? {
                    MainObservation::Stop {
                        t_stop_key,
                        stop_at,
                        tail,
                    } => (t_stop_key, stop_at, tail),
                    other => return Err(eyre!("expected Stop observation, got {other:?}")),
                };

                // Real Hex finish_hotkey_dictation + finish_with_tail:
                let t_finish_call = Instant::now();
                let _ = dictation_audio.become_intentional(stop_at);
                let clip = match dictation_audio.finish_with_tail(stop_at, tail)? {
                    Finish::Transcribe(clip) => clip,
                    Finish::Discard => return Err(eyre!("clip was discarded on trial {trial}")),
                };
                let t_audio_finalized = Instant::now();
                // Match recognition::output::finish_dictation_with, including
                // the speech check before the job reaches the model.
                if clip.is_near_silent() {
                    return Err(eyre!("clip was silent on trial {trial}"));
                }
                let t_speech_checked = Instant::now();

                // Real Hex queued TranscriptionEngine::finish_with_chunks:
                let audio_ms = clip.duration_ms();
                let mut clip = clip;
                let pause_chunks = clip.take_pause_chunks();
                let samples = clip.into_transcription_samples();
                let sel_clone = selection.clone();
                let offline = Box::new(move |model: &mut WarmTranscriber, samples: Vec<f32>| {
                    let transcriber = model
                        .activate(&sel_clone)
                        .map_err(|error| error.to_string())?;
                    transcriber
                        .transcribe_dictation(samples)
                        .map_err(|error| error.to_string())
                });
                let transcribed = engine
                    .finish_with_chunks(None, pause_chunks, samples, offline)
                    .map_err(|_| eyre!("engine unavailable"))?
                    .wait()
                    .map_err(|err| eyre!("transcription failed: {err}"))?;
                let t_inference_done = Instant::now();

                // Real Hex cleanup stage (prepare_transcript + Profiles + CleanupTaggerV3 + smart_spacing):
                let corrected = match prepare_transcript(
                    transcribed.text.clone(),
                    None,
                    TranscriptionTarget::Paste,
                ) {
                    PreparedTranscript::Ready(text) => text,
                    PreparedTranscript::StopPhraseOnly | PreparedTranscript::Empty => String::new(),
                };
                let context = ContextSnapshot {
                    transcription_model: transcribed.model,
                    heard_language: transcribed.language.clone(),
                    ..Default::default()
                };
                let profiles = crate::dictation::config::dictation_profiles();
                let processed = profiles.process_cancellable(
                    &corrected,
                    &selection.language,
                    &context,
                    &AtomicBool::new(false),
                    Source::Dictation,
                );
                let final_text = if crate::labs::smart_spacing() {
                    with_smart_spacing(&processed.text)
                } else {
                    processed.text.clone()
                };
                let t_cleanup_done = Instant::now();

                // Real Hex clipboard preserve + transient write:
                let prev_snap = if worker_pb.changeCount() == eager_change_count {
                    match eager_snapshot {
                        Some(snap) => snap,
                        None => capture_clipboard(&worker_pb)?,
                    }
                } else {
                    capture_clipboard(&worker_pb)?
                };
                *worker_restore.lock().unwrap_or_else(|e| e.into_inner()) = Some(prev_snap);
                write_clipboard_text(&worker_pb, &final_text, true)?;
                let t_clipboard_done = Instant::now();

                // Real Hex LOCAL_GAP Cmd+V sequence via AppKit NSEvent:
                let cmd_flag = NSEventModifierFlags::Command.0 as u64;
                post_flags_event(window_number, COMMAND_KEY_CODE, cmd_flag);
                thread::sleep(LOCAL_GAP);
                post_key_event(window_number, true, V_KEY_CODE, "v", cmd_flag);
                let t_paste_posted = Instant::now();
                // Trailing V-up and Cmd-up match keyboard::post_command_paced.
                thread::spawn(move || {
                    thread::sleep(LOCAL_GAP);
                    post_key_event(window_number, false, V_KEY_CODE, "v", cmd_flag);
                    thread::sleep(LOCAL_GAP);
                    post_flags_event(window_number, COMMAND_KEY_CODE, 0);
                });

                let (t_visible_insert, inserted, text_did_change, restore_ok) =
                    match obs_rx.recv_timeout(Duration::from_secs(5))? {
                        MainObservation::Pasted {
                            t_visible_insert,
                            inserted,
                            text_did_change,
                            restore_ok,
                        } => (t_visible_insert, inserted, text_did_change, restore_ok),
                        other => return Err(eyre!("expected Pasted observation, got {other:?}")),
                    };

                // Release stop tap cleanly so hotkey returns to Idle.
                thread::sleep(Duration::from_millis(40));
                post_flags_event(window_number, RIGHT_OPTION_KEY_CODE, 0);
                drop(dictation_audio);

                let exact_inserted = inserted == final_text && text_did_change;
                let exact_vs_ref = if is_warmup {
                    exact_inserted
                } else {
                    let expected = reference_text
                        .get_or_insert_with(|| final_text.clone())
                        .clone();
                    inserted == expected && text_did_change
                };

                let stop_to_paste_ms = elapsed_ms(t_stop_key, t_visible_insert);
                let start_to_feedback_ms = elapsed_ms(t_start_key, t_start_feedback);
                let start_to_first_sample_ms = elapsed_ms(t_start_key, t_first_audio);
                let speaking_interval_ms =
                    config.speech_end_ms.saturating_sub(config.speech_start_ms) as f64;
                let start_to_paste_ms = elapsed_ms(t_start_key, t_visible_insert);
                let start_to_paste_minus_speaking_ms = start_to_paste_ms - speaking_interval_ms;

                let hotkey_to_finish_ms = elapsed_ms(t_stop_key, t_finish_call);
                let audio_finalize_ms = elapsed_ms(t_finish_call, t_audio_finalized);
                let speech_check_ms = elapsed_ms(t_audio_finalized, t_speech_checked);
                let inference_ms = elapsed_ms(t_speech_checked, t_inference_done);
                let cleanup_ms = elapsed_ms(t_inference_done, t_cleanup_done);
                let clipboard_ms = elapsed_ms(t_cleanup_done, t_clipboard_done);
                let os_paste_to_visible_ms = elapsed_ms(t_clipboard_done, t_visible_insert);
                let post_to_visible_ms = elapsed_ms(t_paste_posted, t_visible_insert);

                writeln!(
                    out,
                    "{}",
                    json!({
                        "type": if is_warmup { "warmup" } else { "trial" },
                        "trial": if is_warmup { trial + 1 } else { trial - config.warmups + 1 },
                        "fixture_open_ms": elapsed_ms(opening, opened_at),
                        "stop_to_paste_ms": stop_to_paste_ms,
                        "start_to_feedback_ms": start_to_feedback_ms,
                        "start_to_first_sample_ms": start_to_first_sample_ms,
                        "start_to_paste_ms": start_to_paste_ms,
                        "speaking_interval_ms": speaking_interval_ms,
                        "start_to_paste_minus_speaking_ms": start_to_paste_minus_speaking_ms,
                        "stages": {
                            "hotkey_to_finish_ms": hotkey_to_finish_ms,
                            "audio_finalize_ms": audio_finalize_ms,
                            "speech_check_ms": speech_check_ms,
                            "inference_ms": inference_ms,
                            "engine_source": transcribed.source.label(),
                            "engine_finish_ms": transcribed.finish_ms,
                            "cleanup_ms": cleanup_ms,
                            "cleanup_obs_ms": processed.observation.as_ref().map(|o| o.latency_ms),
                            "cleanup_fallback": processed.observation.as_ref().and_then(|o| o.fallback.clone()),
                            "clipboard_ms": clipboard_ms,
                            "os_paste_to_visible_ms": os_paste_to_visible_ms,
                            "post_to_visible_ms": post_to_visible_ms,
                        },
                        "audio_ms": audio_ms,
                        "exact_inserted": exact_inserted,
                        "exact_vs_ref": exact_vs_ref,
                        "text_did_change": text_did_change,
                        "restore_ok": restore_ok,
                        "inserted_chars": inserted.chars().count(),
                        "raw_text": transcribed.text,
                        "inserted_text": inserted,
                    })
                )?;
                out.flush()?;

                if !is_warmup {
                    stop_to_paste_vals.push(stop_to_paste_ms);
                    start_to_feedback_vals.push(start_to_feedback_ms);
                    start_to_first_sample_vals.push(start_to_first_sample_ms);
                    start_to_paste_minus_speech_vals.push(start_to_paste_minus_speaking_ms);
                    audio_finalize_vals.push(audio_finalize_ms);
                    speech_check_vals.push(speech_check_ms);
                    inference_vals.push(inference_ms);
                    cleanup_vals.push(cleanup_ms);
                    clipboard_vals.push(clipboard_ms);
                    os_paste_vals.push(os_paste_to_visible_ms);
                    if exact_inserted && exact_vs_ref {
                        exact_matches += 1;
                    }
                }
            }

            writeln!(
                out,
                "{}",
                json!({
                    "type": "summary",
                    "runs": config.runs,
                    "exact_matches": exact_matches,
                    "stop_to_paste": stats(&stop_to_paste_vals),
                    "stop_to_paste_raw_ms": stop_to_paste_vals,
                    "start_to_feedback": stats(&start_to_feedback_vals),
                    "start_to_first_sample": stats(&start_to_first_sample_vals),
                    "start_to_paste_minus_speaking": stats(&start_to_paste_minus_speech_vals),
                    "stages_median": {
                        "audio_finalize": stats(&audio_finalize_vals),
                        "speech_check": stats(&speech_check_vals),
                        "inference": stats(&inference_vals),
                        "cleanup": stats(&cleanup_vals),
                        "clipboard": stats(&clipboard_vals),
                        "os_paste_to_visible": stats(&os_paste_vals),
                    },
                    "reference_text": reference_text,
                })
            )?;
            out.flush()?;

            post_app_defined(window_number, SUBTYPE_QUIT);
            Ok(())
        })?;

    // Main-thread AppKit event pump.
    loop {
        let distant_future = NSDate::distantFuture();
        let ev = unsafe {
            app.nextEventMatchingMask_untilDate_inMode_dequeue(
                NSEventMask::Any,
                Some(&distant_future),
                NSDefaultRunLoopMode,
                true,
            )
        };
        if let Some(ev) = ev {
            if ev.r#type() == NSEventType::ApplicationDefined {
                let subtype = ev.subtype();
                if subtype.0 == SUBTYPE_CLEAR {
                    text_view.setString(&NSString::from_str(""));
                    text_changed.set(false);
                    let _ = obs_tx.send(MainObservation::Cleared);
                    continue;
                }
                if subtype.0 == SUBTYPE_QUIT {
                    break;
                }
            }
            app.sendEvent(&ev);
        }
    }

    driver_handle
        .join()
        .map_err(|_| eyre!("shortcut-to-paste driver thread panicked"))??;
    unsafe { NSProcessInfo::processInfo().endActivity(&app_nap_activity) };
    Ok(())
}
