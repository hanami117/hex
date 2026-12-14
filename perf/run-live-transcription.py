#!/usr/bin/env python3
"""Replay a mono PCM16 WAV through Hex on macOS and check stop-to-paste time.

Pass the baseline and candidate binaries, models directory, and unpadded WAV.
The optional gap in milliseconds controls how long after speech to press Stop.
Use 50 for a release inside the pause check and 250 for a settled pause.
Use --runs 1 for a single long replay per build. Output includes process CPU
time across all threads, including model loading, alongside elapsed times.
"""
import argparse
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

parser = argparse.ArgumentParser(description=__doc__)
for name in ("baseline", "candidate", "models", "recording"):
    parser.add_argument(name)
parser.add_argument("--gap-ms", type=int, choices=range(0, 1001), metavar="0..1000", default=50)
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
if args.runs < 1:
    parser.error("--runs must be positive")


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def replay(binary, home):
    wav = home / "fixture.wav"
    with wave.open(args.recording) as src:
        rate = src.getframerate()
        if src.getnchannels() != 1 or src.getsampwidth() != 2:
            sys.exit("Expected mono PCM16")
        frames = src.getnframes()
        audio = src.readframes(frames)
        if not frames or len(audio) != frames * 2:
            sys.exit("Missing audio")
        params = src.getparams()
    with wave.open(str(wav), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(bytes(2 * (rate * 600 // 1000)) + audio + bytes(4 * rate))
    (home / "models").symlink_to(Path(args.models).resolve(strict=True))
    (home / "settings.json").write_text(json.dumps({
        "transcription": {"language": "en", "model": "cohere_transcribe_2_nano"},
        "clean_up_what_i_say": True,
        "shortcut_mode": "toggle",
        "labs": {"live_text": True},
    }))
    env = dict(os.environ, HEX_APPLICATION_SUPPORT_DIR=str(home), HEX_AUDIO_FIXTURE=str(wav))
    cmd = [binary, "benchmark-shortcut-to-paste", "--speech-end-ms",
           str(round(frames * 1000 / rate)), "--gap-ms", str(args.gap_ms),
           "--warmups", "0", "--runs", str(args.runs)]
    before = child_cpu()
    output = subprocess.check_output(cmd, env=env, text=True,
                                     timeout=args.runs * (frames / rate + 5) + 120)
    cpu_seconds = child_cpu() - before
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    trials = [row for row in rows if row["type"] == "trial"]
    if len(trials) != args.runs:
        sys.exit("Incomplete replay")
    for row in trials:
        if not (row["exact_inserted"] and row["restore_ok"] and row["inserted_text"].strip()
                and row["stages"]["cleanup_fallback"] is None):
            sys.exit("Paste, cleanup, or clipboard restore failed")
    return trials, cpu_seconds


reference = None
for label, binary in [("baseline", args.baseline), ("candidate", args.candidate)]:
    with tempfile.TemporaryDirectory(prefix="hex-replay-") as folder:
        trials, cpu_seconds = replay(binary, Path(folder))
    for row in trials:
        result = row["raw_text"], row["inserted_text"]
        if reference is None:
            reference = result
        if reference != result:
            sys.exit(f"{label} trial {row['trial']} changed the raw or pasted text")
        print(json.dumps(dict(build=label, gap_ms=args.gap_ms, trial=row["trial"],
                              build_cpu_seconds=cpu_seconds, stop_ms=row["stop_to_paste_ms"],
                              stages=row["stages"])), flush=True)
