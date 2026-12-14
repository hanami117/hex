#!/usr/bin/env python3
"""Time Hex on a ten-minute English WAV on Apple silicon.

Pass the Hex binary, models directory, recording, and SHA-256 of the baseline
UTF-8 transcript (the JSON text field, without an added newline).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave

binary, models, recording, expected = sys.argv[1:]
with wave.open(recording) as audio:
    if audio.getnframes() != 600 * audio.getframerate():
        sys.exit("Expected exactly 600 seconds of audio")

command = [binary, "transcribe", recording, "--model", "cohere_transcribe_2_nano",
           "--language", "en", "--json"]


def measure(env):
    start = time.monotonic()
    raw = subprocess.check_output(command, env=env, timeout=180)
    elapsed = time.monotonic() - start
    text = json.loads(raw)["text"]
    if not text.strip() or hashlib.sha256(text.encode()).hexdigest() != expected:
        sys.exit("Transcript differs from the baseline")
    return round(elapsed * 1000, 2)


def watch_encoder(log, active):
    for line in log:
        if re.search(rb"\[METAL_PROF\] ENCODE.*?,ane=[1-9]", line):
            active.set()


with tempfile.TemporaryDirectory(prefix="hex-file-") as home:
    root = Path(home)
    (root / "models").symlink_to(Path(models).resolve(strict=True))
    env = dict(os.environ, HEX_APPLICATION_SUPPORT_DIR=home, HEX_NO_AUDIO="1",
               TRANSCRIBE_COHERE_METAL_PROFILE="1")
    with subprocess.Popen([binary, "service", "--embedded"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as service:
        active = threading.Event()
        threading.Thread(target=watch_encoder, args=(service.stderr, active), daemon=True).start()
        ready = json.loads(service.stdout.readline())
        if ready["pid"] != service.pid or not ready["url"].startswith("http://127.0.0.1:"):
            sys.exit("Expected the isolated local service")
        with (root / "local-api.json").open("x") as discovery:
            json.dump(dict(port=int(ready["url"].split(":")[-1]), token=ready["token"],
                           pid=service.pid, apiVersion=ready["apiVersion"]), discovery)
        # The GPU can answer before Core ML finishes loading. Keep this first
        # request separate and verify the text during warm-up as well.
        start = time.monotonic()
        first = measure(env)
        while not active.wait(0.1):
            if time.monotonic() - start > 120:
                sys.exit("Neural Engine did not start within two minutes")
            measure(env)
        runs = [measure(env) for _ in range(5)]
        print(json.dumps(dict(first_ms=first, warm_ms=runs, warm_median_ms=statistics.median(runs))))
        service.stdin.close()
        if service.wait(timeout=15):
            sys.exit("Service failed to stop")
