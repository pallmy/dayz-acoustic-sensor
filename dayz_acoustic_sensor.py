#!/usr/bin/env python3

import subprocess
import numpy as np
from collections import deque, Counter
import time
import requests
import sys
import threading

from flask import Flask, jsonify
from flask_cors import CORS

# ───────────────────────────────────────────────────────
# CONFIG
# ───────────────────────────────────────────────────────

TWITCH_CHANNEL = "janespalma2004"
STREAM_QUALITY = "worst"

SAMPLE_RATE = 44100
CHUNK = 4096

ALERT_COOLDOWN = 1.5

DISCORD_WEBHOOK = None

# ───────────────────────────────────────────────────────
# FLASK BACKEND
# ───────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

shared_data = {
    "label": "waiting",
    "rms": 0,
    "low": 0,
    "mid": 0,
    "high": 0,
    "delta": 0,
    "alerts": []
}

@app.route("/data")
def data():
    return jsonify(shared_data)

# ───────────────────────────────────────────────────────
# STREAM FUNCTIONS
# ───────────────────────────────────────────────────────

def get_stream_url(channel, quality):

    result = subprocess.run(
        [
            "streamlink",
            "--stream-url",
            f"twitch.tv/{channel}",
            quality
        ],
        capture_output=True,
        text=True
    )

    url = result.stdout.strip()

    if not url:
        raise RuntimeError(result.stderr)

    return url


def open_ffmpeg_pipe(stream_url, sample_rate):

    cmd = [

        "ffmpeg",

        "-fflags", "nobuffer",
        "-flags", "low_delay",

        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",

        "-i", stream_url,

        "-vn",

        "-ac", "1",

        "-ar", str(sample_rate),

        "-f", "f32le",

        "pipe:1",
    ]

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**8
    )

# ───────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ───────────────────────────────────────────────────────

def compute_features(chunk, sample_rate):

    rms = float(np.sqrt(np.mean(chunk ** 2)))

    windowed = chunk * np.hanning(len(chunk))

    fft_mag = np.abs(np.fft.rfft(windowed))

    freqs = np.fft.rfftfreq(len(chunk), 1 / sample_rate)

    low_band = np.mean(
        fft_mag[(freqs >= 20) & (freqs <= 300)]
    )

    mid_band = np.mean(
        fft_mag[(freqs >= 300) & (freqs <= 2000)]
    )

    high_band = np.mean(
        fft_mag[(freqs >= 2000) & (freqs <= 8000)]
    )

    return rms, low_band, mid_band, high_band

# ───────────────────────────────────────────────────────
# CLASSIFIER
# ───────────────────────────────────────────────────────

def classify(rms, low, mid, high, delta):

    # silence
    if rms < 0.001:
        return "silence", 1.0

    # footsteps
    if (
        low > 0.9
        and rms > 0.004
        and delta > 0.0008
    ):
        return "footstep", 0.85

    # movement
    if (
        mid > 0.5
        and rms > 0.006
    ):
        return "movement", 0.7

    # gunshot
    if (
        high > 2.0
        and rms > 0.020
        and delta > 0.008
    ):
        return "gunshot", 0.98

    # explosion
    if rms > 0.060:
        return "explosion", 0.99

    return "ambient", 0.5

# ───────────────────────────────────────────────────────
# ALERT SYSTEM
# ───────────────────────────────────────────────────────

class AlertManager:

    def __init__(self, cooldown, webhook_url=None):

        self.cooldown = cooldown
        self.webhook_url = webhook_url
        self.last_alert = {}

    def should_alert(self, label):

        if label in ("silence", "ambient"):
            return False

        now = time.time()

        last = self.last_alert.get(label, 0)

        return (now - last) >= self.cooldown

    def fire(self, label, rms):

        self.last_alert[label] = time.time()

        ts = time.strftime("%H:%M:%S")

        msg = f"[{ts}] {label.upper()} detected rms={rms:.4f}"

        print("\n" + msg)

        with open("events.log", "a") as f:
            f.write(msg + "\n")

        shared_data["alerts"].insert(0, {
            "time": ts,
            "label": label,
            "rms": rms
        })

        shared_data["alerts"] = shared_data["alerts"][:20]

        if self.webhook_url:

            try:

                requests.post(
                    self.webhook_url,
                    json={"content": msg},
                    timeout=3
                )

            except:
                pass

# ───────────────────────────────────────────────────────
# MAIN LOOP
# ───────────────────────────────────────────────────────

def main():

    print(f"[sensor] connecting to twitch.tv/{TWITCH_CHANNEL}")

    stream_url = get_stream_url(
        TWITCH_CHANNEL,
        STREAM_QUALITY
    )

    print("[sensor] stream resolved")

    proc = open_ffmpeg_pipe(
        stream_url,
        SAMPLE_RATE
    )

    alerts = AlertManager(
        ALERT_COOLDOWN,
        DISCORD_WEBHOOK
    )

    bytes_per_sample = 4

    chunk_bytes = CHUNK * bytes_per_sample

    history = deque(maxlen=8)

    previous_rms = 0.0

    while True:

        raw = b""

        while len(raw) < chunk_bytes:

            packet = proc.stdout.read(
                chunk_bytes - len(raw)
            )

            if not packet:
                break

            raw += packet

        if len(raw) == 0:

            print("\n[sensor] reconnecting...")

            time.sleep(5)

            proc.kill()

            stream_url = get_stream_url(
                TWITCH_CHANNEL,
                STREAM_QUALITY
            )

            proc = open_ffmpeg_pipe(
                stream_url,
                SAMPLE_RATE
            )

            continue

        if len(raw) < chunk_bytes:
            continue

        samples = np.frombuffer(
            raw,
            dtype=np.float32
        ).copy()

        rms, low, mid, high = compute_features(
            samples,
            SAMPLE_RATE
        )

        delta = abs(rms - previous_rms)

        label, conf = classify(
            rms,
            low,
            mid,
            high,
            delta
        )

        previous_rms = rms

        shared_data["label"] = label
        shared_data["rms"] = rms
        shared_data["low"] = low
        shared_data["mid"] = mid
        shared_data["high"] = high
        shared_data["delta"] = delta

        history.append(label)

        voted_label = Counter(history).most_common(1)[0][0]

        bar_len = int(rms * 200)

        bar = "█" * min(bar_len, 40)

        sys.stdout.write(
            f"\r{voted_label:<10} "
            f"| {bar:<40} "
            f"| rms={rms:.4f} "
            f"| low={low:.1f} "
            f"| mid={mid:.1f} "
            f"| high={high:.1f} "
            f"| delta={delta:.4f} "
        )

        sys.stdout.flush()

        if alerts.should_alert(voted_label):

            alerts.fire(
                voted_label,
                rms
            )

# ───────────────────────────────────────────────────────

if __name__ == "__main__":

    threading.Thread(
        target=lambda: app.run(
            host="0.0.0.0",
            port=5000,
            debug=False,
            use_reloader=False
        ),
        daemon=True
    ).start()

    try:
        main()

    except KeyboardInterrupt:
        print("\n[sensor] shutdown")