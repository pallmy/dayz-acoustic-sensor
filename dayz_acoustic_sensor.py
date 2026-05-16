#!/usr/bin/env python3

import subprocess
import numpy as np
from scipy.signal import butter, sosfilt
from collections import deque, Counter
import time
import requests
import sys

# ─── CONFIG ─────────────────────────────────────────────

TWITCH_CHANNEL  = "janespalma2004"
STREAM_QUALITY  = "worst"

SAMPLE_RATE     = 44100
CHUNK           = 2048
ALERT_COOLDOWN  = 5.0

DISCORD_WEBHOOK = None

# ─── SOUND CLASSES ─────────────────────────────────────

SOUND_CLASSES = [
    ("silence",   0.000, 0.040,    0, 22050, 0),
    ("ambient",   0.040, 0.080,  200,  2000, 1),
    ("footstep",  0.060, 0.200,   80,   600, 2),
    ("zombie",    0.100, 0.350,  150,   900, 3),
    ("gunshot",   0.350, 0.750,   50,  4000, 5),
    ("explosion", 0.700, 1.000,   20,  2000, 6),
]

# ─── STREAM FUNCTIONS ─────────────────────────────────

def get_stream_url(channel, quality):
    result = subprocess.run(
        ["streamlink", "--stream-url", f"twitch.tv/{channel}", quality],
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
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",
        "-i", stream_url,
        "-vn",
        "-f", "f32le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "pipe:1",
    ]

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )

# ─── DSP ───────────────────────────────────────────────

def compute_features(chunk, sample_rate):

    rms = float(np.sqrt(np.mean(chunk ** 2)))

    windowed = chunk * np.hanning(len(chunk))

    fft_mag = np.abs(np.fft.rfft(windowed))

    freqs = np.fft.rfftfreq(len(chunk), 1 / sample_rate)

    peak_freq = float(freqs[np.argmax(fft_mag)])

    return rms, peak_freq

def classify(rms, peak_freq):

    best_label = "silence"
    best_priority = -1
    confidence = 0.0

    for label, rms_min, rms_max, freq_lo, freq_hi, priority in SOUND_CLASSES:

        rms_match = rms_min <= rms <= rms_max
        freq_match = freq_lo <= peak_freq <= freq_hi

        if rms_match and freq_match and priority > best_priority:

            best_label = label
            best_priority = priority

            band_center = (rms_min + rms_max) / 2
            band_half = (rms_max - rms_min) / 2

            if band_half > 0:
                confidence = 1.0 - min(abs(rms - band_center) / band_half, 1.0)
            else:
                confidence = 1.0

    return best_label, round(confidence, 2)

# ─── ALERTS ────────────────────────────────────────────

class AlertManager:

    def __init__(self, cooldown, webhook_url=None):

        self.cooldown = cooldown
        self.webhook_url = webhook_url
        self.last_alert = {}
        self.alert_log = deque(maxlen=200)

    def should_alert(self, label):

        if label in ("silence", "ambient"):
            return False

        now = time.time()
        last = self.last_alert.get(label, 0)

        return (now - last) >= self.cooldown

    def fire(self, label, rms, freq, conf):

        now = time.time()
        self.last_alert[label] = now

        ts = time.strftime("%H:%M:%S")

        msg = (
            f"[{ts}] {label.upper():<10} "
            f"rms={rms:.3f} "
            f"freq={freq:.0f}hz "
            f"conf={conf:.2f}"
        )

        print(msg)

        with open("events.log", "a") as f:
            f.write(msg + "\n")

        if self.webhook_url:
            self.send_discord(msg)

    def send_discord(self, msg):

        payload = {
            "content": msg
        }

        try:
            requests.post(self.webhook_url, json=payload, timeout=3)
        except:
            pass

# ─── MAIN ──────────────────────────────────────────────

def main():

    channel = TWITCH_CHANNEL

    if len(sys.argv) > 1:
        channel = sys.argv[1]

    print(f"[sensor] connecting to twitch.tv/{channel}")

    stream_url = get_stream_url(channel, STREAM_QUALITY)

    print("[sensor] stream resolved")

    proc = open_ffmpeg_pipe(stream_url, SAMPLE_RATE)

    alerts = AlertManager(ALERT_COOLDOWN, DISCORD_WEBHOOK)

    bytes_per_sample = 4
    chunk_bytes = CHUNK * bytes_per_sample

    history = deque(maxlen=5)

    while True:

        raw = proc.stdout.read(chunk_bytes)

        if len(raw) < chunk_bytes:

            print("\n[sensor] reconnecting...")

            time.sleep(5)

            proc.kill()

            stream_url = get_stream_url(channel, STREAM_QUALITY)

            proc = open_ffmpeg_pipe(stream_url, SAMPLE_RATE)

            continue

        samples = np.frombuffer(raw, dtype=np.float32).copy()

        rms, peak_freq = compute_features(samples, SAMPLE_RATE)

        label, conf = classify(rms, peak_freq)

        history.append(label)

        voted_label = Counter(history).most_common(1)[0][0]

        bar_len = int(rms * 60)

        bar = "█" * min(bar_len, 60)

        sys.stdout.write(
            f"\r{voted_label:<10} | "
            f"{bar:<60} | "
            f"rms={rms:.3f} | "
            f"{peak_freq:.0f}hz"
        )

        sys.stdout.flush()

        if alerts.should_alert(voted_label):

            print()

            alerts.fire(voted_label, rms, peak_freq, conf)

if __name__ == "__main__":
    main()

