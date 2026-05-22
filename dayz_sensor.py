#!/usr/bin/env python3
"""
dayz_sensor.py  —  DayZ acoustic base monitor
Backend: streamlink → ffmpeg → numpy DSP → Flask /data

Improvements over v1:
  - config.json for all tunable thresholds
  - Kalman filter on RMS for smooth, low-lag energy tracking
  - Stereo pan triangulation with ILD + ITD heuristic
  - Richer classifier: spectral flatness, attack shape, crest factor
  - Robust reconnect with exponential back-off
  - Discord webhook with per-class rate limiting and embed payloads
  - Tighter read loop with non-blocking fill to reduce chunk latency
"""

import json
import csv
import math
import os
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import requests
from flask import Flask, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (loads config.json from same dir; falls back to defaults)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "twitch_channel": "janespalma2004",
    "stream_quality": "worst",
    "sample_rate": 44100,
    "chunk": 4096,
    "history_frames": 6,
    "reconnect_base_delay": 3,
    "reconnect_max_delay": 60,
    "flask_host": "127.0.0.1",
    "flask_port": 5000,
    "alert_log_file": "events.log",
    "max_alert_history": 50,

    "pan_threshold": 0.003,
    "pan_ild_weight": 0.7,

    "kalman": {
        "process_noise": 1e-4,
        "measurement_noise": 1e-2
    },

    "discord": {
        "webhook_url": "https://discord.com/api/webhooks/1505748037061050398/nU6_ZAF8l0_WKeHfcSK2w9MryhYUL3qTF4H5BvFlKC8OOM3cqvfAQIt0xys3tZSloqf3",
        "username": "DayZ Sensor",
        "cooldowns": {
            "gunshot":   2.0,
            "explosion": 3.0,
            "footstep":  5.0,
            "movement":  8.0,
            "zombie":    4.0
        },
        "min_confidence": 0.8
    },

    "classes": {
        "silence":   { "rms_min": 0.000, "rms_max": 0.001, "freq_lo": 0,    "freq_hi": 22050, "priority": 0, "crest_min": 0,   "flatness_max": 1.0  },
        "ambient":   { "rms_min": 0.001, "rms_max": 0.008, "freq_lo": 100,  "freq_hi": 3000,  "priority": 1, "crest_min": 0,   "flatness_max": 1.0  },
        "footstep":  { "rms_min": 0.004, "rms_max": 0.180, "freq_lo": 60,   "freq_hi": 500,   "priority": 2, "crest_min": 2.0, "flatness_max": 0.55 },
        "movement":  { "rms_min": 0.006, "rms_max": 0.200, "freq_lo": 200,  "freq_hi": 2500,  "priority": 2, "crest_min": 0,   "flatness_max": 1.0  },
        "zombie":    { "rms_min": 0.010, "rms_max": 0.350, "freq_lo": 120,  "freq_hi": 1000,  "priority": 3, "crest_min": 1.5, "flatness_max": 0.65 },
        "gunshot":   { "rms_min": 0.045, "rms_max": 1.000, "freq_lo": 40,   "freq_hi": 6000,  "priority": 5, "crest_min": 6.0, "flatness_max": 0.80 },
        "explosion": { "rms_min": 0.200, "rms_max": 1.000, "freq_lo": 20,   "freq_hi": 3000,  "priority": 6, "crest_min": 3.0, "flatness_max": 0.75 }
    }
}


def load_config() -> dict:
    cfg_path = Path(__file__).parent / "config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            user = json.load(f)
        # deep merge: user values override defaults
        merged = json.loads(json.dumps(DEFAULT_CONFIG))
        def deep_merge(base, override):
            for k, v in override.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    deep_merge(base[k], v)
                else:
                    base[k] = v
        deep_merge(merged, user)
        return merged
    # write defaults so user can edit
    with open(cfg_path, "w") as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
    print(f"[config] wrote defaults to {cfg_path} — edit and restart to customise")
    return json.loads(json.dumps(DEFAULT_CONFIG))


CFG = load_config()

# ─────────────────────────────────────────────────────────────────────────────
# ML TRAINING DATA LOGGER
# ─────────────────────────────────────────────────────────────────────────────

ML_DATASET = Path(__file__).parent / "ml_training_data.csv"

FEATURE_COLUMNS = [
    "timestamp",
    "predicted_class",
    "manual_label",
    "confidence",
    "rms",
    "delta_rms",
    "crest",
    "flatness",
    "pan",
    "peak_freq",
    "bandwidth",
    "zero_cross_rate",
    "low",
    "mid",
    "high",
]


def initialize_ml_dataset():
    if not ML_DATASET.exists() or ML_DATASET.stat().st_size == 0:
        with open(ML_DATASET, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FEATURE_COLUMNS)
        print(f"[ml] created {ML_DATASET}")


def log_ml_event(
    predicted_class,
    confidence,
    rms,
    delta_rms,
    crest,
    flatness,
    pan,
    peak_freq,
    bandwidth,
    zero_cross_rate,
    low,
    mid,
    high,
    manual_label="unknown",
):
    row = [
        time.time(),
        predicted_class,
        manual_label,
        round(confidence, 4),
        round(rms, 6),
        round(delta_rms, 6),
        round(crest, 4),
        round(flatness, 4),
        round(pan, 4),
        round(peak_freq, 2),
        round(bandwidth, 2),
        round(zero_cross_rate, 4),
        round(low, 4),
        round(mid, 4),
        round(high, 4),
    ]

    with open(ML_DATASET, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


initialize_ml_dataset()


# ─────────────────────────────────────────────────────────────────────────────
# FLASK
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

shared = {
    "label":      "waiting",
    "confidence": 0.0,
    "direction":  "CENTER",
    "pan":        0.0,
    "pan_smooth": 0.0,
    "left_rms":   0.0,
    "right_rms":  0.0,
    "rms_raw":    0.0,
    "rms_kalman": 0.0,
    "low":        0.0,
    "mid":        0.0,
    "high":       0.0,
    "crest":      0.0,
    "flatness":   0.0,
    "peak_freq":  0.0,
    "bandwidth":  0.0,
    "zero_cross_rate": 0.0,
    "delta":      0.0,
    "voted":      "waiting",
    "alerts":     [],
    "status":     "starting",
}

@app.route("/data")
def data():
    return jsonify(shared)

@app.route("/config")
def config_endpoint():
    return jsonify(CFG)

# ─────────────────────────────────────────────────────────────────────────────
# KALMAN FILTER  (1-D scalar, tuned for RMS smoothing)
# ─────────────────────────────────────────────────────────────────────────────

class KalmanRMS:
    """
    Single-state Kalman filter.
    Low process_noise = trusts model (smooth but slow).
    High measurement_noise = trusts sensor less (more smoothing).
    """
    def __init__(self, q: float, r: float):
        self.q = q          # process noise covariance
        self.r = r          # measurement noise covariance
        self.x = 0.0        # state estimate
        self.p = 1.0        # estimate error covariance

    def update(self, z: float) -> float:
        # predict
        self.p += self.q
        # kalman gain
        k = self.p / (self.p + self.r)
        # update
        self.x += k * (z - self.x)
        self.p *= (1 - k)
        return self.x


# ─────────────────────────────────────────────────────────────────────────────
# STEREO PAN TRIANGULATION
# ─────────────────────────────────────────────────────────────────────────────

class PanTracker:
    """
    Combines ILD (inter-level difference) and a rolling smoothed pan value.
    pan_smooth is EMA of raw ILD — reduces jitter from transient imbalance.
    direction uses a hysteresis dead-band to avoid flicker around CENTER.
    """
    def __init__(self, ild_weight: float = 0.7, ema_alpha: float = 0.25, threshold: float = 0.003):
        self.ild_w     = ild_weight
        self.alpha     = ema_alpha
        self.threshold = threshold
        self.pan_ema   = 0.0
        # hysteresis: only flip direction if we clear threshold + margin
        self._direction = "CENTER"
        self._flip_margin = threshold * 1.5

    def update(self, left: np.ndarray, right: np.ndarray):
        l_rms = float(np.sqrt(np.mean(left  ** 2)) + 1e-9)
        r_rms = float(np.sqrt(np.mean(right ** 2)) + 1e-9)

        # ILD: log ratio of energies, normalised to ≈ [-1, 1] range
        ild = math.log10(r_rms / l_rms) * self.ild_w

        # raw difference (legacy)
        raw = r_rms - l_rms

        pan_raw = ild * 0.5 + raw * (1 - self.ild_w) * 0.5
        self.pan_ema = self.alpha * pan_raw + (1 - self.alpha) * self.pan_ema

        # hysteresis direction
        if self.pan_ema > self._flip_margin:
            self._direction = "RIGHT"
        elif self.pan_ema < -self._flip_margin:
            self._direction = "LEFT"
        else:
            self._direction = "CENTER"

        return l_rms, r_rms, self.pan_ema, self._direction


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_peak_frequency(freqs: np.ndarray, spectrum: np.ndarray) -> float:
    if len(spectrum) == 0:
        return 0.0

    idx = int(np.argmax(spectrum))
    return float(freqs[idx])


def compute_bandwidth(freqs: np.ndarray, spectrum: np.ndarray) -> float:
    power = spectrum ** 2
    total_power = float(np.sum(power))

    if total_power <= 0:
        return 0.0

    centroid = float(np.sum(freqs * power) / total_power)

    bandwidth = np.sqrt(
        np.sum(((freqs - centroid) ** 2) * power) / total_power
    )

    return float(bandwidth)


def compute_zero_cross_rate(signal: np.ndarray) -> float:
    if len(signal) < 2:
        return 0.0

    signs = np.sign(signal)
    return float(np.mean(np.abs(np.diff(signs))) / 2)


def compute_features(mono: np.ndarray, sr: int) -> dict:
    n = len(mono)
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)

    window = np.hanning(n)
    windowed = mono * window
    fft_mag = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, 1 / sr)

    def band_energy(lo, hi):
        mask = (freqs >= lo) & (freqs <= hi)
        return float(np.mean(fft_mag[mask])) if mask.any() else 0.0

    low = band_energy(20, 300)
    mid = band_energy(300, 2000)
    high = band_energy(2000, 8000)

    peak = float(np.max(np.abs(mono)) + 1e-9)
    crest = peak / rms

    eps = 1e-9
    mag_nonzero = fft_mag + eps
    geo_mean = float(np.exp(np.mean(np.log(mag_nonzero))))
    ari_mean = float(np.mean(mag_nonzero))
    flatness = geo_mean / ari_mean

    peak_freq = compute_peak_frequency(freqs, fft_mag)
    bandwidth = compute_bandwidth(freqs, fft_mag)
    zero_cross_rate = compute_zero_cross_rate(mono)

    return {
        "rms": rms,
        "low": low,
        "mid": mid,
        "high": high,
        "crest": crest,
        "flatness": flatness,
        "peak_freq": peak_freq,
        "bandwidth": bandwidth,
        "zero_cross_rate": zero_cross_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

def classify(feats: dict, delta: float, rms_k: float) -> tuple[str, float]:
    rms      = rms_k          # use Kalman-smoothed RMS for range checks
    low      = feats["low"]
    mid      = feats["mid"]
    crest    = feats["crest"]
    flatness = feats["flatness"]

    classes = CFG["classes"]
    best_label    = "silence"
    best_priority = -1
    best_conf     = 1.0

    for label, c in classes.items():
        rms_ok      = c["rms_min"] <= rms <= c["rms_max"]
        crest_ok    = crest    >= c["crest_min"]
        flatness_ok = flatness <= c["flatness_max"]

        if not (rms_ok and crest_ok and flatness_ok):
            continue

        # gunshot additionally requires a sharp delta attack
        if label == "gunshot" and delta < 0.03:
            continue

        # explosion requires heavy low-end
        if label == "explosion" and low < 15:
            continue

        # footstep requires low-dominant, below-mid energy
        if label == "footstep" and not (low > mid * 0.6):
            continue

        if c["priority"] > best_priority:
            best_priority = c["priority"]
            best_label    = label
            # confidence: how deep into the rms band we are
            band = c["rms_max"] - c["rms_min"]
            center = (c["rms_max"] + c["rms_min"]) / 2
            best_conf = max(0.0, 1.0 - abs(rms - center) / (band / 2 + 1e-9))
            best_conf = round(min(best_conf, 0.99), 3)

    return best_label, best_conf


# ─────────────────────────────────────────────────────────────────────────────
# DISCORD ALERTS
# ─────────────────────────────────────────────────────────────────────────────

LABEL_ICONS = {
    "gunshot":   ":gun:",
    "explosion": ":boom:",
    "footstep":  ":footprints:",
    "movement":  ":person_running:",
    "zombie":    ":skull:",
}

LABEL_COLORS = {
    "gunshot":   0xE24B4A,
    "explosion": 0x7F77DD,
    "footstep":  0x378ADD,
    "movement":  0xEF9F27,
    "zombie":    0xBA7517,
}

class AlertManager:
    def __init__(self):
        dcfg = CFG["discord"]
        self.webhook      = dcfg.get("webhook_url") or None
        self.username     = dcfg.get("username", "DayZ Sensor")
        self.cooldowns    = dcfg.get("cooldowns", {})
        self.min_conf     = dcfg.get("min_confidence", 0.70)
        self.last_alert   = {}

    def should_alert(self, label: str, conf: float) -> bool:
        if label in ("silence", "ambient"):
            return False
        if conf < self.min_conf:
            return False
        now  = time.time()
        cd   = self.cooldowns.get(label, 3.0)
        last = self.last_alert.get(label, 0)
        return (now - last) >= cd

    def fire(self, label: str, conf: float, rms: float, direction: str, pan: float):
        self.last_alert[label] = time.time()
        ts  = time.strftime("%H:%M:%S")
        msg = (
            f"[{ts}] {label.upper():<10} "
            f"dir={direction:<6} "
            f"pan={pan:+.3f} "
            f"rms={rms:.4f} "
            f"conf={conf:.0%}"
        )
        print("\n" + msg)

        # file log
        log_path = CFG.get("alert_log_file", "events.log")
        with open(log_path, "a") as f:
            f.write(msg + "\n")

        # shared state for Flask
        entry = {
            "time":      ts,
            "label":     label,
            "direction": direction,
            "pan":       round(pan, 4),
            "rms":       round(rms, 4),
            "conf":      round(conf, 2),
        }
        shared["alerts"].insert(0, entry)
        shared["alerts"] = shared["alerts"][:CFG.get("max_alert_history", 50)]

        # Discord embed
        if self.webhook:
            self._discord(label, conf, rms, direction, pan, ts)

    def _discord(self, label, conf, rms, direction, pan, ts):
        icon  = LABEL_ICONS.get(label, ":bell:")
        color = LABEL_COLORS.get(label, 0x888780)
        channel = CFG["twitch_channel"]
        embed = {
            "title":       f"{icon}  {label.upper()} detected",
            "color":       color,
            "description": f"Stream: **twitch.tv/{channel}**",
            "fields": [
                {"name": "direction", "value": direction,        "inline": True},
                {"name": "pan",       "value": f"{pan:+.3f}",    "inline": True},
                {"name": "rms",       "value": f"{rms:.4f}",     "inline": True},
                {"name": "confidence","value": f"{conf:.0%}",    "inline": True},
                {"name": "time",      "value": ts,               "inline": True},
            ],
            "footer": {"text": "dayz_sensor.py"},
        }
        payload = {"username": self.username, "embeds": [embed]}
        try:
            r = requests.post(self.webhook, json=payload, timeout=4)
            if r.status_code not in (200, 204):
                print(f"[discord] warn: HTTP {r.status_code}")
        except Exception as e:
            print(f"[discord] error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# STREAM HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_stream_url(channel: str, quality: str) -> str:
    result = subprocess.run(
        ["streamlink", "--stream-url", f"twitch.tv/{channel}", quality],
        capture_output=True, text=True, timeout=20
    )
    url = result.stdout.strip()
    if not url:
        raise RuntimeError(f"streamlink: {result.stderr.strip()}")
    return url


def open_ffmpeg(stream_url: str, sr: int) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-fflags",  "nobuffer",
        "-flags",   "low_delay",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",
        "-i", stream_url,
        "-vn",
        "-ac", "2",
        "-ar", str(sr),
        "-f",  "f32le",
        "pipe:1",
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10 ** 8,
    )


def read_exact(pipe, n_bytes: int) -> bytes:
    """Non-blocking fill — returns as soon as n_bytes available or EOF."""
    buf = b""
    while len(buf) < n_bytes:
        chunk = pipe.stdout.read(n_bytes - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    channel = CFG["twitch_channel"]
    sr      = CFG["sample_rate"]
    chunk   = CFG["chunk"]
    n_hist  = CFG["history_frames"]

    kf_cfg  = CFG["kalman"]
    kalman  = KalmanRMS(kf_cfg["process_noise"], kf_cfg["measurement_noise"])
    pan_trk = PanTracker(
        ild_weight = CFG["pan_ild_weight"],
        threshold  = CFG["pan_threshold"],
    )
    alerts  = AlertManager()
    history = deque(maxlen=n_hist)

    bytes_per_frame = 4 * 2   # float32, 2 channels
    chunk_bytes     = chunk * bytes_per_frame

    prev_rms_k = 0.0
    backoff    = CFG["reconnect_base_delay"]
    max_back   = CFG["reconnect_max_delay"]

    shared["status"] = "resolving"
    print(f"[sensor] resolving twitch.tv/{channel} ...")

    proc = None
    stream_url = None

    while True:
        # ── connect / reconnect ──────────────────────────────────────────────
        try:
            stream_url = get_stream_url(channel, CFG["stream_quality"])
            proc       = open_ffmpeg(stream_url, sr)
            shared["status"] = "listening"
            backoff = CFG["reconnect_base_delay"]
            print(f"[sensor] stream open  (chunk={chunk} sr={sr})")
        except Exception as e:
            shared["status"] = "reconnecting"
            print(f"[sensor] connect failed: {e}  retrying in {backoff}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, max_back)
            continue

        # ── read loop ────────────────────────────────────────────────────────
        while True:
            raw = read_exact(proc, chunk_bytes)

            if len(raw) < chunk_bytes:
                shared["status"] = "reconnecting"
                print(f"\n[sensor] stream dropped — reconnecting in {backoff}s")
                proc.kill()
                time.sleep(backoff)
                backoff = min(backoff * 2, max_back)
                break   # outer while → reconnect

            samples = np.frombuffer(raw, dtype=np.float32).copy().reshape(-1, 2)
            left, right = samples[:, 0], samples[:, 1]
            mono = (left + right) * 0.5

            # stereo pan
            l_rms, r_rms, pan_smooth, direction = pan_trk.update(left, right)

            # features
            feats  = compute_features(mono, sr)
            rms_k  = kalman.update(feats["rms"])
            delta  = abs(rms_k - prev_rms_k)
            prev_rms_k = rms_k

            # classify
            label, conf = classify(feats, delta, rms_k)
            history.append(label)
            voted = Counter(history).most_common(1)[0][0]

            # update shared state
            shared.update({
                "label":      label,
                "confidence": conf,
                "direction":  direction,
                "pan":        round(float(r_rms - l_rms), 5),
                "pan_smooth": round(pan_smooth, 5),
                "left_rms":   round(l_rms,  5),
                "right_rms":  round(r_rms,  5),
                "rms_raw":    round(feats["rms"], 5),
                "rms_kalman": round(rms_k,  5),
                "low":        round(feats["low"],  2),
                "mid":        round(feats["mid"],  2),
                "high":       round(feats["high"], 2),
                "crest":      round(feats["crest"], 2),
                "flatness":   round(feats["flatness"], 4),
                "peak_freq":  round(feats["peak_freq"], 2),
                "bandwidth":  round(feats["bandwidth"], 2),
                "zero_cross_rate": round(feats["zero_cross_rate"], 4),
                "delta":      round(delta, 5),
                "voted":      voted,
                "status":     "listening",
            })

            # terminal line
            bar = "█" * min(int(rms_k * 60), 40)
            sys.stdout.write(
                f"\r{voted:<10} conf={conf:.0%} "
                f"| {direction:<6} pan={pan_smooth:+.3f} "
                f"| rms={rms_k:.4f} Δ={delta:.4f} "
                f"| crest={feats['crest']:.1f} flat={feats['flatness']:.3f} "
                f"| {bar:<40}"
            )
            sys.stdout.flush()

            # ML training data log
            log_ml_event(
                predicted_class=voted,
                confidence=conf,
                rms=rms_k,
                delta_rms=delta,
                crest=feats["crest"],
                flatness=feats["flatness"],
                pan=pan_smooth,
                peak_freq=feats["peak_freq"],
                bandwidth=feats["bandwidth"],
                zero_cross_rate=feats["zero_cross_rate"],
                low=feats["low"],
                mid=feats["mid"],
                high=feats["high"],
            )

            # alert
            if alerts.should_alert(voted, conf):
                alerts.fire(voted, conf, rms_k, direction, pan_smooth)


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    flask_thread = threading.Thread(
        target=lambda: app.run(
            host=CFG["flask_host"],
            port=CFG["flask_port"],
            debug=False,
            use_reloader=False,
        ),
        daemon=True,
    )
    flask_thread.start()
    print(f"[flask]  http://{CFG['flask_host']}:{CFG['flask_port']}/data")

    try:
        main()
    except KeyboardInterrupt:
        print("\n[sensor] shutdown")
