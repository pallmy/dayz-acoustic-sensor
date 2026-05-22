#!/usr/bin/env python3

import json
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, jsonify
from flask_cors import CORS


DEFAULT_CHANNEL = "janespalma2004"
DEFAULT_QUALITY = "worst"

VISION_HOST = "127.0.0.1"
VISION_PORT = 5001

FRAME_WIDTH = 640
FRAME_HEIGHT = 360

# ── Detection thresholds ──────────────────────────────────────────────────────
MIN_CONTOUR_AREA = 220          # px²  — smaller = catches more small motion
MOTION_SCORE_TRIGGER = 500      # sum of contour areas that fires an alert

# MOG2 params — short history so slow-movers don't get absorbed
MOG2_HISTORY = 80
MOG2_VAR_THRESHOLD = 16         # lower = more sensitive

# Frame-diff pipeline (catches what MOG2 absorbs into background)
DIFF_THRESHOLD = 18             # pixel-level change threshold (0-255)
DIFF_SCORE_TRIGGER = 300        # min changed-px count to count as motion

# Optical flow assist — used in very dark frames to boost sensitivity
FLOW_MAGNITUDE_THRESHOLD = 1.2  # px/frame
FLOW_PIXEL_COUNT_TRIGGER = 180  # min pixels with significant flow

# Dark frame detection — if mean brightness < this, use adaptive pipeline
DARK_FRAME_THRESHOLD = 45       # 0-255 mean

# Alert hold
ALERT_HOLD_SECONDS = 1.5
DISCORD_ALERT_COOLDOWN = 5.0

SHOW_DEBUG_WINDOW = True

# ─────────────────────────────────────────────────────────────────────────────


def load_config():
    cfg_path = Path(__file__).parent / "config.json"
    if not cfg_path.exists():
        return {}
    try:
        with open(cfg_path) as f:
            return json.load(f)
    except Exception:
        return {}


CFG = load_config()
TWITCH_CHANNEL = CFG.get("twitch_channel", DEFAULT_CHANNEL)
STREAM_QUALITY = CFG.get("stream_quality", DEFAULT_QUALITY)
DISCORD_CFG = CFG.get("discord", {})
DISCORD_WEBHOOK = DISCORD_CFG.get("webhook_url", "")
DISCORD_USERNAME = DISCORD_CFG.get("username", "DayZ Vision")

app = Flask(__name__)
CORS(app)

shared = {
    "motion_detected": False,
    "motion_score": 0,
    "zone": "NONE",
    "x": 0, "y": 0, "w": 0, "h": 0,
    "last_motion_time": 0.0,
    "status": "starting",
    "source": f"twitch.tv/{TWITCH_CHANNEL}",
    "pipeline": "none",       # which pipeline triggered: mog2 / diff / flow
    "dark_frame": False,
}

LAST_VISION_ALERT = 0.0


@app.route("/vision")
def vision():
    return jsonify(shared)


# ── Stream helpers ────────────────────────────────────────────────────────────

def get_stream_url(channel: str, quality: str) -> str:
    result = subprocess.run(
        ["streamlink", "--stream-url", f"twitch.tv/{channel}", quality],
        capture_output=True, text=True, timeout=20,
    )
    url = result.stdout.strip()
    if not url:
        raise RuntimeError(result.stderr.strip())
    return url


def open_ffmpeg_video(stream_url: str) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",
        "-i", stream_url,
        "-an",
        "-vf", f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}",
        "-pix_fmt", "bgr24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    return subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8,
    )


def read_frame(proc: subprocess.Popen):
    frame_size = FRAME_WIDTH * FRAME_HEIGHT * 3
    raw = proc.stdout.read(frame_size)
    if len(raw) != frame_size:
        return None
    frame = np.frombuffer(raw, dtype=np.uint8).copy()
    return frame.reshape((FRAME_HEIGHT, FRAME_WIDTH, 3))


# ── Zone classifier ───────────────────────────────────────────────────────────

def classify_zone(cx: int, cy: int, frame_w: int, frame_h: int) -> str:
    h = "LEFT" if cx < frame_w / 3 else ("CENTER" if cx < 2 * frame_w / 3 else "RIGHT")
    v = "UPPER" if cy < frame_h / 3 else ("MIDDLE" if cy < 2 * frame_h / 3 else "LOWER")
    return f"{v}-{h}"


# ── Discord ───────────────────────────────────────────────────────────────────

def send_vision_discord_alert(zone, motion_score, pipeline):
    global LAST_VISION_ALERT
    if not DISCORD_WEBHOOK:
        return
    now = time.time()
    if now - LAST_VISION_ALERT < DISCORD_ALERT_COOLDOWN:
        return
    LAST_VISION_ALERT = now
    ts = time.strftime("%H:%M:%S")
    payload = {
        "username": DISCORD_USERNAME,
        "embeds": [{
            "title": "👁️ VISUAL MOTION detected",
            "color": 0x44AAFF,
            "description": f"Stream: twitch.tv/{TWITCH_CHANNEL}",
            "fields": [
                {"name": "zone",     "value": zone,          "inline": True},
                {"name": "score",    "value": str(motion_score), "inline": True},
                {"name": "pipeline", "value": pipeline,      "inline": True},
                {"name": "time",     "value": ts,            "inline": True},
            ],
            "footer": {"text": "dayz_vision.py"},
        }],
    }
    try:
        r = requests.post(DISCORD_WEBHOOK, json=payload, timeout=4)
        if r.status_code not in (200, 204):
            print(f"[vision discord] warn HTTP {r.status_code}")
    except Exception as e:
        print(f"[vision discord] error: {e}")


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(frame: np.ndarray, dark: bool) -> np.ndarray:
    """
    Return a sharpened, contrast-enhanced gray frame.
    In dark scenes, apply CLAHE to recover shadow detail.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if dark:
        # Adaptive histogram equalisation — lifts shadow detail dramatically
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    # Unsharp mask — counters Twitch's DCT block blurring
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    return gray


def build_kernel(size: int = 5) -> np.ndarray:
    return np.ones((size, size), np.uint8)


# ── Pipeline 1: MOG2 (fast motion) ───────────────────────────────────────────

def mog2_mask(subtractor, gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    fg = subtractor.apply(blurred)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    k = build_kernel(5)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.dilate(fg, k, iterations=2)
    return fg


# ── Pipeline 2: Frame-difference (slow / absorbed motion) ────────────────────

def diff_mask(gray: np.ndarray, prev_gray: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(gray, prev_gray)
    _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    k = build_kernel(5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.dilate(mask, k, iterations=2)
    return mask


# ── Pipeline 3: Optical flow (dark / compressed scenes) ──────────────────────

def flow_mask(gray: np.ndarray, prev_gray: np.ndarray) -> np.ndarray:
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray,
        None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2,
        flags=0,
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mask = (mag > FLOW_MAGNITUDE_THRESHOLD).astype(np.uint8) * 255
    k = build_kernel(5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.dilate(mask, k, iterations=2)
    return mask.astype(np.uint8)


# ── Contour scoring ───────────────────────────────────────────────────────────

def score_contours(mask: np.ndarray):
    """
    Returns (best_box, total_score).
    best_box = {x, y, w, h, area} or None.
    """
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    best_box = None
    total = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_CONTOUR_AREA:
            continue
        total += int(area)
        x, y, w, h = cv2.boundingRect(c)
        if best_box is None or area > best_box["area"]:
            best_box = {"x": x, "y": y, "w": w, "h": h, "area": area}
    return best_box, total


# ── Temporal consistency buffer ───────────────────────────────────────────────
# Require motion in N of the last M frames to confirm detection.
# This kills Twitch compression artifacts (single-frame noise).

CONFIRM_WINDOW = 4   # frames to look back
CONFIRM_MIN    = 2   # hits needed within that window

motion_history: deque = deque(maxlen=CONFIRM_WINDOW)


def confirmed(hit: bool) -> bool:
    motion_history.append(1 if hit else 0)
    return sum(motion_history) >= CONFIRM_MIN


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_motion_detector():
    backoff = 3
    max_backoff = 60

    while True:
        proc = None
        try:
            shared["status"] = "resolving"
            print(f"[vision] resolving twitch.tv/{TWITCH_CHANNEL} ...")

            stream_url = get_stream_url(TWITCH_CHANNEL, STREAM_QUALITY)
            proc = open_ffmpeg_video(stream_url)

            shared["status"] = "watching"
            print(f"[vision] stream open: twitch.tv/{TWITCH_CHANNEL}")
            backoff = 3

            subtractor = cv2.createBackgroundSubtractorMOG2(
                history=MOG2_HISTORY,
                varThreshold=MOG2_VAR_THRESHOLD,
                detectShadows=False,
            )

            prev_gray = None
            last_trigger_time = 0.0
            motion_history.clear()

            while True:
                frame = read_frame(proc)
                if frame is None:
                    shared["status"] = "reconnecting"
                    print(f"[vision] stream dropped — reconnecting in {backoff}s")
                    proc.kill()
                    time.sleep(backoff)
                    backoff = min(backoff * 2, max_backoff)
                    break

                frame_h, frame_w = frame.shape[:2]
                mean_brightness = int(cv2.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[0])
                dark = mean_brightness < DARK_FRAME_THRESHOLD

                gray = preprocess(frame, dark)

                # ── Run all three pipelines ───────────────────────────────
                mog_mask = mog2_mask(subtractor, gray)
                mog_box, mog_score = score_contours(mog_mask)

                best_box, motion_score, active_pipeline = None, 0, "none"

                if mog_box and mog_score >= MOTION_SCORE_TRIGGER:
                    best_box, motion_score = mog_box, mog_score
                    active_pipeline = "mog2"

                if prev_gray is not None:
                    df_mask = diff_mask(gray, prev_gray)
                    df_box, df_score = score_contours(df_mask)

                    fl_mask = flow_mask(gray, prev_gray)
                    fl_box, fl_score = score_contours(fl_mask)
                    fl_pixel_count = int(np.count_nonzero(fl_mask))

                    # Frame-diff wins if it catches something MOG2 missed
                    if df_box and df_score >= DIFF_SCORE_TRIGGER:
                        if motion_score == 0 or df_score > motion_score:
                            best_box, motion_score = df_box, df_score
                            active_pipeline = "diff"

                    # Optical flow wins in dark scenes
                    if dark and fl_box and fl_pixel_count >= FLOW_PIXEL_COUNT_TRIGGER:
                        if motion_score == 0 or fl_score > motion_score:
                            best_box, motion_score = fl_box, fl_score
                            active_pipeline = "flow"

                    # Fuse: combine diff + flow in dark scenes for final mask
                    if dark and prev_gray is not None:
                        fused = cv2.bitwise_or(df_mask, fl_mask)
                        fused_box, fused_score = score_contours(fused)
                        if fused_box and fused_score > motion_score:
                            best_box, motion_score = fused_box, fused_score
                            active_pipeline = "fused"

                prev_gray = gray.copy()

                # ── Temporal confirmation ─────────────────────────────────
                raw_hit = best_box is not None and motion_score > 0
                if not confirmed(raw_hit):
                    best_box = None

                now = time.time()

                if best_box:
                    x, y, w, h = best_box["x"], best_box["y"], best_box["w"], best_box["h"]
                    cx, cy = x + w // 2, y + h // 2
                    zone = classify_zone(cx, cy, frame_w, frame_h)
                    last_trigger_time = now

                    shared.update({
                        "motion_detected": True,
                        "motion_score": motion_score,
                        "zone": zone,
                        "x": x, "y": y, "w": w, "h": h,
                        "last_motion_time": now,
                        "status": "watching",
                        "source": f"twitch.tv/{TWITCH_CHANNEL}",
                        "pipeline": active_pipeline,
                        "dark_frame": dark,
                    })

                   # send_vision_discord_alert(zone, motion_score, active_pipeline)

                    if SHOW_DEBUG_WINDOW:
                        color = {
                            "mog2": (0, 255, 0),
                            "diff": (0, 200, 255),
                            "flow": (255, 100, 0),
                            "fused": (180, 0, 255),
                        }.get(active_pipeline, (255, 255, 255))

                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(
                            frame,
                            f"{active_pipeline.upper()} {zone} [{motion_score}]",
                            (x, max(25, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                        )

                else:
                    still_held = (now - last_trigger_time) <= ALERT_HOLD_SECONDS
                    shared.update({
                        "motion_detected": still_held,
                        "motion_score": motion_score,
                        "zone": shared["zone"] if still_held else "NONE",
                        "status": "watching",
                        "source": f"twitch.tv/{TWITCH_CHANNEL}",
                        "pipeline": "none",
                        "dark_frame": dark,
                    })

                if SHOW_DEBUG_WINDOW:
                    # Brightness overlay
                    dark_label = f"DARK({mean_brightness})" if dark else f"LIT({mean_brightness})"
                    cv2.putText(frame, dark_label, (8, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 50), 1)

                    cv2.imshow("DayZ Twitch Vision", frame)
                    cv2.imshow("MOG2 Mask", mog_mask)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        proc.kill()
                        cv2.destroyAllWindows()
                        return

        except KeyboardInterrupt:
            if proc:
                proc.kill()
            cv2.destroyAllWindows()
            print("\n[vision] shutdown")
            return

        except Exception as e:
            shared["status"] = "error"
            print(f"[vision] error: {e}")
            print(f"[vision] retrying in {backoff}s")
            if proc:
                proc.kill()
            time.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)


if __name__ == "__main__":
    flask_thread = threading.Thread(
        target=lambda: app.run(
            host=VISION_HOST, port=VISION_PORT,
            debug=False, use_reloader=False,
        ),
        daemon=True,
    )
    flask_thread.start()

    print(f"[vision] API at http://{VISION_HOST}:{VISION_PORT}/vision")
    print(f"[vision] source twitch.tv/{TWITCH_CHANNEL}")
    print("[vision] press q in preview window to quit")

    run_motion_detector()
