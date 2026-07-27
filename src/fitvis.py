#!/usr/bin/env python3
"""
FitVis - Computer Vision Gym Assistant
============================================================
Analyzes squats and bicep curls in real time (webcam or video),
computes joint angles with MediaPipe Pose, and displays live
form feedback on screen.

Usage:
    python fitvis.py

Controls while running:
    1       -> switch to squat
    2       -> switch to bicep curl
    r       -> reset the rep counter
    q / ESC -> quit
"""

import os
import sys
import ssl
import time
import math
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

MODEL_NAME = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".fitvis", "models")
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
VISIBILITY_THRESHOLD = 0.4

WINDOW_NAME = "FitVis"

# Standard MediaPipe Pose landmark indices (BlazePose topology, 33 points)
LM_INDEX = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_foot_index": 31, "r_foot_index": 32,
}

SKELETON_EDGES = [
    ("l_shoulder", "r_shoulder"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("l_ankle", "l_foot_index"), ("r_ankle", "r_foot_index"),
]

# Minimalist palette (inspired by Apple's system colors)
COLOR_BG_BAR = (28, 28, 30)       # overlay bar background (BGR)
COLOR_TEXT = (245, 245, 247)      # primary text
COLOR_SUBTEXT = (150, 150, 155)   # secondary text
COLOR_WARNING = (10, 159, 255)    # amber (BGR)
COLOR_GOOD = (88, 209, 48)        # green (BGR)
COLOR_NEUTRAL = (200, 150, 100)   # soft blue (BGR)
COLOR_LINE = (215, 210, 210)      # skeleton lines
COLOR_JOINT = (255, 132, 10)      # key joints (BGR)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


# ---------------------------------------------------------------------------
# MODEL DOWNLOAD (one-time, cached locally)
# ---------------------------------------------------------------------------

def _ssl_context():
    """Build an SSL context with a trusted CA bundle.

    On some macOS Python installs (python.org, Homebrew), Python does not
    use the system's root certificates, which makes any HTTPS download
    fail with CERTIFICATE_VERIFY_FAILED. Using certifi's bundled CA file
    sidesteps that, regardless of how Python was installed.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_with_progress(url, dest_path, context):
    with urllib.request.urlopen(url, context=context) as response:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        block_size = 65536
        with open(dest_path, "wb") as out_file:
            while True:
                block = response.read(block_size)
                if not block:
                    break
                out_file.write(block)
                downloaded += len(block)
                if total > 0:
                    pct = min(100, downloaded * 100 // total)
                    sys.stdout.write(f"\r  {pct}%")
                    sys.stdout.flush()


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading pose model (one-time, ~5-10 MB)...")

    try:
        _download_with_progress(MODEL_URL, MODEL_PATH, _ssl_context())
        print("\nModel ready.")
    except Exception as exc:
        print(f"\nCould not download the model: {exc}")
        print("Check your internet connection and try again.")
        print("If this is a CERTIFICATE_VERIFY_FAILED error on macOS, run:")
        print("  pip install --upgrade certifi")
        sys.exit(1)


# ---------------------------------------------------------------------------
# GEOMETRY
# ---------------------------------------------------------------------------

def calculate_angle(a, b, c):
    """Angle in degrees at vertex b, formed by points a-b-c."""
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) or 1e-6
    cos_angle = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return math.degrees(math.acos(cos_angle))


def angle_from_vertical(top_pt, bottom_pt):
    """How much the top->bottom segment leans away from vertical."""
    dx = top_pt[0] - bottom_pt[0]
    dy = top_pt[1] - bottom_pt[1]
    return math.degrees(math.atan2(abs(dx), abs(dy) or 1e-6))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def extract_points(landmarks, w, h):
    """dict name -> (x_px, y_px, visibility) for a single frame."""
    pts = {}
    for name, idx in LM_INDEX.items():
        lm = landmarks[idx]
        vis = lm.visibility if lm.visibility is not None else 1.0
        pts[name] = (lm.x * w, lm.y * h, vis)
    return pts


def pick_side(pts, joints):
    l_vis = sum(pts[f"l_{j}"][2] for j in joints)
    r_vis = sum(pts[f"r_{j}"][2] for j in joints)
    return "l" if l_vis >= r_vis else "r"


def side_visible(pts, side, joints):
    return all(pts[f"{side}_{j}"][2] >= VISIBILITY_THRESHOLD for j in joints)


# ---------------------------------------------------------------------------
# EXERCISE ANALYSIS
# ---------------------------------------------------------------------------

class SquatTracker:
    NAME = "Squat"
    JOINTS = ["shoulder", "hip", "knee", "ankle"]

    # Trigger thresholds (lenient, just detect that the movement started)
    DOWN_ANGLE = 140
    UP_ANGLE = 160
    # Strict good-form threshold (must go past this for correct depth;
    # otherwise the rep still counts but gets flagged)
    GOOD_DEPTH_ANGLE = 100
    MAX_TORSO_LEAN = 45

    def __init__(self):
        self.stage = "up"
        self.reps = 0
        self._min_knee = 180.0
        self._max_lean = 0.0

    def reset(self):
        self.__init__()

    def update(self, pts):
        side = pick_side(pts, self.JOINTS)
        if not side_visible(pts, side, self.JOINTS):
            return {"reps": self.reps, "status": "neutral",
                    "message": "Full body not detected"}

        hip = pts[f"{side}_hip"]
        knee = pts[f"{side}_knee"]
        ankle = pts[f"{side}_ankle"]
        shoulder = pts[f"{side}_shoulder"]

        knee_angle = calculate_angle(hip, knee, ankle)
        torso_lean = angle_from_vertical(shoulder, hip)

        self._min_knee = min(self._min_knee, knee_angle)
        self._max_lean = max(self._max_lean, torso_lean)

        message, status = None, "neutral"

        if knee_angle < self.DOWN_ANGLE and self.stage == "up":
            self.stage = "down"
        elif knee_angle > self.UP_ANGLE and self.stage == "down":
            self.stage = "up"
            self.reps += 1
            issues = []
            if self._min_knee > self.GOOD_DEPTH_ANGLE:
                issues.append("Go lower: increase your squat depth")
            if self._max_lean > self.MAX_TORSO_LEAN:
                issues.append("Keep your torso more upright")
            message = issues[0] if issues else "Good depth and posture"
            status = "warning" if issues else "good"
            self._min_knee, self._max_lean = 180.0, 0.0

        if message is None:
            if self.stage == "down" and torso_lean > self.MAX_TORSO_LEAN:
                message, status = "Keep your torso more upright", "warning"
            elif self.stage == "down":
                message, status = "Going down...", "neutral"
            else:
                message, status = "Ready, start lowering", "neutral"

        return {"reps": self.reps, "status": status, "message": message,
                "side": side, "angles": {"Knee": knee_angle, "Torso": torso_lean}}


class CurlTracker:
    NAME = "Bicep Curl"
    JOINTS = ["shoulder", "elbow", "wrist", "hip"]

    # Trigger thresholds (lenient, just detect that the movement started)
    EXTENDED_ANGLE = 150
    CONTRACTED_ANGLE = 100
    # Strict good-form thresholds (full range of motion)
    MIN_ROM_EXTENSION = 160
    MAX_ROM_CONTRACTION = 70
    MAX_ELBOW_DRIFT = 0.35
    MAX_SHOULDER_SWING = 0.12

    def __init__(self):
        self.stage = "extended"
        self.reps = 0
        self._min_elbow = 180.0
        self._max_elbow = 0.0
        self._shoulder_x = []

    def reset(self):
        self.__init__()

    def update(self, pts):
        side = pick_side(pts, self.JOINTS)
        if not side_visible(pts, side, self.JOINTS):
            return {"reps": self.reps, "status": "neutral",
                    "message": "Full arm not detected"}

        shoulder = pts[f"{side}_shoulder"]
        elbow = pts[f"{side}_elbow"]
        wrist = pts[f"{side}_wrist"]
        hip = pts[f"{side}_hip"]

        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        torso_len = dist(shoulder, hip) or 1e-6
        elbow_drift = abs(elbow[0] - shoulder[0]) / torso_len

        self._min_elbow = min(self._min_elbow, elbow_angle)
        self._max_elbow = max(self._max_elbow, elbow_angle)
        self._shoulder_x.append(shoulder[0])

        message, status = None, "neutral"

        if elbow_angle < self.CONTRACTED_ANGLE and self.stage == "extended":
            self.stage = "contracted"
        elif elbow_angle > self.EXTENDED_ANGLE and self.stage == "contracted":
            self.stage = "extended"
            self.reps += 1
            issues = []
            if self._max_elbow < self.MIN_ROM_EXTENSION:
                issues.append("Fully extend your arm")
            if self._min_elbow > self.MAX_ROM_CONTRACTION:
                issues.append("Curl higher: complete the contraction")
            if self._shoulder_x:
                swing = (max(self._shoulder_x) - min(self._shoulder_x)) / torso_len
                if swing > self.MAX_SHOULDER_SWING:
                    issues.append("Avoid swinging your shoulders")
            message = issues[0] if issues else "Good range of motion"
            status = "warning" if issues else "good"
            self._min_elbow, self._max_elbow = 180.0, 0.0
            self._shoulder_x = []

        if message is None:
            if elbow_drift > self.MAX_ELBOW_DRIFT:
                message, status = "Keep your elbow close to your torso", "warning"
            elif self.stage == "contracted":
                message, status = "Curling up...", "neutral"
            else:
                message, status = "Ready for the curl", "neutral"

        return {"reps": self.reps, "status": status, "message": message,
                "side": side, "angles": {"Elbow": elbow_angle}}


# ---------------------------------------------------------------------------
# DRAWING (minimalist style)
# ---------------------------------------------------------------------------

def draw_translucent_rect(frame, pt1, pt2, color, alpha=0.75):
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_skeleton(frame, pts):
    for a, b in SKELETON_EDGES:
        pa, pb = pts[a], pts[b]
        if pa[2] < VISIBILITY_THRESHOLD or pb[2] < VISIBILITY_THRESHOLD:
            continue
        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                  COLOR_LINE, 2, cv2.LINE_AA)
    for name, (x, y, vis) in pts.items():
        if vis < VISIBILITY_THRESHOLD:
            continue
        cv2.circle(frame, (int(x), int(y)), 4, COLOR_JOINT, -1, cv2.LINE_AA)


def status_color(status):
    return {"good": COLOR_GOOD, "warning": COLOR_WARNING}.get(status, COLOR_NEUTRAL)


def draw_ui(frame, exercise_name, result, fps):
    h, w = frame.shape[:2]

    # Top bar
    draw_translucent_rect(frame, (0, 0), (w, 64), COLOR_BG_BAR, 0.75)
    cv2.putText(frame, "FitVis", (20, 42), FONT_BOLD, 1.0, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(frame, exercise_name, (150, 42), FONT, 0.8, COLOR_SUBTEXT, 1, cv2.LINE_AA)

    # Rep counter (top right)
    reps_text = str(result.get("reps", 0))
    (tw, th), _ = cv2.getTextSize(reps_text, FONT_BOLD, 1.3, 2)
    cv2.putText(frame, reps_text, (w - tw - 30, 46), FONT_BOLD, 1.3, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(frame, "REPS", (w - tw - 30, 60), FONT, 0.4, COLOR_SUBTEXT, 1, cv2.LINE_AA)

    # Bottom feedback bar
    bar_top = h - 70
    draw_translucent_rect(frame, (0, bar_top), (w, h), COLOR_BG_BAR, 0.75)
    color = status_color(result.get("status", "neutral"))
    cv2.rectangle(frame, (0, bar_top), (6, h), color, -1)
    message = result.get("message", "")
    cv2.putText(frame, message, (24, bar_top + 32), FONT, 0.75, COLOR_TEXT, 2, cv2.LINE_AA)

    hints = "1 Squat   2 Curl   R Reset   Q Quit"
    cv2.putText(frame, hints, (24, bar_top + 56), FONT, 0.5, COLOR_SUBTEXT, 1, cv2.LINE_AA)

    fps_text = f"{fps:.0f} FPS"
    (fw, _), _ = cv2.getTextSize(fps_text, FONT, 0.5, 1)
    cv2.putText(frame, fps_text, (w - fw - 20, bar_top + 56), FONT, 0.5, COLOR_SUBTEXT, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# VIDEO SOURCE SELECTION
# ---------------------------------------------------------------------------

def choose_source():
    print("\nFitVis - Select video source")
    print("  [1] Webcam")
    print("  [2] Video file")
    choice = input("Option (1/2, Enter = webcam): ").strip() or "1"

    if choice == "2":
        path = None
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="Select a video",
                filetypes=[("Videos", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")],
            )
            root.destroy()
        except Exception:
            pass
        if not path:
            path = input("Video file path: ").strip()
        if not path or not os.path.exists(path):
            print("Invalid file.")
            sys.exit(1)
        return path

    cam_index = input("Camera index (Enter = 0): ").strip()
    return int(cam_index) if cam_index else 0


# ---------------------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------------------

def main():
    ensure_model()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    source = choose_source()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Could not open the video source.")
        sys.exit(1)

    trackers = {"squat": SquatTracker(), "curl": CurlTracker()}
    current = "squat"

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    prev_time = time.time()
    start_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1) if isinstance(source, int) else frame
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)

        result_mp = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result_mp.pose_landmarks:
            pts = extract_points(result_mp.pose_landmarks[0], w, h)
            draw_skeleton(frame, pts)
            result = trackers[current].update(pts)
        else:
            result = {"reps": trackers[current].reps, "status": "neutral",
                      "message": "Person not detected in frame"}

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_ui(frame, trackers[current].NAME, result, fps)
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("1"):
            current = "squat"
        elif key == ord("2"):
            current = "curl"
        elif key == ord("r"):
            trackers[current].reset()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
