"""Shared settings and functions for collect.py, train.py and demo.py."""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_FILE = ROOT / "model.pt"
POSE_MODEL_FILE = ROOT / "pose_model.joblib"   # final-movement model
POSE_FRAMES = 5       # last 5 of the 30 frames (about 0.3 s) = "final movement"
HAND_FILE = ROOT / "hand_landmarker.task"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task")

# NinaPro DB1 movements. Names and order: Atzori et al., BioRob 2012, Table I.
EXERCISES = {
    "A": [  # finger movements
        "Index flexion", "Index extension",
        "Middle flexion", "Middle extension",
        "Ring flexion", "Ring extension",
        "Little finger flexion", "Little finger extension",
        "Thumb adduction", "Thumb abduction",
        "Thumb flexion", "Thumb extension",
    ],
    "B": [  # hand postures (1-8) and wrist movements (9-17)
        "Thumb up",
        "Ring+little flexed, thumb over them and middle",
        "Ring and little finger flexion",
        "Thumb opposing base of little finger",
        "Finger abduction",
        "Fingers flexed together",
        "Pointing index",
        "Fingers closed together",
        "Wrist supination (middle finger axis)",
        "Wrist pronation (middle finger axis)",
        "Wrist supination (little finger axis)",
        "Wrist pronation (little finger axis)",
        "Wrist flexion",
        "Wrist extension",
        "Wrist radial deviation",
        "Wrist ulnar deviation",
        "Wrist extension with closed hand",
    ],
    "C": [  # grasps and functional movements
        "Large diameter grasp", "Small diameter grasp", "Fixed hook",
        "Index finger extension grasp", "Medium wrap", "Ring grasp",
        "Prismatic four-finger grasp", "Stick grasp", "Writing tripod",
        "Power sphere", "Three-finger sphere", "Precision sphere",
        "Tripod", "Prismatic pinch", "Tip pinch", "Quadpod",
        "Lateral grasp", "Parallel extension", "Parallel flexion",
        "Power disk", "Open a bottle with tripod grasp",
        "Turn a screw with stick grasp",
        "Cut with index finger extension grasp",
    ],
}

# class 0 = rest, 1-12 = A, 13-29 = B, 30-52 = C
LABELS = ["Rest"] + [f"{s}{i}: {n}" for s, names in EXERCISES.items()
                     for i, n in enumerate(names, 1)]

CLIP_SECONDS = 2.0
SEQ_LEN = 30          # every clip is resampled to this many frames
N_FEATURES = 78       # 63 coordinates + 15 joint angles

# (a, b, c): angle at point b
JOINTS = [(0, 1, 2), (1, 2, 3), (2, 3, 4),
          (0, 5, 6), (5, 6, 7), (6, 7, 8),
          (0, 9, 10), (9, 10, 11), (10, 11, 12),
          (0, 13, 14), (13, 14, 15), (14, 15, 16),
          (0, 17, 18), (17, 18, 19), (18, 19, 20)]


MIN_MODEL_BYTES = 1_000_000        # the real model is several MB


def _model_help():
    return (
        "\nHow to get the hand model (hand_landmarker.task):\n"
        "1. Open this link in your browser (use another network or a phone\n"
        "   hotspot if it is blocked):\n"
        f"   {HAND_URL}\n"
        "2. Save the file with exactly the name 'hand_landmarker.task' in:\n"
        f"   {ROOT}\n"
        "3. Run the script again.\n")


def ensure_model():
    """Make sure hand_landmarker.task exists; explain clearly if it cannot."""
    if HAND_FILE.exists():
        size = HAND_FILE.stat().st_size
        if size < MIN_MODEL_BYTES:
            print(f"{HAND_FILE.name} is only {size} bytes, so the download is "
                  "broken. Delete it and download it again." + _model_help())
            raise SystemExit(1)
        return
    print("Downloading the hand landmark model (one time, a few MB)...")
    tmp = HAND_FILE.with_suffix(".part")
    try:
        urllib.request.urlretrieve(HAND_URL, tmp)
        if tmp.stat().st_size < MIN_MODEL_BYTES:
            raise OSError("incomplete download")
        tmp.replace(HAND_FILE)
    except Exception as e:                      # no internet, DNS, proxy...
        if tmp.exists():
            tmp.unlink()
        print(f"Download failed: {e}" + _model_help())
        raise SystemExit(1)


def create_detector():
    ensure_model()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        # load from memory, so folder names with spaces or other letters work
        base_options=mp.tasks.BaseOptions(model_asset_buffer=HAND_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


def open_camera(index=0):
    cap = None
    if sys.platform == "win32":                 # DirectShow opens faster on Windows
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open the camera. Close other apps that use it, "
                         "or try --camera 1.")
    return cap


def extract_features(points):
    """points: (21, 3) array -> (78,) feature vector."""
    p = points - points[0]                      # wrist becomes the origin
    p = p / (np.linalg.norm(p[9]) + 1e-6)       # remove hand size
    angles = []
    for a, b, c in JOINTS:
        u, v = p[a] - p[b], p[c] - p[b]
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
        angles.append(np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi)
    return np.concatenate([p.ravel(), angles]).astype(np.float32)


_last_ms = 0


def read_frame(cap, detector):
    """Return (mirrored frame, features or None, time in seconds)."""
    global _last_ms
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("The camera stopped sending frames.")
    frame = cv2.flip(frame, 1)
    now = time.monotonic()
    _last_ms = max(_last_ms + 1, int(now * 1000))   # must always increase
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect_for_video(image, _last_ms)
    if not result.hand_landmarks:
        return frame, None, now
    h, w = frame.shape[:2]
    for lm in result.hand_landmarks[0]:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)
    points = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[0]])
    return frame, extract_features(points), now


def resample(times, feats):
    """Turn frames recorded at any FPS into exactly SEQ_LEN frames."""
    t = np.asarray(times)
    f = np.stack(feats)
    new_t = np.linspace(t[0], t[-1], SEQ_LEN)
    return np.stack([np.interp(new_t, t, f[:, i]) for i in range(f.shape[1])],
                    axis=1).astype(np.float32)


def put_text(frame, text, line=0, color=(0, 255, 255)):
    pos = (10, 30 + 32 * line)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
