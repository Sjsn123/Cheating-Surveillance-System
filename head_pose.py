import cv2
import dlib
import numpy as np
import math
from collections import deque

# --- Models ---
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("model/shape_predictor_68_face_landmarks.dat")

# 3D model points (nose, chin, eye corners, mouth corners)
MODEL_POINTS = np.array([
    (0.0,   0.0,   0.0),     # Nose tip (30)
    (0.0,  -50.0, -10.0),    # Chin (8)
    (-30.0, 40.0, -10.0),    # Left eye outer (36)
    (30.0,  40.0, -10.0),    # Right eye outer (45)
    (-25.0,-30.0, -10.0),    # Left mouth corner (48)
    (25.0, -30.0, -10.0)     # Right mouth corner (54)
], dtype=np.float64)

# Camera intrinsics (approx for 640x480)
FOCAL_LENGTH = 640.0
CENTER = (320.0, 240.0)
CAMERA_MATRIX = np.array([
    [FOCAL_LENGTH, 0, CENTER[0]],
    [0, FOCAL_LENGTH, CENTER[1]],
    [0, 0, 1]
], dtype=np.float64)
DIST_COEFFS = np.zeros((4, 1))  # assume no distortion

# Thresholds (relaxed)
PITCH_THRESHOLD = 15.0
YAW_THRESHOLD   = 20.0
ROLL_THRESHOLD  = 15.0

# Smoothing
HIST = 10
yaw_hist = deque(maxlen=HIST)
pitch_hist = deque(maxlen=HIST)
roll_hist = deque(maxlen=HIST)

def _angles_from_points(image_points):
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, CAMERA_MATRIX, DIST_COEFFS, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw   = math.atan2(-R[2, 0], sy)
        roll  = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw   = math.atan2(-R[2, 0], sy)
        roll  = 0.0
    return np.degrees([pitch, yaw, roll])

def _smooth_append(hist, val):
    hist.append(float(val))
    return float(np.mean(hist)) if len(hist) else float(val)

def process_head_pose(frame, calibrated_angles=None):
    """
    If calibrated_angles is None:
        returns (frame, (pitch, yaw, roll))  # for calibration collection
    Else:
        returns (frame, direction_string)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    if not faces:
        # During calibration return None angles; after calibration say "Looking at Screen" to avoid spurious warning
        return frame, None if calibrated_angles is None else "Looking at Screen"

    face = faces[0]
    lm = predictor(gray, face)

    pts = np.array([
        (lm.part(30).x, lm.part(30).y),  # Nose
        (lm.part(8).x,  lm.part(8).y),   # Chin
        (lm.part(36).x, lm.part(36).y),  # Left eye
        (lm.part(45).x, lm.part(45).y),  # Right eye
        (lm.part(48).x, lm.part(48).y),  # Left mouth
        (lm.part(54).x, lm.part(54).y),  # Right mouth
    ], dtype=np.float64)

    ang = _angles_from_points(pts)
    if ang is None:
        return frame, None if calibrated_angles is None else "Looking at Screen"

    pitch = _smooth_append(pitch_hist, ang[0])
    yaw   = _smooth_append(yaw_hist,   ang[1])
    roll  = _smooth_append(roll_hist,  ang[2])

    if calibrated_angles is None:
        # Return numeric tuple for calibration aggregation
        return frame, (float(pitch), float(yaw), float(roll))

    # Use offsets (ensure float)
    p0, y0, r0 = [float(x) for x in calibrated_angles[:3]]
    dp = float(pitch - p0)
    dy = float(yaw   - y0)
    dr = float(roll  - r0)

    # Decide direction (with tolerances)
    if abs(dy) <= YAW_THRESHOLD and abs(dp) <= PITCH_THRESHOLD and abs(dr) <= ROLL_THRESHOLD:
        direction = "Looking at Screen"
    elif dy < -YAW_THRESHOLD:
        direction = "Looking Left"
    elif dy > YAW_THRESHOLD:
        direction = "Looking Right"
    elif dp > PITCH_THRESHOLD:
        direction = "Looking Down"
    elif dp < -PITCH_THRESHOLD:
        direction = "Looking Up"
    else:
        direction = "Looking at Screen"

    # (Optional) draw a simple axis line (nose forward)
    nose = (int(pts[0, 0]), int(pts[0, 1]))
    cv2.circle(frame, nose, 3, (0, 255, 255), -1)

    return frame, direction
