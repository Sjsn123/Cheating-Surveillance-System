import cv2
from cvzone.HandTrackingModule import HandDetector
import math
from collections import deque

detector = HandDetector(detectionCon=0.7, maxHands=2)

# Track last N centers to estimate speed
HIST = 6
centers_hist = deque(maxlen=HIST)

# Tunables
PIXEL_SPEED_THRESHOLD = 35.0  # frame-to-frame center movement (px)
FACE_LINE_Y_RATIO = 0.45      # top half considered "face zone"

def _speed(p1, p2):
    return math.hypot(p2[0]-p1[0], p2[1]-p1[1])

def process_hand_gestures(frame):
    hands, frame = detector.findHands(frame, draw=True)
    alert = False

    if hands:
        # Consider the most confident hand
        h = hands[0]
        cx, cy = h['center']
        centers_hist.append((cx, cy))
        if len(centers_hist) >= 2:
            v = _speed(centers_hist[-2], centers_hist[-1])
            if v > PIXEL_SPEED_THRESHOLD:
                alert = True

        # If hand bbox center is in upper part of frame -> likely near/over face
        H = frame.shape[0]
        face_line_y = int(H * FACE_LINE_Y_RATIO)
        cv2.line(frame, (0, face_line_y), (frame.shape[1], face_line_y), (80, 80, 80), 1)

        x, y, w, hbox = h['bbox']
        hand_mid_y = int(y + hbox/2)
        if hand_mid_y < face_line_y:
            alert = True

        # Draw label
        cv2.putText(frame, f"Hand v>thresh:{'YES' if alert else 'NO'}",
                    (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if alert else (0, 200, 0), 2)
    else:
        centers_hist.clear()

    return frame, alert
