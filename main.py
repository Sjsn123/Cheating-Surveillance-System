# main.py
import cv2
import os
import time
import csv
import numpy as np
import sys
import winsound
from head_pose import process_head_pose
from eye_movement import process_eye_movement
from hand_gestures import process_hand_gestures
from mobile_detection import process_mobile_detection
from face_detection import detect_faces
from voice_record import VoiceRecorder

try:
    import sounddevice as sd
    HAVE_SOUNDDEVICE = True
except Exception:
    HAVE_SOUNDDEVICE = False

# ---------------- CONFIG ----------------
LOG_DIR = "log"
os.makedirs(LOG_DIR, exist_ok=True)
EVENT_CSV = os.path.join(LOG_DIR, "events.csv")
VIDEO_FILE = os.path.join(LOG_DIR, f"session_{int(time.time())}.mp4")
AUDIO_FILE = os.path.join(LOG_DIR, f"session_{int(time.time())}.wav")
FRAME_W, FRAME_H = 640, 480
FPS = 20.0
CALIBRATION_SECONDS = 5.0
CALIBRATION_MIN_SAMPLES = 10
WARNING_LIMIT = 3
SUSTAIN_TIME = 2.5
TALKING_THRESHOLD = 0.008

# ---------------- STATE ----------------
calibration_samples = []
calibrated_angles = None
calibration_start = None
warnings_count = 0
head_timer = eye_timer = hand_timer = None
exam_started = False
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(VIDEO_FILE, fourcc, FPS, (FRAME_W, FRAME_H))
if not os.path.exists(EVENT_CSV):
    with open(EVENT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "event", "evidence_file"])

recorder = VoiceRecorder(filename=AUDIO_FILE)

# ---------------- FUNCTIONS ----------------
def log_event(event, frame=None):
    global warnings_count
    ts = int(time.time())
    fname = ""
    if frame is not None:
        fname = os.path.join(LOG_DIR, f"{event}_{ts}.png")
        cv2.imwrite(fname, frame)
    with open(EVENT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([ts, event, fname])
    print(f"[EVENT] {event} -> {fname}")
    return fname

def add_warning(reason, frame):
    global warnings_count
    warnings_count += 1
    log_event(f"warning_{warnings_count}_{reason}", frame)

def is_talking(sample_sec=0.7, samplerate=16000, thresh=TALKING_THRESHOLD):
    if not HAVE_SOUNDDEVICE or not exam_started:
        return False
    try:
        rec = sd.rec(int(sample_sec * samplerate), samplerate=samplerate, channels=1, blocking=True)
        vol = float(np.linalg.norm(rec) / rec.size)
        return vol > thresh
    except Exception as e:
        print("Sound error:", e)
        return False

def check_sustained(flag, timer_ref, reason, frame):
    if flag:
        if timer_ref is None:
            timer_ref = time.time()
        elif time.time() - timer_ref >= SUSTAIN_TIME:
            add_warning(reason, frame)
            timer_ref = None
    else:
        timer_ref = None
    return timer_ref

def draw_status_overlay(frame):
    cv2.rectangle(frame, (0, FRAME_H-70), (FRAME_W, FRAME_H), (20,20,20), -1)
    cv2.putText(frame, f"Warnings: {warnings_count}/{WARNING_LIMIT}", (10, FRAME_H-40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
    cv2.putText(frame, "Press 'n' to start exam, 'q' to quit",
                (10, FRAME_H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

def stop_everything(cap):
    cap.release()
    out.release()
    recorder.stop()
    cv2.destroyAllWindows()

def run_proctoring(frame_callback=None):
    """
    frame_callback(frame) -> Streamlit or GUI can pass frames here for display
    """
    global calibration_samples, calibrated_angles, calibration_start
    global head_timer, eye_timer, hand_timer, warnings_count, exam_started

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    calibration_start = time.time()

    print("Calibration started: keep your head straight, look at the screen.")
    recorder.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        # ---- Calibration ----
        if calibrated_angles is None:
            elapsed = time.time() - calibration_start
            cv2.putText(frame, f"Calibrating... hold still ({max(0, CALIBRATION_SECONDS - elapsed):.1f}s)",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            _, angles = process_head_pose(frame, None)
            if angles is not None:
                calibration_samples.append(angles)
            if elapsed >= CALIBRATION_SECONDS and len(calibration_samples) >= CALIBRATION_MIN_SAMPLES:
                calibrated_angles = np.median(np.array(calibration_samples, dtype=float), axis=0)
                log_event("calibration_complete", frame)
            if frame_callback:
                frame_callback(frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('n'):
                exam_started = True
            continue

        # ---- Monitoring ----
        faces = detect_faces(frame)
        if len(faces) > 1:
            log_event("multiple_people_detected", frame)
            cv2.putText(frame, "MULTIPLE PEOPLE DETECTED - EXAM TERMINATED", (30, FRAME_H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
            stop_everything(cap)
            sys.exit(0)

        frame, head_dir = process_head_pose(frame, calibrated_angles)
        frame, eye_dir = process_eye_movement(frame)
        frame, hand_alert = process_hand_gestures(frame)
        frame, mobile_detected = process_mobile_detection(frame)

        if mobile_detected:
            winsound.Beep(1000, 700)
            log_event("mobile_detected_exam_terminated", frame)
            stop_everything(cap)
            sys.exit(0)

        talking_now = is_talking(sample_sec=0.4) if HAVE_SOUNDDEVICE else False
        if talking_now and exam_started:
            add_warning("talking_detected", frame)

        head_bad = head_dir not in ("Looking at Screen", "Forward", "Unknown")
        eye_bad = eye_dir not in ("Looking Center", "Looking Forward", "Center")
        hand_bad = bool(hand_alert)

        head_timer = check_sustained(head_bad, head_timer, f"head_{head_dir.replace(' ','')}", frame)
        eye_timer = check_sustained(eye_bad, eye_timer, f"eyes_{eye_dir.replace(' ','')}", frame)
        hand_timer = check_sustained(hand_bad, hand_timer, "hands_alert", frame)

        draw_status_overlay(frame)

        if frame_callback:
            frame_callback(frame)

        if warnings_count >= WARNING_LIMIT:
            log_event("max_warnings_reached", frame)
            stop_everything(cap)
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('n'):
            exam_started = True

    stop_everything(cap)
    print("Session saved to:", VIDEO_FILE)
    print("Audio saved to:", AUDIO_FILE)
    print("Events logged at:", EVENT_CSV)

if __name__ == "__main__":
    run_proctoring()
