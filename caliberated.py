import cv2
from head_pose import process_head_pose

cap = cv2.VideoCapture(0)

# ---- Step 1: Calibration ----
print("Calibration: Please look straight at the screen...")
calibration_samples = []
while len(calibration_samples) < 30:  # collect 30 frames
    ret, frame = cap.read()
    if not ret:
        break
    frame, angles = process_head_pose(frame, calibrated_angles=None)
    if angles is not None:
        calibration_samples.append(angles)
    cv2.imshow("Calibration", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# average neutral angles
calibrated_angles = [sum(x)/len(x) for x in zip(*calibration_samples)]
print("Calibration done. Neutral angles:", calibrated_angles)

# ---- Step 2: Detection ----
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame, direction = process_head_pose(frame, calibrated_angles=calibrated_angles)
    if direction is not None:
        cv2.putText(frame, direction, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    cv2.imshow("Head Pose Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
