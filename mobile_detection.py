import cv2
import torch
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO(r"model\best_yolov12.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def process_mobile_detection(frame):
    """
    Detects mobile phones in the given frame using YOLO.
    
    Args:
        frame (numpy.ndarray): Input video frame.

    Returns:
        frame (numpy.ndarray): Frame with bounding boxes and labels drawn.
        mobile_detected (bool): True if a mobile phone is detected, else False.
    """
    results = model(frame, verbose=False)
    mobile_detected = False

    for result in results:
        for box in result.boxes:
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())

            # Only consider detections with high confidence for class 'mobile' (index 0)
            if conf < 0.8 or cls != 0:
                continue

            # Get bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw detection box and label
            label = f"Mobile ({conf:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            mobile_detected = True

    return frame, mobile_detected
