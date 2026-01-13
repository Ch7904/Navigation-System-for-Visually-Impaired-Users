from ultralytics import YOLO
import cv2

# Load models
model_coco = YOLO("yolov8n.pt")   # pretrained COCO model
model_custom = YOLO("runs/detect/train2/weights/best.pt")  # your custom model

# Open webcam
cap = cv2.VideoCapture(0)

# Get screen resolution to resize later
screen_width = 1280   # adjust to your monitor
screen_height = 720

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection with COCO model
    results_coco = model_coco.predict(frame, conf=0.5, verbose=False)

    # Check if COCO detected anything
    if len(results_coco[0].boxes) > 0:
        detections = results_coco
        color = (255, 0, 0)  # Blue for COCO
        prefix = "COCO"
    else:
        # Run custom model if no COCO detections
        results_custom = model_custom.predict(frame, conf=0.5, verbose=False)
        detections = results_custom
        color = (0, 255, 0)  # Green for Custom
        prefix = "Custom"

    # Draw detections
    combined_frame = frame.copy()
    for box in detections[0].boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        label = f"{prefix}-{detections[0].names[int(box.cls[0])]} {box.conf[0]:.2f}"
        cv2.rectangle(combined_frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
        cv2.putText(combined_frame, label, (xyxy[0], xyxy[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Resize frame to fit screen
    combined_frame = cv2.resize(combined_frame, (screen_width, screen_height))

    # Show combined results
    cv2.imshow("YOLO Detection (COCO + Custom Fallback)", combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
from ultralytics import YOLO
import cv2

# Load models
model_coco = YOLO("runs/detect/train2/weights/best.pt")   # pretrained COCO model
model_custom = YOLO("runs/detect/train14/weights/best.pt")  # your custom model

# Open webcam
cap = cv2.VideoCapture(0)

# Get screen resolution to resize later
screen_width = 1280   # adjust to your monitor
screen_height = 720

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection with COCO model
    results_coco = model_coco.predict(frame, conf=0.5, verbose=False)

    # Check if COCO detected anything
    if len(results_coco[0].boxes) > 0:
        detections = results_coco
        color = (255, 0, 0)  # Blue for COCO
        prefix = "COCO"
    else:
        # Run custom model if no COCO detections
        results_custom = model_custom.predict(frame, conf=0.5, verbose=False)
        detections = results_custom
        color = (0, 255, 0)  # Green for Custom
        prefix = "Custom"

    # Draw detections
    combined_frame = frame.copy()
    for box in detections[0].boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        label = f"{prefix}-{detections[0].names[int(box.cls[0])]} {box.conf[0]:.2f}"
        cv2.rectangle(combined_frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
        cv2.putText(combined_frame, label, (xyxy[0], xyxy[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Resize frame to fit screen
    combined_frame = cv2.resize(combined_frame, (screen_width, screen_height))

    # Show combined results
    cv2.imshow("YOLO Detection (COCO + Custom Fallback)", combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
