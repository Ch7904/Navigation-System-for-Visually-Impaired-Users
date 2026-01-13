from ultralytics import YOLO
import cv2
import time

# Load your trained model
model = YOLO("runs/detect/train2/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)  # 0 = default webcam
cap.set(3, 1280)  # Set width
cap.set(4, 720)   # Set height

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO detection
    results = model.predict(frame, conf=0.5, verbose=False)

    # Draw boxes on frame
    annotated_frame = results[0].plot()

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Put FPS on screen
    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("YOLO Live Detection", annotated_frame)

    # Press 'q' to quit or 's' to save snapshot
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        filename = f"snapshot_{int(time.time())}.jpg"
        cv2.imwrite(filename, annotated_frame)
        print(f"                                                                      Saved snapshot: {filename}")

cap.release()
cv2.destroyAllWindows()
