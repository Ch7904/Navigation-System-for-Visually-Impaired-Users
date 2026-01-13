from ultralytics import YOLO
import cv2
import numpy as np
import time
import os
import pyttsx3

# --
# Text-to-Speech Setup
# --
engine = pyttsx3.init()
engine.setProperty("rate", 160)  # speaking speed

def speak(text):
    engine.say(text)
    engine.runAndWait()

# --
# Load Models
# --
DETECT_MODEL_PATH = "runs//detect//train2//weights//best.pt"
SEGMENT_MODEL_PATH = "runs//segment//train3//weights//best.pt"

print("Loading models...")
detector = YOLO(DETECT_MODEL_PATH)
segmenter = YOLO(SEGMENT_MODEL_PATH)
print("Models loaded successfully!")

# --
# Webcam Setup
# --
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

os.makedirs("snapshots", exist_ok=True)
prev_time = 0

last_spoken = ""  # To avoid repeating same sentence continuously

# --
# Real-time Processing Loop
# --
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    #  Object Detection 
    det_results = detector(frame, conf=0.5, verbose=False)
    det_vis = det_results[0].plot()

    boxes = det_results[0].boxes.xyxy.cpu().numpy() if det_results[0].boxes is not None else []
    classes = det_results[0].boxes.cls.cpu().numpy().astype(int) if len(boxes) > 0 else []

    #  Speech Description Logic 
    descriptions = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        label = detector.names.get(classes[i], "object")

        width = frame.shape[1]
        center_x = (x1 + x2) / 2

        if center_x < width * 0.33:
            loc = "left"
        elif center_x > width * 0.66:
            loc = "right"
        else:
            loc = "center"

        descriptions.append(f"{label} on the {loc}")

    if descriptions:
        spoken_text = ", ".join(descriptions)
        if spoken_text != last_spoken:   # Avoid repeating the same thing every frame
            speak(spoken_text)
            last_spoken = spoken_text

    #  Segmentation 
    seg_results = segmenter(frame, conf=0.5, verbose=False)
    masks = seg_results[0].masks.data.cpu().numpy() if seg_results[0].masks is not None else []

    seg_vis = frame.copy()
    if len(masks) > 0:
        mask_layer = np.zeros_like(frame, dtype=np.uint8)
        for mask in masks:
            mask = (mask * 255).astype(np.uint8)
            color_mask = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
            color_mask = cv2.resize(color_mask, (mask_layer.shape[1], mask_layer.shape[0]))
            if len(color_mask.shape) == 2:
                color_mask = cv2.cvtColor(color_mask, cv2.COLOR_GRAY2BGR)
            mask_layer = cv2.addWeighted(mask_layer, 1, color_mask, 0.3, 0)
        seg_vis = cv2.addWeighted(frame, 0.7, mask_layer, 0.3, 0)

    #  Fusion 
    fusion = cv2.addWeighted(seg_vis, 0.8, det_vis, 0.7, 0)

    #  FPS Calculation 
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time
    cv2.putText(fusion, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    #  Display output 
    cv2.imshow("YOLO Fusion (Detection + Segmentation + Speech)", fusion)

    #  Key Controls 
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        filename = f"snapshots/fused_{int(time.time())}.jpg"
        cv2.imwrite(filename, fusion)
        print(f"📸 Saved snapshot: {filename}")

cap.release()
cv2.destroyAllWindows()
print("Stream closed safely.")