import cv2
import numpy as np
import os
from ultralytics import YOLO
import pyttsx3


# TEXT TO SPEECH

engine = pyttsx3.init()
engine.setProperty("rate", 160)

def speak(text):
    print("🔊:", text)
    engine.say(text)
    engine.runAndWait()


# MODEL PATHS

DETECT_MODEL_PATH = "runs/detect/train22/weights/best.pt"
SEGMENT_MODEL_PATH = "runs/segment/train3/weights/best.pt"
IMAGE_PATH = "try1.jpg"


# LOAD MODELS

print("Loading models...")
detector = YOLO(DETECT_MODEL_PATH)
segmenter = YOLO(SEGMENT_MODEL_PATH)
print("Models loaded successfully!")


# LOAD IMAGE

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Image not found at: {IMAGE_PATH}")
h, w = image.shape[:2]


# OBJECT DETECTION VIS

detect_results = detector(image)
det_vis = detect_results[0].plot()


# SEGMENTATION

seg_results = segmenter(image)
masks = seg_results[0].masks.data.cpu().numpy() if seg_results[0].masks is not None else []
seg_classes = seg_results[0].boxes.cls.cpu().numpy().astype(int) if seg_results[0].masks is not None else []


# CLASSES FOR NAVIGATION

WALKABLE = {"floor", "road", "sidewalk", "path", "ground", "grass"}
OBSTACLE = {"person", "table", "chair", "car", "tree", "wall", "sofa", "plant", "signboard", "bus"}


# NAVIGATION MASK

nav_mask = np.zeros((h, w), dtype=np.uint8)  # 1 = walkable, 2 = obstacle

for mask, cls in zip(masks, seg_classes):
    label = segmenter.names.get(cls, "region")
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_bin = (mask > 0.5).astype(np.uint8)

    if label in WALKABLE:
        nav_mask[mask_bin == 1] = 1
    elif label in OBSTACLE:
        nav_mask[mask_bin == 1] = 2


# NAVIGATION DECISION

left = nav_mask[:, :w // 3]
center = nav_mask[:, w // 3: 2 * w // 3]
right = nav_mask[:, 2 * w // 3:]

def score(region):
    walk = np.sum(region == 1)
    obs = np.sum(region == 2)
    return walk, obs

walk_L, obs_L = score(left)
walk_C, obs_C = score(center)
walk_R, obs_R = score(right)

if obs_C > obs_L and obs_C > obs_R:
    if walk_L > walk_R:
        speak("Obstacle ahead. Move left.")
    elif walk_R > walk_L:
        speak("Obstacle ahead. Move right.")
    else:
        speak("Obstacle blocking forward path. Stop.")
else:
    speak("Path is clear. Move forward.")


# SEGMENTATION VISUALIZATION WITH LABELS

seg_vis = image.copy()
if len(masks) > 0:
    layer = np.zeros_like(image, dtype=np.uint8)
    for mask, cls in zip(masks, seg_classes):
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask_resized > 0.5).astype(np.uint8)

        # Colorize mask
        color = cv2.applyColorMap((mask_bin * 255).astype(np.uint8), cv2.COLORMAP_JET)
        layer = cv2.addWeighted(layer, 1, color, 0.5, 0)

        # Draw contours and labels
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        label = segmenter.names.get(cls, "region")
        for cnt in contours:
            if cv2.contourArea(cnt) > 100:  # only large enough regions
                x, y, w_box, h_box = cv2.boundingRect(cnt)
                cv2.rectangle(seg_vis, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                cv2.putText(seg_vis, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

seg_vis = cv2.addWeighted(seg_vis, 0.7, layer, 0.3, 0)


# FUSION VIEW

fusion = cv2.addWeighted(seg_vis, 0.8, det_vis, 0.7, 0)


# DISPLAY

cv2.imshow("Object Detection", det_vis)
cv2.imshow("Segmentation with Labels", seg_vis)
cv2.imshow("Navigation Fused Output", fusion)
cv2.waitKey(0)
cv2.destroyAllWindows()


# SAVE ALL OUTPUTS

os.makedirs("output", exist_ok=True)
cv2.imwrite("output/detection.jpg", det_vis)
cv2.imwrite("output/segmentation.jpg", seg_vis)
cv2.imwrite("output/fusion_navigation.jpg", fusion)
print("Saved all results to: output/ folder")
