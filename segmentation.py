from ultralytics import YOLO
import os

# Path to your trained model
MODEL_PATH = "runs/segment/train3/weights/best.pt"  # or last.pt

# Image URL
IMAGE_URL = "park.jpg"

# Output folder
OUTPUT_DIR = "runs/segment/test_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model
model = YOLO(MODEL_PATH)

# Run segmentation
results = model.predict(
    IMAGE_URL,   # single image URL or local path
    save=True,
    save_dir=OUTPUT_DIR,
    show=True
)

print(f"Segmentation done! Output saved to {OUTPUT_DIR}")
