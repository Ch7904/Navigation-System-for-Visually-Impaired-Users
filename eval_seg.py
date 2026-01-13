import os
from ultralytics import YOLO
from tqdm import tqdm

# -------------------------
# Paths
# -------------------------
MODEL_PATH = "runs/segment/train3/weights/best.pt"
LABEL_DIR = r"datasets/ade20k/labels/val"   # folder with .txt annotations
IMAGE_DIR = r"datasets/ade20k/images/val"   # folder with images

# -------------------------
# Load Model
# -------------------------
model = YOLO(MODEL_PATH)

total_masks = 0
correct_class_predictions = 0

print("\n🔍 Evaluating Mask Class Accuracy...\n")

for label_file in tqdm(os.listdir(LABEL_DIR)):

    if not label_file.endswith(".txt"):
        continue

    img_file = label_file.replace(".txt", ".jpg")
    img_path = os.path.join(IMAGE_DIR, img_file)

    if not os.path.exists(img_path):
        continue

    # Read GT class IDs
    with open(os.path.join(LABEL_DIR, label_file), "r") as f:
        gt_classes = [int(line.split()[0]) for line in f.readlines()]

    # Run prediction
    results = model(img_path)[0]

    if results.boxes is None:
        continue

    pred_classes = results.boxes.cls.cpu().numpy().astype(int)

    # Compare predicted mask class vs GT mask class count-wise
    total_masks += len(gt_classes)

    # Number of matches (order-independent comparison)
    for cls_id in pred_classes:
        if cls_id in gt_classes:
            correct_class_predictions += 1
            gt_classes.remove(cls_id)  # Prevent double counting

# -------------------------
# Result
# -------------------------
mask_class_accuracy = (correct_class_predictions / total_masks) * 100

print("\n✅ Evaluation Complete:")
print(f"🎯 Mask Class Accuracy: {mask_class_accuracy:.2f}%\n")
