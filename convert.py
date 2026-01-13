import os
import cv2
import numpy as np
from tqdm import tqdm

# Define paths
image_dir = "datasets/ade20k/images/train"
mask_dir = "datasets/ade20k/annotations/train"
label_dir = "datasets/ade20k/labels/train"
os.makedirs(label_dir, exist_ok=True)

def mask_to_yolo(mask_path, save_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    h, w = mask.shape[:2]
    unique_classes = np.unique(mask)

    with open(save_path, 'w') as f:
        for cls_id in unique_classes:
            if cls_id == 0:  # skip background
                continue
            binary_mask = np.uint8(mask == cls_id)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if len(contour) < 3:
                    continue
                polygon = contour.reshape(-1, 2)
                polygon = polygon / np.array([[w, h]])  # normalize
                polygon = polygon.flatten().tolist()
                polygon_str = ' '.join(map(str, polygon))
                f.write(f"{int(cls_id)} {polygon_str}\n")

print("Converting ADE20K annotations to YOLO format...")
for mask_file in tqdm(os.listdir(mask_dir)):
    if not mask_file.endswith('.png'):
        continue
    img_name = os.path.splitext(mask_file)[0]
    save_path = os.path.join(label_dir, f"{img_name}.txt")
    mask_path = os.path.join(mask_dir, mask_file)
    mask_to_yolo(mask_path, save_path)

print("✅ Conversion complete! Labels saved in:", label_dir)
