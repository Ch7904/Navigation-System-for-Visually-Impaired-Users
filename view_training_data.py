import os
import cv2
import random
import matplotlib.pyplot as plt

# Paths to your dataset
images_path = "datasets/coco128/images/train2017"
labels_path = "datasets/coco128/labels/train2017"

# COCO128 class names
class_names = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# Number of random images to show
N = 8

# Pick N random images
all_images = os.listdir(images_path)
random_images = random.sample(all_images, N)

plt.figure(figsize=(15, 10))
for idx, img_file in enumerate(random_images):
    img_path = os.path.join(images_path, img_file)
    label_path = os.path.join(labels_path, img_file.replace(".jpg", ".txt"))

    # Read image
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    # Draw bounding boxes if labels exist
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                cls_id, x_center, y_center, bw, bh = map(float, line.strip().split())
                cls_id = int(cls_id)

                # Convert normalized coords to pixel coords
                x1 = int((x_center - bw / 2) * w)
                y1 = int((y_center - bh / 2) * h)
                x2 = int((x_center + bw / 2) * w)
                y2 = int((y_center + bh / 2) * h)

                # Draw rectangle
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, class_names[cls_id], (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Convert BGR → RGB for matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(2, N // 2, idx + 1)
    plt.imshow(img_rgb)
    plt.axis("off")

plt.tight_layout()
plt.show()
