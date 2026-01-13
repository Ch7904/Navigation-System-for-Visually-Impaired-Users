from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/train22/weights/best.pt")   # <-- change path if needed

# Evaluate on your validation set
metrics = model.val(data="datasets_merged/combined.yaml")        # <-- Make sure dataset yaml path is correct

# Print result summary
print("mAP@0.5:", metrics.box.map50)
print("mAP@0.5:0.95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)

# Print class-wise performance (this is what we want now)
print("Per-class AP scores:")
print(metrics.box.ap_class)
