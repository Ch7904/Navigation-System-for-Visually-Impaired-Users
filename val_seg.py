from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/segment/train3/weights/best.pt")   # <-- change path if needed

# Evaluate on your validation set
metrics = model.val(data="datasets/ade20k/ade20k.yaml")    
print("mAP@0.5:", metrics.seg.map50)
print("mAP@0.5:0.95:", metrics.seg.map)
print("Precision:", metrics.seg.precision)
print("Recall:", metrics.seg.recall)

print("Per-class AP scores:")
print(metrics.seg.ap_class)
