import os

OFFSET = 131  # COCO has 80 classes

def shift_labels(label_dir):
    for root, _, files in os.walk(label_dir):
        for file in files:
            if file.endswith(".txt"):
                path = os.path.join(root, file)
                with open(path, "r") as f:
                    lines = f.readlines()
                shifted = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        parts[0] = str(int(parts[0]) + OFFSET)
                        shifted.append(" ".join(parts) + "\n")
                with open(path, "w") as f:
                    f.writelines(shifted)
    print(f"✅ Shifted labels in {label_dir} by +{OFFSET}")

# Example: shift custom dataset class IDs
shift_labels("datasets/doors/train/labels")
