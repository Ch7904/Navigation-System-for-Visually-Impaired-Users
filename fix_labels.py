import os

def fix_labels(label_dir):
    for root, _, files in os.walk(label_dir):
        for file in files:
            if file.endswith(".txt"):
                path = os.path.join(root, file)
                with open(path, "r") as f:
                    lines = f.readlines()
                fixed_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        parts[0] = str(int(parts[0]) - 1)  # shift class ID down by 1
                        fixed_lines.append(" ".join(parts) + "\n")
                with open(path, "w") as f:
                    f.writelines(fixed_lines)
    print(f"✅ Fixed labels in: {label_dir}")

# Run for both train and val
fix_labels("datasets/ade20k/labels/train")
fix_labels("datasets/ade20k/labels/val")
