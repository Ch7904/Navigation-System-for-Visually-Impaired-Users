import os

def count_unique_classes(label_dir):
    classes = set()
    for root, _, files in os.walk(label_dir):
        for f in files:
            if f.endswith('.txt'):
                with open(os.path.join(root, f)) as file:
                    for line in file:
                        if line.strip():
                            cls = int(line.split()[0])
                            classes.add(cls)
    print(f"Unique class IDs found: {len(classes)}")
    print(f"Max class ID: {max(classes)}")
    print(f"Min class ID: {min(classes)}")
count_unique_classes("datasets/ade20k/labels/train")
