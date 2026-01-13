import os

def find_invalid_labels(label_dir, nc=150):
    bad_files = []
    for root, _, files in os.walk(label_dir):
        for f in files:
            if f.endswith('.txt'):
                path = os.path.join(root, f)
                with open(path) as file:
                    for line in file:
                        if line.strip():
                            cls = int(line.split()[0])
                            if cls >= nc or cls < 0:
                                bad_files.append((path, cls))
    return bad_files

bad = find_invalid_labels("datasets/ade20k/labels/train", nc=150)
print("Invalid labels:", bad)
