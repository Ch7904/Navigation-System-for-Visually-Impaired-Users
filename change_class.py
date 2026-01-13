import glob

folders = [
    r"C:\\Users\\Chidam\\Desktop\\UNI\\Project\\datasets\\ade20k\\labels\\train",
    r"C:\\Users\\Chidam\\Desktop\\UNI\\Project\\datasets\\ade20k\\labels\\val"
]

for folder in folders:
    label_paths = glob.glob(folder + "/*.txt")
    for path in label_paths:
        with open(path, "r") as f:
            lines = f.readlines()
        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if parts:
                cls_id = int(parts[0])
                # Subtract 1 to shift class IDs to 0–149
                cls_id_new = max(0, cls_id - 1)  # avoid negative values
                if cls_id_new != cls_id:
                    changed = True
                parts[0] = str(cls_id_new)
            new_lines.append(" ".join(parts) + "\n")
        if changed:
            with open(path, "w") as f:
                f.writelines(new_lines)
            print(f"Updated class IDs in {path}")
