import yaml, glob, os

# ✅ Paths to all your datasets' data.yaml files
yaml_paths = [
    "C:\\Users\\Chidam\\Desktop\\UNI\\Project\\datasets\\inside.v1-indoor.yolov8\data.yaml",
    "C:\\Users\\Chidam\\Desktop\\UNI\\Project\\datasets_merged\\combined.yaml"
]

def clean_label(name):
    """Normalize label names (case-insensitive, trimmed, YOLO-safe)."""
    return name.strip().lower().replace(" ", "_")

# Step 1: Collect all unique cleaned class names
all_names = []
for yml in yaml_paths:
    with open(yml) as f:
        data = yaml.safe_load(f)
        names = data["names"]
        if isinstance(names, dict):  # some YAMLs use dict format
            names = list(names.values())
        for n in names:
            clean_name = clean_label(n)
            if clean_name not in all_names:
                all_names.append(clean_name)

# Step 2: Create a global master map (same for all datasets)
master_map = {name: i for i, name in enumerate(sorted(all_names))}

print("\n✅ Global Class Mapping:")
for name, idx in master_map.items():
    print(f"{idx}: {name}")

# Save class mapping for reference
with open("global_class_mapping.txt", "w") as f:
    for name, idx in master_map.items():
        f.write(f"{idx},{name}\n")
print("\n📝 Saved class mapping to global_class_mapping.txt")

# Step 3: Remap each dataset’s label files automatically
for yml in yaml_paths:
    with open(yml) as f:
        dataset = yaml.safe_load(f)
        names = dataset["names"]
        if isinstance(names, dict):
            names = list(names.values())

        # Local map: old ID → new global ID
        local_map = {}
        for i, n in enumerate(names):
            clean_name = clean_label(n)
            if clean_name in master_map:
                local_map[i] = master_map[clean_name]

    print(f"\n📦 Remapping labels for {yml}:")
    for old_id, new_id in local_map.items():
        print(f"  {names[old_id]} ({old_id}) → {new_id}")

    # Find label folder (assumes "labels" is sibling of data.yaml)
    label_dir = os.path.join(os.path.dirname(yml), "labels")
    for path in glob.glob(os.path.join(label_dir, "**/*.txt"), recursive=True):
        with open(path) as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    old_id = int(parts[0])
                    if old_id in local_map:
                        parts[0] = str(local_map[old_id])
                    new_lines.append(" ".join(parts) + "\n")
                except ValueError:
                    continue  # skip invalid lines
        with open(path, "w") as f:
            f.writelines(new_lines)

print("\n🚀 All datasets cleaned and remapped successfully!")
