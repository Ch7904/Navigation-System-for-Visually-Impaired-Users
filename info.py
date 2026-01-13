names = []
with open("datasets/ade20k/objectInfo150.txt", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip() and not line.startswith("Idx"):
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                name = parts[4].split(",")[0].strip()  # take the first name before a comma
                names.append(name)

print(f"Total classes found: {len(names)}")
print("names:", names)
