import os

def fix_labels(folder, mapping):
    files = [f for f in os.listdir(folder) if f.endswith('.txt')]
    for fname in files:
        fpath = os.path.join(folder, fname)
        lines = open(fpath).readlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            old_class = int(parts[0])
            new_class = mapping.get(old_class, None)
            if new_class is None:
                continue
            parts[0] = str(new_class)
            new_lines.append(" ".join(parts))
        with open(fpath, "w") as f:
            f.write("\n".join(new_lines))
    print(f"Đã sửa {len(files)} file trong {folder}")

# Forklift: 0=Forklift→2, 2=Truck→1, bỏ Person và Yoto
# Container: 0,1,2,3 đều → 0
mapping = {0: 2, 2: 1, 3: 0, 1: 1}

fix_labels("dataset/labels/train", mapping)
fix_labels("dataset/labels/val",   mapping)

print("Xong!")