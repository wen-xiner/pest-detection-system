"""
Filter 14 pest classes from IP102 dataset for YOLOv8 classification format.
"""
import os
import shutil
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# ── config ──────────────────────────────────────────────────
INPUT_DIR  = Path("E:/pest-detection-system/ip102/ip102_v1.1")
OUTPUT_DIR = Path("E:/pest-detection-system/pest_14classes")

TARGET_CLASSES = [
    "brown plant hopper",
    "rice leaf roller",
    "asiatic rice borer",
    "yellow rice borer",
    "Locustoidea",
    "grain spreader thrips",
    "rice water weevil",
    "Phyllocnistis citrella Stainton",
    "Panonchus citri McGregor",
    "Icerya purchasi Maskell",
    "Toxoptera citricidus",
    "Papilio xuthus",
    "Deporaus marginatus Pascoe",
    "Prodenia litura",
]
# ────────────────────────────────────────────────────────────


def load_id_mapping(classes_txt: Path) -> dict:
    """Return {class_name: class_id} from classes.txt (format: 'id name')."""
    mapping = {}
    with open(classes_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2:
                mapping[parts[1].strip()] = int(parts[0])
    return mapping


def parse_split_file(filepath: Path) -> list:
    """
    Parse train.txt / val.txt.
    Returns list of (image_filename, class_id).
    """
    entries = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                entries.append((parts[0], int(parts[1])))
    return entries


def main():
    # 1. Load class ID mapping
    classes_txt = INPUT_DIR / "classes.txt"
    print(f"[1/6] Loading class mapping from {classes_txt}")
    id_map = load_id_mapping(classes_txt)
    print(f"      Total classes: {len(id_map)}")

    # 2. Resolve target class IDs
    print(f"[2/6] Resolving {len(TARGET_CLASSES)} target classes...")
    target_ids = {}
    missing_in_dataset = []
    for name in TARGET_CLASSES:
        if name in id_map:
            target_ids[name] = id_map[name]
        else:
            missing_in_dataset.append(name)

    if missing_in_dataset:
        print(f"      WARNING: {len(missing_in_dataset)} classes NOT found in dataset:")
        for n in missing_in_dataset:
            print(f"        - {n}")

    # Keep original ordering of TARGET_CLASSES
    class_names_ordered = [n for n in TARGET_CLASSES if n in target_ids]

    print(f"      Matched {len(class_names_ordered)} classes:")
    for name in class_names_ordered:
        print(f"        ID {target_ids[name]:>3}  →  {name}")

    # 3. Parse train.txt and val.txt
    print("[3/6] Parsing split files...")
    train_entries = parse_split_file(INPUT_DIR / "train.txt")
    val_entries   = parse_split_file(INPUT_DIR / "val.txt")
    print(f"      train.txt: {len(train_entries)} entries")
    print(f"      val.txt:   {len(val_entries)} entries")

    # 4. Filter entries that belong to target IDs
    print("[4/6] Filtering target-class images...")
    target_id_set = set(target_ids.values())

    def filter_entries(entries):
        return [(fname, cid) for fname, cid in entries if cid in target_id_set]

    train_filtered = filter_entries(train_entries)
    val_filtered   = filter_entries(val_entries)
    print(f"      train: {len(train_filtered)} images")
    print(f"      val:   {len(val_filtered)} images")

    # 5. Create output directories and copy images
    print("[5/6] Creating output structure and copying images...")
    images_dir = INPUT_DIR / "images"

    # Prepare reverse mapping: old_id -> class_name
    id_to_name = {vid: name for name, vid in target_ids.items()}

    # Counters for reporting
    stats = defaultdict(lambda: {"train": 0, "val": 0})
    total_copied = 0
    copy_errors = []

    splits = [
        ("train", train_filtered),
        ("val",   val_filtered),
    ]

    for split_name, entries in splits:
        for fname, old_id in tqdm(entries, desc=f"  Copying {split_name}", unit="img"):
            class_name = id_to_name[old_id]
            dst_dir = OUTPUT_DIR / split_name / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)

            src = images_dir / fname
            dst = dst_dir / fname

            try:
                shutil.copy2(src, dst)
                stats[class_name][split_name] += 1
                total_copied += 1
            except OSError as e:
                copy_errors.append((fname, str(e)))

    print(f"      Copied: {total_copied} images")
    if copy_errors:
        print(f"      ERRORS: {len(copy_errors)} files failed")
        for fn, err in copy_errors[:5]:
            print(f"        {fn}: {err}")
        if len(copy_errors) > 5:
            print(f"        ... and {len(copy_errors) - 5} more")

    # 6. Statistics table
    print("\n[6/6] Per-class statistics:")
    print(f"      {'Class':<40s} {'Train':>6s}  {'Val':>6s}  {'Total':>6s}")
    print(f"      {'─'*40} {'─'*6}  {'─'*6}  {'─'*6}")

    grand_train = 0
    grand_val = 0
    warnings = []

    for name in class_names_ordered:
        t = stats[name]["train"]
        v = stats[name]["val"]
        total = t + v
        grand_train += t
        grand_val   += v
        flag = "  ⚠ NO SAMPLES" if total == 0 else ""
        print(f"      {name:<40s} {t:>6d}  {v:>6d}  {total:>6d}{flag}")
        if total == 0:
            warnings.append(name)

    print(f"      {'─'*40} {'─'*6}  {'─'*6}  {'─'*6}")
    print(f"      {'Total':<40s} {grand_train:>6d}  {grand_val:>6d}  {grand_train + grand_val:>6d}")

    if warnings:
        print(f"\n      ⚠ WARNING: {len(warnings)} class(es) have ZERO samples:")
        for w in warnings:
            print(f"        - {w}")

    # 7. Generate dataset.yaml
    print("\n[7/6] Generating dataset.yaml...")
    yaml_content = f"""# YOLOv8 Classification Dataset — 14 pest classes from IP102
path: {OUTPUT_DIR.resolve().as_posix()}
train: train
val: val
nc: {len(class_names_ordered)}
names: {class_names_ordered}
"""
    with open(OUTPUT_DIR / "dataset.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"      Written to {OUTPUT_DIR / 'dataset.yaml'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
