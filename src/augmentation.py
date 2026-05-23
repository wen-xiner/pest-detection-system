"""
Pest classification augmentation module.

Provides:
  1. Offline augmentation — oversamples minority classes to balance the dataset
  2. Training config — returns optimal augmentation hyperparameters for YOLOv8-cls
  3. Visualization — visual comparison of original vs augmented samples
  4. TTA (Test-Time Augmentation) — multi-view inference wrapper

Usage:
  from augmentation import augment_minority_classes, get_train_aug_config

  # 1. Balance the dataset
  augment_minority_classes("E:/pest-detection-system/pest_14classes", target_count=400)

  # 2. Get optimal training augmentation args
  aug_cfg = get_train_aug_config()
  model.train(**aug_cfg, ...)
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# ── Optional heavy imports ──────────────────────────────────────
try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import albumentations as A

    HAS_ALB = True
except ImportError:
    HAS_ALB = False

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# ==================================================================
# 1.  Offline augmentation — minority-class oversampling
# ==================================================================

# Per-class augmentation count multipliers based on sample scarcity
# Classes with fewer samples get more variants per source image
SCARCITY_MULTIPLIERS = {
    0: 6,  # < 100  samples → 6 variants each
    100: 4,  # 100–200 → 4 variants
    200: 2,  # 200–400 → 2 variants
    400: 0,  # ≥ 400   → no offline augmentation needed
}


def _get_variant_count(current_count: int, target_count: int) -> int:
    """How many augmented variants to generate per original image."""
    if current_count >= target_count:
        return 0
    for threshold, mult in sorted(SCARCITY_MULTIPLIERS.items(), reverse=True):
        if current_count < threshold:
            continue
        return mult
    return 6  # fallback for < 100


# ── PIL-based augmentation (always available) ─────────────────

def _pil_geometric(img: Image.Image) -> Image.Image:
    """Random rotation + slight shear + scale."""
    # Rotation ±25°
    angle = random.uniform(-25, 25)
    # Slight shear via perspective
    w, h = img.size
    dx = int(w * random.uniform(-0.08, 0.08))
    dy = int(h * random.uniform(-0.08, 0.08))
    # Random scale 85%–115%
    scale = random.uniform(0.85, 1.15)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.BICUBIC)
    # Rotate
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    # Crop back to original size (center crop if larger, pad if smaller)
    return _center_crop_or_pad(img, w, h)


def _pil_color(img: Image.Image) -> Image.Image:
    """Random color jitter: brightness, contrast, saturation, hue."""
    ops = [
        (ImageEnhance.Brightness, random.uniform(0.6, 1.5)),
        (ImageEnhance.Contrast, random.uniform(0.6, 1.5)),
        (ImageEnhance.Color, random.uniform(0.5, 1.8)),
    ]
    random.shuffle(ops)
    for enhancer_cls, factor in ops:
        if random.random() < 0.7:
            img = enhancer_cls(img).enhance(factor)
    return img


def _pil_noise(img: Image.Image) -> Image.Image:
    """Add Gaussian noise."""
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, random.uniform(3, 12), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _pil_cutout(img: Image.Image) -> Image.Image:
    """Random erasing / cutout: black out 1–3 rectangular regions."""
    arr = np.array(img)
    h, w = arr.shape[:2]
    for _ in range(random.randint(1, 3)):
        cw = int(w * random.uniform(0.05, 0.25))
        ch = int(h * random.uniform(0.05, 0.25))
        cx = random.randint(0, max(1, w - cw))
        cy = random.randint(0, max(1, h - ch))
        fill = random.randint(0, 80) if random.random() < 0.5 else arr[cy, cx, :]
        arr[cy: cy + ch, cx: cx + cw] = fill
    return Image.fromarray(arr)


def _pil_blur(img: Image.Image) -> Image.Image:
    """Random blur: Gaussian or motion-like via box blur."""
    if random.random() < 0.5:
        radius = random.uniform(0.5, 1.8)
        return img.filter(ImageFilter.GaussianBlur(radius))
    else:
        # Simulate motion blur via directional box blur
        return img.filter(ImageFilter.BoxBlur(random.uniform(0.5, 1.5)))


def _pil_horizontal_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def _pil_vertical_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_TOP_BOTTOM)


# Composite augmentation pipelines (each applies 2–4 transforms)
PIL_AUG_PIPELINES = [
    lambda img: _pil_color(_pil_geometric(img)),
    lambda img: _pil_noise(_pil_color(img)),
    lambda img: _pil_cutout(_pil_geometric(img)),
    lambda img: _pil_blur(_pil_color(_pil_geometric(img))),
    lambda img: _pil_horizontal_flip(_pil_color(_pil_geometric(img))),
    lambda img: _pil_cutout(_pil_color(img)),
    lambda img: _pil_noise(_pil_geometric(_pil_color(img))),
    lambda img: _pil_geometric(_pil_color(_pil_blur(img))),
]


def _pil_augment(img: Image.Image) -> Image.Image:
    """Apply a random composite augmentation pipeline."""
    pipeline = random.choice(PIL_AUG_PIPELINES)
    return pipeline(img)


# ── Albumentations-based augmentation (faster, richer) ────────

def _build_albumentations_pipeline(heavy: bool = False) -> A.Compose:
    """Build an albumentations Compose for pest image augmentation."""
    transforms = [
        A.RandomRotate90(p=0.3),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.15),
        A.ShiftScaleRotate(
            shift_limit=0.08, scale_limit=0.15, rotate_limit=25,
            border_mode=cv2.BORDER_REFLECT_101, p=0.8,
        ),
        A.OneOf([
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.5, hue=0.08, p=1.0),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=40, val_shift_limit=40, p=1.0),
        ], p=0.7),
        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 40.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.06), intensity=(0.05, 0.25), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.92, 1.08), p=1.0),
        ], p=0.3),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=(3, 7), p=1.0),
            A.ImageCompression(quality_lower=40, quality_upper=90, p=1.0),
        ], p=0.25),
        A.CoarseDropout(
            max_holes=3, max_height=32, max_width=32,
            min_holes=1, min_height=8, min_width=8,
            fill_value=0, p=0.3,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
        A.RandomGamma(gamma_limit=(70, 130), p=0.2),
    ]
    if heavy:
        transforms.extend([
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=20, p=0.15),
            A.GridDistortion(num_steps=5, distort_limit=0.15, p=0.15),
            A.OpticalDistortion(distort_limit=0.15, shift_limit=0.15, p=0.1),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), p=0.15),
        ])
    return A.Compose(transforms)


_ALB_PIPELINE_LIGHT: Optional[A.Compose] = None
_ALB_PIPELINE_HEAVY: Optional[A.Compose] = None


def _alb_augment(img: np.ndarray, heavy: bool = False) -> np.ndarray:
    """Apply albumentations pipeline to a numpy image (H, W, C) RGB."""
    global _ALB_PIPELINE_LIGHT, _ALB_PIPELINE_HEAVY
    if heavy:
        if _ALB_PIPELINE_HEAVY is None:
            _ALB_PIPELINE_HEAVY = _build_albumentations_pipeline(heavy=True)
        pipe = _ALB_PIPELINE_HEAVY
    else:
        if _ALB_PIPELINE_LIGHT is None:
            _ALB_PIPELINE_LIGHT = _build_albumentations_pipeline(heavy=False)
        pipe = _ALB_PIPELINE_LIGHT
    return pipe(image=img)["image"]


def augment_single_image(img: np.ndarray, heavy: bool = False) -> np.ndarray:
    """
    Apply a single round of augmentation to an image.

    Args:
        img: numpy array (H, W, 3) RGB, uint8
        heavy: if True, apply stronger augmentation (for very scarce classes)

    Returns:
        Augmented image (H, W, 3) RGB, uint8
    """
    if HAS_ALB:
        return _alb_augment(img, heavy=heavy)
    else:
        pil_img = Image.fromarray(img)
        return np.array(_pil_augment(pil_img))


# ==================================================================
# 2.  Batch offline augmentation for minority classes
# ==================================================================

def augment_minority_classes(
    data_dir: str,
    target_count: int = 400,
    splits: tuple = ("train",),
    dry_run: bool = False,
) -> dict:
    """
    Oversample minority classes to reach target_count.

    Scans each class directory under data_dir/split, and for classes with
    fewer than target_count images, generates augmented variants.

    Args:
        data_dir: Path to dataset root (e.g. "E:/pest-detection-system/pest_14classes")
        target_count: Minimum number of images per class after augmentation
        splits: Which splits to augment (default: train only)
        dry_run: If True, only print what would be done; no files written

    Returns:
        {class_name: {"before": N, "after": N, "generated": N}}
    """
    data_dir = Path(data_dir)
    report = {}

    for split in splits:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"  [skip] {split_dir} not found")
            continue

        print(f"\n{'[DRY RUN] ' if dry_run else ''}Augmenting {split_dir} "
              f"(target ≥ {target_count})")
        print(f"  {'Class':<38s} {'Before':>7s}  {'Gen':>6s}  {'After':>7s}")
        print(f"  {'─' * 38} {'─' * 7}  {'─' * 6}  {'─' * 7}")

        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            class_name = cls_dir.name
            images = [p for p in cls_dir.glob("*")
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
            before = len(images)

            if before == 0:
                print(f"  {class_name:<38s} {'0':>7s}  {'—':>6s}  {'0':>7s}")
                report[class_name] = {"before": 0, "after": 0, "generated": 0}
                continue

            variants_per_img = _get_variant_count(before, target_count)
            needed = max(0, target_count - before)
            generated = 0

            if variants_per_img == 0 or dry_run:
                after = before
            else:
                # Distribute augmented variants across source images
                for i, img_path in enumerate(images):
                    if generated >= needed:
                        break
                    # How many variants from this specific image
                    n_variants = min(variants_per_img, needed - generated)
                    try:
                        img = _read_image_rgb(img_path)
                    except Exception:
                        continue
                    for v in range(n_variants):
                        try:
                            heavy = before < 200  # stronger aug for very scarce
                            aug = augment_single_image(img, heavy=heavy)
                            out_name = f"{img_path.stem}_aug{generated:05d}.jpg"
                            out_path = cls_dir / out_name
                            _write_image_rgb(out_path, aug)
                            generated += 1
                        except Exception as e:
                            print(f"\n    [warn] {img_path.name}: {e}")
                            continue
                after = before + generated

            flag = " ⚠" if before < target_count else ""
            print(f"  {class_name:<38s} {before:>7d}  {generated:>6d}  {after:>7d}{flag}")
            report[class_name] = {"before": before, "after": after, "generated": generated}

    return report


# ==================================================================
# 3.  Training augmentation configuration
# ==================================================================

def get_train_aug_config(heavy: bool = False) -> dict:
    """
    Return optimized augmentation hyperparameters for YOLOv8-cls train().

    Design decisions for pest fine-grained classification:
      - mosaic=0        — mosaic is designed for detection, distorts classification
      - mixup≈0.25      — label-space mixing, reduces overfitting
      - cutmix≈0.15     — spatial mixing, complementary to mixup
      - erasing≈0.3–0.5 — random erasing, forces model to use multiple cues
      - hsv_h small      — hue changes should be subtle to preserve species color
      - degrees±20–30   — insects appear in varied orientations

    Args:
        heavy: If True, use stronger augmentation (for small datasets)

    Returns:
        Dict of kwargs to merge into model.train()
    """
    if heavy:
        return {
            # ── color ──
            "hsv_h": 0.015,  # small hue shift — species color is discriminative
            "hsv_s": 0.8,  # moderate saturation variation
            "hsv_v": 0.5,  # brightness variation (field vs lab)
            # ── geometric ──
            "degrees": 30,  # wider rotation range
            "translate": 0.15,  # more translation
            "scale": 0.6,  # wider scale variation
            "shear": 5.0,  # small shear (helps with angled views)
            "perspective": 0.0003,  # tiny perspective (simulates off-angle shots)
            "fliplr": 0.5,
            "flipud": 0.1,  # insects can be upside-down
            # ── mixing ──
            "mosaic": 0.0,  # disabled — mosaic harms fine-grained classification
            "mixup": 0.3,  # stronger label mixing
            "cutmix": 0.2,  # spatial cut-and-paste
            # ── erasing / auto ──
            "erasing": 0.5,  # random erasing probability
            "auto_augment": "randaugment",  # RandAugment with default (N=3, M=9)
        }
    else:
        return {
            # ── color ──
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            # ── geometric ──
            "degrees": 20,
            "translate": 0.1,
            "scale": 0.5,
            "shear": 3.0,  # ← was 0, now enable mild shear
            "perspective": 0.0,
            "fliplr": 0.5,
            "flipud": 0.0,
            # ── mixing ──
            "mosaic": 0.0,  # ← was 1.0, disabled for classification
            "mixup": 0.25,  # ← was 0.2, slightly stronger
            "cutmix": 0.15,  # ← was 0.0, now enabled
            # ── erasing / auto ──
            "erasing": 0.4,  # ← keeping as-is but now explicit
            "auto_augment": "randaugment",
        }


# ==================================================================
# 4.  Visualization
# ==================================================================

def visualize_augmentations(
    image_path: str,
    num_variants: int = 8,
    cols: int = 4,
    save_path: Optional[str] = None,
) -> None:
    """
    Generate a grid showing original + N augmented variants of an image.

    Args:
        image_path: Path to source image
        num_variants: Number of augmented variants to generate
        cols: Grid columns
        save_path: If provided, save figure to this path; otherwise display
    """
    import matplotlib.pyplot as plt

    img = _read_image_rgb(Path(image_path))

    rows = (num_variants + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if rows > 1 else ([axes] if cols == 1 else axes)

    # Original
    axes[0].imshow(img)
    axes[0].set_title("Original", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Augmented variants
    for i in range(1, min(num_variants + 1, len(axes))):
        aug = augment_single_image(img)
        axes[i].imshow(aug)
        axes[i].set_title(f"Aug #{i}", fontsize=9)
        axes[i].axis("off")

    for j in range(num_variants + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Augmentation Preview — {Path(image_path).name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"  Saved to {save_path}")
    else:
        plt.show()
    plt.close(fig)


def visualize_class_distribution(data_dir: str, save_path: Optional[str] = None) -> None:
    """
    Bar chart comparing train/val class distribution.
    """
    import matplotlib.pyplot as plt

    data_dir = Path(data_dir)
    splits = {}
    for split in ("train", "val"):
        split_dir = data_dir / split
        if split_dir.exists():
            counts = {}
            for cls in sorted(split_dir.iterdir()):
                if cls.is_dir():
                    counts[cls.name] = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
            splits[split] = counts

    classes = sorted(set(splits.get("train", {}).keys()) | set(splits.get("val", {}).keys()))
    # abbreviate long names
    short_names = [n[:35] + "…" if len(n) > 35 else n for n in classes]

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (split_name, counts) in enumerate(splits.items()):
        values = [counts.get(c, 0) for c in classes]
        offset = width * (i - 0.5)
        bars = ax.bar(x + offset, values, width, label=split_name, alpha=0.85)
        for bar, v in zip(bars, values):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                        str(v), ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Image Count")
    ax.set_title("Dataset Class Distribution")
    ax.legend()
    ax.axhline(y=400, color="red", linestyle="--", alpha=0.5, label="Target (400)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"  Saved to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ==================================================================
# 5.  Test-Time Augmentation (TTA)
# ==================================================================

TTA_TRANSFORMS = [
    lambda img: img,  # original
    lambda img: np.array(Image.fromarray(img).transpose(Image.FLIP_LEFT_RIGHT)),
    lambda img: np.fliplr(img),  # same as above but explicit
]


def tta_predict(model, image: np.ndarray, num_aug: int = 5) -> np.ndarray:
    """
    Test-time augmentation: average predictions over multiple views.

    Args:
        model: Ultralytics YOLO model
        image: numpy array (H, W, 3) RGB
        num_aug: Number of augmented views (including original)

    Returns:
        Averaged probability vector
    """
    probs = []
    for i in range(num_aug):
        if i == 0:
            aug_img = image
        else:
            aug_img = augment_single_image(image, heavy=False)
        result = model(Image.fromarray(aug_img), verbose=False)
        probs.append(result[0].probs.data.cpu().numpy())
    return np.mean(probs, axis=0)


# ==================================================================
# Helpers
# ==================================================================

def _read_image_rgb(path: Path) -> np.ndarray:
    """Read image as RGB numpy array."""
    if HAS_CV2:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        return np.array(Image.open(path).convert("RGB"))


def _write_image_rgb(path: Path, img: np.ndarray) -> None:
    """Write RGB numpy array as JPEG."""
    if HAS_CV2:
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        Image.fromarray(img).save(str(path), quality=95)


def _center_crop_or_pad(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Center-crop or pad image to target size."""
    w, h = img.size
    # Crop
    if w > target_w or h > target_h:
        left = (w - target_w) // 2
        top = (h - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))
    # Pad
    if w < target_w or h < target_h:
        new = Image.new("RGB", (max(w, target_w), max(h, target_h)), (0, 0, 0))
        new.paste(img, ((target_w - w) // 2, (target_h - h) // 2))
        img = new
    return img
