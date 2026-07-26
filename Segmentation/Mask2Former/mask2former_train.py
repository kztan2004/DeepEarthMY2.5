"""
Mask2Former – LoveDA Remote Sensing Segmentation
=================================================
Dataset:  LoveDA (NeurIPS 2021)
          https://github.com/Junjue-Wang/LoveDA
          https://zenodo.org/record/5706578

Label convention (original LoveDA masks):
    0  → no-data  (ignored)
    1  → background
    2  → building
    3  → road
    4  → water
    5  → barren
    6  → forest
    7  → agriculture

Remapping applied internally: raw 1-7 → 0-6, raw 0 → IGNORE_INDEX (7).

Expected directory layout (after unzipping Train.zip / Val.zip):
    loveda/
      Train/
        Urban/
          images_png/   *.png   (1024×1024 RGB)
          masks_png/    *.png   (1024×1024 single-channel, values 0-7)
        Rural/
          images_png/
          masks_png/
      Val/
        Urban/
          images_png/
          masks_png/
        Rural/
          images_png/
          masks_png/
      Test/
        Urban/
          images_png/
        Rural/
          images_png/

Download commands:
    wget https://zenodo.org/record/5706578/files/Train.zip
    wget https://zenodo.org/record/5706578/files/Val.zip
    wget https://zenodo.org/record/5706578/files/Test.zip
    unzip Train.zip -d loveda/
    unzip Val.zip   -d loveda/
    unzip Test.zip  -d loveda/

Install:
    pip install torch torchvision transformers accelerate scipy einops timm

Usage:
    # Train (urban+rural)
    python mask2former_loveda.py --mode train --root ./loveda

    # Train urban only
    python mask2former_loveda.py --mode train --root ./loveda --scene urban

    # Evaluate
    python mask2former_loveda.py --mode eval --root ./loveda --ckpt ./output/checkpoint_best

    # Predict a single image
    python mask2former_loveda.py --mode infer --ckpt ./output/checkpoint_best --image sample.png
"""

import os, math, json, logging, argparse, csv

#allocate VRAM incrementally rather than in large chunks, reducing the chance of OOM when the other pipeline spikes.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    get_cosine_schedule_with_warmup,
)


from tqdm import tqdm
import random

# ══════════════════════════════════════════════════════════════
# 0. REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

# ══════════════════════════════════════════════════════════════
# 1. CONFIG
# ══════════════════════════════════════════════════════════════

class Config:
    # ── LoveDA specifics ───────────────────────────────────────
    # Original LoveDA mask values: 0 = no-data, 1-7 = classes
    # Remapping: raw 1-7 → 0-6, raw 0 → IGNORE_INDEX (7)
    LABEL_OFFSET  = 1          # raw label 1-7  →  model label 0-6
    IGNORE_INDEX  = 7          # no-data pixels marked as 7 after remapping

    NUM_CLASSES   = 7
    ID2LABEL = {
        0: "background",
        1: "building",
        2: "road",
        3: "water",
        4: "barren",
        5: "forest",
        6: "agriculture",
    }
    LABEL2ID = {v: k for k, v in ID2LABEL.items()}

    # ── Model ──────────────────────────────────────────────────
    # Options (swap freely):
    #   facebook/mask2former-swin-tiny-coco-semantic
    #   facebook/mask2former-swin-small-coco-semantic
    #   facebook/mask2former-swin-base-IN21k-384-bs16-160k-res640
    #   facebook/mask2former-swin-large-IN21k-384-bs16-160k-res640
    BACKBONE = "facebook/mask2former-swin-tiny-ade-semantic"

    # ── Data ───────────────────────────────────────────────────
    DATA_ROOT   = "/home/amy/FYP2_Train_Test_Val_v2"
    SCENES      = ["Urban", "Rural"]   # or ["Urban"] / ["Rural"]
    IMAGE_SIZE  = (512, 512)           # crop size fed to model
    FULL_SIZE   = (1024, 1024)         # native LoveDA resolution
    MEAN        = [0.485, 0.456, 0.406]
    STD         = [0.229, 0.224, 0.225]

    # ── Training ───────────────────────────────────────────────
    EPOCHS          = 80
    BATCH_SIZE      = 8
    GRAD_ACCUM      = 2          # effective batch = 4×4 = 16
    LR              = 5e-5
    BACKBONE_LR_MULT = 0.1      # lower LR for pretrained backbone
    WEIGHT_DECAY    = 0.01
    WARMUP_RATIO    = 0.05
    MAX_GRAD_NORM   = 1.0
    MIXED_PRECISION = True

    # ── Augmentation ───────────────────────────────────────────
    SCALE_RANGE   = (0.5, 2.0)  # random scale before crop
    H_FLIP_PROB   = 0.5
    V_FLIP_PROB   = 0.5         # remote sensing benefits from vertical flip
    ROT_PROB      = 0.5         # 90° rotations (remote sensing invariant)
    COLOR_JITTER  = True

    # ── Logging / saving ───────────────────────────────────────
    OUTPUT_DIR     = "./output"
    LOG_INTERVAL   = 20
    EVAL_INTERVAL  = 1
    SAVE_BEST      = True

    # ── Misc ───────────────────────────────────────────────────
    NUM_WORKERS = 8
    USE_COMPILE  = False
    SEED        = 42
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

    # Per-class colour palette for visualisation (BGR-friendly for OpenCV too)
    PALETTE = np.array([
        [255, 255, 255], 
        [255, 0, 0], 
        [255, 255, 0], 
        [0, 0, 255],
        [159, 129, 183], 
        [0, 255, 0], 
        [255, 195, 128]
    ], dtype=np.uint8)

cfg = Config()

# ══════════════════════════════════════════════════════════════
# 2. LOGGING
# ══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("loveda")


# ══════════════════════════════════════════════════════════════
# 3. DATASET
# ══════════════════════════════════════════════════════════════

class LoveDADataset(Dataset):
    """
    Loads Urban / Rural scenes from the official LoveDA folder layout.

        {root}/{Split}/{Scene}/images_png/*.png
        {root}/{Split}/{Scene}/masks_png/*.png

    Label remapping applied internally:
        raw 0          → IGNORE_INDEX (7)     no-data
        raw 1-7        → 0-6                  semantic classes
    """

    def __init__(
        self,
        root: str,
        split: Literal["Train", "Val", "Test"] = "Train",
        scenes: Optional[List[str]] = None,
        processor: Optional[Mask2FormerImageProcessor] = None,
        augment: bool = True,
    ):
        self.split     = split
        self.processor = processor
        self.augment   = augment and (split == "Train")
        scenes         = scenes or cfg.SCENES

        root_path = Path(root) / split
        self.samples: List[Tuple[Path, Optional[Path]]] = []

        for scene in scenes:
            scene_path  = root_path / scene
            img_dir     = scene_path / "images_png"
            mask_dir    = scene_path / "masks_png"

            if not img_dir.exists():
                log.warning(f"Missing: {img_dir}")
                continue

            for img_path in sorted(img_dir.glob("*.png")):
                mask_path = mask_dir / img_path.name
                if split != "Test" and not mask_path.exists():
                    log.warning(f"No mask for {img_path.name}, skipping.")
                    continue
                self.samples.append(
                    (img_path, mask_path if split != "Test" else None)
                )

        if not self.samples:
            raise FileNotFoundError(
                f"No samples found in {root_path}. "
                f"Scenes requested: {scenes}. "
                f"Check your folder layout."
            )
        log.info(f"[{split}] {len(self.samples)} samples  (scenes: {scenes})")

    # ── Label helpers ─────────────────────────────────────────

    @staticmethod
    def remap_mask(raw: np.ndarray) -> np.ndarray:
        """raw 0 → IGNORE_INDEX (7), raw 1-7 → 0-6."""
        out        = np.full(raw.shape, cfg.IGNORE_INDEX, dtype=np.int64)
        valid      = raw > 0
        out[valid] = raw[valid].astype(np.int64) - cfg.LABEL_OFFSET
        return out

    # ── Augmentation ──────────────────────────────────────────

    def _random_scale_crop(
        self, img: Image.Image, mask: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        # FIX: scale from FULL_SIZE (1024×1024), not IMAGE_SIZE.
        # Previously scaling IMAGE_SIZE meant at scale=0.5 we only sampled
        # 256×256 of real content before cropping to 512×512 — impossible and
        # caused resize artifacts. Now we scale the native 1024×1024 first,
        # then take a valid 512×512 crop from the scaled result.
        scale  = np.random.uniform(*cfg.SCALE_RANGE)
        new_h  = int(cfg.FULL_SIZE[0] * scale)
        new_w  = int(cfg.FULL_SIZE[1] * scale)

        # Ensure the scaled image is at least as large as the crop target
        new_h  = max(new_h, cfg.IMAGE_SIZE[0])
        new_w  = max(new_w, cfg.IMAGE_SIZE[1])

        img    = img.resize((new_w, new_h), Image.BILINEAR)
        mask   = mask.resize((new_w, new_h), Image.NEAREST)

        crop_h, crop_w = cfg.IMAGE_SIZE
        top  = np.random.randint(0, new_h - crop_h + 1)
        left = np.random.randint(0, new_w - crop_w + 1)
        return TF.crop(img, top, left, crop_h, crop_w), \
               TF.crop(mask, top, left, crop_h, crop_w)

    def _augment(
        self, img: Image.Image, mask: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        # 1. Random scale + crop from 1024 native
        img, mask = self._random_scale_crop(img, mask)

        # 2. Horizontal flip
        if np.random.rand() < cfg.H_FLIP_PROB:
            img, mask = TF.hflip(img), TF.hflip(mask)

        # 3. Vertical flip (important for RS imagery)
        if np.random.rand() < cfg.V_FLIP_PROB:
            img, mask = TF.vflip(img), TF.vflip(mask)

        # 4. 90° rotation (RS images have no canonical orientation)
        if np.random.rand() < cfg.ROT_PROB:
            k = np.random.choice([1, 2, 3])  # 90, 180, 270
            img  = img.rotate(90 * k)
            mask = mask.rotate(90 * k)

        # 5. Color jitter (image only)
        if cfg.COLOR_JITTER and np.random.rand() < 0.8:
            jitter = transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            )
            img = jitter(img)

        return img, mask

    # ── __getitem__ ───────────────────────────────────────────

    def __getitem__(self, idx: int) -> Dict:
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if mask_path is not None:
            mask_raw = np.array(Image.open(mask_path), dtype=np.uint8)
            mask_img = Image.fromarray(mask_raw)
            # Store full-resolution remapped mask for val metrics BEFORE any
            # resize — post_process_semantic_segmentation will upsample
            # predictions to this size, giving correct 1024×1024 evaluation.
            orig_mask_np = self.remap_mask(mask_raw)
        else:
            mask_img     = None
            orig_mask_np = None

        # ── Augment / resize ──────────────────────────────────
        if self.augment and mask_img is not None:
            image, mask_img = self._augment(image, mask_img)
        else:
            image    = image.resize(cfg.IMAGE_SIZE[::-1], Image.BILINEAR)
            if mask_img is not None:
                mask_img = mask_img.resize(cfg.IMAGE_SIZE[::-1], Image.NEAREST)

        # Remap resized mask for processor supervision (values: 0-6 valid, 7=ignore)
        if mask_img is not None:
            mask_np = self.remap_mask(np.array(mask_img, dtype=np.uint8))
        else:
            mask_np = None


        # ── HuggingFace processor ─────────────────────────────
        if self.processor is not None and mask_np is not None:
            # Pass mask_np directly as the segmentation map.
            # instance_id_to_semantic_id is an identity mapping for each valid
            # class present in this crop (cls_id → cls_id).
            # Ignore pixels (value == cfg.IGNORE_INDEX) are excluded by the
            # processor via ignore_index set in build_processor().
            # We do NOT build a separate instance_map — doing so caused a
            # KeyError because the zero-filled background of instance_map was
            # not in the mapping dict.
            instance_id_to_semantic_id: Dict[int, int] = {
                int(cls_id): int(cls_id)
                for cls_id in np.unique(mask_np)
                if cls_id != cfg.IGNORE_INDEX and 0 <= cls_id < cfg.NUM_CLASSES
            }

            encoding = self.processor(
                images=image,
                segmentation_maps=mask_np.astype(np.int64),
                instance_id_to_semantic_id=instance_id_to_semantic_id,
                return_tensors="pt",
            )
            pixel_values = encoding["pixel_values"].squeeze(0)
            pixel_mask   = encoding["pixel_mask"].squeeze(0)

            # Normalise mask_labels and class_labels to Tensor regardless of
            # transformers version.  Older versions return List[Tensor(H,W)];
            # newer versions already return a stacked Tensor(N,H,W).
            # The model's Hungarian matcher does mask_labels[i].to(device),
            # so the final result must be a single Tensor of shape (N, H, W).
            def _to_tensor(x, stack_dtype, empty_shape):
                """Accept Tensor or list-of-Tensors; always return a Tensor."""
                if isinstance(x, torch.Tensor):
                    return x.to(stack_dtype)
                if isinstance(x, (list, tuple)) and len(x) > 0:
                    return torch.stack(list(x), dim=0).to(stack_dtype)
                # empty — no valid instances in this crop
                return torch.zeros(empty_shape, dtype=stack_dtype)

            H, W = encoding["pixel_values"].shape[-2:]
            raw_ml = encoding["mask_labels"][0]
            raw_cl = encoding["class_labels"][0]
            mask_labels  = _to_tensor(raw_ml, torch.float, (0, H, W))  # (N, H, W)
            class_labels = _to_tensor(raw_cl, torch.long,  (0,))       # (N,)
        else:
            to_t  = transforms.ToTensor()
            norm  = transforms.Normalize(cfg.MEAN, cfg.STD)
            pixel_values = norm(to_t(image))
            pixel_mask   = torch.ones(cfg.IMAGE_SIZE, dtype=torch.long)
            mask_labels  = []
            class_labels = []

        out = {
            "pixel_values": pixel_values,
            "pixel_mask":   pixel_mask,
            "mask_labels":  mask_labels,
            "class_labels": class_labels,
            "img_name":     img_path.name,
        }
        # raw_mask = full-resolution remapped mask (1024×1024 for val/train)
        # used by validate() to compute metrics at native resolution
        if orig_mask_np is not None:
            out["raw_mask"] = torch.from_numpy(orig_mask_np)
        return out

    def __len__(self) -> int:
        return len(self.samples)


def collate_fn(batch: List[Dict]) -> Dict:
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    pixel_mask   = torch.stack([b["pixel_mask"]   for b in batch])
    return {
        "pixel_values": pixel_values,
        "pixel_mask":   pixel_mask,
        "mask_labels":  [b["mask_labels"]  for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "raw_masks":    [b.get("raw_mask") for b in batch],
        "img_names":    [b["img_name"]     for b in batch],
    }



# ══════════════════════════════════════════════════════════════
# 3b. DEEPEARTHMY DATASET
# ══════════════════════════════════════════════════════════════

class DeepEarthMYDataset(Dataset):
    """
    Loads the DeepEarthMY dataset with layout:

        {root}/
          images/
            train/  *.png  (RGB satellite images)
            val/    *.png
            test/   *.png
          masks/
            train/  *.png  (single-channel, values 0-6 valid, 7=ignore)
            val/    *.png
            (no test masks)

    Masks are expected pre-remapped (0-6 valid classes, 7 = ignore).
    No internal remap is applied — values are used as-is.
    Image and mask files are matched by filename stem.
    """

    def __init__(
        self,
        root: str,
        split: Literal["train", "val", "test"] = "train",
        processor: Optional[Mask2FormerImageProcessor] = None,
        augment: bool = True,
    ):
        self.split     = split
        self.processor = processor
        self.augment   = augment and (split == "train")

        base     = Path(root)
        img_dir  = base / "images" / split
        mask_dir = base / "masks"  / split

        if not img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {img_dir}")

        self.samples: List[Tuple[Path, Optional[Path]]] = []

        for img_path in sorted(img_dir.glob("*.png")):
            if split == "test":
                self.samples.append((img_path, None))
            else:
                mask_path = mask_dir / img_path.name
                if not mask_path.exists():
                    # try matching by stem in case extensions differ
                    candidates = list(mask_dir.glob(img_path.stem + ".*"))
                    if candidates:
                        mask_path = candidates[0]
                    else:
                        log.warning(f"No mask for {img_path.name}, skipping.")
                        continue
                self.samples.append((img_path, mask_path))

        if not self.samples:
            raise FileNotFoundError(
                f"No samples found in {img_dir}. Check your folder layout."
            )
        log.info(f"[DeepEarthMY/{split}] {len(self.samples)} samples")

    @staticmethod
    def remap_mask(raw: np.ndarray) -> np.ndarray:
        """raw 0 → IGNORE_INDEX (7), raw 1-7 → 0-6."""
        out        = np.full(raw.shape, cfg.IGNORE_INDEX, dtype=np.int64)
        valid      = raw > 0
        out[valid] = raw[valid].astype(np.int64) - cfg.LABEL_OFFSET
        return out

    # ── Augmentation (shared logic with LoveDADataset) ────────
    # DeepEarthMY images may not be 1024×1024 — scale from actual image size.

    def _random_scale_crop(
        self, img: Image.Image, mask: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        scale  = np.random.uniform(*cfg.SCALE_RANGE)
        new_h  = int(img.height * scale)
        new_w  = int(img.width  * scale)
        new_h  = max(new_h, cfg.IMAGE_SIZE[0])
        new_w  = max(new_w, cfg.IMAGE_SIZE[1])

        img    = img.resize((new_w, new_h), Image.BILINEAR)
        mask   = mask.resize((new_w, new_h), Image.NEAREST)

        crop_h, crop_w = cfg.IMAGE_SIZE
        top  = np.random.randint(0, new_h - crop_h + 1)
        left = np.random.randint(0, new_w - crop_w + 1)
        return TF.crop(img, top, left, crop_h, crop_w), TF.crop(mask, top, left, crop_h, crop_w)

    def _augment(
        self, img: Image.Image, mask: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        img, mask = self._random_scale_crop(img, mask)
        if np.random.rand() < cfg.H_FLIP_PROB:
            img, mask = TF.hflip(img), TF.hflip(mask)
        if np.random.rand() < cfg.V_FLIP_PROB:
            img, mask = TF.vflip(img), TF.vflip(mask)
        if np.random.rand() < cfg.ROT_PROB:
            k = np.random.choice([1, 2, 3])
            img  = img.rotate(90 * k)
            mask = mask.rotate(90 * k)
        if cfg.COLOR_JITTER and np.random.rand() < 0.8:
            jitter = transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            )
            img = jitter(img)
        return img, mask

    # ── __getitem__ ───────────────────────────────────────────

    def __getitem__(self, idx: int) -> Dict:
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if mask_path is not None:
            mask_raw     = np.array(Image.open(mask_path), dtype=np.uint8)
            orig_mask_np = self.remap_mask(mask_raw)
            mask_img     = Image.fromarray(mask_raw)
        else:
            orig_mask_np = None
            mask_img     = None

        # ── Augment / resize ──────────────────────────────────
        if self.augment and mask_img is not None:
            image, mask_img = self._augment(image, mask_img)
        else:
            image = image.resize(cfg.IMAGE_SIZE[::-1], Image.BILINEAR)
            if mask_img is not None:
                mask_img = mask_img.resize(cfg.IMAGE_SIZE[::-1], Image.NEAREST)

        if mask_img is not None:
            mask_np = self.remap_mask(np.array(mask_img, dtype=np.uint8))
        else:
            mask_np = None

        # ── HuggingFace processor ─────────────────────────────
        if self.processor is not None and mask_np is not None:
            instance_id_to_semantic_id: Dict[int, int] = {
                int(cls_id): int(cls_id)
                for cls_id in np.unique(mask_np)
                if cls_id != cfg.IGNORE_INDEX and 0 <= cls_id < cfg.NUM_CLASSES
            }
            encoding = self.processor(
                images=image,
                segmentation_maps=mask_np.astype(np.int64),
                instance_id_to_semantic_id=instance_id_to_semantic_id,
                return_tensors="pt",
            )
            pixel_values = encoding["pixel_values"].squeeze(0)
            pixel_mask   = encoding["pixel_mask"].squeeze(0)

            def _to_tensor(x, stack_dtype, empty_shape):
                if isinstance(x, torch.Tensor):
                    return x.to(stack_dtype)
                if isinstance(x, (list, tuple)) and len(x) > 0:
                    return torch.stack(list(x), dim=0).to(stack_dtype)
                return torch.zeros(empty_shape, dtype=stack_dtype)

            H, W         = encoding["pixel_values"].shape[-2:]
            mask_labels  = _to_tensor(encoding["mask_labels"][0],  torch.float, (0, H, W))
            class_labels = _to_tensor(encoding["class_labels"][0], torch.long,  (0,))
        else:
            to_t  = transforms.ToTensor()
            norm  = transforms.Normalize(cfg.MEAN, cfg.STD)
            pixel_values = norm(to_t(image))
            pixel_mask   = torch.ones(cfg.IMAGE_SIZE, dtype=torch.long)
            mask_labels  = []
            class_labels = []

        out = {
            "pixel_values": pixel_values,
            "pixel_mask":   pixel_mask,
            "mask_labels":  mask_labels,
            "class_labels": class_labels,
            "img_name":     img_path.name,
        }
        if orig_mask_np is not None:
            out["raw_mask"] = torch.from_numpy(orig_mask_np)
        return out

    def __len__(self) -> int:
        return len(self.samples)

# ══════════════════════════════════════════════════════════════
# 4. METRICS
# ══════════════════════════════════════════════════════════════

class SegMetrics:
    """Per-class IoU, mIoU (excluding background optionally), pixel-accuracy."""

    def __init__(
        self,
        num_classes: int = cfg.NUM_CLASSES,
        ignore_index: int = cfg.IGNORE_INDEX,
        exclude_bg: bool = False,   # set True to match some paper conventions
    ):
        self.nc          = num_classes
        self.ignore      = ignore_index
        self.exclude_bg  = exclude_bg
        self.cm          = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        valid = (gt != self.ignore) & (gt >= 0) & (gt < self.nc)
        p = pred[valid].astype(int)
        g = gt[valid].astype(int)
        # Clip pred to valid class range — post_process_semantic_segmentation
        # can return values >= NUM_CLASSES for unmatched queries, which would
        # cause np.add.at to write out-of-bounds into the confusion matrix.
        p = p.clip(0, self.nc - 1)
        np.add.at(self.cm, (g, p), 1)

    def compute(self) -> Dict:
        cm  = self.cm
        TP  = np.diag(cm)
        FP  = cm.sum(0) - TP
        FN  = cm.sum(1) - TP

        # ── Per-class metrics ──────────────────────────────────
        iou_denom   = TP + FP + FN
        iou         = np.where(iou_denom > 0, TP / iou_denom,  np.nan)

        prec_denom  = TP + FP
        precision   = np.where(prec_denom > 0, TP / prec_denom, np.nan)

        rec_denom   = TP + FN
        recall      = np.where(rec_denom  > 0, TP / rec_denom,  np.nan)

        f1_denom    = precision + recall
        f1          = np.where(f1_denom   > 0,
                               2 * precision * recall / f1_denom,
                               np.nan)

        start = 1 if self.exclude_bg else 0

        # ── Aggregate (mean over present classes) ──────────────
        miou    = float(np.nanmean(iou[start:]))
        mean_f1 = float(np.nanmean(f1[start:]))
        mean_pr = float(np.nanmean(precision[start:]))
        mean_re = float(np.nanmean(recall[start:]))
        acc     = float(TP.sum() / cm.sum()) if cm.sum() > 0 else 0.0

        def _pc(arr):
            return {cfg.ID2LABEL[i]: round(float(arr[i]) if not np.isnan(arr[i]) else 0., 4)
                    for i in range(self.nc)}

        return {
            "mIoU":             round(miou,    4),
            "mean_f1":          round(mean_f1, 4),
            "mean_precision":   round(mean_pr, 4),
            "mean_recall":      round(mean_re, 4),
            "pixel_acc":        round(acc,     4),
            "per_class_iou":       _pc(iou),
            "per_class_f1":        _pc(f1),
            "per_class_precision": _pc(precision),
            "per_class_recall":    _pc(recall),
        }

    def reset(self):
        self.cm[:] = 0


# ══════════════════════════════════════════════════════════════
# 5. MODEL
# ══════════════════════════════════════════════════════════════

def build_model() -> Mask2FormerForUniversalSegmentation:
    log.info(f"Loading: {cfg.BACKBONE}")
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        cfg.BACKBONE,
        id2label=cfg.ID2LABEL,
        label2id=cfg.LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    return model


def build_processor() -> Mask2FormerImageProcessor:
    return Mask2FormerImageProcessor.from_pretrained(
        cfg.BACKBONE,
        do_resize=True,
        size={"height": cfg.IMAGE_SIZE[0], "width": cfg.IMAGE_SIZE[1]},
        do_normalize=True,
        image_mean=cfg.MEAN,
        image_std=cfg.STD,
        ignore_index=cfg.IGNORE_INDEX,
        do_reduce_labels=False,
    )


# ══════════════════════════════════════════════════════════════
# 6. TRAINER
# ══════════════════════════════════════════════════════════════

class LoveDATrainer:

    def __init__(self, args):
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)

        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        self.device = torch.device(cfg.DEVICE)

        self.processor = build_processor()
        self.model     = build_model().to(self.device)

        scenes = [s.capitalize() for s in args.scene] if args.scene else cfg.SCENES

        dataset_name = getattr(args, "dataset", "loveda")
        if dataset_name == "deepearthmy":
            train_ds = DeepEarthMYDataset(cfg.DATA_ROOT, "train", self.processor, augment=True)
            val_ds   = DeepEarthMYDataset(cfg.DATA_ROOT, "val",   self.processor, augment=False)
        else:
            train_ds = LoveDADataset(cfg.DATA_ROOT, "Train", scenes, self.processor, augment=True)
            val_ds   = LoveDADataset(cfg.DATA_ROOT, "Val",   scenes, self.processor, augment=False)

        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True, drop_last=True,
            prefetch_factor=2, persistent_workers=True,
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=2, persistent_workers=True,
        )

        # ── Layer-wise LR: backbone gets 10× lower LR ─────────
        backbone_params = []
        head_params     = []
        for name, p in self.model.named_parameters():
            if "model.pixel_level_module.encoder" in name:
                backbone_params.append(p)
            else:
                head_params.append(p)

        self.optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": cfg.LR * cfg.BACKBONE_LR_MULT},
            {"params": head_params,     "lr": cfg.LR},
        ], weight_decay=cfg.WEIGHT_DECAY)

        total_steps  = math.ceil(len(self.train_loader) / cfg.GRAD_ACCUM) * cfg.EPOCHS
        warmup_steps = int(total_steps * cfg.WARMUP_RATIO)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        self.scaler      = torch.cuda.amp.GradScaler(enabled=cfg.MIXED_PRECISION and cfg.DEVICE == "cuda")
        self.best_miou   = 0.0
        self.global_step = 0
        self.history: List[Dict] = []

        if cfg.DEVICE == "cuda":
            torch.backends.cudnn.benchmark = True   # picks fastest conv kernel for fixed 512×512
        if cfg.USE_COMPILE and cfg.DEVICE == "cuda":
            log.info("Compiling model with torch.compile (mode=reduce-overhead)...")
            self.model = torch.compile(self.model, mode="reduce-overhead")
            log.info("Compilation done.")
    # ── Train one epoch ───────────────────────────────────────

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss        = 0.0
        n_updates         = 0
        _did_backward     = False
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(pbar):
            pv  = batch["pixel_values"].to(self.device, non_blocking=True)
            pm  = batch["pixel_mask"].to(self.device, non_blocking=True)
            ml  = [m.to(self.device, non_blocking=True) for m in batch["mask_labels"]]
            cl  = [c.to(self.device, non_blocking=True) for c in batch["class_labels"]]

            with torch.cuda.amp.autocast(enabled=cfg.MIXED_PRECISION and cfg.DEVICE == "cuda"):
                out  = self.model(pixel_values=pv, pixel_mask=pm,
                                  mask_labels=ml, class_labels=cl)
                loss = out.loss

            # out.loss is None when every sample in the batch has empty mask_labels
            # (all-ignore crop). Skip backward for this step — do not call
            # scaler.scale(None) as it won't register inf checks, causing
            # "No inf checks were recorded" AssertionError on scaler.step().
            if loss is None:
                log.warning(f"Ep {epoch} step {step}: loss is None (all-ignore batch), skipping.")
                if (step + 1) % cfg.GRAD_ACCUM == 0 and not _did_backward:
                    self.optimizer.zero_grad()   # clear any partial grads
                continue

            loss = loss / cfg.GRAD_ACCUM
            self.scaler.scale(loss).backward()
            _did_backward  = True
            total_loss    += loss.item() * cfg.GRAD_ACCUM
            pbar.set_postfix(loss=loss.item())

            if (step + 1) % cfg.GRAD_ACCUM == 0:
                if _did_backward:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.MAX_GRAD_NORM)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.global_step += 1
                    n_updates        += 1
                    _did_backward     = False
                self.optimizer.zero_grad()

        return total_loss / max(n_updates, 1)

    # ── Validate ──────────────────────────────────────────────

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict:
        self.model.eval()
        metrics    = SegMetrics()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.val_loader:
            pv = batch["pixel_values"].to(self.device, non_blocking=True)
            pm = batch["pixel_mask"].to(self.device, non_blocking=True)
            ml = [m.to(self.device, non_blocking=True) for m in batch["mask_labels"]]
            cl = [c.to(self.device, non_blocking=True) for c in batch["class_labels"]]

            # forward with labels to get val loss
            out = self.model(pixel_values=pv, pixel_mask=pm,
                             mask_labels=ml, class_labels=cl)
            if out.loss is not None:
                total_loss += out.loss.item()
                n_batches  += 1

            gt_masks = batch["raw_masks"]

            # Build target_sizes and a filtered gt list together so indices
            # stay aligned — post_process returns one map per target_size entry.
            # If a gt is None (should not happen in val, but guard anyway) skip it.
            valid_pairs  = [(gt, (gt.shape[0], gt.shape[1]))
                            for gt in gt_masks if gt is not None]
            if not valid_pairs:
                continue
            valid_gts, target_sizes = zip(*valid_pairs)

            preds = self.processor.post_process_semantic_segmentation(
                out, target_sizes=list(target_sizes)
            )

            for pred_map, gt in zip(preds, valid_gts):
                pred_np = pred_map.cpu().numpy()  # already at target size
                gt_np   = gt.numpy()
                # Shapes must match after post_process — log a warning if not
                if pred_np.shape != gt_np.shape:
                    log.warning(
                        f"Shape mismatch pred={pred_np.shape} gt={gt_np.shape}, "
                        f"resizing pred to gt size."
                    )
                    pred_np = np.array(
                        Image.fromarray(pred_np.astype(np.uint8)).resize(
                            (gt_np.shape[1], gt_np.shape[0]), Image.NEAREST
                        )
                    )
                metrics.update(pred_np, gt_np)

        val_loss = total_loss / max(n_batches, 1)
        res      = metrics.compute()
        res["val_loss"] = round(val_loss, 6)

        log.info(
            f"Ep {epoch:3d} ▶  loss {val_loss:.4f} | "
            f"mIoU {res['mIoU']:.4f} | F1 {res['mean_f1']:.4f} | "
            f"Prec {res['mean_precision']:.4f} | Rec {res['mean_recall']:.4f} | "
            f"PixAcc {res['pixel_acc']:.4f}"
        )
        for cls in cfg.ID2LABEL.values():
            log.info(
                f"        {cls:<14s}  "
                f"IoU {res['per_class_iou'][cls]:.4f}  "
                f"F1 {res['per_class_f1'][cls]:.4f}  "
                f"P {res['per_class_precision'][cls]:.4f}  "
                f"R {res['per_class_recall'][cls]:.4f}"
            )
        return res

    # ── Checkpoint ────────────────────────────────────────────

    def save(self, epoch: int, tag: str = "last"):
        d = Path(cfg.OUTPUT_DIR) / f"checkpoint_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(d))
        self.processor.save_pretrained(str(d))
        torch.save({
            "epoch": epoch, "global_step": self.global_step,
            "best_miou": self.best_miou,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler":    self.scaler.state_dict(),
        }, d / "trainer_state.pt")
        log.info(f"Checkpoint → {d}")

    def load(self, path: str, fresh_schedule: bool = False) -> int:
        state = torch.load(path, map_location=self.device)
        self.global_step = state.get("global_step", 0)
        self.best_miou   = state.get("best_miou", 0.)

        # Load fine-tuned model weights from the checkpoint folder
        ckpt_dir = str(Path(path).parent)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            ckpt_dir,
            id2label=cfg.ID2LABEL,
            label2id=cfg.LABEL2ID,
            ignore_mismatched_sizes=True,
        ).to(self.device)

        # Rebuild optimizer param groups to match new model instance
        backbone_params, head_params = [], []
        for name, p in self.model.named_parameters():
            if "model.pixel_level_module.encoder" in name:
                backbone_params.append(p)
            else:
                head_params.append(p)
        self.optimizer.param_groups[0]["params"] = backbone_params
        self.optimizer.param_groups[1]["params"] = head_params

        # Restore optimizer/scaler state always
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])

        if fresh_schedule:
            # Rebuild cosine schedule for the NEW total epoch count so the LR
            # curve spans the remaining epochs rather than being near-zero.
            # Useful when resuming at epoch 40 and extending to e.g. 60.
            start_epoch   = state.get("epoch", 0)
            remaining_eps = cfg.EPOCHS - start_epoch
            steps_per_ep  = math.ceil(len(self.train_loader) / cfg.GRAD_ACCUM)
            total_steps   = steps_per_ep * remaining_eps
            warmup_steps  = int(total_steps * cfg.WARMUP_RATIO)
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer, warmup_steps, total_steps
            )
            log.info(
                f"Fresh cosine schedule: {remaining_eps} epochs, "
                f"{total_steps} steps, {warmup_steps} warmup steps  "
                f"(LR reset to {cfg.LR:.2e})"
            )
        else:
            self.scheduler.load_state_dict(state["scheduler"])

        log.info(f"Resumed from {path} | best mIoU {self.best_miou:.4f}")
        return state.get("epoch", 0)

    # ── Main loop ─────────────────────────────────────────────

    def fit(self, resume: Optional[str] = None, fresh_schedule: bool = False):
        start = 0
        if resume:
            start = self.load(resume, fresh_schedule=fresh_schedule)
            log.info(f"Resumed from epoch: {start}")

        for epoch in range(start, cfg.EPOCHS):
            log.info("─" * 65)
            log.info(f"Epoch {epoch+1}/{cfg.EPOCHS}")

            train_loss = self.train_epoch(epoch + 1)
            record = {"epoch": epoch + 1, "train_loss": round(train_loss, 6)}

            if (epoch + 1) % cfg.EVAL_INTERVAL == 0:
                res = self.validate(epoch + 1)
                record.update(res)
                miou = res["mIoU"]
                if cfg.SAVE_BEST and miou > self.best_miou:
                    self.best_miou = miou
                    self.save(epoch + 1, "best")
                    log.info(f"★ New best mIoU: {self.best_miou:.4f}")

            self.save(epoch + 1, "last")
            self.history.append(record)

            # ── JSON: full per-class detail ────────────────────
            with open(Path(cfg.OUTPUT_DIR) / "history.json", "w") as f:
                json.dump(self.history, f, indent=2)

            # ── CSV: flat summary row per epoch ───────────────
            csv_path = Path(cfg.OUTPUT_DIR) / "metrics.csv"
            csv_exists = csv_path.exists()
            csv_cols = [
                "epoch", "train_loss", "val_loss",
                "mIoU", "mean_f1", "mean_precision", "mean_recall", "pixel_acc",
            ] + [f"iou_{c}"  for c in cfg.ID2LABEL.values()]               + [f"f1_{c}"   for c in cfg.ID2LABEL.values()]               + [f"prec_{c}" for c in cfg.ID2LABEL.values()]               + [f"rec_{c}"  for c in cfg.ID2LABEL.values()]
            with open(csv_path, "a", newline="") as csvf:
                writer = csv.DictWriter(csvf, fieldnames=csv_cols, extrasaction="ignore")
                if not csv_exists:
                    writer.writeheader()
                flat = {k: record.get(k, "") for k in csv_cols[:8]}
                for c in cfg.ID2LABEL.values():
                    flat[f"iou_{c}"]  = record.get("per_class_iou",  {}).get(c, "")
                    flat[f"f1_{c}"]   = record.get("per_class_f1",   {}).get(c, "")
                    flat[f"prec_{c}"] = record.get("per_class_precision", {}).get(c, "")
                    flat[f"rec_{c}"]  = record.get("per_class_recall",    {}).get(c, "")
                writer.writerow(flat)

        log.info(f"Done. Best mIoU: {self.best_miou:.4f}")


# ══════════════════════════════════════════════════════════════
# 7. INFERENCE
# ══════════════════════════════════════════════════════════════

class LoveDAInference:
    """Load a saved checkpoint and predict on arbitrary images."""

    def __init__(self, ckpt_dir: str, device: str = cfg.DEVICE):
        self.device    = torch.device(device)
        self.processor = Mask2FormerImageProcessor.from_pretrained(ckpt_dir)
        self.model     = Mask2FormerForUniversalSegmentation.from_pretrained(
            ckpt_dir
        ).to(self.device).eval()

    @torch.no_grad()
    def predict(self, image: Image.Image, tta: bool = False) -> np.ndarray:
        """Returns (H, W) array of class indices 0-6."""
        if not tta:
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out    = self.model(**inputs)
            pred   = self.processor.post_process_semantic_segmentation(
                out, target_sizes=[(image.height, image.width)]
            )[0]
            return pred.cpu().numpy()

        # ── TTA: Full D4 (8 passes), soft logit averaging ────────────────
        import torch.nn.functional as F

        def _soft_logits(img: Image.Image) -> torch.Tensor:
            """Returns (C, H, W) soft score map at original image resolution."""
            inputs = self.processor(images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out    = self.model(**inputs)
            # Reconstruct per-class soft maps from query outputs
            # class_queries_logits: (1, Q, C+1)  — +1 for null/no-object class
            # masks_queries_logits: (1, Q, H', W')
            cql = out.class_queries_logits          # (1, Q, C+1)
            mql = out.masks_queries_logits          # (1, Q, H', W')
            probs_cls  = cql.softmax(-1)[..., :-1]  # (1, Q, C)  drop null class
            probs_mask = mql.sigmoid()               # (1, Q, H', W')
            # weighted sum over queries → (1, C, H', W')
            soft = torch.einsum("bqc,bqhw->bchw", probs_cls, probs_mask)
            soft = F.interpolate(
                soft, size=(image.height, image.width),
                mode="bilinear", align_corners=False
            )
            return soft.squeeze(0)   # (C, H, W)

        def _augment_variants(img: Image.Image):
            """Yield (augmented_img, inverse_fn) pairs — full D4 group."""
            yield img,                                                              lambda x: x
            yield img.transpose(Image.FLIP_LEFT_RIGHT),                            lambda x: torch.flip(x, [2])
            yield img.transpose(Image.FLIP_TOP_BOTTOM),                            lambda x: torch.flip(x, [1])
            yield img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM), lambda x: torch.flip(x, [2]).flip([1])
            yield img.rotate(90,  expand=True),                                    lambda x: torch.rot90(x, 3, [1, 2])
            yield img.rotate(180, expand=True),                                    lambda x: torch.rot90(x, 2, [1, 2])
            yield img.rotate(270, expand=True),                                    lambda x: torch.rot90(x, 1, [1, 2])
            yield img.rotate(90,  expand=True).transpose(Image.FLIP_LEFT_RIGHT),   lambda x: torch.rot90(torch.flip(x, [2]), 3, [1, 2])

        acc = None
        for aug_img, inv_fn in _augment_variants(image):
            soft = inv_fn(_soft_logits(aug_img))    # (C, H, W)
            acc  = soft if acc is None else acc + soft

        return (acc / 8).argmax(dim=0).cpu().numpy().astype(np.int64)

    def colorize(self, seg: np.ndarray) -> Image.Image:
        rgb = np.zeros((*seg.shape, 3), dtype=np.uint8)
        for cls_id, color in enumerate(cfg.PALETTE):
            rgb[seg == cls_id] = color
        return Image.fromarray(rgb)

    def overlay(self, image: Image.Image, seg: np.ndarray, alpha: float = 0.5) -> Image.Image:
        """Blend original image with colour segmentation map."""
        color_map = self.colorize(seg).resize(image.size, Image.NEAREST)
        return Image.blend(image.convert("RGB"), color_map, alpha)

    def run_test(self, root: str, output_dir: str, scenes: Optional[List[str]] = None,
                 tta: bool = False) -> None:
        """
        Run inference over the LoveDA Test split and save raw label masks.

        Output values are 1-7 (original LoveDA convention, matching input masks_png).
        Model outputs 0-6 are shifted back (+1) to match the benchmark format.
        Output layout:
            {output_dir}/Urban/masks_png/*.png
            {output_dir}/Rural/masks_png/*.png
        """
        scenes     = scenes or cfg.SCENES
        output_dir = Path(output_dir)
        test_root  = Path(root) / "Test"
        total      = 0

        for scene in scenes:
            img_dir = test_root / scene / "images_png"
            if not img_dir.exists():
                log.warning(f"Test scene missing: {img_dir}")
                continue

            img_paths = sorted(img_dir.glob("*.png"))
            mask_out  = output_dir / scene / "masks_png"
            mask_out.mkdir(parents=True, exist_ok=True)
            log.info(f"[Test/{scene}] {len(img_paths)} images → {mask_out}  (tta={tta})")

            for img_path in tqdm(img_paths, desc=f"Test/{scene}"):
                image  = Image.open(img_path).convert("RGB")
                seg    = self.predict(image, tta=tta)              # model: 0-6
                mask   = (seg + 1).clip(1, 7).astype(np.uint8)    # LoveDA: 1-7
                Image.fromarray(mask, mode="L").save(str(mask_out / img_path.name))
                total += 1

        log.info(f"Done. {total} masks saved → {output_dir}")

    def run_test_deepearthmy(self, root: str, output_dir: str, tta: bool = False) -> None:
        """
        Run inference over DeepEarthMY test split and save raw label masks.

        Output layout:
            {output_dir}/masks/test/*.png   values 0-6 (no remap needed)
        """
        img_dir  = Path(root) / "images" / "test"
        mask_out = Path(output_dir) / "masks" / "test"
        mask_out.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(img_dir.glob("*.png"))
        if not img_paths:
            log.warning(f"No test images found in {img_dir}")
            return

        log.info(f"[DeepEarthMY/test] {len(img_paths)} images → {mask_out}  (tta={tta})")
        for img_path in tqdm(img_paths, desc="DeepEarthMY/test"):
            image = Image.open(img_path).convert("RGB")
            seg   = self.predict(image, tta=tta)   # 0-6
            mask  = seg.astype(np.uint8)            # save as-is (already 0-6)
            Image.fromarray(mask, mode="L").save(str(mask_out / img_path.name))

        log.info(f"Done. {len(img_paths)} masks saved → {mask_out}")


# ══════════════════════════════════════════════════════════════
# 8. ENTRY POINT
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("Mask2Former – LoveDA")
    p.add_argument("--mode",   choices=["train", "eval", "infer", "test"], default="train")
    p.add_argument("--root",   default=cfg.DATA_ROOT,
                   help="Root dir with Train/ Val/ Test/ folders")
    p.add_argument("--scene",  nargs="+", choices=["urban", "rural"],
                   default=None, help="Scenes to use (default: urban + rural)")
    p.add_argument("--resume", default=None,
                   help="Path to trainer_state.pt to resume from")
    p.add_argument("--ckpt",   default=None,
                   help="Checkpoint dir for eval / infer")
    p.add_argument("--image",  default=None,
                   help="Image path for --mode infer")
    p.add_argument("--output", default=cfg.OUTPUT_DIR)
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--bs",     type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--lr",     type=float, default=cfg.LR)
    p.add_argument("--backbone", default=cfg.BACKBONE,
                   help="HuggingFace model ID for backbone")
    p.add_argument("--dataset", choices=["loveda", "deepearthmy"], default="loveda",
                   help="Dataset layout: loveda (default) or deepearthmy")
    p.add_argument("--tta", action="store_true",
                   help="Enable Test-Time Augmentation (8 passes: 4 flips × 2 rotations). "
                        "Applies to --mode infer and --mode test. ~8× slower, +0.01–0.03 mIoU.")
    p.add_argument("--fresh-schedule", action="store_true",
                   help="When resuming, rebuild the cosine LR schedule from scratch "
                        "for the remaining epochs instead of restoring the saved state. "
                        "Useful when extending past the original EPOCHS limit.")
    return p.parse_args()


def main():
    set_seed(42)
    args = parse_args()
    cfg.DATA_ROOT  = args.root
    cfg.EPOCHS     = args.epochs
    cfg.BATCH_SIZE = args.bs
    cfg.LR         = args.lr
    cfg.OUTPUT_DIR = args.output
    cfg.BACKBONE   = args.backbone

    if args.mode == "train":
        trainer = LoveDATrainer(args)
        trainer.fit(resume=args.resume, fresh_schedule=args.fresh_schedule)

    elif args.mode == "eval":
        assert args.ckpt, "--ckpt required"
        trainer = LoveDATrainer(args)
        trainer.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            args.ckpt
        ).to(trainer.device)
        res = trainer.validate(epoch=0)
        print(json.dumps(res, indent=2))

    elif args.mode == "infer":
        assert args.ckpt,  "--ckpt required"
        assert args.image, "--image required"
        inf   = LoveDAInference(args.ckpt)
        img   = Image.open(args.image).convert("RGB")
        seg   = inf.predict(img, tta=args.tta)
        out_d = Path(args.output)
        out_d.mkdir(parents=True, exist_ok=True)
        inf.colorize(seg).save(str(out_d / "pred_colormap.png"))
        inf.overlay(img, seg).save(str(out_d / "pred_overlay.png"))
        log.info(f"Saved → {out_d / 'pred_colormap.png'} & pred_overlay.png")

    elif args.mode == "test":
        assert args.ckpt, "--ckpt required"
        inf = LoveDAInference(args.ckpt)
        if getattr(args, "dataset", "loveda") == "deepearthmy":
            inf.run_test_deepearthmy(root=cfg.DATA_ROOT, output_dir=cfg.OUTPUT_DIR,
                                     tta=args.tta)
        else:
            scenes = [s.capitalize() for s in args.scene] if args.scene else cfg.SCENES
            inf.run_test(root=cfg.DATA_ROOT, output_dir=cfg.OUTPUT_DIR, scenes=scenes,
                         tta=args.tta)


if __name__ == "__main__":
    main()