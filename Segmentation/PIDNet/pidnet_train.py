"""
PIDNet – DeepEarthMY Remote Sensing Segmentation
=================================================
Architecture: PIDNet (Proportional-Integral-Derivative Network)
              A real-time semantic segmentation model with a three-branch
              PID-inspired architecture.
              Paper: https://arxiv.org/abs/2206.02066
              Repo:  https://github.com/XuJiacong/PIDNet

Dataset: DeepEarthMY
Label convention (masks pre-remapped, values 0-6 valid, 7=ignore):
    0  → background
    1  → building
    2  → road
    3  → water
    4  → barren
    5  → forest
    6  → agriculture
    7  → ignore (no-data / boundary pixels)

Expected directory layout:
    {root}/
      images/
        train/  *.png   (RGB satellite images)
        val/    *.png
        test/   *.png
      masks/
        train/  *.png   (single-channel, values 0-6 valid, 7=ignore)
        val/    *.png
        test/   *.png   (optional — needed for --mode eval_test)

Install:
    pip install torch torchvision timm scipy

PIDNet weights (pretrained on ImageNet):
    Download from https://github.com/XuJiacong/PIDNet/tree/main/pretrained_models
    Place as:  pretrained/pidnet_s_imagenet.pth
               pretrained/pidnet_m_imagenet.pth
               pretrained/pidnet_l_imagenet.pth

Usage:
    # Train
    python pidnet_train.py --mode train --root ./deepearthmy

    # Evaluate
    python pidnet_train.py --mode eval  --root ./deepearthmy --ckpt ./output/checkpoint_best.pth

    # Predict a single image
    python pidnet_train.py --mode infer --ckpt ./output/checkpoint_best.pth --image sample.png

    # Evaluate test split (requires ground-truth masks in masks/test/)
    python pidnet_train.py --mode eval_test --root ./deepearthmy --ckpt ./output/checkpoint_best.pth

    # Run test split inference (no masks needed — saves prediction PNGs)
    python pidnet_train.py --mode test  --root ./deepearthmy --ckpt ./output/checkpoint_best.pth
"""

import os, math, json, logging, argparse, csv, copy
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm
import random

# ══════════════════════════════════════════════════════════════
# 0. REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════

def set_seed(seed: int = 67) -> None:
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
    # ── DeepEarthMY label scheme ───────────────────────────────
    # Raw mask values: 0 = no-data, 1-7 = classes
    # Remapping: raw 1-7 → 0-6, raw 0 → IGNORE_INDEX (7)
    LABEL_OFFSET = 1          # raw label 1-7  →  model label 0-6
    IGNORE_INDEX = 7          # no-data pixels marked as 7 after remapping
    NUM_CLASSES  = 7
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
    # Options: "pidnet_s" | "pidnet_m" | "pidnet_l"
    # Matching pretrained weights:
    #   pidnet_s → pretrained/pidnet_s_imagenet.pth
    #   pidnet_m → pretrained/pidnet_m_imagenet.pth
    #   pidnet_l → pretrained/pidnet_l_imagenet.pth
    MODEL_SIZE   = "pidnet_s"
    PRETRAINED   = f"pretrained/PIDNet_S_ImageNet.pth.tar"   # set None to train from scratch

    # ── Data ───────────────────────────────────────────────────
    DATA_ROOT  = "/mnt/d/kuangzhi/Segmentation/LoveDA_test"
    IMAGE_SIZE = (512, 512)      # H × W fed to model
    MEAN       = [0.485, 0.456, 0.406]
    STD        = [0.229, 0.224, 0.225]

    # ── Training ───────────────────────────────────────────────
    EPOCHS          = 250
    BATCH_SIZE      = 16
    GRAD_ACCUM      = 1          # effective batch = BATCH_SIZE × GRAD_ACCUM
    LR              = 1e-2       # SGD base LR (poly decay)
    BACKBONE_LR_MULT = 0.1      # head vs backbone ratio for Adam variant
    WEIGHT_DECAY    = 5e-4
    MOMENTUM        = 0.9        # for SGD
    WARMUP_RATIO    = 0.05
    MAX_GRAD_NORM   = 1.0
    MIXED_PRECISION = True
    OPTIMIZER       = "sgd"      # "sgd" | "adamw"

    # ── Loss ───────────────────────────────────────────────────
    # PIDNet uses OhemCrossEntropy on the main (D) branch output
    # and an auxiliary cross-entropy on the P and I branches.
    OHEM_THRESH    = 0.9         # keep top-k hard pixels
    OHEM_MIN_KEPT  = 131072       # minimum pixels to keep regardless of thresh
    AUX_WEIGHT     = 0.4         # weight for auxiliary branch losses

    # ── Augmentation ───────────────────────────────────────────
    SCALE_RANGE  = (0.5, 2.0)
    H_FLIP_PROB  = 0.5
    V_FLIP_PROB  = 0.5
    ROT_PROB     = 0.5
    COLOR_JITTER = True

    # ── Logging / saving ───────────────────────────────────────
    OUTPUT_DIR    = "./output"
    LOG_INTERVAL  = 20
    EVAL_INTERVAL = 1
    SAVE_BEST     = True

    # ── Test-Time Augmentation (TTA) ───────────────────────────
    # Applies D4 group (hflip, vflip, rot90×3) during inference/eval.
    # Logits are averaged after un-transforming each augmented prediction.
    TTA_EVAL  = False   # enable TTA in validate() / evaluate_split()
    TTA_INFER = False   # enable TTA in PIDNetInference.predict()

    # ── Misc ───────────────────────────────────────────────────
    NUM_WORKERS = 4
    SEED        = 67
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

    PALETTE = np.array([
        [255, 255, 255],
        [255, 0,   0  ],
        [255, 255, 0  ],
        [0,   0,   255],
        [159, 129, 183],
        [0,   255, 0  ],
        [255, 195, 128],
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
log = logging.getLogger("pidnet")


# ══════════════════════════════════════════════════════════════
# 3. DATASET
# ══════════════════════════════════════════════════════════════

class DeepEarthMYDataset(Dataset):
    """
    DeepEarthMY dataset for PIDNet.

        {root}/images/{split}/*.png   — RGB images
        {root}/masks/{split}/*.png    — single-channel raw masks (0=no-data, 1-7=classes)

    Masks are remapped internally: raw 0 → IGNORE_INDEX (7), raw 1-7 → 0-6.
    """

    def __init__(
        self,
        root: str,
        split: Literal["train", "val", "test"] = "train",
        augment: bool = True,
    ):
        self.split   = split
        self.augment = augment and (split == "train")

        base     = Path(root)
        img_dir  = base / "images" / split
        mask_dir = base / "masks"  / split

        if not img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {img_dir}")

        self.samples: List[Tuple[Path, Optional[Path]]] = []

        for img_path in sorted(img_dir.glob("*.png")):
            # Resolve mask — test masks are optional (present = eval mode, absent = infer mode)
            mask_path = mask_dir / img_path.name
            if not mask_path.exists():
                candidates = list(mask_dir.glob(img_path.stem + ".*"))
                mask_path  = candidates[0] if candidates else None

            if mask_path is None and split != "test":
                log.warning(f"No mask for {img_path.name}, skipping.")
                continue

            # mask_path is None only for test images without ground-truth
            self.samples.append((img_path, mask_path))

        if not self.samples:
            raise FileNotFoundError(f"No samples in {img_dir}. Check folder layout.")
        log.info(f"[DeepEarthMY/{split}] {len(self.samples)} samples")

        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(cfg.MEAN, cfg.STD)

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
        scale = np.random.uniform(*cfg.SCALE_RANGE)
        new_h = max(int(img.height * scale), cfg.IMAGE_SIZE[0])
        new_w = max(int(img.width  * scale), cfg.IMAGE_SIZE[1])
        img   = img.resize((new_w, new_h), Image.BILINEAR)
        mask  = mask.resize((new_w, new_h), Image.NEAREST)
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
            img = transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            )(img)
        return img, mask

    # ── __getitem__ ───────────────────────────────────────────

    def __getitem__(self, idx: int) -> Dict:
        img_path, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if mask_path is not None:
            mask_raw = np.array(Image.open(mask_path), dtype=np.uint8)
            mask_img = Image.fromarray(mask_raw)   # keep raw uint8 for augmentation
        else:
            mask_raw = None
            mask_img = None

        if self.augment and mask_img is not None:
            image, mask_img = self._augment(image, mask_img)
        else:
            image = image.resize(cfg.IMAGE_SIZE[::-1], Image.BILINEAR)
            if mask_img is not None:
                mask_img = mask_img.resize(cfg.IMAGE_SIZE[::-1], Image.NEAREST)

        pixel_values = self.normalize(self.to_tensor(image))

        if mask_img is not None:
            # Apply remap AFTER augmentation so spatial ops work on raw uint8
            mask_tensor = torch.from_numpy(
                self.remap_mask(np.array(mask_img, dtype=np.uint8))
            )
        else:
            mask_tensor = torch.full(cfg.IMAGE_SIZE, cfg.IGNORE_INDEX, dtype=torch.long)

        return {
            "pixel_values": pixel_values,   # (3, H, W)
            "labels":       mask_tensor,     # (H, W) int64
            "img_name":     img_path.name,
        }

    def __len__(self) -> int:
        return len(self.samples)


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels":       torch.stack([b["labels"]       for b in batch]),
        "img_names":    [b["img_name"] for b in batch],
    }


# ══════════════════════════════════════════════════════════════
# 4. PIDNET MODEL
# ══════════════════════════════════════════════════════════════
#
# Faithful re-implementation of the official PIDNet architecture.
# Source: https://github.com/XuJiacong/PIDNet  (MIT licence)
# Original author: Jiacong Xu (jiacong.xu@tamu.edu)
#
# Key design:
#   I-branch  — deep integral context  (layer1→5, PAPPM/DAPPM)
#   P-branch  — shallow proportional   (layer3_→5_)
#   D-branch  — boundary derivative    (layer3_d→5_d, diff3/diff4)
#
# Variants:
#   pidnet_s  m=2, n=3, planes=32,  PAPPM,  Light_Bag
#   pidnet_m  m=2, n=3, planes=64,  PAPPM,  Light_Bag
#   pidnet_l  m=3, n=4, planes=64,  DAPPM,  Bag
# ──────────────────────────────────────────────────────────────

BatchNorm2d = nn.BatchNorm2d
_BN_MOM    = 0.1
_ALGC      = False   # align_corners — False matches official repo


# ── BasicBlock ────────────────────────────────────────────────

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super().__init__()
        self.conv1      = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1        = BatchNorm2d(planes, momentum=_BN_MOM)
        self.relu       = nn.ReLU(inplace=True)
        self.conv2      = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2        = BatchNorm2d(planes, momentum=_BN_MOM)
        self.downsample = downsample
        self.no_relu    = no_relu

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return out if self.no_relu else self.relu(out)


# ── Bottleneck ────────────────────────────────────────────────

class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super().__init__()
        self.conv1      = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1        = BatchNorm2d(planes, momentum=_BN_MOM)
        self.conv2      = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2        = BatchNorm2d(planes, momentum=_BN_MOM)
        self.conv3      = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3        = BatchNorm2d(planes * self.expansion, momentum=_BN_MOM)
        self.relu       = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.no_relu    = no_relu

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return out if self.no_relu else self.relu(out)


# ── segmenthead ───────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """BN → ReLU → Conv3×3 → BN → ReLU → Conv1×1 (matches official segmenthead)."""

    def __init__(self, inplanes, interplanes, outplanes):
        super().__init__()
        self.bn1   = BatchNorm2d(inplanes,    momentum=_BN_MOM)
        self.conv1 = nn.Conv2d(inplanes, interplanes, 3, padding=1, bias=False)
        self.bn2   = BatchNorm2d(interplanes, momentum=_BN_MOM)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(interplanes, outplanes, 1, bias=True)

    def forward(self, x):
        x   = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(x)))
        return out


# ── DAPPM (used by PIDNet-L, m=3) ────────────────────────────

class DAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super().__init__()
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(5,  stride=2, padding=2),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(9,  stride=4, padding=4),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale3 = nn.Sequential(
            nn.AvgPool2d(17, stride=8, padding=8),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale4 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale0 = nn.Sequential(
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.process1 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, 3, padding=1, bias=False),
        )
        self.process2 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, 3, padding=1, bias=False),
        )
        self.process3 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, 3, padding=1, bias=False),
        )
        self.process4 = nn.Sequential(
            BatchNorm2d(branch_planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, 3, padding=1, bias=False),
        )
        self.compression = nn.Sequential(
            BatchNorm2d(branch_planes * 5, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes * 5, outplanes, 1, bias=False),
        )
        self.shortcut = nn.Sequential(
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, outplanes, 1, bias=False),
        )

    def forward(self, x):
        h, w   = x.shape[2], x.shape[3]
        x_list = [self.scale0(x)]
        x_list.append(self.process1(F.interpolate(self.scale1(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_list[0]))
        x_list.append(self.process2(F.interpolate(self.scale2(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_list[1]))
        x_list.append(self.process3(F.interpolate(self.scale3(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_list[2]))
        x_list.append(self.process4(F.interpolate(self.scale4(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_list[3]))
        return self.compression(torch.cat(x_list, dim=1)) + self.shortcut(x)


# ── PAPPM (used by PIDNet-S/M, m=2) ──────────────────────────

class PAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super().__init__()
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(5,  stride=2, padding=2),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(9,  stride=4, padding=4),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale3 = nn.Sequential(
            nn.AvgPool2d(17, stride=8, padding=8),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale4 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        self.scale0 = nn.Sequential(
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, branch_planes, 1, bias=False),
        )
        # Parallel grouped conv over the 4 pooled scales (key PAPPM difference vs DAPPM)
        self.scale_process = nn.Sequential(
            BatchNorm2d(branch_planes * 4, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes * 4, branch_planes * 4, 3, padding=1, groups=4, bias=False),
        )
        self.compression = nn.Sequential(
            BatchNorm2d(branch_planes * 5, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes * 5, outplanes, 1, bias=False),
        )
        self.shortcut = nn.Sequential(
            BatchNorm2d(inplanes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, outplanes, 1, bias=False),
        )

    def forward(self, x):
        h, w   = x.shape[2], x.shape[3]
        x_     = self.scale0(x)
        scales = [
            F.interpolate(self.scale1(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_,
            F.interpolate(self.scale2(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_,
            F.interpolate(self.scale3(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_,
            F.interpolate(self.scale4(x), (h,w), mode='bilinear', align_corners=_ALGC) + x_,
        ]
        scale_out = self.scale_process(torch.cat(scales, dim=1))
        return self.compression(torch.cat([x_, scale_out], dim=1)) + self.shortcut(x)


# ── PagFM ─────────────────────────────────────────────────────

class PagFM(nn.Module):
    def __init__(self, in_channels, mid_channels, after_relu=False, with_channel=False):
        super().__init__()
        self.with_channel = with_channel
        self.after_relu   = after_relu
        self.f_x = nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1, bias=False), BatchNorm2d(mid_channels))
        self.f_y = nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1, bias=False), BatchNorm2d(mid_channels))
        if with_channel:
            self.up = nn.Sequential(nn.Conv2d(mid_channels, in_channels, 1, bias=False), BatchNorm2d(in_channels))
        if after_relu:
            self.relu = nn.ReLU(inplace=True)

    def forward(self, x, y):
        input_size = x.shape[2:]
        if self.after_relu:
            y, x = self.relu(y), self.relu(x)
        y_q = F.interpolate(self.f_y(y), size=input_size, mode='bilinear', align_corners=False)
        x_k = self.f_x(x)
        sim_map = torch.sigmoid(self.up(x_k * y_q) if self.with_channel
                                else torch.sum(x_k * y_q, dim=1, keepdim=True))
        y = F.interpolate(y, size=input_size, mode='bilinear', align_corners=False)
        return (1 - sim_map) * x + sim_map * y


# ── Light_Bag (used by PIDNet-S/M) ────────────────────────────

class Light_Bag(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_p = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), BatchNorm2d(out_channels))
        self.conv_i = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), BatchNorm2d(out_channels))

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        return self.conv_p((1 - edge_att) * i + p) + self.conv_i(i + edge_att * p)


# ── Bag (used by PIDNet-L) ────────────────────────────────────

class Bag(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            BatchNorm2d(in_channels, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        )

    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        return self.conv(edge_att * p + (1 - edge_att) * i)


# ── PIDNet ────────────────────────────────────────────────────

class PIDNet(nn.Module):
    """
    Official PIDNet architecture (Xu et al., 2022).
    https://arxiv.org/abs/2206.02066

    Three branches:
      I-branch  — Integral   (deep context via layer1→5 + PAPPM/DAPPM)
      P-branch  — Proportion (shallow detail via layer3_→5_)
      D-branch  — Derivative (boundary via layer3_d→5_d + diff3/diff4)

    Training output:  [x_extra_p, x_final, x_extra_d]   (logits at H/8)
    Inference output: x_final upsampled to full resolution
    """

    def __init__(
        self,
        m: int = 2,
        n: int = 3,
        num_classes: int = cfg.NUM_CLASSES,
        planes: int = 32,
        ppm_planes: int = 96,
        head_planes: int = 128,
        augment: bool = True,
    ):
        super().__init__()
        self.augment = augment

        # ── I Branch stem ─────────────────────────────────────
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, 3, stride=2, padding=1, bias=False),
            BatchNorm2d(planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, 3, stride=2, padding=1, bias=False),
            BatchNorm2d(planes, momentum=_BN_MOM), nn.ReLU(inplace=True),
        )
        self.relu   = nn.ReLU(inplace=True)

        # ── I Branch layers ───────────────────────────────────
        self.layer1 = self._make_layer(BasicBlock, planes,   planes,   m)
        self.layer2 = self._make_layer(BasicBlock, planes,   planes*2, m, stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes*2, planes*4, n, stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes*4, planes*8, n, stride=2)
        self.layer5 = self._make_layer(Bottleneck, planes*8, planes*8, 2, stride=2)

        # ── P Branch ──────────────────────────────────────────
        self.compression3 = nn.Sequential(
            nn.Conv2d(planes*4, planes*2, 1, bias=False),
            BatchNorm2d(planes*2, momentum=_BN_MOM),
        )
        self.compression4 = nn.Sequential(
            nn.Conv2d(planes*8, planes*2, 1, bias=False),
            BatchNorm2d(planes*2, momentum=_BN_MOM),
        )
        self.pag3    = PagFM(planes*2, planes)
        self.pag4    = PagFM(planes*2, planes)
        self.layer3_ = self._make_layer(BasicBlock, planes*2, planes*2, m)
        self.layer4_ = self._make_layer(BasicBlock, planes*2, planes*2, m)
        self.layer5_ = self._make_layer(Bottleneck, planes*2, planes*2, 1)

        # ── D Branch ──────────────────────────────────────────
        if m == 2:
            # PIDNet-S / PIDNet-M  →  Light_Bag + PAPPM
            self.layer3_d = self._make_single_layer(BasicBlock, planes*2, planes)
            self.layer4_d = self._make_layer(Bottleneck, planes, planes, 1)
            self.diff3    = nn.Sequential(
                nn.Conv2d(planes*4, planes,   3, padding=1, bias=False),
                BatchNorm2d(planes, momentum=_BN_MOM),
            )
            self.diff4    = nn.Sequential(
                nn.Conv2d(planes*8, planes*2, 3, padding=1, bias=False),
                BatchNorm2d(planes*2, momentum=_BN_MOM),
            )
            self.spp = PAPPM(planes*16, ppm_planes, planes*4)
            self.dfm = Light_Bag(planes*4, planes*4)
        else:
            # PIDNet-L  →  Bag + DAPPM
            self.layer3_d = self._make_single_layer(BasicBlock, planes*2, planes*2)
            self.layer4_d = self._make_single_layer(BasicBlock, planes*2, planes*2)
            self.diff3    = nn.Sequential(
                nn.Conv2d(planes*4, planes*2, 3, padding=1, bias=False),
                BatchNorm2d(planes*2, momentum=_BN_MOM),
            )
            self.diff4    = nn.Sequential(
                nn.Conv2d(planes*8, planes*2, 3, padding=1, bias=False),
                BatchNorm2d(planes*2, momentum=_BN_MOM),
            )
            self.spp = DAPPM(planes*16, ppm_planes, planes*4)
            self.dfm = Bag(planes*4, planes*4)

        self.layer5_d = self._make_layer(Bottleneck, planes*2, planes*2, 1)

        # ── Prediction Heads ──────────────────────────────────
        if self.augment:
            self.seghead_p = SegmentationHead(planes*2, head_planes, num_classes)
            self.seghead_d = SegmentationHead(planes*2, planes,      1)
        self.final_layer = SegmentationHead(planes*4, head_planes, num_classes)

        # ── Weight init ───────────────────────────────────────
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(mod, BatchNorm2d):
                nn.init.constant_(mod.weight, 1)
                nn.init.constant_(mod.bias,   0)

    # ── Layer builders ────────────────────────────────────────

    @staticmethod
    def _make_layer(block, inplanes, planes, blocks, stride=1):
        downsample = None
        out_ch = planes * block.expansion
        if stride != 1 or inplanes != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, out_ch, 1, stride=stride, bias=False),
                BatchNorm2d(out_ch, momentum=_BN_MOM),
            )
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = out_ch
        for i in range(1, blocks):
            no_relu = (i == blocks - 1)
            layers.append(block(inplanes, planes, stride=1, no_relu=no_relu))
        return nn.Sequential(*layers)

    @staticmethod
    def _make_single_layer(block, inplanes, planes, stride=1):
        downsample = None
        out_ch = planes * block.expansion
        if stride != 1 or inplanes != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, out_ch, 1, stride=stride, bias=False),
                BatchNorm2d(out_ch, momentum=_BN_MOM),
            )
        return block(inplanes, planes, stride, downsample, no_relu=True)

    # ── Forward ───────────────────────────────────────────────

    def forward(self, x):
        w_out = x.shape[-1] // 8
        h_out = x.shape[-2] // 8

        # ── Stem + layer1/2 ───────────────────────────────────
        x  = self.conv1(x)           # /4
        x  = self.layer1(x)          # planes   @ H/4
        x  = self.relu(self.layer2(self.relu(x)))   # planes*2 @ H/8

        # ── Stage 3 ───────────────────────────────────────────
        x_  = self.layer3_(x)        # P: planes*2 @ H/8
        x_d = self.layer3_d(x)       # D: planes   @ H/8  (no_relu out)

        x   = self.relu(self.layer3(x))              # I: planes*4 @ H/16

        x_  = self.pag3(x_, self.compression3(x))   # P ← I guidance
        x_d = x_d + F.interpolate(                   # D ← I difference
            self.diff3(x), size=[h_out, w_out],
            mode='bilinear', align_corners=_ALGC)

        if self.augment:
            temp_p = x_

        # ── Stage 4 ───────────────────────────────────────────
        x   = self.relu(self.layer4(x))              # I: planes*8 @ H/32
        x_  = self.layer4_(self.relu(x_))            # P: planes*2 @ H/8
        x_d = self.layer4_d(self.relu(x_d))          # D: planes*2 @ H/8

        x_  = self.pag4(x_, self.compression4(x))   # P ← I guidance
        x_d = x_d + F.interpolate(                   # D ← I difference
            self.diff4(x), size=[h_out, w_out],
            mode='bilinear', align_corners=_ALGC)

        if self.augment:
            temp_d = x_d

        # ── Stage 5 ───────────────────────────────────────────
        x_  = self.layer5_(self.relu(x_))            # P: planes*4 @ H/8
        x_d = self.layer5_d(self.relu(x_d))          # D: planes*4 @ H/8
        x   = F.interpolate(
            self.spp(self.layer5(x)),                 # I: planes*4 @ H/8
            size=[h_out, w_out], mode='bilinear', align_corners=_ALGC)

        # ── Fusion & output ───────────────────────────────────
        x_  = self.final_layer(self.dfm(x_, x, x_d))

        if self.augment:
            x_extra_p = self.seghead_p(temp_p)       # (B, C, H/8, W/8)
            x_extra_d = self.seghead_d(temp_d)       # (B, 1, H/8, W/8)
            return [x_extra_p, x_, x_extra_d]        # matches official return order
        else:
            return x_


# ── Factory ───────────────────────────────────────────────────

_CONFIGS = {
    # variant: (m, n, planes, ppm_planes, head_planes)
    "pidnet_s": (2, 3, 32, 96,  128),
    "pidnet_m": (2, 3, 64, 96,  128),
    "pidnet_l": (3, 4, 64, 112, 256),
}

def build_pidnet(num_classes: int = cfg.NUM_CLASSES, augment: bool = True) -> PIDNet:
    m, n, planes, ppm_planes, head_planes = _CONFIGS[cfg.MODEL_SIZE]
    model = PIDNet(m=m, n=n, num_classes=num_classes, planes=planes,
                   ppm_planes=ppm_planes, head_planes=head_planes, augment=augment)

    if cfg.PRETRAINED and Path(cfg.PRETRAINED).exists():
        pretrained_state = torch.load(cfg.PRETRAINED, map_location="cpu")
        if "state_dict" in pretrained_state:
            pretrained_state = pretrained_state["state_dict"]
        model_dict = model.state_dict()
        # Match by key name AND shape — official loading strategy
        pretrained_state = {k: v for k, v in pretrained_state.items()
                            if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_state)
        model.load_state_dict(model_dict, strict=False)
        log.info(f"Loaded {len(pretrained_state)} pretrained params from {cfg.PRETRAINED}")
    else:
        log.info("No pretrained weights found — training from scratch.")
    return model


# ══════════════════════════════════════════════════════════════
# 5. LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════

class OhemCrossEntropy(nn.Module):
    """
    Online Hard Example Mining Cross-Entropy.
    Keeps only the hardest `min_kept` pixels where p(gt) < thresh.
    """

    def __init__(
        self,
        ignore_label: int = cfg.IGNORE_INDEX,
        thresh: float     = cfg.OHEM_THRESH,
        min_kept: int     = cfg.OHEM_MIN_KEPT,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ignore_label = ignore_label
        self.thresh       = thresh
        self.min_kept     = min_kept
        self.criterion    = nn.CrossEntropyLoss(
            weight=weight, ignore_index=ignore_label, reduction="none"
        )

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, H, W) at input resolution (already upsampled).
        labels: (B, H, W) int64.
        """
        losses = self.criterion(logits, labels)      # (B, H, W)
        valid  = (labels != self.ignore_label).view(-1)
        losses_flat = losses.view(-1)[valid]

        if losses_flat.numel() == 0:
            return losses.mean()

        # sort descending → take top-k hard examples
        n_keep = max(self.min_kept, int(self.thresh * losses_flat.numel()))
        n_keep = min(n_keep, losses_flat.numel())
        sorted_losses, _ = losses_flat.sort(descending=True)
        threshold = sorted_losses[n_keep - 1].item()

        return losses_flat[losses_flat >= threshold].mean()


class BoundaryBCE(nn.Module):
    """
    Binary cross-entropy for the boundary (D-branch) output.
    Boundary pixels are where adjacent pixels differ in class.
    """

    def __init__(self, ignore_index: int = cfg.IGNORE_INDEX):
        super().__init__()
        self.ignore = ignore_index

    def _make_boundary(self, labels: torch.Tensor) -> torch.Tensor:
        """labels: (B, H, W) int64 → boundary: (B, 1, H, W) float32."""
        b, h, w = labels.shape
        # shift right / down and compare
        edge = torch.zeros_like(labels, dtype=torch.float32)
        edge[:, :, 1:] = (labels[:, :, 1:] != labels[:, :, :-1]).float()
        edge[:, 1:, :] = edge[:, 1:, :] + (labels[:, 1:, :] != labels[:, :-1, :]).float()
        edge = (edge > 0).float()
        # ignore pixels with ignore_index
        edge[(labels == self.ignore)] = 0.0
        return edge.unsqueeze(1)

    def forward(self, d_out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        d_out:  (B, 1, H/8, W/8)  raw boundary logits.
        labels: (B, H, W)         ground-truth class labels.
        """
        gt_bound = self._make_boundary(labels)                    # (B, 1, H, W)
        gt_bound = F.interpolate(gt_bound, size=d_out.shape[2:],  # → H/8 × W/8
                                 mode="nearest")
        valid = (labels != self.ignore)
        valid_ds = F.interpolate(
            valid.unsqueeze(1).float(), size=d_out.shape[2:], mode="nearest"
        ).bool().squeeze(1)
        if not valid_ds.any():
            return d_out.sum() * 0.0
        return F.binary_cross_entropy_with_logits(
            d_out.squeeze(1)[valid_ds],
            gt_bound.squeeze(1)[valid_ds],
        )


class PIDNetLoss(nn.Module):
    """
    Combined loss:  main (D-branch OHEM CE)
                  + aux_weight * P-branch CE
                  + aux_weight * D-branch boundary BCE
    """

    def __init__(self, aux_weight: float = cfg.AUX_WEIGHT):
        super().__init__()
        self.aux_weight = aux_weight
        self.seg_loss   = OhemCrossEntropy()
        self.aux_loss   = nn.CrossEntropyLoss(ignore_index=cfg.IGNORE_INDEX)
        self.bnd_loss   = BoundaryBCE()

    def forward(
        self,
        p_out: torch.Tensor,   # (B, C, H/8, W/8)  P-branch
        d_out: torch.Tensor,   # (B, 1, H/8, W/8)  D-branch boundary
        main_out: torch.Tensor,# (B, C, H/8, W/8)  main output
        labels: torch.Tensor,  # (B, H, W)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h, w = labels.shape[1], labels.shape[2]

        # Upsample all predictions to label resolution before loss
        main_up = F.interpolate(main_out, (h, w), mode="bilinear", align_corners=_ALGC)
        p_up    = F.interpolate(p_out,    (h, w), mode="bilinear", align_corners=_ALGC)

        loss_main = self.seg_loss(main_up, labels)
        loss_p    = self.aux_loss(p_up, labels)
        loss_d    = self.bnd_loss(d_out, labels)

        total = loss_main + self.aux_weight * loss_p + self.aux_weight * loss_d

        return total, {
            "loss_main": loss_main.item(),
            "loss_p":    loss_p.item(),
            "loss_d":    loss_d.item(),
        }


# ══════════════════════════════════════════════════════════════
# 6. METRICS
# ══════════════════════════════════════════════════════════════

class SegMetrics:
    """Per-class IoU, mIoU, F1, precision, recall, pixel accuracy."""

    def __init__(
        self,
        num_classes: int  = cfg.NUM_CLASSES,
        ignore_index: int = cfg.IGNORE_INDEX,
        exclude_bg: bool  = False,
    ):
        self.nc         = num_classes
        self.ignore     = ignore_index
        self.exclude_bg = exclude_bg
        self.cm         = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        valid = (gt != self.ignore) & (gt >= 0) & (gt < self.nc)
        p = pred[valid].astype(int).clip(0, self.nc - 1)
        g = gt[valid].astype(int)
        np.add.at(self.cm, (g, p), 1)

    def compute(self) -> Dict:
        cm = self.cm
        TP = np.diag(cm)
        FP = cm.sum(0) - TP
        FN = cm.sum(1) - TP

        iou_d   = TP + FP + FN
        iou     = np.where(iou_d  > 0, TP / iou_d,  np.nan)
        prec_d  = TP + FP
        prec    = np.where(prec_d > 0, TP / prec_d, np.nan)
        rec_d   = TP + FN
        rec     = np.where(rec_d  > 0, TP / rec_d,  np.nan)
        f1_d    = prec + rec
        f1      = np.where(f1_d   > 0, 2 * prec * rec / f1_d, np.nan)

        start   = 1 if self.exclude_bg else 0
        miou    = float(np.nanmean(iou[start:]))
        mean_f1 = float(np.nanmean(f1[start:]))
        mean_pr = float(np.nanmean(prec[start:]))
        mean_re = float(np.nanmean(rec[start:]))
        acc     = float(TP.sum() / cm.sum()) if cm.sum() > 0 else 0.0

        def _pc(arr):
            return {cfg.ID2LABEL[i]: round(float(arr[i]) if not np.isnan(arr[i]) else 0., 4)
                    for i in range(self.nc)}

        return {
            "mIoU":                round(miou,    4),
            "mean_f1":             round(mean_f1, 4),
            "mean_precision":      round(mean_pr, 4),
            "mean_recall":         round(mean_re, 4),
            "pixel_acc":           round(acc,     4),
            "per_class_iou":       _pc(iou),
            "per_class_f1":        _pc(f1),
            "per_class_precision": _pc(prec),
            "per_class_recall":    _pc(rec),
        }

    def reset(self):
        self.cm[:] = 0


# ══════════════════════════════════════════════════════════════
# 7. LR SCHEDULER — Poly decay with warm-up
# ══════════════════════════════════════════════════════════════

class PolyLR(torch.optim.lr_scheduler._LRScheduler):
    """LR = base_lr × (1 - iter/max_iter)^power, with linear warm-up."""

    def __init__(self, optimizer, max_iters: int, power: float = 0.9,
                 warmup_iters: int = 0, last_epoch: int = -1):
        self.max_iters   = max_iters
        self.power       = power
        self.warmup_iters = warmup_iters
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        it = self.last_epoch
        if it < self.warmup_iters:
            scale = (it + 1) / max(self.warmup_iters, 1)
        else:
            ratio = (it - self.warmup_iters) / max(self.max_iters - self.warmup_iters, 1)
            scale = (1 - min(ratio, 1.0)) ** self.power
        return [base_lr * scale for base_lr in self.base_lrs]


# ══════════════════════════════════════════════════════════════
# 8. TRAINER
# ══════════════════════════════════════════════════════════════

class PIDNetTrainer:

    def __init__(self, args):
        set_seed(cfg.SEED)
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        self.device = torch.device(cfg.DEVICE)

        # ── Data ──────────────────────────────────────────────
        train_ds = DeepEarthMYDataset(cfg.DATA_ROOT, "train", augment=True)
        val_ds   = DeepEarthMYDataset(cfg.DATA_ROOT, "val",   augment=False)

        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True, drop_last=True,persistent_workers=True, 
            prefetch_factor=2,
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True,persistent_workers=True,   # ← keep workers alive between epochs
            prefetch_factor=2,
        )

        # ── Model & loss ──────────────────────────────────────
        self.model     = build_pidnet(augment=True).to(self.device)
        self.criterion = PIDNetLoss(aux_weight=cfg.AUX_WEIGHT)

        # ── Optimiser ─────────────────────────────────────────
        if cfg.OPTIMIZER == "sgd":
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=cfg.LR, momentum=cfg.MOMENTUM,
                weight_decay=cfg.WEIGHT_DECAY,
                nesterov=True,
            )
        else:
            # AdamW with backbone / head LR split
            backbone_params, head_params = [], []
            for name, p in self.model.named_parameters():
                if any(n in name for n in ["conv1", "layer1", "layer2", "layer3", "layer4", "layer5"]):
                    backbone_params.append(p)
                else:
                    head_params.append(p)
            self.optimizer = torch.optim.AdamW([
                {"params": backbone_params, "lr": cfg.LR * cfg.BACKBONE_LR_MULT},
                {"params": head_params,     "lr": cfg.LR},
            ], weight_decay=cfg.WEIGHT_DECAY)

        total_iters  = math.ceil(len(self.train_loader) / cfg.GRAD_ACCUM) * cfg.EPOCHS
        warmup_iters = int(total_iters * cfg.WARMUP_RATIO)
        self.scheduler = PolyLR(self.optimizer, total_iters, warmup_iters=warmup_iters)

        self.scaler    = torch.cuda.amp.GradScaler(
            enabled=cfg.MIXED_PRECISION and cfg.DEVICE == "cuda"
        )
        self.best_miou   = 0.0
        self.global_step = 0
        self.history: List[Dict] = []

    # ── Train one epoch ───────────────────────────────────────

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_updates  = 0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(pbar):
            images = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            with torch.cuda.amp.autocast(enabled=cfg.MIXED_PRECISION and cfg.DEVICE == "cuda"):
                # Official return order: [x_extra_p, x_final, x_extra_d]
                p_out, main_out, d_out = self.model(images)
                loss, _ = self.criterion(p_out, d_out, main_out, labels)
                loss = loss / cfg.GRAD_ACCUM

            self.scaler.scale(loss).backward()
            total_loss += loss.item() * cfg.GRAD_ACCUM
            pbar.set_postfix(loss=f"{loss.item() * cfg.GRAD_ACCUM:.4f}")

            if (step + 1) % cfg.GRAD_ACCUM == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.MAX_GRAD_NORM)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
                n_updates += 1

        # Flush any remaining accumulated gradients (last partial batch)
        if len(self.train_loader) % cfg.GRAD_ACCUM != 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.MAX_GRAD_NORM)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()
            n_updates += 1

        return total_loss / max(n_updates, 1)

    # ── Validate ──────────────────────────────────────────────

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict:
        # Switch to inference mode (returns full-res logits, no aux outputs)
        self.model.augment = False
        self.model.eval()

        metrics    = SegMetrics()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.val_loader:
            images = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Inference mode: returns x_final at H/8 — upsample to label resolution
            logits_s = self.model(images)    # (B, C, H/8, W/8)
            logits   = F.interpolate(logits_s, size=labels.shape[1:],
                                     mode='bilinear', align_corners=_ALGC)
            loss   = nn.CrossEntropyLoss(ignore_index=cfg.IGNORE_INDEX)(logits, labels)
            total_loss += loss.item()
            n_batches  += 1

            preds = logits.argmax(dim=1).cpu().numpy()
            gts   = labels.cpu().numpy()
            for pred, gt in zip(preds, gts):
                metrics.update(pred, gt)

        self.model.augment = True   # restore for next training epoch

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

    # ── Evaluate any split with ground-truth masks ───────────

    @torch.no_grad()
    def evaluate_split(self, split: str = "test") -> Dict:
        """
        Run full metrics on any split that has ground-truth masks.
        Saves results to {OUTPUT_DIR}/test_metrics.json and test_metrics.csv.

        Usage:
            trainer.load(ckpt_path)
            results = trainer.evaluate_split("test")
        """
        log.info(f"{'─'*65}")
        log.info(f"Evaluating split: '{split}'")

        ds = DeepEarthMYDataset(cfg.DATA_ROOT, split, augment=False)

        # Check we actually have masks
        n_with_mask = sum(1 for _, m in ds.samples if m is not None)
        if n_with_mask == 0:
            raise RuntimeError(
                f"No ground-truth masks found for split='{split}'. "
                f"Place masks under {{root}}/masks/{split}/ to enable evaluation."
            )
        log.info(f"  {n_with_mask}/{len(ds)} images have ground-truth masks")

        loader = DataLoader(
            ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True, persistent_workers=(cfg.NUM_WORKERS > 0),
        )

        self.model.augment = False
        self.model.eval()

        metrics    = SegMetrics()
        total_loss = 0.0
        n_batches  = 0
        loss_fn    = nn.CrossEntropyLoss(ignore_index=cfg.IGNORE_INDEX)

        for batch in tqdm(loader, desc=f"eval/{split}"):
            images = batch["pixel_values"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits_s = self.model(images)
            logits   = F.interpolate(logits_s, size=labels.shape[1:],
                                     mode='bilinear', align_corners=_ALGC)

            # Only compute loss for images that have real masks (not all-ignore)
            has_valid = (labels != cfg.IGNORE_INDEX).any(dim=(1, 2))
            if has_valid.any():
                total_loss += loss_fn(logits[has_valid], labels[has_valid]).item()
                n_batches  += 1

            preds = logits.argmax(dim=1).cpu().numpy()
            gts   = labels.cpu().numpy()
            for pred, gt in zip(preds, gts):
                metrics.update(pred, gt)

        res = metrics.compute()
        if n_batches > 0:
            res[f"{split}_loss"] = round(total_loss / n_batches, 6)

        # ── Pretty log ────────────────────────────────────────
        log.info(
            f"[{split}]  mIoU {res['mIoU']:.4f} | "
            f"F1 {res['mean_f1']:.4f} | "
            f"Prec {res['mean_precision']:.4f} | "
            f"Rec {res['mean_recall']:.4f} | "
            f"PixAcc {res['pixel_acc']:.4f}"
        )
        log.info(f"  {'Class':<14s}  {'IoU':>6}  {'F1':>6}  {'Prec':>6}  {'Rec':>6}")
        log.info(f"  {'─'*46}")
        for cls in cfg.ID2LABEL.values():
            log.info(
                f"  {cls:<14s}  "
                f"{res['per_class_iou'][cls]:>6.4f}  "
                f"{res['per_class_f1'][cls]:>6.4f}  "
                f"{res['per_class_precision'][cls]:>6.4f}  "
                f"{res['per_class_recall'][cls]:>6.4f}"
            )

        # ── Save JSON ─────────────────────────────────────────
        out_dir = Path(cfg.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{split}_metrics.json"
        with open(json_path, "w") as f:
            json.dump(res, f, indent=2)
        log.info(f"Saved → {json_path}")

        # ── Save CSV ──────────────────────────────────────────
        csv_path = out_dir / f"{split}_metrics.csv"
        csv_cols = (
            [f"{split}_loss", "mIoU", "mean_f1", "mean_precision", "mean_recall", "pixel_acc"]
            + [f"iou_{c}"  for c in cfg.ID2LABEL.values()]
            + [f"f1_{c}"   for c in cfg.ID2LABEL.values()]
            + [f"prec_{c}" for c in cfg.ID2LABEL.values()]
            + [f"rec_{c}"  for c in cfg.ID2LABEL.values()]
        )
        flat = {k: res.get(k, "") for k in csv_cols[:6]}
        for c in cfg.ID2LABEL.values():
            flat[f"iou_{c}"]  = res.get("per_class_iou",  {}).get(c, "")
            flat[f"f1_{c}"]   = res.get("per_class_f1",   {}).get(c, "")
            flat[f"prec_{c}"] = res.get("per_class_precision", {}).get(c, "")
            flat[f"rec_{c}"]  = res.get("per_class_recall",    {}).get(c, "")
        with open(csv_path, "w", newline="") as csvf:
            writer = csv.DictWriter(csvf, fieldnames=csv_cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(flat)
        log.info(f"Saved → {csv_path}")

        return res

    # ── Checkpoint ────────────────────────────────────────────

    def save(self, epoch: int, tag: str = "last"):
        d = Path(cfg.OUTPUT_DIR)
        d.mkdir(parents=True, exist_ok=True)
        ckpt_path = d / f"checkpoint_{tag}.pth"
        torch.save({
            "epoch":       epoch,
            "global_step": self.global_step,
            "best_miou":   self.best_miou,
            "model":       self.model.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "scheduler":   self.scheduler.state_dict(),
            "scaler":      self.scaler.state_dict(),
        }, ckpt_path)
        log.info(f"Checkpoint → {ckpt_path}")

    def load(self, path: str) -> int:
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.global_step = state.get("global_step", 0)
        self.best_miou   = state.get("best_miou",   0.)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        log.info(f"Resumed from {path} | best mIoU {self.best_miou:.4f}")
        return state.get("epoch", 0)

    # ── Main loop ─────────────────────────────────────────────

    def fit(self, resume: Optional[str] = None):
        start = 0
        if resume:
            start = self.load(resume)

        for epoch in range(start, cfg.EPOCHS):
            log.info("─" * 65)
            log.info(f"Epoch {epoch+1}/{cfg.EPOCHS}")

            train_loss = self.train_epoch(epoch + 1)
            record = {"epoch": epoch + 1, "train_loss": round(train_loss, 6)}

            if (epoch + 1) % cfg.EVAL_INTERVAL == 0:
                res  = self.validate(epoch + 1)
                record.update(res)
                miou = res["mIoU"]
                if cfg.SAVE_BEST and miou > self.best_miou:
                    self.best_miou = miou
                    self.save(epoch + 1, "best")
                    log.info(f"★ New best mIoU: {self.best_miou:.4f}")

            self.save(epoch + 1, "last")
            self.history.append(record)

            # ── JSON log ──────────────────────────────────────
            with open(Path(cfg.OUTPUT_DIR) / "history.json", "w") as f:
                json.dump(self.history, f, indent=2)

            # ── CSV log ───────────────────────────────────────
            csv_path  = Path(cfg.OUTPUT_DIR) / "metrics.csv"
            csv_exists = csv_path.exists()
            csv_cols   = [
                "epoch", "train_loss", "val_loss",
                "mIoU", "mean_f1", "mean_precision", "mean_recall", "pixel_acc",
            ] + [f"iou_{c}"  for c in cfg.ID2LABEL.values()] \
              + [f"f1_{c}"   for c in cfg.ID2LABEL.values()] \
              + [f"prec_{c}" for c in cfg.ID2LABEL.values()] \
              + [f"rec_{c}"  for c in cfg.ID2LABEL.values()]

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
# 9. INFERENCE
# ══════════════════════════════════════════════════════════════

class PIDNetInference:
    """Load a saved checkpoint and predict on arbitrary images."""

    def __init__(self, ckpt_path: str, device: str = cfg.DEVICE):
        self.device = torch.device(device)
        # Build with augment=True so all checkpoint keys (seghead_p, seghead_d)
        # are present, then switch augment off for inference-only forward pass.
        self.model  = build_pidnet(augment=True).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.model.augment = False   # inference path: returns full-res logits only
        self.model.eval()
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cfg.MEAN, cfg.STD),
        ])

    @torch.no_grad()
    def _forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Run model and upsample to tensor's (H, W). Returns (1, C, H, W) float logits."""
        h, w     = tensor.shape[2], tensor.shape[3]
        logits_s = self.model(tensor)
        return F.interpolate(logits_s, size=(h, w), mode='bilinear', align_corners=_ALGC)

    @torch.no_grad()
    def predict(self, image: Image.Image, tta: bool = False) -> np.ndarray:
        """
        Returns (H, W) array of class indices 0-6.

        When tta=True, applies the D4 symmetry group (identity + hflip + vflip +
        rot90 x 3) — 6 augmentations well-suited to aerial/satellite imagery.
        Logits are un-transformed and averaged before argmax.
        """
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)

        if not tta:
            logits = self._forward(tensor)
        else:
            # Full D4 group: identity + hflip + vflip + hvflip + rot90×3 + rot90+hflip×3 = 8
            aug_pairs = [
                (lambda x: x,                                                   lambda x: x),
                (lambda x: torch.flip(x, [3]),                                  lambda x: torch.flip(x, [3])),
                (lambda x: torch.flip(x, [2]),                                  lambda x: torch.flip(x, [2])),
                (lambda x: torch.flip(x, [2]).flip([3]),                        lambda x: torch.flip(x, [3]).flip([2])),
                (lambda x: torch.rot90(x, 1, [2, 3]),                           lambda x: torch.rot90(x, 3, [2, 3])),
                (lambda x: torch.rot90(x, 2, [2, 3]),                           lambda x: torch.rot90(x, 2, [2, 3])),
                (lambda x: torch.rot90(x, 3, [2, 3]),                           lambda x: torch.rot90(x, 1, [2, 3])),
                (lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [3]),          lambda x: torch.rot90(torch.flip(x, [3]), 3, [2, 3])),
            ]
            acc = None
            for aug_fn, inv_fn in aug_pairs:
                aug_logits = inv_fn(self._forward(aug_fn(tensor)))
                acc = aug_logits if acc is None else acc + aug_logits
            logits = acc / len(aug_pairs)

        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        return pred

    def colorize(self, seg: np.ndarray) -> Image.Image:
        rgb = np.zeros((*seg.shape, 3), dtype=np.uint8)
        for cls_id, color in enumerate(cfg.PALETTE):
            rgb[seg == cls_id] = color
        return Image.fromarray(rgb)

    def overlay(self, image: Image.Image, seg: np.ndarray, alpha: float = 0.5) -> Image.Image:
        color_map = self.colorize(seg).resize(image.size, Image.NEAREST)
        return Image.blend(image.convert("RGB"), color_map, alpha)

    def run_test_deepearthmy(self, root: str, output_dir: str, tta: bool = False) -> None:
        """
        Run inference over DeepEarthMY test split and save raw label masks.
        Output: {output_dir}/masks/test/*.png  (values 0-6)

        Args:
            tta: If True, apply D4 test-time augmentation (identity + hflip +
                 vflip + rot90x1/2/3 = 6 passes, logits averaged). Increases
                 inference time ~6x but typically improves boundary accuracy.
        """
        img_dir  = Path(root) / "images" / "test"
        mask_out = Path(output_dir) / "masks" / "test"
        mask_out.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(img_dir.glob("*.png"))
        if not img_paths:
            log.warning(f"No test images found in {img_dir}")
            return

        tta_tag = " [TTA: D4 x6]" if tta else ""
        log.info(f"[DeepEarthMY/test] {len(img_paths)} images → {mask_out}{tta_tag}")
        for img_path in tqdm(img_paths, desc="DeepEarthMY/test" + ("+TTA" if tta else "")):
            image = Image.open(img_path).convert("RGB")
            seg   = self.predict(image, tta=tta)
            Image.fromarray(seg.astype(np.uint8), mode="L").save(
                str(mask_out / img_path.name)
            )
        log.info(f"Done. {len(img_paths)} masks saved → {mask_out}")


# ══════════════════════════════════════════════════════════════
# 10. ENTRY POINT
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("PIDNet – DeepEarthMY")
    p.add_argument("--mode",    choices=["train", "eval", "infer", "test", "eval_test"], default="train")
    p.add_argument("--root",    default=cfg.DATA_ROOT, help="Dataset root dir")
    p.add_argument("--resume",  default=None, help="Path to checkpoint .pth to resume from")
    p.add_argument("--ckpt",    default=None, help="Checkpoint .pth for eval / infer / test")
    p.add_argument("--image",   default=None, help="Image path for --mode infer")
    p.add_argument("--output",  default=cfg.OUTPUT_DIR)
    p.add_argument("--epochs",  type=int,   default=cfg.EPOCHS)
    p.add_argument("--bs",      type=int,   default=cfg.BATCH_SIZE)
    p.add_argument("--lr",      type=float, default=cfg.LR)
    p.add_argument("--model",   default=cfg.MODEL_SIZE,
                   choices=["pidnet_s", "pidnet_m", "pidnet_l"])
    p.add_argument("--pretrained", default=cfg.PRETRAINED,
                   help="Path to ImageNet pretrained PIDNet weights")
    p.add_argument("--optimizer", default=cfg.OPTIMIZER, choices=["sgd", "adamw"])
    p.add_argument("--tta", action="store_true",
                   help="Enable D4 TTA (6 flips/rotations) for test / infer modes")
    return p.parse_args()


def main():
    set_seed(67)
    args = parse_args()

    cfg.DATA_ROOT  = args.root
    cfg.EPOCHS     = args.epochs
    cfg.BATCH_SIZE = args.bs
    cfg.LR         = args.lr
    cfg.OUTPUT_DIR = args.output
    cfg.MODEL_SIZE = args.model
    cfg.PRETRAINED = args.pretrained
    cfg.OPTIMIZER  = args.optimizer

    if args.mode == "train":
        trainer = PIDNetTrainer(args)
        trainer.fit(resume=args.resume)

    elif args.mode == "eval":
        assert args.ckpt, "--ckpt required for eval"
        trainer = PIDNetTrainer(args)
        trainer.load(args.ckpt)
        res = trainer.validate(epoch=0)
        print(json.dumps(res, indent=2))

    elif args.mode == "infer":
        assert args.ckpt,  "--ckpt required for infer"
        assert args.image, "--image required for infer"
        inf   = PIDNetInference(args.ckpt)
        img   = Image.open(args.image).convert("RGB")
        seg   = inf.predict(img)
        out_d = Path(args.output)
        out_d.mkdir(parents=True, exist_ok=True)
        inf.colorize(seg).save(str(out_d / "pred_colormap.png"))
        inf.overlay(img, seg).save(str(out_d / "pred_overlay.png"))
        log.info(f"Saved → {out_d / 'pred_colormap.png'} & pred_overlay.png")

    elif args.mode == "eval_test":
        assert args.ckpt, "--ckpt required for eval_test"
        trainer = PIDNetTrainer(args)
        trainer.load(args.ckpt)
        res = trainer.evaluate_split("test")
        print(json.dumps(res, indent=2))

    elif args.mode == "test":
        assert args.ckpt, "--ckpt required for test"
        inf = PIDNetInference(args.ckpt)
        inf.run_test_deepearthmy(root=cfg.DATA_ROOT, output_dir=cfg.OUTPUT_DIR,
                                 tta=args.tta)


if __name__ == "__main__":
    main()
