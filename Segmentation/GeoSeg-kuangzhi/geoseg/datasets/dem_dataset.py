import os
import os.path as osp
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as albu

# 7 classes
CLASSES = ('background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural')
NUM_CLASSES = 7
IGNORE_INDEX = 7

ORIGIN_IMG_SIZE = (1024, 1024)  # (H, W)


def default_test_transform(img):
    img = np.array(img)
    img = albu.Normalize()(image=img)["image"]
    return img

class DEMDataset(Dataset):
    """
    DeepEarthMY dataset in LoveDA-style structure.

    Expected structure:

    root_dir/
      Train/
        Urban/images_png/*.png
        Urban/masks_convert/*.png
        Rural/images_png/*.png
        Rural/masks_convert/*.png
      Val/
        ...
      Test/
        ... (if no masks in test, set with_mask=False)
    """

    def __init__(
        self,
        root_dir,
        split="train",                 # "Train" | "Val" | "Test"
        img_dir="images",
        mask_dir="masks_convert",      # <- your masks_convert
        img_suffix=".png",
        mask_suffix=".png",
        transform=None,                # function(img, mask)->(img_np, mask_np) for train/val
        mosaic_ratio=0.0,              # set >0 for train
        img_size=ORIGIN_IMG_SIZE,
        with_mask=True                 # True for Train/Val, maybe False for Test
    ):
        self.root_dir = root_dir
        self.split = split
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size
        self.with_mask = with_mask

        self.samples = self._collect_samples()

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples found. Check root_dir/split/Urban|Rural/{img_dir} and {mask_dir}."
            )

    def _collect_samples(self):
        samples = []
        for area in ["Urban", "Rural"]:
            img_root = osp.join(self.root_dir, self.split, area, self.img_dir)

            if not osp.exists(img_root):
                continue

            if self.with_mask:
                mask_root = osp.join(self.root_dir, self.split, area, self.mask_dir)
                if not osp.exists(mask_root):
                    continue

            for fname in os.listdir(img_root):
                if not fname.endswith(self.img_suffix):
                    continue

                img_id = osp.splitext(fname)[0]
                img_path = osp.join(img_root, fname)

                if self.with_mask:
                    mask_path = osp.join(mask_root, img_id + self.mask_suffix)
                    if not osp.exists(mask_path):
                        continue
                else:
                    mask_path = None

                samples.append((img_id, area, img_path, mask_path))

        return samples

    def __len__(self):
        return len(self.samples)

    def _read_img(self, img_path):
        return Image.open(img_path).convert("RGB")

    def _read_mask(self, mask_path):
        # IMPORTANT: mask_convert should already be label IDs (0..6, optional 7 ignore)
        # Convert to L so we get a 2D label map; safe if file is already single-channel labels.
        return Image.open(mask_path).convert("L")

    def _sanitize_mask(self, mask_np):
        """
        Keep labels in 0..6, treat everything else as ignore=7.
        This protects you after augmentation (crop/pad/mosaic).
        """
        mask_np = mask_np.astype(np.int64)
        mask_np[(mask_np < 0) | (mask_np > NUM_CLASSES)] = IGNORE_INDEX  # >7 or negative
        # If you only want 0..6 valid and 7 ignore:
        mask_np[(mask_np > 6) & (mask_np != IGNORE_INDEX)] = IGNORE_INDEX
        return mask_np.astype(np.uint8)

    def __getitem__(self, index):
        img_id, area, img_path, mask_path = self.samples[index]

        # Mosaic (train only)
        if self.with_mask and self.mosaic_ratio > 0 and random.random() < self.mosaic_ratio:
            img, mask = self._load_mosaic(index)
        else:
            img = self._read_img(img_path)
            mask = self._read_mask(mask_path) if self.with_mask else None

        # Apply user transform
        if self.transform is not None and self.with_mask:
            img, mask = self.transform(img, mask)  # should return numpy arrays
            # sanitize after transform
            mask = self._sanitize_mask(np.array(mask, dtype=np.uint8))
        elif self.transform is None and self.with_mask:
            # no transform, just to numpy
            img = np.array(img)
            mask = self._sanitize_mask(np.array(mask, dtype=np.uint8))
        else:
            # test without mask
            img = default_test_transform(img)

        img = torch.from_numpy(img).permute(2, 0, 1).float()

        if self.with_mask:
            mask = torch.from_numpy(mask).long()
            return {"img": img, "gt_semantic_seg": mask, "img_id": img_id, "img_type": area}
        else:
            return {"img": img, "img_id": img_id, "img_type": area}

    def _load_mosaic(self, index):
        # pick 4 indices
        idxs = [index] + [random.randint(0, len(self.samples) - 1) for _ in range(3)]

        imgs, masks = [], []
        for i in idxs:
            img_id, area, img_path, mask_path = self.samples[i]
            img = np.array(self._read_img(img_path))
            mask = np.array(self._read_mask(mask_path), dtype=np.uint8)
            imgs.append(img)
            masks.append(mask)

        h, w = self.img_size
        start_x = w // 4
        start_y = h // 4
        cx = random.randint(start_x, w - start_x)
        cy = random.randint(start_y, h - start_y)

        # crop sizes
        sizes = [
            (cx, cy),         # A
            (w - cx, cy),     # B
            (cx, h - cy),     # C
            (w - cx, h - cy)  # D
        ]

        crops_img = []
        crops_mask = []

        for img, mask, (cw, ch) in zip(imgs, masks, sizes):
            crop = albu.RandomCrop(width=cw, height=ch)
            out = crop(image=img, mask=mask)
            crops_img.append(out["image"])
            crops_mask.append(out["mask"])

        top = np.concatenate([crops_img[0], crops_img[1]], axis=1)
        bottom = np.concatenate([crops_img[2], crops_img[3]], axis=1)
        mosaic_img = np.concatenate([top, bottom], axis=0)

        top_m = np.concatenate([crops_mask[0], crops_mask[1]], axis=1)
        bottom_m = np.concatenate([crops_mask[2], crops_mask[3]], axis=1)
        mosaic_mask = np.concatenate([top_m, bottom_m], axis=0)

        mosaic_mask = self._sanitize_mask(mosaic_mask)

        # return as PIL to be compatible with your transform(img, mask) style
        return Image.fromarray(mosaic_img), Image.fromarray(mosaic_mask)
