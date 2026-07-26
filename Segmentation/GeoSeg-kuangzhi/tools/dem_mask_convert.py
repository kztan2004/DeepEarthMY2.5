import glob
import os
import numpy as np
import cv2
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
import argparse
from PIL import Image

SEED = 42

COLOR_MAP = dict(
    IGNORE=(0, 0, 0),
    Background=(255, 255, 255),
    Building=(255, 0, 0),
    Road=(255, 255, 0),
    Water=(0, 0, 255),
    Barren=(159, 129, 183),
    Forest=(0, 255, 0),
    Agricultural=(255, 195, 128),
)

#CLASS_NAMES = {
#    0: "Background",
#    1: "Building",
#    2: "Road",
#    3: "Water",
#    4: "Barren",
#    5: "Forest",
#    6: "Agricultural",
#}

# class ID -> name
CLASS_NAMES = {
    1: "Background",
    2: "Building",
    3: "Road",
    4: "Water",
    5: "Barren",
    6: "Forest",
    7: "Agricultural",
}

def seed_everything(seed):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-dir", default="data/LoveDA/Train/Rural/masks_png")
    parser.add_argument("--output-mask-dir", default="data/LoveDA/Train/Rural/masks_png_rgb")
    return parser.parse_args()

def render(mask):
    """Render RGB using the new logic."""
    cm = np.array(list(COLOR_MAP.values()), dtype=np.uint8)
    color_img = cm[mask]
    return Image.fromarray(color_img)

def process_mask(inp):
    mask_path, output_dir = inp

    mask_filename = os.path.splitext(os.path.basename(mask_path))[0]
    
    # read raw mask
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    mask = mask + 1

    # generate RGB
    rgb_img = render(mask)

    out_path = os.path.join(output_dir, f"{mask_filename}.png")
    rgb_img.save(out_path)

if __name__ == "__main__":
    seed_everything(SEED)
    args = parse_args()

    mask_paths = glob.glob(os.path.join(args.mask_dir, "*.png"))

    # ensure output folder exists
    if not os.path.exists(args.output_mask_dir):
        os.makedirs(args.output_mask_dir)

    inp = [(mask_path, args.output_mask_dir) for mask_path in mask_paths]

    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(process_mask, inp)
    t1 = time.time()

    print(f"RGB masks generated in {t1 - t0:.2f} seconds")
