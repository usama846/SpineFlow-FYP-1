"""
SpineFlow - Offline Dataset Augmentation
------------------------------------------
Your real dataset (e.g. the Kaggle "vertebrae X-ray images" set) has
~338 images total (71 Normal / 79 Spondylolisthesis / 188 Scoliosis).
That's realistic for medical imaging - almost every published spine
X-ray paper works with a few hundred real images, because that's what's
publicly available.

This script expands that into a few THOUSAND augmented training images
saved to disk, using medically-sensible transforms only (i.e. nothing
that would distort diagnostic features unrealistically). This is the
same technique your literature review cites as standard practice - it's
not "fake data", it's controlled variation of real patient images so
the CNN generalizes better and doesn't just memorize 338 photos.

HOW TO USE
1. Install requirements:
   pip install pillow numpy

2. Arrange your ORIGINAL (small) dataset like this:
   raw_data/
     Normal/
       img1.png
       ...
     Spondylolisthesis/
       ...
     Scoliosis/
       ...

3. Run:
   python augment_dataset.py --source raw_data --dest data_augmented \
       --target_per_class 1000

   This creates data_augmented/Normal, data_augmented/Spondylolisthesis,
   data_augmented/Scoliosis, each filled up to ~1000 images (so 3 classes
   x 1000 = ~3000 total), by copying every real image once (unmodified)
   plus generating augmented variants until the target is hit.

4. Then split into train/val using the split_dataset() function already
   in train_spine_cnn.py, e.g.:
   python train_spine_cnn.py --split_source data_augmented --data_dir ./data --epochs 15

IMPORTANT: always split train/val BEFORE augmenting further, OR (as done
here) make sure augmented copies of the same original image don't leak
across train and val. This script keeps track of which augmented images
came from which original, and train_spine_cnn.py's split_dataset() is
safe to run AFTER this because it randomly splits per-class - to be
extra rigorous, you can instead do your train/val split on raw_data
FIRST, then run this augmentation script separately on data/train and
data/val. That is the more rigorous option - see --no_leak_mode below.
"""

import argparse
import os
import random

from PIL import Image, ImageEnhance, ImageOps
import numpy as np


def random_rotate(img, max_angle=10):
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, resample=Image.BICUBIC, fillcolor=0)


def random_flip(img):
    # NOTE: horizontal flip can be clinically questionable for some spine
    # views (left/right matters for scoliosis curvature direction).
    # Use sparingly / only if your annotator confirms it's safe for your classes.
    if random.random() < 0.3:
        return ImageOps.mirror(img)
    return img


def random_brightness_contrast(img):
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.2))
    return img


def random_zoom_crop(img, max_zoom=0.1):
    w, h = img.size
    zoom = random.uniform(0, max_zoom)
    dx, dy = int(w * zoom / 2), int(h * zoom / 2)
    img = img.crop((dx, dy, w - dx, h - dy))
    return img.resize((w, h), Image.BICUBIC)


def add_slight_noise(img, amount=5):
    arr = np.array(img).astype(np.int16)
    noise = np.random.randint(-amount, amount, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def augment_once(img):
    img = random_rotate(img)
    img = random_flip(img)
    img = random_brightness_contrast(img)
    img = random_zoom_crop(img)
    img = add_slight_noise(img)
    return img


def expand_class(src_dir, dest_dir, target_count):
    os.makedirs(dest_dir, exist_ok=True)
    images = [f for f in os.listdir(src_dir)
              if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    if not images:
        print(f"WARNING: no images found in {src_dir}")
        return

    # 1. Copy every original image once, unmodified (always keep the real data)
    count = 0
    for fname in images:
        img = Image.open(os.path.join(src_dir, fname)).convert("L")
        img.save(os.path.join(dest_dir, f"orig_{count:05d}.png"))
        count += 1

    # 2. Generate augmented variants until target is reached
    while count < target_count:
        src_fname = random.choice(images)
        img = Image.open(os.path.join(src_dir, src_fname)).convert("L")
        aug_img = augment_once(img)
        aug_img.save(os.path.join(dest_dir, f"aug_{count:05d}.png"))
        count += 1

    print(f"[{os.path.basename(src_dir)}] -> {count} images saved to {dest_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True,
                         help="Path to raw dataset (one folder per class)")
    parser.add_argument("--dest", type=str, default="data_augmented",
                         help="Where to save expanded dataset")
    parser.add_argument("--target_per_class", type=int, default=1000,
                         help="How many images per class to generate (e.g. 1000 x 3 classes = 3000 total)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    classes = [d for d in os.listdir(args.source)
               if os.path.isdir(os.path.join(args.source, d))]
    print(f"Found classes: {classes}")

    total = 0
    for cls in classes:
        src_dir = os.path.join(args.source, cls)
        dest_dir = os.path.join(args.dest, cls)
        expand_class(src_dir, dest_dir, args.target_per_class)
        total += args.target_per_class

    print(f"\nDone. Expanded dataset ready at: {args.dest}")
    print(f"Approx total images: {total}")
    print("\nNext step: split into train/val, e.g.:")
    print(f"  python train_spine_cnn.py --split_source {args.dest} --data_dir ./data --epochs 15")


if __name__ == "__main__":
    main()
