"""Makes the images to train with, from drawn dials and photos of real ones.

    pip install numpy pillow
    python images.py <folder of photos> images.npz

The name of each photo starts with where the needle points, as `7.3_....jpg`. See `README.md` for the photos of
the published model.
"""

import argparse
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from draw import SIZE, disturb, draw_dial

USUAL = r"(arial|arialbd|ARIALN|calibri|calibrib|tahoma|verdana|consola|trebuc|DejaVuSans)"
FOLDERS = (Path("C:/Windows/Fonts"), Path("/usr/share/fonts"))
# `None` is the font of Pillow.
FONTS = [None] + [
    str(path)
    for folder in FOLDERS
    for path in sorted(folder.rglob("*.ttf"))
    if re.fullmatch(USUAL, path.stem, re.IGNORECASE)
]
# Images made by one process at a time.
PART = 2000


def labelled(folder):
    """The photos, and where their needle points, in turns."""
    photos = [(path, re.match(r"(\d\.\d)[_.]", path.name)) for path in sorted(folder.glob("*.jpg"))]
    return [(path, float(match[1]) / 10) for path, match in photos if match]


def make_part(job):
    seed, photos = job
    rng = np.random.default_rng(seed)
    images, turns = np.empty((PART, SIZE, SIZE, 3), np.uint8), np.empty(PART, np.float32)
    for i in range(PART):
        if photos:
            path, turn = photos[rng.integers(len(photos))]
            image = Image.open(path).convert("RGB")
        else:
            image, turn = draw_dial(rng, FONTS)
        images[i], turns[i] = disturb(rng, image, turn, any_angle=bool(photos))
    return images, turns


def make_images(folder, count, share, seed=0):
    photos = labelled(folder)
    print(f"{len(photos)} photos")
    parts = count // PART
    jobs = [((seed, part), photos if part < share * parts else None) for part in range(parts)]
    with Pool() as pool:
        made = pool.map(make_part, jobs, chunksize=1)
    return np.concatenate([images for images, _ in made]), np.concatenate([turns for _, turns in made])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--share", type=float, default=0.22, help="part of them made from photos")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    images, turns = make_images(args.photos, args.count, args.share, args.seed)
    np.savez(args.result, images=images, turns=turns)


if __name__ == "__main__":
    main()
