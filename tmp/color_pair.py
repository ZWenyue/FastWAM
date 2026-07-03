#!/usr/bin/env python3
"""Compare two confirmed real frames against the trainset distribution."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import tmp.color_stats as cs  # reuse stat helpers

TRAIN_DIR = Path("logs/ws_client_frame_trainsets")
KEY = "head_rgb.png"

REAL_FRAMES = [
    Path("logs/ws_client_frame/1780630304.5995824") / KEY,
    Path("logs/ws_client_frame/1780630431.6870358") / KEY,
]


def main() -> None:
    train = cs._collect(TRAIN_DIR)
    ta = cs._agg(train)
    cs._print_block(f"TRAIN (mean over {len(train)} frames)", ta)

    reals = []
    for p in REAL_FRAMES:
        s = cs._frame_stats(cs._load(p))
        reals.append(s)
        cs._print_block(f"REAL {p.parent.name}", s)

    ra = cs._agg(reals)
    cs._print_block("REAL (mean of the 2 confirmed frames)", ra)

    print("\n=== GAP (train - real_2frames) ===")
    print(f"  d RGB mean: {cs._fmt(ta['rgb_mean'] - ra['rgb_mean'])}")
    print(f"  d HSV sat : {float(ta['sat_mean'] - ra['sat_mean']):+.4f}  "
          f"(ratio {float(ta['sat_mean']/(ra['sat_mean']+1e-9)):.3f}x)")
    print(f"  d HSV val : {float(ta['val_mean'] - ra['val_mean']):+.4f}  "
          f"(ratio {float(ta['val_mean']/(ra['val_mean']+1e-9)):.3f}x)")
    print(f"  d LAB mean: {cs._fmt(ta['lab_mean'] - ra['lab_mean'])}")
    print(f"  LAB std ratio (train/real): {cs._fmt(ta['lab_std']/(ra['lab_std']+1e-9))}")


if __name__ == "__main__":
    main()
