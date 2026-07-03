#!/usr/bin/env python3
"""Per-camera color stats: trainset vs the 2 confirmed real frames."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import tmp.color_stats as cs

TRAIN_DIR = Path("logs/ws_client_frame_trainsets")
REAL_DIRS = [
    Path("logs/ws_client_frame/1780630304.5995824"),
    Path("logs/ws_client_frame/1780630431.6870358"),
]
CAMS = ("head_rgb.png", "left_wrist_rgb.png", "right_wrist_rgb.png")


def _collect_cam(d: Path, cam: str) -> list[dict]:
    out = []
    for sub in sorted(d.iterdir()):
        p = sub / cam
        if p.exists():
            out.append(cs._frame_stats(cs._load(p)))
    return out


def main() -> None:
    for cam in CAMS:
        train = _collect_cam(TRAIN_DIR, cam)
        reals = [cs._frame_stats(cs._load(d / cam)) for d in REAL_DIRS if (d / cam).exists()]
        print("\n" + "#" * 60)
        print(f"# CAMERA: {cam}   (train {len(train)} / real {len(reals)})")
        print("#" * 60)
        if not train or not reals:
            print("  [skip] missing frames")
            continue
        ta, ra = cs._agg(train), cs._agg(reals)
        cs._print_block("TRAIN", ta)
        cs._print_block("REAL", ra)
        print("\n  -- GAP (train - real) --")
        print(f"  d RGB mean: {cs._fmt(ta['rgb_mean'] - ra['rgb_mean'])}")
        print(f"  HSV sat   : real {float(ra['sat_mean']):.3f} -> train {float(ta['sat_mean']):.3f}"
              f"  (x{float(ta['sat_mean']/(ra['sat_mean']+1e-9)):.3f})")
        print(f"  HSV val   : real {float(ra['val_mean']):.3f} -> train {float(ta['val_mean']):.3f}"
              f"  (x{float(ta['val_mean']/(ra['val_mean']+1e-9)):.3f})")
        print(f"  LAB mean  : real {cs._fmt(ra['lab_mean'])} -> train {cs._fmt(ta['lab_mean'])}")
        print(f"  LAB std   : real {cs._fmt(ra['lab_std'])} -> train {cs._fmt(ta['lab_std'])}")


if __name__ == "__main__":
    main()
