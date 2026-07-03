#!/usr/bin/env python3
"""Read-only color-gap analysis between real-robot frames and trainset frames."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REAL_DIR = Path("logs/ws_client_frame")
TRAIN_DIR = Path("logs/ws_client_frame_trainsets")
KEY = "head_rgb.png"


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """rgb float [0,1] HxWx3 -> hsv (H in [0,1], S,V in [0,1])."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    diff = mx - mn
    v = mx
    s = np.where(mx > 0, diff / (mx + 1e-12), 0.0)
    return np.stack([np.zeros_like(v), s, v], -1)  # hue not needed here


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb float [0,1] HxWx3 -> CIE Lab (approx, D65)."""
    def _f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)

    m = np.array(
        [[0.412453, 0.357580, 0.180423],
         [0.212671, 0.715160, 0.072169],
         [0.019334, 0.119193, 0.950227]]
    )
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = lin @ m.T
    xn, yn, zn = 0.95047, 1.0, 1.08883
    fx, fy, fz = _f(xyz[..., 0] / xn), _f(xyz[..., 1] / yn), _f(xyz[..., 2] / zn)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    bb = 200 * (fy - fz)
    return np.stack([L, a, bb], -1)


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _frame_stats(rgb: np.ndarray) -> dict:
    hsv = _rgb_to_hsv(rgb)
    lab = _rgb_to_lab(rgb)
    return {
        "rgb_mean": rgb.reshape(-1, 3).mean(0) * 255,
        "rgb_std": rgb.reshape(-1, 3).std(0) * 255,
        "sat_mean": hsv[..., 1].mean(),
        "val_mean": hsv[..., 2].mean(),
        "lab_mean": lab.reshape(-1, 3).mean(0),
        "lab_std": lab.reshape(-1, 3).std(0),
    }


def _collect(d: Path) -> list[dict]:
    out = []
    for sub in sorted(d.iterdir()):
        p = sub / KEY
        if p.exists():
            out.append(_frame_stats(_load(p)))
    return out


def _agg(stats: list[dict]) -> dict:
    keys = stats[0].keys()
    return {k: np.mean([s[k] for s in stats], axis=0) for k in keys}


def _fmt(v) -> str:
    a = np.atleast_1d(np.asarray(v, dtype=float))
    return "[" + ", ".join(f"{x:7.2f}" for x in a) + "]"


def _print_block(title: str, s: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"  RGB mean : {_fmt(s['rgb_mean'])}")
    print(f"  RGB std  : {_fmt(s['rgb_std'])}")
    print(f"  HSV sat  : {float(s['sat_mean']):.4f}")
    print(f"  HSV val  : {float(s['val_mean']):.4f}")
    print(f"  LAB mean : {_fmt(s['lab_mean'])}")
    print(f"  LAB std  : {_fmt(s['lab_std'])}")


def main() -> None:
    real = _collect(REAL_DIR)
    train = _collect(TRAIN_DIR)
    print(f"real frames: {len(real)}   train frames: {len(train)}")

    if real:
        _print_block(f"REAL (mean over {len(real)} frames)", _agg(real))
    if train:
        _print_block(f"TRAIN (mean over {len(train)} frames)", _agg(train))

    # Specific pair the user pointed at.
    pair = [
        ("REAL  single", REAL_DIR / "1780622600.9826422" / KEY),
        ("TRAIN single", TRAIN_DIR / "20260605_014357_046338" / KEY),
    ]
    for title, p in pair:
        if p.exists():
            _print_block(title + f" ({p.parent.name})", _frame_stats(_load(p)))
        else:
            print(f"\n[skip] {title}: not found {p}")

    if real and train:
        ra, ta = _agg(real), _agg(train)
        print("\n=== GAP (train - real, set-level) ===")
        print(f"  d RGB mean: {_fmt(ta['rgb_mean'] - ra['rgb_mean'])}")
        print(f"  d HSV sat : {float(ta['sat_mean'] - ra['sat_mean']):+.4f}  "
              f"(ratio {float(ta['sat_mean']/ (ra['sat_mean']+1e-9)):.3f}x)")
        print(f"  d HSV val : {float(ta['val_mean'] - ra['val_mean']):+.4f}  "
              f"(ratio {float(ta['val_mean']/ (ra['val_mean']+1e-9)):.3f}x)")
        print(f"  d LAB mean: {_fmt(ta['lab_mean'] - ra['lab_mean'])}")
        print(f"  LAB std ratio (train/real): {_fmt(ta['lab_std']/(ra['lab_std']+1e-9))}")


if __name__ == "__main__":
    sys.exit(main())
