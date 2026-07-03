#!/usr/bin/env python3
"""Render original vs fixed vs adaptive color-match for the confirmed real head frame."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

import bt.fastwam_ws_server_experiment as srv
from tmp.verify_color_match import _make_adapter, _chw_uint8

REAL = Path("logs/ws_client_frame/1780630304.5995824")
TRAIN_REF = Path("logs/ws_client_frame_trainsets/20260605_014357_046338")
OUT = Path("tmp/color_compare_head.png")


def _to_img(t_uint8: torch.Tensor) -> np.ndarray:
    return t_uint8.permute(1, 2, 0).cpu().numpy().astype(np.uint8)


def main() -> None:
    cam = "head_rgb"
    src = _chw_uint8(REAL / f"{cam}.png")
    fixed = _make_adapter("fixed")._color_match_chw(src, cam)
    adaptive = _make_adapter("adaptive")._color_match_chw(src, cam)

    panels = [_to_img(src), _to_img(fixed), _to_img(adaptive)]
    ref = REAL / f"{cam}.png"
    train_ref = TRAIN_REF / f"{cam}.png"
    if train_ref.exists():
        tr = np.asarray(Image.open(train_ref).convert("RGB").resize(panels[0].shape[1::-1]))
        panels.append(tr)

    h = max(p.shape[0] for p in panels)
    gap = 6
    canvas_w = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = np.full((h, canvas_w, 3), 255, dtype=np.uint8)
    x = 0
    for p in panels:
        canvas[: p.shape[0], x : x + p.shape[1]] = p
        x += p.shape[1] + gap
    Image.fromarray(canvas).save(OUT)
    labels = "real(orig) | fixed | adaptive" + (" | train-ref" if train_ref.exists() else "")
    print(f"saved {OUT}  panels: {labels}")


if __name__ == "__main__":
    main()
