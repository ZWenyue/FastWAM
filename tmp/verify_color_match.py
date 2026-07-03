#!/usr/bin/env python3
"""Verify FastWAMAdapter._color_match_chw moves real frames toward the train distribution.

Builds the adapter without running its heavy __init__ (no model/checkpoint needed):
we only exercise the pure color-match method.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

import bt.fastwam_ws_server_experiment as srv

REAL = Path("logs/ws_client_frame/1780630304.5995824")
CAMS = ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")


def _make_adapter(mode: str):
    a = object.__new__(srv.FastWAMAdapter)
    a._device = "cpu"
    a._color_match = srv._normalize_color_match(mode)
    a._color_match_tensors = {}
    if a._color_match != "off":
        for cam_key, s in srv._COLOR_MATCH_STATS.items():
            def _v(name, s=s):
                return torch.tensor(s[name], dtype=torch.float32).view(3, 1, 1)
            a._color_match_tensors[cam_key] = (
                _v("train_mean"), _v("train_std"), _v("real_mean"), _v("real_std"),
            )
    return a


def _chw_uint8(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _stats(t_uint8: torch.Tensor):
    x = t_uint8.to(torch.float32)
    return x.mean(dim=(1, 2)).tolist(), x.std(dim=(1, 2)).tolist()


def _fmt(v):
    return "[" + ", ".join(f"{x:6.2f}" for x in v) + "]"


def main() -> None:
    off = _make_adapter("off")
    fixed = _make_adapter("fixed")
    adaptive = _make_adapter("adaptive")

    for cam in CAMS:
        p = REAL / f"{cam}.png"
        src = _chw_uint8(p)
        tgt_mean = srv._COLOR_MATCH_STATS[cam]["train_mean"]
        tgt_std = srv._COLOR_MATCH_STATS[cam]["train_std"]

        m0, s0 = _stats(off._color_match_chw(src, cam))
        mf, sf = _stats(fixed._color_match_chw(src, cam))
        ma, sa = _stats(adaptive._color_match_chw(src, cam))

        print(f"\n=== {cam} ===")
        print(f"  target  mean {_fmt(tgt_mean)}  std {_fmt(tgt_std)}")
        print(f"  off     mean {_fmt(m0)}  std {_fmt(s0)}")
        print(f"  fixed   mean {_fmt(mf)}  std {_fmt(sf)}")
        print(f"  adaptiv mean {_fmt(ma)}  std {_fmt(sa)}")

        # adaptive must land on the target mean exactly (per-image normalization);
        # std can fall slightly short where values clip at [0, 255].
        assert np.allclose(ma, tgt_mean, atol=0.6), (cam, ma, tgt_mean)
        assert np.allclose(sa, tgt_std, atol=2.0), (cam, sa, tgt_std)
        # fixed must move mean strictly closer to target than the untouched frame.
        d_off = np.abs(np.array(m0) - np.array(tgt_mean)).sum()
        d_fix = np.abs(np.array(mf) - np.array(tgt_mean)).sum()
        assert d_fix < d_off, (cam, d_off, d_fix)
        # off must be a true no-op.
        assert m0 == _stats(src)[0]

    print("\nOK: adaptive hits target; fixed moves toward target; off is a no-op.")


if __name__ == "__main__":
    main()
