#!/usr/bin/env python3
"""固定输入、连续 infer N 次，量化 action 的确定性 (A/B 判别)。

实验目的（见 docs/抖动和底座不动的问题.md）：把同一帧 obs（同三路图 +
同 state + 同 prompt）连续喂给 ``fastwam_ws_server`` N 次（默认 20），
比较 N 段 actions 是否一致。

- 情况 A：手臂维 (0-13) 的 ``max|actions_i - actions_0| < 0.01 rad`` → 推理链路基本确定。
- 情况 B：手臂维 ``> 0.05 rad`` 或符号频繁翻转 → 同输入下输出不稳定。

输入帧默认取一个 ``logs/ws_client_frame/<ref_time>`` 目录，里面含：
    head_rgb.png / left_wrist_rgb.png / right_wrist_rgb.png  (原始三路相机图)
    state_action.csv                                          (state_* 列即 obs.state)

用法：
    # 先在另一个终端跑起服务端 (bt/run_ws_server.sh)，然后：
    python bt/ws_repeat_infer_experiment.py \
        --frame-dir logs/ws_client_frame/1780841334.8162975 \
        --num-requests 20 \
        --prompt "Open the door with a downward-press handle, go through it, and enter the room."
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import websockets

# msgpack: 与服务端 / 部署客户端保持一致的 ndarray 封装。
try:
    from Websocket import msgpack as msgpack_numpy  # type: ignore
except Exception:
    try:
        from openpi_client import msgpack_numpy  # type: ignore
    except Exception:
        import msgpack
        import msgpack_numpy as _mpn

        class _Packer:
            def pack(self, obj):
                return msgpack.packb(obj, default=_mpn.encode, use_bin_type=True)

        def _unpack(buf):
            return msgpack.unpackb(buf, object_hook=_mpn.decode, raw=False)

        class _MsgpackNumpy:
            Packer = _Packer
            unpackb = staticmethod(_unpack)

        msgpack_numpy = _MsgpackNumpy()


# 23 维 state/action 的布局（见 send_dataset_to_ws.py / fastwam_ws_server.py）。
ARM_DIMS = list(range(0, 14))   # left_arm(0-6) + right_arm(7-13)
BASE_DIMS = list(range(16, 23))  # torso(16-19) + chassis(20-22)


def _load_image_uint8(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _load_state_from_csv(csv_path: Path) -> np.ndarray:
    """读取 state_action.csv 第一行数据，取所有 state_* 列作为 obs.state。"""
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        first_row = next(reader)
    state_cols = [i for i, name in enumerate(header) if name.startswith("state_")]
    if not state_cols:
        raise ValueError(f"no state_* columns in {csv_path}")
    state = np.asarray([float(first_row[i]) for i in state_cols], dtype=np.float32)
    return state


def _build_obs(frame_dir: Path, prompt: str) -> dict:
    head = _load_image_uint8(frame_dir / "head_rgb.png")
    left = _load_image_uint8(frame_dir / "left_wrist_rgb.png")
    right = _load_image_uint8(frame_dir / "right_wrist_rgb.png")
    state = _load_state_from_csv(frame_dir / "state_action.csv")
    return {
        "head_rgb": head,
        "left_wrist_rgb": left,
        "right_wrist_rgb": right,
        "state": state,
        "prompt": prompt,
        "role": "image",
        # 固定 ref_time，让服务端 20 次保存到同一帧目录，避免刷屏。
        "ref_time": f"repeat_infer_{frame_dir.name}",
    }


def _analyze(actions_runs: list[np.ndarray], threshold_same: float, threshold_diff: float) -> dict:
    """actions_runs: list of [T, A]. 返回 per-dim 统计与 A/B 结论。"""
    stack = np.stack(actions_runs, axis=0)  # [N, T, A]
    n_runs, T, A = stack.shape

    ref = stack[0]                                   # [T, A]
    abs_diff = np.abs(stack - ref[None])             # [N, T, A]
    max_abs_diff_per_dim = abs_diff.max(axis=(0, 1))  # [A]
    std_per_dim = stack.std(axis=0).mean(axis=0)      # [A]  (先对 N 求 std，再对 T 平均)

    arm = [d for d in ARM_DIMS if d < A]
    arm_max = float(max_abs_diff_per_dim[arm].max()) if arm else 0.0
    arm_argmax = arm[int(np.argmax(max_abs_diff_per_dim[arm]))] if arm else -1

    if arm_max < threshold_same:
        verdict = "A"
        verdict_desc = (
            f"情况 A：手臂维 max|Δ| = {arm_max:.5f} rad < {threshold_same} → 同输入近乎同输出，"
            "推理链路基本确定。微抖大概率在模型之外（重规划/闭环/state 噪声/执行层）。"
        )
    elif arm_max > threshold_diff:
        verdict = "B"
        verdict_desc = (
            f"情况 B：手臂维 max|Δ| = {arm_max:.5f} rad > {threshold_diff} → 同输入输出明显不同，"
            "推理本身不稳定（seed/步数/OOD），或输入未真正锁死。"
        )
    else:
        verdict = "borderline"
        verdict_desc = (
            f"边界情况：手臂维 max|Δ| = {arm_max:.5f} rad，介于 {threshold_same} 与 {threshold_diff} 之间。"
        )

    return {
        "n_runs": n_runs,
        "T": T,
        "A": A,
        "max_abs_diff_per_dim": max_abs_diff_per_dim,
        "std_per_dim": std_per_dim,
        "arm_max": arm_max,
        "arm_argmax": arm_argmax,
        "verdict": verdict,
        "verdict_desc": verdict_desc,
    }


def _print_report(stats: dict) -> None:
    A = stats["A"]
    md = stats["max_abs_diff_per_dim"]
    sd = stats["std_per_dim"]

    print("\n" + "=" * 72)
    print(f"重复推理实验结果  (N={stats['n_runs']}, T={stats['T']}, action_dim={A})")
    print("=" * 72)
    print(f"{'dim':>4} | {'max|Δ vs run0|':>16} | {'std over runs':>14} | group")
    print("-" * 72)
    for d in range(A):
        if d in ARM_DIMS:
            group = "arm"
        elif d in BASE_DIMS:
            group = "base"
        else:
            group = "gripper"
        print(f"{d:>4} | {md[d]:>16.6f} | {sd[d]:>14.6f} | {group}")
    print("-" * 72)
    arm = [d for d in ARM_DIMS if d < A]
    base = [d for d in BASE_DIMS if d < A]
    if arm:
        print(f"手臂维 (0-13)  : max|Δ| = {md[arm].max():.6f}  mean std = {sd[arm].mean():.6f}")
    if base:
        print(f"底座维 (16-22) : max|Δ| = {md[base].max():.6f}  mean std = {sd[base].mean():.6f}")
    print("=" * 72)
    print(stats["verdict_desc"])
    print("=" * 72 + "\n")


async def _run(args: argparse.Namespace) -> None:
    frame_dir = Path(args.frame_dir).expanduser()
    if not frame_dir.is_absolute():
        frame_dir = (PROJECT_ROOT / frame_dir).resolve()
    if not frame_dir.exists():
        raise FileNotFoundError(f"frame dir not found: {frame_dir}")

    obs = _build_obs(frame_dir, args.prompt)
    print(f"frame_dir : {frame_dir}")
    print(f"prompt    : {obs['prompt']}")
    print(f"state[:14]: {np.round(obs['state'][:14], 6).tolist()}")
    print(
        "image shapes:",
        obs["head_rgb"].shape,
        obs["left_wrist_rgb"].shape,
        obs["right_wrist_rgb"].shape,
    )

    packer = msgpack_numpy.Packer()
    actions_runs: list[np.ndarray] = []

    async with websockets.connect(args.url, max_size=None, compression=None) as ws:
        metadata = msgpack_numpy.unpackb(await ws.recv())
        print("metadata:", metadata)

        for i in range(args.num_requests):
            await ws.send(packer.pack(obs))
            resp = msgpack_numpy.unpackb(await ws.recv())
            if isinstance(resp, str):
                raise RuntimeError(resp)
            actions = np.asarray(resp["actions"], dtype=np.float32)
            if actions.ndim != 2:
                raise ValueError(f"expected actions [T, A], got {actions.shape}")
            actions_runs.append(actions)
            print(
                f"  run {i:>2}: actions shape={actions.shape} "
                f"arm[0,:14]={np.round(actions[0, :14], 5).tolist()}"
            )

    shapes = {a.shape for a in actions_runs}
    if len(shapes) != 1:
        raise RuntimeError(f"runs returned different action shapes: {shapes}")

    stats = _analyze(actions_runs, args.threshold_same, args.threshold_diff)
    _print_report(stats)

    if args.save_csv:
        out = Path(args.save_csv).expanduser()
        if not out.is_absolute():
            out = (PROJECT_ROOT / out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack(actions_runs, axis=0)  # [N, T, A]
        A = stack.shape[2]
        with open(out, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_idx", "chunk_offset"] + [f"action_{i}" for i in range(A)])
            for run_idx in range(stack.shape[0]):
                for chunk_offset in range(stack.shape[1]):
                    writer.writerow(
                        [run_idx, chunk_offset]
                        + [float(x) for x in stack[run_idx, chunk_offset]]
                    )
        print(f"saved per-run actions to: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8000")
    ap.add_argument(
        "--frame-dir",
        default="logs/ws_client_frame/1780841334.8162975",
        help="含 head_rgb.png/left_wrist_rgb.png/right_wrist_rgb.png/state_action.csv 的帧目录。",
    )
    ap.add_argument("--num-requests", type=int, default=20)
    ap.add_argument(
        "--prompt",
        default="Open the door with a downward-press handle, go through it, and enter the room.",
        help="必须与服务端训练/部署使用的 prompt 一致。",
    )
    ap.add_argument("--threshold-same", type=float, default=0.01, help="手臂维 max|Δ| 小于此值判为情况 A。")
    ap.add_argument("--threshold-diff", type=float, default=0.05, help="手臂维 max|Δ| 大于此值判为情况 B。")
    ap.add_argument("--save-csv", default="tmp/ws_repeat_infer.csv", help="保存每次 run 的 actions；置空则不保存。")
    args = ap.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
