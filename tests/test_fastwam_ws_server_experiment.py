import numpy as np
import torch

from bt.fastwam_ws_server_experiment import (
    FastWAMAdapter,
    _COLOR_MATCH_STATS,
    _TwoClientObsMixer,
    _normalize_color_match,
)


def test_two_client_obs_mixer_combines_images_from_image_role_and_state_from_state_role() -> None:
    mixer = _TwoClientObsMixer(image_role="image", state_role="state")
    image_obs = {
        "role": "image",
        "head_rgb": np.full((2, 2, 3), 1, dtype=np.uint8),
        "left_wrist_rgb": np.full((2, 2, 3), 2, dtype=np.uint8),
        "right_wrist_rgb": np.full((2, 2, 3), 3, dtype=np.uint8),
        "state": np.array([10.0, 11.0], dtype=np.float32),
        "prompt": "image prompt",
        "ref_time": 123.0,
    }
    state_obs = {
        "role": "state",
        "head_rgb": np.full((2, 2, 3), 4, dtype=np.uint8),
        "left_wrist_rgb": np.full((2, 2, 3), 5, dtype=np.uint8),
        "right_wrist_rgb": np.full((2, 2, 3), 6, dtype=np.uint8),
        "state": np.array([20.0, 21.0], dtype=np.float32),
        "prompt": "state prompt",
        "ref_time": 456.0,
    }

    assert mixer.update(image_obs) is None

    mixed = mixer.update(state_obs)

    assert mixed is not None
    assert mixed["role"] == "mixed"
    assert mixed["prompt"] == "image prompt"
    assert mixed["ref_time"] == 123.0
    np.testing.assert_array_equal(mixed["head_rgb"], image_obs["head_rgb"])
    np.testing.assert_array_equal(mixed["left_wrist_rgb"], image_obs["left_wrist_rgb"])
    np.testing.assert_array_equal(mixed["right_wrist_rgb"], image_obs["right_wrist_rgb"])
    np.testing.assert_array_equal(mixed["state"], state_obs["state"])


def _make_color_match_adapter(*, strength: float) -> FastWAMAdapter:
    adapter = object.__new__(FastWAMAdapter)
    adapter._device = "cpu"
    adapter._color_match = _normalize_color_match("fixed")
    adapter._color_match_strength = strength
    adapter._color_match_tensors = {}
    for cam_key, stats in _COLOR_MATCH_STATS.items():
        adapter._color_match_tensors[cam_key] = tuple(
            torch.tensor(stats[name], dtype=torch.float32).view(3, 1, 1)
            for name in ("train_mean", "train_std", "real_mean", "real_std")
        )
    return adapter


def test_color_match_strength_blends_original_and_matched_frame() -> None:
    src = torch.tensor(
        [
            [[129, 130], [131, 132]],
            [[114, 115], [116, 117]],
            [[103, 104], [105, 106]],
        ],
        dtype=torch.uint8,
    )

    matched = _make_color_match_adapter(strength=1.0)._color_match_chw(src, "head_rgb")
    original = _make_color_match_adapter(strength=0.0)._color_match_chw(src, "head_rgb")
    half = _make_color_match_adapter(strength=0.5)._color_match_chw(src, "head_rgb")

    torch.testing.assert_close(original, src)
    expected_half = (
        src.to(dtype=torch.float32) * 0.5 + matched.to(dtype=torch.float32) * 0.5
    ).clamp(0.0, 255.0).to(dtype=torch.uint8)
    torch.testing.assert_close(half, expected_half)
