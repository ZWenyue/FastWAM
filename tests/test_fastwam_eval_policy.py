from pathlib import Path

import torch
from PIL import Image

from bt.fastwam_eval_policy import save_eval_input_images_once


def test_save_eval_input_images_once_writes_sample_and_model_images(tmp_path: Path) -> None:
    sample_video = torch.zeros(3, 2, 4, 5, dtype=torch.float32)
    pre_resize_video = torch.zeros(3, 2, 3, 8, 10, dtype=torch.float32)
    model_input = torch.ones(1, 3, 4, 5, dtype=torch.float32)

    saved_dir = save_eval_input_images_once(
        tmp_path,
        sample_video,
        model_input,
        pre_resize_video=pre_resize_video,
    )
    second_saved_dir = save_eval_input_images_once(
        tmp_path,
        sample_video,
        model_input,
        pre_resize_video=pre_resize_video,
    )

    assert saved_dir == tmp_path
    assert second_saved_dir is None
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "input_image.png",
        "model_input.png",
        "pre_resize_head_rgb.png",
        "pre_resize_left_wrist_rgb.png",
        "pre_resize_right_wrist_rgb.png",
    ]
    assert Image.open(tmp_path / "input_image.png").size == (5, 4)
    assert Image.open(tmp_path / "model_input.png").size == (5, 4)
    assert Image.open(tmp_path / "pre_resize_head_rgb.png").size == (10, 8)
