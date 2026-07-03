import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from bt.fastwam_ws_server import (
    FastWAMAdapter,
    _ClientFrameSaver,
    _StateActionCsvLogger,
    _configure_logging,
)


def test_client_frame_saver_writes_raw_and_model_input_once(tmp_path: Path) -> None:
    obs = {
        "head_rgb": np.full((4, 5, 3), [255, 0, 0], dtype=np.uint8),
        "left_wrist_rgb": np.full((4, 5, 3), [0, 255, 0], dtype=np.uint8),
        "right_wrist_rgb": np.full((4, 5, 3), [0, 0, 255], dtype=np.uint8),
    }
    model_input = torch.zeros(1, 3, 4, 5, dtype=torch.float32)

    saver = _ClientFrameSaver(tmp_path)

    saved_dir = saver.save_once(obs, model_input)
    second_saved_dir = saver.save_once(obs, model_input)

    assert saved_dir == tmp_path
    assert second_saved_dir is None
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "head_rgb.png",
        "left_wrist_rgb.png",
        "model_input.png",
        "right_wrist_rgb.png",
    ]
    assert Image.open(tmp_path / "head_rgb.png").size == (5, 4)
    assert Image.open(tmp_path / "model_input.png").size == (5, 4)


class _ForbiddenTransform:
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        raise AssertionError("CPU image transforms should not be used in websocket preprocessing")


def test_prep_image_resizes_and_normalizes_on_target_device() -> None:
    adapter = FastWAMAdapter.__new__(FastWAMAdapter)
    adapter._concat_mode = "robotwin"
    adapter._video_h = 384
    adapter._video_w = 320
    adapter._device = "cpu"
    adapter._dtype = torch.float32
    adapter._resize_transform = _ForbiddenTransform()
    adapter._crop_transform = _ForbiddenTransform()

    head = np.full((480, 640, 3), [255, 0, 0], dtype=np.uint8)
    left = np.full((480, 640, 3), [0, 255, 0], dtype=np.uint8)
    right = np.full((480, 640, 3), [0, 0, 255], dtype=np.uint8)

    out = adapter._prep_image(head, left, right)

    assert out.device.type == "cpu"
    assert out.dtype == torch.float32
    assert out.shape == (1, 3, 384, 320)
    assert float(out.min()) >= -1.0
    assert float(out.max()) <= 1.0


def test_state_action_csv_logger_writes_one_row_per_action_step(tmp_path: Path) -> None:
    csv_path = tmp_path / "state_action.csv"
    logger = _StateActionCsvLogger(
        csv_path,
        state_dim=2,
        action_dim=3,
        timestamp_fn=lambda: "2026-06-03T04:01:00Z",
    )

    logger.append(
        request_id=7,
        prompt="pick cube",
        state=np.array([0.5, -1.25], dtype=np.float32),
        actions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        infer_ms=12.5,
        total_ms=20.0,
    )

    rows = csv_path.read_text(encoding="utf-8").splitlines()

    assert rows == [
        "timestamp,request_id,chunk_offset,prompt,infer_ms,total_ms,state_0,state_1,action_0,action_1,action_2",
        "2026-06-03T04:01:00Z,7,0,pick cube,12.5,20.0,0.5,-1.25,1.0,2.0,3.0",
        "2026-06-03T04:01:00Z,7,1,pick cube,12.5,20.0,0.5,-1.25,4.0,5.0,6.0",
    ]


class _CountingPromptModel:
    def __init__(self) -> None:
        self.calls = 0

    def encode_prompt(self, prompt: str):
        self.calls += 1
        ctx = torch.zeros(1, 4, 8, dtype=torch.float32)
        mask = torch.ones(1, 4, dtype=torch.bool)
        return ctx, mask


def test_encode_prompt_caches_repeated_prompt() -> None:
    adapter = FastWAMAdapter.__new__(FastWAMAdapter)
    adapter._default_prompt = "do something"
    adapter._model = _CountingPromptModel()
    adapter._prompt_cache = {}

    ctx1, mask1 = adapter._encode_prompt("pick cube")
    ctx2, mask2 = adapter._encode_prompt("pick cube")

    assert adapter._model.calls == 1
    assert torch.equal(ctx1, ctx2)
    assert torch.equal(mask1, mask2)

    adapter._encode_prompt("place cube")
    assert adapter._model.calls == 2


def test_state_action_csv_logger_resets_file_on_init(tmp_path: Path) -> None:
    csv_path = tmp_path / "ws_state_action.csv"
    csv_path.write_text("stale,header\nstale,row\n", encoding="utf-8")

    logger = _StateActionCsvLogger(
        csv_path,
        state_dim=2,
        action_dim=3,
        timestamp_fn=lambda: "2026-06-03T04:01:00Z",
    )
    logger.append(
        request_id=1,
        prompt="pick cube",
        state=np.array([0.5, -1.25], dtype=np.float32),
        actions=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        infer_ms=12.5,
        total_ms=20.0,
    )

    rows = csv_path.read_text(encoding="utf-8").splitlines()

    assert "stale" not in csv_path.read_text(encoding="utf-8")
    assert rows == [
        "timestamp,request_id,chunk_offset,prompt,infer_ms,total_ms,state_0,state_1,action_0,action_1,action_2",
        "2026-06-03T04:01:00Z,1,0,pick cube,12.5,20.0,0.5,-1.25,1.0,2.0,3.0",
    ]


def test_configure_logging_writes_info_to_file(tmp_path: Path) -> None:
    root_logger = logging.getLogger()
    old_handlers = list(root_logger.handlers)
    old_level = root_logger.level
    log_path = tmp_path / "ws_infer.log"

    try:
        _configure_logging(log_path)
        logging.getLogger("bt.fastwam_ws_server").info(
            "[fastwam_ws] infer done: actions_shape=(32, 23) model_infer_ms=86.1 total_ms=111.0"
        )
        for handler in root_logger.handlers:
            handler.flush()

        assert "[fastwam_ws] infer done" in log_path.read_text(encoding="utf-8")
    finally:
        for handler in root_logger.handlers:
            handler.close()
        root_logger.handlers[:] = old_handlers
        root_logger.setLevel(old_level)
