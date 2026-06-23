# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import torch

from fastgen.callbacks.tensorboard_jsonl import TensorBoardJsonlCallback


def test_tensorboard_jsonl_callback_writes_scalar_metrics(tmp_path):
    config = SimpleNamespace(
        log_config=SimpleNamespace(save_path=str(tmp_path)),
        trainer=SimpleNamespace(logging_iter=2),
    )
    callback = TensorBoardJsonlCallback(enable_tensorboard=False)
    callback.config = config
    callback.on_app_begin()

    fake_scheduler = SimpleNamespace(get_last_lr=lambda: [0.001])
    fake_model = SimpleNamespace(scheduler_dict={"net": fake_scheduler})

    callback.on_training_step_end(
        fake_model,
        data_batch=None,
        output_batch=None,
        loss_dict={"loss": torch.tensor(2.0), "ignored_vector": torch.ones(2)},
        iteration=1,
    )
    callback.on_optimizer_step_begin(fake_model, iteration=2)
    callback.on_training_step_end(
        fake_model,
        data_batch=None,
        output_batch=None,
        loss_dict={"loss": torch.tensor(4.0)},
        iteration=2,
    )
    callback.on_app_end(fake_model, iteration=2)

    metrics_path = tmp_path / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]

    assert any(row["step"] == 1 and row.get("train/loss") == 2.0 for row in rows)
    assert any(row["step"] == 2 and row.get("optimizer/lr_net") == 0.001 for row in rows)
    assert any(row["step"] == 2 and row.get("train/loss") == 4.0 for row in rows)
    assert all("ignored_vector" not in row for row in rows)
