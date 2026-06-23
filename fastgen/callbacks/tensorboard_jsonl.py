# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from numbers import Real
import os
import time
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

import torch

from fastgen.callbacks.callback import Callback
from fastgen.utils.distributed import is_rank0, world_size
import fastgen.utils.logging_utils as logger

if TYPE_CHECKING:
    from fastgen.methods import FastGenModel


def _to_scalar(value: Any) -> Optional[float]:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().float().item()
    elif hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except ValueError:
            return None

    if isinstance(value, bool) or not isinstance(value, Real):
        return None

    value = float(value)
    return value if math.isfinite(value) else None


@dataclass
class _ScalarDictRecord:
    scalar_dict: dict[str, float] = field(default_factory=dict)
    iter_count_dict: dict[str, int] = field(default_factory=dict)

    def add(self, scalar_dict: Optional[Dict[str, Any]]) -> None:
        if scalar_dict is None:
            return
        for scalar_name, scalar_val in scalar_dict.items():
            value = _to_scalar(scalar_val)
            if value is None:
                continue
            self.scalar_dict[scalar_name] = self.scalar_dict.get(scalar_name, 0.0) + value
            self.iter_count_dict[scalar_name] = self.iter_count_dict.get(scalar_name, 0) + 1

    def reset(self) -> None:
        self.scalar_dict = {}
        self.iter_count_dict = {}

    def gather_dict(self, dictionary: Dict[str, float | int]) -> Dict[str, float | int]:
        n_ranks = world_size()
        if n_ranks > 1:
            dict_list = [None for _ in range(n_ranks)]
            torch.distributed.all_gather_object(dict_list, dictionary)
            dictionary = {}
            for current_dict in dict_list:
                for key, value in current_dict.items():
                    dictionary[key] = dictionary.get(key, 0.0) + value
        return dictionary

    def get_stat(self) -> Dict[str, float]:
        rank_dict = self.gather_dict({key: 1 for key in self.scalar_dict.keys()})
        count_dict = self.gather_dict(self.iter_count_dict)
        scalar_dict = self.gather_dict(self.scalar_dict)

        avg_scalar_dict = {}
        for scalar_name, scalar_val in scalar_dict.items():
            count = count_dict.get(scalar_name, 0)
            ranks = rank_dict.get(scalar_name, 1)
            if count <= 0:
                continue
            avg_scalar = (scalar_val / count) * (ranks / world_size())
            avg_scalar_dict[scalar_name] = avg_scalar
        self.reset()
        return avg_scalar_dict


class TensorBoardJsonlCallback(Callback):
    """Write scalar training metrics to TensorBoard event files and JSONL."""

    def __init__(
        self,
        every_n: Optional[int] = None,
        tensorboard_dir: str = "tensorboard",
        jsonl_filename: str = "metrics.jsonl",
        enable_tensorboard: bool = True,
        enable_jsonl: bool = True,
        flush_secs: int = 30,
    ) -> None:
        self.every_n = every_n
        self.tensorboard_dir = tensorboard_dir
        self.jsonl_filename = jsonl_filename
        self.enable_tensorboard = enable_tensorboard
        self.enable_jsonl = enable_jsonl
        self.flush_secs = flush_secs

        self.writer = None
        self.jsonl_file = None
        self.loss_dict_record = _ScalarDictRecord()
        self.val_loss_dict_record = _ScalarDictRecord()

    def on_app_begin(self) -> None:
        assert hasattr(self, "config"), "Missing config in TensorBoardJsonlCallback."
        if self.every_n is None:
            self.every_n = self.config.trainer.logging_iter

        if not is_rank0():
            return

        save_path = self.config.log_config.save_path
        os.makedirs(save_path, exist_ok=True)

        if self.enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_path = os.path.join(save_path, self.tensorboard_dir)
                os.makedirs(tb_path, exist_ok=True)
                self.writer = SummaryWriter(log_dir=tb_path, flush_secs=self.flush_secs)
                logger.info(f"TensorBoard scalar logs: {tb_path}")
            except Exception as exc:
                self.writer = None
                logger.warning(f"TensorBoard writer disabled: {exc}")

        if self.enable_jsonl:
            jsonl_path = os.path.join(save_path, self.jsonl_filename)
            self.jsonl_file = open(jsonl_path, "a", encoding="utf-8")
            logger.info(f"JSONL scalar logs: {jsonl_path}")

    def _write_scalars(self, scalars: Dict[str, Any], iteration: int) -> None:
        if not is_rank0():
            return

        scalar_values = {}
        for key, value in scalars.items():
            scalar_value = _to_scalar(value)
            if scalar_value is not None:
                scalar_values[key] = scalar_value
        if not scalar_values:
            return

        if self.writer is not None:
            for key, value in scalar_values.items():
                self.writer.add_scalar(key, value, global_step=iteration)
            self.writer.flush()

        if self.jsonl_file is not None:
            row = {"step": int(iteration), "wall_time": time.time()}
            row.update(scalar_values)
            self.jsonl_file.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            self.jsonl_file.flush()

    def on_optimizer_step_begin(self, model: FastGenModel, iteration: int = 0) -> None:
        assert hasattr(self, "config"), "Missing config in TensorBoardJsonlCallback."
        if iteration % self.every_n != 0:
            return

        metrics = {}
        for name, scheduler in model.scheduler_dict.items():
            lr_values = scheduler.get_last_lr()
            if lr_values:
                metrics[f"optimizer/lr_{name}"] = lr_values[0]
        self._write_scalars(metrics, iteration)

    def log_stats(self, scalar_record: _ScalarDictRecord, iteration: int = 0, group: str = "train") -> None:
        avg_scalar_dict = scalar_record.get_stat()
        metrics = {f"{group}/{name}": val for name, val in avg_scalar_dict.items()}
        self._write_scalars(metrics, iteration)

    def on_training_step_end(
        self,
        model: FastGenModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor | Callable],
        loss_dict: dict[str, torch.Tensor],
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch
        self.loss_dict_record.add(loss_dict)
        if iteration % self.every_n == 0 or iteration == 1:
            self.log_stats(self.loss_dict_record, iteration=iteration, group="train")

    def on_validation_step_end(
        self,
        model: FastGenModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor | Callable],
        loss_dict: dict[str, torch.Tensor],
        step: int = 0,
        iteration: int = 0,
        idx: int = 0,
    ) -> None:
        del model, data_batch, output_batch, step, iteration, idx
        self.val_loss_dict_record.add(loss_dict)

    def on_validation_end(self, model: FastGenModel, iteration: int = 0, idx: int = 0) -> None:
        del model
        self.log_stats(self.val_loss_dict_record, iteration=iteration, group=f"val{idx}")

    def on_app_end(self, model: FastGenModel, iteration: int = 0) -> None:
        del model, iteration
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.jsonl_file is not None:
            self.jsonl_file.close()
            self.jsonl_file = None
