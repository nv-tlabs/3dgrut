# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Grow to the coverage budget, score once and refine the surviving Gaussians."""

from dataclasses import dataclass

import torch

from threedgrut.model.model import MixtureOfGaussians
from threedgrut.utils.logger import logger

from .growth import GrowthController
from .rgb_score import score_training_views
from .selection import select_rows, validate_threshold_scale
from .view_coverage import ViewCoverage


@dataclass(frozen=True)
class SelectionSummary:
    teacher_count: int
    retained_count: int
    used_fallback: bool


class TailorStrategy(GrowthController):
    def __init__(self, config, model: MixtureOfGaussians, coverage: ViewCoverage):
        validate_threshold_scale(config.strategy.threshold_scale)
        super().__init__(config, model, coverage.exploration_cap)
        self.coverage = coverage
        self.teacher_scores: torch.Tensor | None = None
        self.selection: SelectionSummary | None = None
        logger.info(
            "Using Tailor with COLMAP, global-shutter pinholes, 3DGUT, default splat order, "
            "SH, sigmoid density, fixed background and Adam. "
            f"Coverage cap={self.exploration_cap}, consolidation update={self.consolidation_update}, "
            f"threshold_scale={config.strategy.threshold_scale}"
        )

    @torch.no_grad()
    def _post_optimizer_step(self, step: int, scene_extent: float, train_dataset, batch=None, writer=None) -> bool:
        update = step + 1
        if update < self.consolidation_update:
            return super()._post_optimizer_step(step, scene_extent, train_dataset, batch, writer)
        if update == self.consolidation_update and self.teacher_scores is None and self.selection is None:
            scores = score_training_views(self.model, train_dataset, self.coverage.weights_by_filename)
            self._prepare_selection(scores)
        return False

    def _prepare_selection(self, scores: torch.Tensor) -> None:
        """Keep the scored teacher intact through the boundary checkpoint and any validation."""
        teacher_count = self.model.num_gaussians
        if scores.shape != (teacher_count,) or scores.device != self.model.positions.device:
            raise ValueError("Expected one RGB score per teacher Gaussian on the model device")
        rows, used_fallback = select_rows(scores, self.conf.strategy.threshold_scale)
        self.teacher_scores = scores

        @torch.no_grad()
        def select_before_training(model, args, kwargs):
            # MixtureOfGaussians.forward takes an explicit train flag, independent of model.training.
            train = kwargs.get("train", args[1] if len(args) > 1 else False)
            if not train or self._suspended:
                return
            if model.num_gaussians != teacher_count:
                raise RuntimeError("The teacher population changed after RGB scoring")
            if len(rows) < teacher_count:
                self._keep_rows(rows)
                model.build_acc(rebuild=True)
            self.selection = SelectionSummary(teacher_count, len(rows), used_fallback)
            self.teacher_scores = None
            handle.remove()
            logger.info(f"Tailor selection teacher={teacher_count}, retained={len(rows)}, fallback={used_fallback}")

        handle = self.model.register_forward_pre_hook(select_before_training, with_kwargs=True)
