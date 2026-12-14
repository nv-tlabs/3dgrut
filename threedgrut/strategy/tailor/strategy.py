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

import torch

from threedgrut.datasets.utils import MultiEpochsDataLoader
from threedgrut.model.model import MixtureOfGaussians
from threedgrut.utils.logger import logger

from .checkpoint import SelectionSummary, restore_checkpoint, save_checkpoint
from .config import TrainingCoverage
from .growth import GrowthController
from .rgb_score import score_training_views
from .selection import select_rows, validate_threshold_scale


class _TrainingViews(torch.utils.data.Sampler[int]):
    """Regenerate each shuffled epoch from its seed, independent of worker prefetch."""

    def __init__(self, size: int, seed: int, completed: int):
        self.size = size
        self.seed = seed
        self.epoch, self.offset = divmod(completed, size)

    def __len__(self):
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed((self.seed + self.epoch) % 2**64)
        order = torch.randperm(self.size, generator=generator)
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        yield from order[offset:].tolist()


class TailorStrategy(GrowthController):
    def __init__(self, config, model: MixtureOfGaussians, coverage: TrainingCoverage):
        validate_threshold_scale(config.strategy.threshold_scale)
        super().__init__(config, model, coverage.exploration_cap)
        self.coverage = coverage
        self.completed = 0
        self.view_seed = torch.initial_seed()
        self.teacher_scores: torch.Tensor | None = None
        self.selection: SelectionSummary | None = None
        logger.info(
            "Using Tailor with COLMAP, global-shutter pinholes, 3DGUT, default splat order, "
            "SH, sigmoid density, fixed background and Adam. "
            f"Coverage cap={self.exploration_cap}, consolidation update={self.consolidation_update}, "
            f"threshold_scale={config.strategy.threshold_scale}"
        )

    def make_train_dataloader(self, dataset, kwargs):
        # The sampler may be several batches ahead. Only completed updates count as consumed.
        sampler = _TrainingViews(len(dataset), self.view_seed, self.completed)
        generator = torch.Generator().manual_seed(self.view_seed)
        return MultiEpochsDataLoader(dataset, **dict(kwargs, shuffle=False, sampler=sampler, generator=generator))

    def init_densification_buffer(self, checkpoint=None):
        if checkpoint is None:
            super().init_densification_buffer()
            self.initial_count = self.model.num_gaussians
        else:
            restore_checkpoint(self, checkpoint)

    def get_strategy_parameters(self) -> dict:
        return {"tailor": save_checkpoint(self)}

    @torch.no_grad()
    def _post_optimizer_step(self, step: int, scene_extent: float, train_dataset, batch=None, writer=None) -> bool:
        update = step + 1
        self.completed = update
        if update < self.consolidation_update:
            changed = super()._post_optimizer_step(step, scene_extent, train_dataset, batch, writer)
            if changed:
                # Successive resizes leave cached blocks too small for the next set of parameters and Adam moments.
                torch.cuda.empty_cache()
            return changed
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
