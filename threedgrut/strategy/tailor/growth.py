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
# Coverage-budgeted growth follows the method described in
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Grow the SH model after each scheduled native Adam update."""

import torch

from threedgrut.model.model import MixtureOfGaussians
from threedgrut.strategy.base import BaseStrategy
from threedgrut.utils.misc import quaternion_to_so3


def _growth_targets(initial: int, cap: int, iterations: int) -> dict[int, int]:
    """Map completed updates to quadratic targets, leaving a full interval before consolidation."""
    if iterations < 3:
        raise ValueError("Tailor growth requires at least three iterations")
    if initial < 1 or cap < 1:
        raise ValueError("Tailor growth requires a positive cap and at least one Gaussian")

    interval = max(1, (iterations + 30) // 60)
    events = (4 * iterations // 5) // interval - 1
    start = min(initial, cap)
    delta = cap - start
    slope = 2 * delta / events
    curvature = (delta - slope * events) / events**2
    targets = {i * interval: int(curvature * i**2 + slope * i + start) for i in range(1, events)}
    targets[events * interval] = cap
    return targets


def _parent_weights(stats: torch.Tensor, opacity: torch.Tensor) -> torch.Tensor:
    count, total, squares = stats.unbind(dim=1)
    mean = total / (count + 1)
    variance = (squares / (count + 1) - mean.square()).clamp_min_(0)
    weights = variance * count * opacity.flatten().square()
    # The floor gives a uniform draw when the whole accumulation window is empty.
    return weights.nan_to_num_(posinf=0).clamp_min_(1e-12)


def _sample(weights: torch.Tensor, count: int) -> torch.Tensor:
    """Draw distinct rows using the training RNG."""
    if count == 0:
        return weights.new_empty(0, dtype=torch.long)
    if weights.numel() <= 2**24:
        return torch.multinomial(weights, count, replacement=False)
    # Above multinomial's category limit, Gumbel top-k keeps the draw on the same device.
    uniform = torch.rand_like(weights).clamp_(1e-12, 1 - 1e-7)
    gumbel = -torch.log(-torch.log(uniform))
    return (weights.log() + gumbel).topk(count, sorted=False).indices


class GrowthController(BaseStrategy):
    """Apply growth after Adam. The trainer rebuilds the scene when the callback returns True."""

    def __init__(self, config, model: MixtureOfGaussians, exploration_cap: int):
        super().__init__(config, model)
        self.exploration_cap = exploration_cap
        self.consolidation_update = 4 * config.n_iterations // 5

    @torch.no_grad()
    def init_densification_buffer(self, checkpoint=None):
        if checkpoint is not None:
            raise NotImplementedError("Restoring Tailor growth from a checkpoint is unsupported")
        model = self.model
        self.targets = _growth_targets(model.num_gaussians, self.exploration_cap, self.conf.n_iterations)
        if model.num_gaussians > self.exploration_cap:
            self._keep_rows(torch.arange(self.exploration_cap, device=model.positions.device))
        model.renderer.growth_stats = model.positions.new_zeros((model.num_gaussians, 3))

    def _update_rows(self, transform, transform_state):
        """Keep all Gaussian fields aligned, including before optimizer setup and for frozen fields."""
        model = self.model
        names = ["positions", "rotation", "scale", "density", *model.feature_fields()]

        def update(name, param):
            return torch.nn.Parameter(transform(name, param), requires_grad=param.requires_grad)

        if model.optimizer is not None:
            self._update_param_with_optimizer(update, transform_state, names=names)
            optimized = {group["name"] for group in model.optimizer.param_groups}
            names = [name for name in names if name not in optimized]
        for name in names:
            setattr(model, name, update(name, getattr(model, name)))

    def _keep_rows(self, rows: torch.Tensor):
        self._update_rows(lambda name, param: param[rows], lambda key, moment: moment[rows])

    def _append(self, weights: torch.Tensor, count: int, extent: float):
        model = self.model
        scale = model.get_scale()
        selected = torch.zeros_like(weights, dtype=torch.bool)
        selected[_sample(weights, count)] = True
        small = scale.amax(dim=1) <= 0.001 * extent

        # Repeat both group draws to preserve seeded sampling. Only clones return to source order.
        clone_mask = selected & small
        split_mask = selected & ~small
        n_clones = int(clone_mask.sum().item())
        clones = _sample(weights.masked_fill(~clone_mask, 0), n_clones).sort().values
        splits = _sample(weights.masked_fill(~split_mask, 0), count - n_clones)
        parents = torch.cat((clones, splits))
        if splits.numel():
            std = scale[splits]
            samples = torch.normal(torch.zeros_like(std), std)
            rotation = quaternion_to_so3(model.rotation[splits])
            offsets = torch.bmm(rotation, samples.unsqueeze(-1)).squeeze(-1)

        def append(name, param):
            children = param[parents]
            if splits.numel() and name == "positions":
                children[n_clones:] += offsets
            elif splits.numel() and name == "scale":
                children[n_clones:] = model.scale_activation_inv(std / 1.6)
            return torch.cat((param, children))

        def append_zeros(key, moment):
            return torch.cat((moment, moment.new_zeros((count, *moment.shape[1:]))))

        self._update_rows(append, append_zeros)

    def _survivors(self, weights: torch.Tensor, update: int, extent: float) -> torch.Tensor | None:
        """Return rows to retain in source order, or None when nothing is removed."""
        model = self.model
        eligible = model.get_density().flatten() < 0.005
        # 3DGUT exposes visibility but no projected radius. Use the world-space size test.
        if update > max(1, (self.conf.n_iterations + 5) // 10):
            eligible |= model.get_scale().amax(dim=1) > 0.1 * extent
        budget = int(eligible.sum().item()) // 2
        if not budget:
            return None

        # Draw on CPU across the whole population, then intersect with eligible old rows.
        removal = torch.zeros(model.num_gaussians, dtype=torch.float32, device="cpu")
        removal[: len(weights)] = (weights + 1e-6).reciprocal()
        candidates = _sample(removal, budget).to(eligible.device)
        remove = torch.zeros_like(eligible)
        remove[candidates] = eligible[candidates]
        keep = (~remove).nonzero().flatten()
        return keep if len(keep) < model.num_gaussians else None

    @torch.no_grad()
    def _post_optimizer_step(self, step: int, scene_extent: float, train_dataset, batch=None, writer=None) -> bool:
        update = step + 1
        if update not in self.targets:
            return False

        model = self.model
        weights = _parent_weights(model.renderer.growth_stats, model.get_density())
        # Each parent can contribute at most one child. Start each event from the actual population.
        additions = min(model.num_gaussians, max(0, self.targets[update] - model.num_gaussians))
        if additions:
            self._append(weights, additions, scene_extent)

        if update == max(self.targets):
            model.renderer.growth_stats = None
            return bool(additions)

        keep = self._survivors(weights, update, scene_extent)
        if keep is not None:
            self._keep_rows(keep)
        # Appending starts a fresh window. Pruning alone preserves the survivors' history.
        if additions:
            model.renderer.growth_stats = weights.new_zeros((model.num_gaussians, 3))
        elif keep is not None:
            model.renderer.growth_stats = model.renderer.growth_stats[keep]
        return bool(additions) or keep is not None
