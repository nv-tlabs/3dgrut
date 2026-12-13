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

"""Persist only Tailor state alongside the trainer's model and Adam checkpoint."""

import hashlib
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch

from .growth import _growth_targets

if TYPE_CHECKING:
    from .strategy import TailorStrategy

_VERSION = 1


@dataclass(frozen=True)
class SelectionSummary:
    teacher_count: int
    retained_count: int
    used_fallback: bool


def _phase(completed: int, boundary: int) -> str:
    if completed < boundary:
        return "growth"
    if completed == boundary:
        return "selection"
    return "refinement"


def _row_digest(model, stats, scores) -> str:
    """Bind the row-aligned buffers to their exact ordered Gaussian parameters at checkpoint time."""
    digest = hashlib.sha256()
    for tensor in (
        model.positions,
        model.rotation,
        model.scale,
        model.density,
        model.features_albedo,
        model.features_specular,
        stats,
        scores,
    ):
        if tensor is not None:
            digest.update(tensor.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def save_checkpoint(strategy: "TailorStrategy") -> dict:
    model = strategy.model
    stats = model.renderer.growth_stats
    scores = strategy.teacher_scores
    device = model.positions.device
    return {
        "version": _VERSION,
        "phase": _phase(strategy.completed, strategy.consolidation_update),
        "completed": strategy.completed,
        "initial_count": strategy.initial_count,
        "next_event": next((i for i in strategy.targets if i > strategy.completed), None),
        "cap": strategy.exploration_cap,
        "weights": strategy.coverage.weights_by_filename,
        "scene_id": strategy.coverage.scene_id,
        "view_seed": strategy.view_seed,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "active_sh": model.n_active_features,
        "rows": model.num_gaussians,
        "row_digest": _row_digest(model, stats, scores),
        "growth_stats": stats,
        "teacher_scores": scores,
        "selection": asdict(strategy.selection) if strategy.selection else None,
    }


def _validate_training(strategy, checkpoint, state):
    saved = checkpoint["config"]
    conf = strategy.conf
    for key in ("n_iterations", "dataset", "model", "render", "optimizer", "scheduler", "loss", "val_frequency"):
        if saved[key] != conf[key]:
            raise ValueError(f"Tailor checkpoint has incompatible {key}")
    if state["scene_id"] != strategy.coverage.scene_id:
        raise ValueError("Tailor checkpoint does not match the training scene or view order")
    if state["cap"] != strategy.exploration_cap or state["weights"] != strategy.coverage.weights_by_filename:
        raise ValueError("Tailor checkpoint has different coverage weights or cap")

    completed = state["completed"]
    if type(completed) is not int or not 0 <= completed <= conf.n_iterations or completed != checkpoint["global_step"]:
        raise ValueError("Tailor checkpoint has an invalid completed update or global_step")
    if state["phase"] != _phase(completed, strategy.consolidation_update):
        raise ValueError("Tailor checkpoint phase does not match the completed update")
    if not 0 < state["initial_count"] <= state["cap"]:
        raise ValueError("Tailor checkpoint has an invalid initial count")
    if type(state["view_seed"]) is not int or not 0 <= state["view_seed"] < 2**64:
        raise ValueError("Tailor checkpoint has an invalid view seed")
    if state["phase"] != "selection" and saved.strategy.threshold_scale != conf.strategy.threshold_scale:
        raise ValueError("Change strategy.threshold_scale only when resuming a scored Tailor teacher")


def _validate_rows(model, state):
    n = model.num_gaussians
    if n != state["rows"] or not 0 < n <= state["cap"]:
        raise ValueError("Tailor checkpoint has an invalid Gaussian count")
    if state["active_sh"] != model.n_active_features:
        raise ValueError("Tailor checkpoint has a different active SH degree")
    for group in model.optimizer.param_groups:
        (param,) = group["params"]
        moments = model.optimizer.state.get(param)
        if state["completed"] and (not moments or int(moments["step"]) != state["completed"]):
            raise ValueError(f"Tailor checkpoint has an inconsistent Adam step for {group['name']}")
        if moments and any(moments[key].shape != param.shape for key in ("exp_avg", "exp_avg_sq")):
            raise ValueError(f"Tailor checkpoint has inconsistent Adam rows for {group['name']}")

    stats, scores = state["growth_stats"], state["teacher_scores"]
    if state["next_event"] is not None:
        if stats is None or stats.shape != (n, 3) or stats.dtype != torch.float32:
            raise ValueError("Expected Tailor growth_stats with one row per Gaussian")
    elif stats is not None:
        raise ValueError("Unexpected Tailor growth_stats after the last growth event")
    if state["phase"] == "selection":
        if scores is None or scores.shape != (n,) or scores.dtype != torch.float64:
            raise ValueError("Expected one Tailor teacher score per Gaussian")
    elif scores is not None:
        raise ValueError("Unexpected Tailor scores outside the selection phase")
    if (state["selection"] is not None) != (state["phase"] == "refinement"):
        raise ValueError("Tailor checkpoint selection summary does not match its phase")
    if state["row_digest"] != _row_digest(model, stats, scores):
        raise ValueError("Tailor checkpoint Gaussian parameters or row order changed")


def restore_checkpoint(strategy: "TailorStrategy", checkpoint: dict) -> None:
    """Restore after the native model and optimizer, before creating the training iterator."""
    state = checkpoint.get("tailor")
    if not isinstance(state, dict) or state.get("version") != _VERSION:
        raise ValueError("Expected a supported Tailor checkpoint for resume")
    _validate_training(strategy, checkpoint, state)
    completed = state["completed"]
    targets = _growth_targets(state["initial_count"], strategy.exploration_cap, strategy.conf.n_iterations)
    if state["next_event"] != next((i for i in targets if i > completed), None):
        raise ValueError("Tailor checkpoint growth cursor does not match the completed update")
    model = strategy.model
    _validate_rows(model, state)

    strategy.completed = completed
    strategy.initial_count = state["initial_count"]
    strategy.targets = targets
    strategy.view_seed = state["view_seed"]
    model.renderer.growth_stats = state["growth_stats"]
    if state["phase"] == "selection":
        strategy._prepare_selection(state["teacher_scores"])
    elif state["phase"] == "refinement":
        summary = SelectionSummary(**state["selection"])
        if not model.num_gaussians == summary.retained_count <= summary.teacher_count <= strategy.exploration_cap:
            raise ValueError("Tailor checkpoint retained count does not match the model")
        strategy.selection = summary

    torch.set_rng_state(state["cpu_rng"])
    if model.positions.is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"], model.positions.device)
