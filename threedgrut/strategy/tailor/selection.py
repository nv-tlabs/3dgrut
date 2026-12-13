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
# Selection for refinement follows the method described in
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Select Gaussian rows from the frozen teacher's RGB removal scores."""

import math

import torch

_RGB_THRESHOLD = 1.0861312095724554e-5


def validate_threshold_scale(threshold_scale: float) -> None:
    if type(threshold_scale) not in (int, float) or not math.isfinite(threshold_scale) or threshold_scale <= 0:
        raise ValueError("strategy.threshold_scale must be finite and positive")


@torch.no_grad()
def select_rows(scores: torch.Tensor, threshold_scale: float = 1.0) -> tuple[torch.Tensor, bool]:
    """Return row indices in teacher order and whether the top-tenth fallback was needed."""
    validate_threshold_scale(threshold_scale)
    if scores.ndim != 1 or not scores.numel() or scores.is_complex():
        raise ValueError("Expected a nonempty vector of real RGB scores")
    if not (torch.isfinite(scores) & (scores >= 0)).all():
        raise ValueError("RGB scores must be finite and nonnegative")

    rows = torch.where(scores.double() > _RGB_THRESHOLD * threshold_scale)[0]
    if rows.numel():
        return rows, False

    # Stable ranking breaks ties by source index. Restore source order before slicing.
    count = max(1, scores.numel() // 10)
    ranked = torch.argsort(scores, descending=True, stable=True)
    return ranked[:count].sort().values, True
