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
# RGB removal scoring follows the method described in
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Score a frozen Gaussian model using its training cameras, without advancing the training loader."""

import math
from typing import TYPE_CHECKING

import torch

from threedgrut.datasets.protocols import Batch

if TYPE_CHECKING:
    from threedgrut.datasets.dataset_colmap import ColmapDataset
    from threedgrut.model.model import MixtureOfGaussians


@torch.no_grad()
def score_training_views(
    model: "MixtureOfGaussians", dataset: "ColmapDataset", weights_by_filename: dict[str, float]
) -> torch.Tensor:
    """Sum the weighted squared RGB changes per Gaussian in training filename order."""
    views = {image.name: i for i, image in enumerate(dataset.cam_extrinsics)}
    if dataset.split != "train" or not views or len(views) != len(dataset.cam_extrinsics):
        raise ValueError("RGB scoring requires a nonempty training split with unique filenames")
    if views.keys() != weights_by_filename.keys():
        raise ValueError("RGB scoring requires one coverage weight per unique training filename")
    if any(not math.isfinite(w) or w < 0 for w in weights_by_filename.values()):
        raise ValueError("Coverage weights must be finite and nonnegative")
    background = getattr(model.background, "background_color_type", None)
    if background not in ("black", "white"):
        raise ValueError("RGB scoring requires a fixed black or white background")
    if model.num_gaussians == 0:
        raise ValueError("RGB scoring requires at least one Gaussian")

    score_view = model.renderer.rgb_removal_scorer(model, white_background=background == "white")
    scores = model.positions.new_zeros(model.num_gaussians, dtype=torch.float64)
    poses = dataset.get_poses()
    for name, index in sorted(views.items()):
        weight = weights_by_filename[name]
        if weight == 0:
            continue
        # Only the loaded rays and pose are needed. Avoid decoding images or sampling a new batch.
        params, origins, directions, camera, _ = dataset.intrinsics[dataset.get_intrinsics_idx(index)]
        if camera != "OpenCVPinholeCameraModelParameters" or params["shutter_type"] != "GLOBAL":
            raise ValueError("RGB scoring requires global-shutter pinhole cameras")
        batch = Batch(
            rays_ori=origins.to(scores.device),
            rays_dir=directions.to(scores.device),
            T_to_world=torch.as_tensor(poses[index]).unsqueeze(0),
            intrinsics_OpenCVPinholeCameraModelParameters=params,
        )
        height, width = directions.shape[1:3]
        scores.add_(score_view(batch), alpha=weight / math.sqrt(width * height))
        del batch
    return scores
