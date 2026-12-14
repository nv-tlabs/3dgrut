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

"""Check the supported Tailor training path before creating workers or compiling the renderer."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from threedgrut.datasets.dataset_colmap import ColmapDataset

from .colmap_observations import read_training_observations
from .selection import validate_threshold_scale
from .view_coverage import ViewCoverage, compute_coverage


def validate_config(conf: DictConfig) -> None:
    """Reject incompatible Hydra overrides before opening the scene."""
    required = {
        "dataset.type": "colmap",
        "render.method": "3dgut",
        "model.feature_type": "sh",
        "model.density_activation": "sigmoid",
        "model.background.name": "background-color",
        "optimizer.type": "adam",
        "render.particle_feature_half": False,
        "render.feature_output_half": False,
        "render.splat.k_buffer_size": 0,
        "render.splat.global_z_order": True,
        "render.splat.fine_grained_load_balancing": False,
    }
    for name, expected in required.items():
        value = OmegaConf.select(conf, name)
        if value != expected:
            raise ValueError(f"Tailor requires {name}={expected!r}, got {value!r}")
    # The renderer's SH degree sets the row stride. The model clamps larger degrees to match.
    model_degree = conf.model.progressive_training.max_n_features
    render_degree = conf.render.particle_radiance_sph_degree
    if model_degree < render_degree:
        raise ValueError(
            f"Tailor requires model.progressive_training.max_n_features ({model_degree}) to be at least "
            f"render.particle_radiance_sph_degree ({render_degree})"
        )
    if conf.model.background.color not in ("black", "white"):
        raise ValueError("Tailor requires model.background.color=black or white")
    if conf.post_processing.method is not None:
        raise ValueError("Tailor scores renderer RGB directly and requires post_processing.method=null")
    if conf.import_ply.enabled and conf.import_ply.init_global_step != 0:
        raise ValueError("Tailor growth from a PLY requires import_ply.init_global_step=0")
    if type(conf.n_iterations) is not int or conf.n_iterations < 3:
        raise ValueError("Tailor requires n_iterations to be an integer of at least 3")
    validate_threshold_scale(conf.strategy.threshold_scale)


@dataclass(frozen=True)
class TrainingCoverage(ViewCoverage):
    scene_id: str


def prepare_coverage(dataset: ColmapDataset) -> TrainingCoverage:
    """Validate the cameras used for training and compute the budget from their sparse tracks."""
    for camera_id in {image.camera_id for image in dataset.cam_extrinsics}:
        params, _, _, camera, _ = dataset.intrinsics[camera_id]
        if camera != "OpenCVPinholeCameraModelParameters" or params["shutter_type"] != "GLOBAL":
            raise ValueError(f"Tailor requires global-shutter pinhole cameras, check COLMAP camera {camera_id}")
        for key in ("radial_coeffs", "tangential_coeffs", "thin_prism_coeffs"):
            if any(params[key]):
                raise ValueError(f"Tailor requires undistorted images, COLMAP camera {camera_id} has nonzero {key}")

    observations = read_training_observations(dataset)
    coverage = compute_coverage(observations)

    # Identify the ordered reconstruction and loaded cameras. Check image and mask metadata
    # without decoding or reading all training images a second time.
    scene = hashlib.sha256(dataset.get_poses().tobytes())
    scene.update(observations.point_ids.tobytes())
    scene.update(observations.xyz.tobytes())
    for i, image in enumerate(dataset.cam_extrinsics):
        params = dataset.intrinsics[image.camera_id][0]
        scene.update(json.dumps([image.id, image.name, params], sort_keys=True).encode())
        scene.update(observations.point_rows_by_view[i].tobytes())
        for path in (Path(dataset.image_paths[i]), Path(dataset.mask_paths[i])):
            if path.is_file():
                stat = path.stat()
                scene.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return TrainingCoverage(coverage.exploration_cap, coverage.weights_by_filename, scene.hexdigest())
