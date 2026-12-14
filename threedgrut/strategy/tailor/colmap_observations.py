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
# The training-view observations follow the coverage method described in
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Collect the sparse COLMAP observations used for training-view coverage."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from threedgrut.datasets.colmap_gsplat import transform_points
from threedgrut.datasets.dataset_colmap import ColmapDataset
from threedgrut.datasets.protocols import get_dataset_world_transform
from threedgrut.datasets.utils import (
    read_colmap_points3D_binary,
    read_colmap_points3D_text,
)


@dataclass
class TrainingObservations:
    """Views follow dataset order. Each view indexes rows of xyz in point-file order."""

    image_ids: tuple[int, ...]
    image_names: tuple[str, ...]
    centers: np.ndarray
    focal_lengths: np.ndarray  # (fx, fy) in loaded pixels
    image_sizes: np.ndarray  # (width, height) used to generate the rays
    point_ids: np.ndarray
    xyz: np.ndarray
    point_rows_by_view: tuple[np.ndarray, ...]


def _training_point_rows(point_ids, images):
    row_by_id = {point_id: row for row, point_id in enumerate(point_ids.tolist())}
    if len(row_by_id) != len(point_ids):
        raise ValueError("Duplicate point ID in COLMAP points3D.")

    visible = np.zeros(len(point_ids), dtype=bool)
    source_rows = []
    for image in images:
        try:
            observed = {row_by_id[point_id] for point_id in image.point3D_ids if point_id != -1}
        except KeyError as exc:
            raise ValueError(f"COLMAP image {image.name!r} references missing point ID {exc.args[0]}.") from exc
        rows = np.asarray(sorted(observed), dtype=np.intp)
        visible[rows] = True
        source_rows.append(rows)
    if not visible.any():
        raise ValueError("No COLMAP point observations in the training split.")

    # Dropping unobserved points compacts the point table without reordering it.
    compact_row = np.cumsum(visible) - 1
    return visible, tuple(compact_row[rows] for rows in source_rows)


def read_training_observations(dataset: ColmapDataset) -> TrainingObservations:
    """Join the filtered training images to sparse points in the dataset's world frame."""
    if dataset.split != "train":
        raise ValueError("Tailor requires the COLMAP training split.")
    sparse = Path(dataset.path) / "sparse" / "0"
    if (sparse / "points3D.bin").is_file():
        xyz, _, _, point_ids = read_colmap_points3D_binary(sparse / "points3D.bin", return_ids=True)
    elif (sparse / "points3D.txt").is_file():
        xyz, _, _, point_ids = read_colmap_points3D_text(sparse / "points3D.txt", return_ids=True)
    else:
        raise FileNotFoundError(f"Tailor requires points3D.bin or points3D.txt in {sparse}.")

    images = dataset.cam_extrinsics
    visible, rows_by_view = _training_point_rows(point_ids, images)
    xyz = xyz[visible]
    transform = get_dataset_world_transform(dataset)
    if transform is not None:
        xyz = transform_points(transform, xyz)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite COLMAP point coordinates in the training split.")

    cameras = [dataset.intrinsics[image.camera_id][0] for image in images]
    return TrainingObservations(
        image_ids=tuple(image.id for image in images),
        image_names=tuple(image.name for image in images),
        centers=np.asarray(dataset.get_observer_points(), dtype=np.float64),
        focal_lengths=np.asarray([camera["focal_length"] for camera in cameras], dtype=np.float64),
        image_sizes=np.asarray([camera["resolution"] for camera in cameras], dtype=np.int64),
        point_ids=point_ids[visible],
        xyz=xyz,
        point_rows_by_view=rows_by_view,
    )
