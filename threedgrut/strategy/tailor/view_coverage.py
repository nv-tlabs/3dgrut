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
# The coverage budget follows the method described in
#
# TailorGS: Made-to-Measure Density Control for 3D Gaussian Splatting by
# Afif Boudaoud, Jiayi Liu, Alexandru Calotoiu and Torsten Hoefler
# https://arxiv.org/abs/2609.31248
#
# If you use this code in your research, please cite the above work.

"""Estimate the Gaussian exploration cap from training-view coverage on CPU."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

import numpy as np
from scipy.cluster.hierarchy import DisjointSet

if TYPE_CHECKING:
    from .colmap_observations import TrainingObservations

_VOXEL_FACTOR = 0.02
_CAP_COEFFICIENT = 62.03708272768537


@dataclass(frozen=True)
class ViewCoverage:
    exploration_cap: int
    weights_by_filename: dict[str, float]


def _components(tracks: list[np.ndarray], point_count: int) -> Iterator[tuple[list[int], np.ndarray]]:
    """Connect views through a single representative per point, keeping both source orders."""
    groups = DisjointSet()
    owner = np.full(point_count, -1, dtype=np.intp)
    new_points = {}
    for view, rows in enumerate(tracks):
        if not rows.size:
            continue
        groups.add(view)
        previous = owner[rows]
        new_points[view] = rows[previous < 0]
        owner[new_points[view]] = view
        for neighbor in np.unique(previous[previous >= 0]):
            groups.merge(view, int(neighbor))

    for group in groups.subsets():
        views = sorted(group)
        rows = np.concatenate([new_points[i] for i in views])
        # The fallback frame depends on point-file order, even across views.
        rows.sort()
        yield views, rows


def _ordered_axes(centers: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Resolve ambiguous axes in camera then point order, leaving missing directions zero."""
    scale = max(np.linalg.norm(centers, axis=1).max(), np.linalg.norm(points, axis=1).max())
    axes = np.zeros((3, 3))
    rank = 0
    for vector in chain(centers, points):
        residual = vector.copy()
        basis = axes[:, :rank]
        for _ in range(2):  # Reorthogonalize nearly collinear observations.
            residual -= basis @ (basis.T @ residual)
        length = np.linalg.norm(residual)
        if length > 1e-12 * scale:
            axes[:, rank] = residual / length
            rank += 1
            if rank == 3:
                break
    return axes


def _camera_axes(centers: np.ndarray, points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Orient principal axes by the odd moments of the centered camera positions."""
    covariance = centers.T @ (centers * weights[:, None])
    eigenvalues, axes = np.linalg.eigh(covariance)
    trace = np.trace(covariance)
    if len(centers) < 3 or trace <= 0 or np.min(np.diff(eigenvalues)) < 1e-9 * trace:
        return _ordered_axes(centers, points)

    axes = axes[:, ::-1].copy()
    for axis in axes.T:
        projected = centers @ axis
        variance = weights @ (projected * projected)
        moment = weights @ (projected**3)
        if abs(moment) <= 1e-12 * variance**1.5:
            moment = weights @ (projected * np.abs(projected))
            if abs(moment) <= 1e-12 * variance:
                return _ordered_axes(centers, points)
        if moment < 0:
            axis *= -1
    return axes


def _voxel_width(depths: np.ndarray, shares: np.ndarray) -> float:
    """Scale the midpoint of the weighted median interval, including exact half-mass ties."""
    order = np.argsort(depths, kind="stable")
    mass = shares[order].astype(np.longdouble)
    cumulative = np.cumsum(mass / mass.sum())
    left = np.searchsorted(cumulative, 0.5 - 1e-15)
    right = np.searchsorted(cumulative, 0.5 + 1e-15, side="right")
    width = _VOXEL_FACTOR * ((depths[order[left]] + depths[order[right]]) / 2)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Each training component needs a positive finite depth scale.")
    return width


def _bin_weights(
    points: np.ndarray, centers: np.ndarray, width: float, tracks: list[np.ndarray], local_row: np.ndarray
) -> list[float]:
    """Count each view once per occupied voxel and signed dominant ray axis."""
    cells = np.floor(points / width)
    if not np.all(np.abs(cells) < 2**62):
        raise ValueError("Training points exceed the coverage voxel grid.")
    occupied, voxel = np.unique(cells, axis=0, return_inverse=True)
    voxel = voxel.reshape(-1)

    def view_bins():
        for center, track in zip(centers, tracks, strict=True):
            rows = local_row[track]
            rays = points[rows] - center
            axis = np.argmax(np.abs(rays), axis=1)
            positive = rays[np.arange(len(rows)), axis] >= 0
            direction = 2 * axis + positive
            yield np.unique(6 * voxel[rows] + direction)

    # Revisit each view to avoid storing a second copy of all incidences.
    occupancy = np.zeros(6 * len(occupied), dtype=np.int32)
    for bins in view_bins():
        occupancy[bins] += 1
    return [np.mean(1.0 / occupancy[bins]) for bins in view_bins()]


def _training_tracks(observations: "TrainingObservations") -> tuple[list[np.ndarray], np.ndarray]:
    """Count distinct training views per point, preserving the adapter's compact row indices."""
    if len(observations.point_rows_by_view) != len(observations.image_names):
        raise ValueError("Expected one set of point rows per training view.")
    tracks = []
    counts = np.zeros(len(observations.xyz), dtype=np.int32)
    for rows in observations.point_rows_by_view:
        # Reuse the adapter's sorted arrays unless a caller supplied repetitions or a different order.
        if np.any(rows[1:] <= rows[:-1]):
            rows = np.unique(rows)
        if rows.size and (rows[0] < 0 or rows[-1] >= len(counts)):
            raise ValueError("Training observation references a point row outside the sparse cloud.")
        counts[rows] += 1
        tracks.append(rows)
    if not counts.any():
        raise ValueError("Coverage requires training-view point observations.")
    return tracks, counts


def compute_coverage(observations: "TrainingObservations") -> ViewCoverage:
    """Fit a grid per connected component and weight each view by its mean reciprocal bin occupancy.

    Weights are keyed by full training filenames. Views with no observations contribute zero to the cap.
    """
    names = observations.image_names
    if len(set(names)) != len(names):
        raise ValueError("Training image names must be unique.")
    sizes = observations.image_sizes
    if sizes.shape != (len(names), 2) or sizes.dtype.kind not in "iu" or np.any(sizes <= 0):
        raise ValueError("Expected a positive loaded width and height for each training view.")
    focal = np.asarray(observations.focal_lengths, dtype=np.float64)
    if focal.shape != sizes.shape or not np.isfinite(focal).all() or np.any(focal <= 0):
        raise ValueError("Expected two positive finite focal lengths for each training view.")
    area = np.prod(sizes, axis=1, dtype=np.float64)
    normalized_focal = np.sqrt(np.prod(focal, axis=1) / area)

    points = observations.xyz
    centers = observations.centers
    if centers.shape != (len(names), 3) or not np.isfinite(centers).all():
        raise ValueError("Expected a finite 3D center for each training view.")
    tracks, counts = _training_tracks(observations)
    weights = np.zeros(len(names))
    local_row = np.empty(len(points), dtype=np.intp)
    for views, rows in _components(tracks, len(points)):
        view_tracks = [tracks[v] for v in views]
        shares = np.empty(len(views))
        depths = np.empty(len(views))
        for i, track in enumerate(view_tracks):
            view = views[i]
            # Accumulate in source order to preserve half-mass ties in the median.
            shares[i] = np.cumsum(1.0 / counts[track])[-1] / len(track)
            distances = np.linalg.norm(points[track] - centers[view], axis=1)
            depths[i] = np.median(distances / normalized_focal[view])

        width = _voxel_width(depths, shares)
        # Track shares discount repeated views when fitting the grid. Bin occupancy sets the final weights.
        mass = shares / shares.sum()
        origin = mass @ centers[views]
        cameras = centers[views] - origin
        cloud = points[rows] - origin
        axes = _camera_axes(cameras, cloud, mass)
        local_row[rows] = np.arange(len(rows))
        weights[views] = _bin_weights(cloud @ axes, cameras @ axes, width, view_tracks, local_row)

    cap = round(_CAP_COEFFICIENT * math.fsum(weights * np.sqrt(area)))
    return ViewCoverage(cap, dict(zip(names, map(float, weights), strict=True)))
