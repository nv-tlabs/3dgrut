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

from types import SimpleNamespace

import numpy as np
import pytest

from threedgrut.strategy.tailor.view_coverage import compute_coverage


def _scene(points, centers, tracks):
    """Supply just the numerical observations, independent of the COLMAP loader."""
    return SimpleNamespace(
        image_names=tuple(f"cam{i}/frame.png" for i in range(len(centers))),
        centers=np.asarray(centers, dtype=np.float64),
        xyz=np.asarray(points, dtype=np.float64),
        point_rows_by_view=tuple(np.asarray(rows, dtype=np.intp) for rows in tracks),
        image_sizes=np.full((len(centers), 2), 100),
        focal_lengths=np.full((len(centers), 2), 100.0),
    )


def test_disconnected_tracks_and_empty_view():
    # Two different tracks at the same position belong to separate components.
    scene = _scene([[1, 0, 0], [1, 0, 0]], np.zeros((3, 3)), [[0], [1], []])
    separate = compute_coverage(scene)
    assert separate.weights_by_filename == {"cam0/frame.png": 1, "cam1/frame.png": 1, "cam2/frame.png": 0}
    assert separate.exploration_cap == 12407

    # A bridging view connects both components and occupies the shared bin only once.
    scene.point_rows_by_view = (np.array([0]), np.array([1]), np.array([1, 0, 1]))
    connected = compute_coverage(scene)
    assert list(connected.weights_by_filename.values()) == [1 / 3] * 3
    assert connected.exploration_cap == 6204


def test_focal_normalized_depth_and_resizing():
    scene = _scene([[1.01, 0, 0], [1.03, 0, 0], [1.05, 0, 0]], np.zeros((2, 3)), [[0, 1], [0, 2]])
    scene.image_sizes = np.array([[100, 25], [700, 175]])
    scene.focal_lengths = np.array([[204, 51], [103, 103]])
    # Equal shares and depths 0.5 and 3.5 give width 0.04. Only the last point has a private bin.
    result = compute_coverage(scene)
    assert list(result.weights_by_filename.values()) == [0.5, 0.75]
    assert result.exploration_cap == 17836

    scene.image_sizes *= 2
    scene.focal_lengths *= 2
    resized = compute_coverage(scene)
    assert resized.weights_by_filename == result.weights_by_filename
    assert resized.exploration_cap == 35671  # Round once, after scaling.


def test_overlap_discounts_repeated_views_when_fitting_the_grid():
    scene = _scene([[1.01, 0, 0], [1.03, 0, 0], [1.05, 0, 0]], np.zeros((3, 3)), [[0, 1, 2], [0], [0]])
    scene.focal_lengths = np.array([[200, 200], [10, 10], [10, 10]])
    # The first view carries over half of the track share, so its scale separates the three points.
    result = compute_coverage(scene)
    assert list(result.weights_by_filename.values()) == pytest.approx([7 / 9, 1 / 3, 1 / 3])
    assert result.exploration_cap == 8961
    scene.point_rows_by_view = (np.array([0, 0, 1, 2, 0]), np.array([0]), np.array([0]))
    assert compute_coverage(scene) == result


def test_six_directions_and_duplicate_views():
    centers = np.vstack((np.eye(3), -np.eye(3)))
    single = compute_coverage(_scene([[0, 0, 0]], centers, [[0]] * 6))
    twice = compute_coverage(_scene([[0, 0, 0]], np.tile(centers, (2, 1)), [[0]] * 12))
    assert list(single.weights_by_filename.values()) == [1.0] * 6
    assert list(twice.weights_by_filename.values()) == [0.5] * 12
    assert single.exploration_cap == twice.exploration_cap == 37222


def test_collinear_cameras_use_the_point_to_complete_the_frame():
    scene = _scene([[0, 0, 0]], [[-1, 0.3, 0], [-1, 0.7, 0], [-1, 1.8, 0]], [[0]] * 3)
    result = compute_coverage(scene)
    assert list(result.weights_by_filename.values()) == [0.5, 0.5, 1.0]


def test_coincident_cameras_use_point_file_order():
    # Row 0 sets the first axis even though it is first observed in the second view.
    points = [[1, 0, 0], [1, 1, 0], [0.79, 0.65, 0], [0.81, 0.65, 0]]
    scene = _scene(points, np.zeros((2, 3)), [[1, 2, 3], [0, 1, 2]])
    scene.focal_lengths.fill(20.3)
    result = compute_coverage(scene)
    assert list(result.weights_by_filename.values()) == [0.5, 2 / 3]


def test_rigid_transform_preserves_coverage_and_inputs():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(20, 3))
    centers = np.array([[0, 1, 2], [1, -1, 1], [3, 2, 1], [-2, 0, -3], [1, 2, 1]], dtype=np.float64)
    tracks = [range(len(points))] * len(centers)
    scene = _scene(points.copy(), centers.copy(), tracks)
    result = compute_coverage(scene)
    np.testing.assert_array_equal(scene.xyz, points)
    np.testing.assert_array_equal(scene.centers, centers)
    assert result.exploration_cap == 19852

    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = _scene(points @ rotation + [2, -4, 1], centers @ rotation + [2, -4, 1], tracks)
    assert compute_coverage(moved) == result


def test_unusable_coverage():
    with pytest.raises(ValueError, match="observations"):
        compute_coverage(_scene([[1, 0, 0]], [[0, 0, 0]], [[]]))
    with pytest.raises(ValueError, match="depth scale"):
        compute_coverage(_scene([[0, 0, 0]], [[0, 0, 0]], [[0]]))


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("image_names", ("view.png", "view.png"), "unique"),
        ("image_sizes", np.array([[0, 80], [60, 80]]), "width and height"),
        ("focal_lengths", np.array([[50, 50], [50, np.nan]]), "focal lengths"),
        ("centers", np.full((2, 3), np.inf), "center"),
        ("point_rows_by_view", (np.array([0]),), "per training view"),
        ("point_rows_by_view", (np.array([0]), np.array([-1])), "point row"),
    ],
)
def test_invalid_training_view(field, value, message):
    scene = _scene([[1, 0, 0]], np.zeros((2, 3)), [[0], [0]])
    setattr(scene, field, value)
    with pytest.raises(ValueError, match=message):
        compute_coverage(scene)
