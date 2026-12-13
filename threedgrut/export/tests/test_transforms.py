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

"""Tests for estimate_normalizing_transform (down-axis alignment)."""

import numpy as np
import pytest

pytest.importorskip("pxr", reason="usd-core (pxr) is only available on linux x86_64")

from threedgrut.export.transforms import estimate_normalizing_transform


def _poses_with_down(down, dtype=np.float64) -> np.ndarray:
    poses = np.tile(np.eye(4, dtype=dtype), (2, 1, 1))
    poses[:, :3, 1] = down
    poses[:, :3, 3] = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    return poses


def _down_tilted(tilt: float, toward: int, dtype=np.float64) -> np.ndarray:
    """Unit down vector tilted by ``tilt`` radians from -Y toward axis ``toward``."""
    down = np.zeros(3, dtype=dtype)
    down[1] = -np.cos(tilt)
    down[toward] = np.sin(tilt)
    return down


def _assert_rotation(T) -> None:
    R = T[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "down",
    [
        [0.0, 1.0, 0.0],  # already aligned
        [0.0, -1.0, 0.0],  # exactly anti-parallel
        [1e-7, -1.0, 0.0],  # nearly anti-parallel
        [1e-4, -1.0, 0.0],  # nearly anti-parallel
        [2e-3, -1.0, 0.0],  # nearly anti-parallel
        [1.0, 0.0, 0.0],
        [0.3, -0.5, 0.8],
    ],
)
def test_normalizing_transform_aligns_down_with_y(down):
    T = estimate_normalizing_transform(_poses_with_down(down))
    R = T[:3, :3]
    d = np.asarray(down) / np.linalg.norm(down)

    np.testing.assert_allclose(R @ d, [0.0, 1.0, 0.0], atol=1e-6)
    _assert_rotation(T)


@pytest.mark.parametrize("tilt", [0.0015, 0.002, 0.01])
def test_float32_poses_close_to_antiparallel_keep_unit_scale(tilt):
    """Regression: float32 poses near -Y must not shrink the exported geometry.

    COLMAP and NeRF poses are float32. A formulation dividing by 1 + cos(theta) loses
    precision to cancellation for these poses (det ~ 0.97 at tilt 0.0015).
    """
    down = _down_tilted(tilt, toward=0, dtype=np.float32)
    T = estimate_normalizing_transform(_poses_with_down(down, dtype=np.float32))
    R = T[:3, :3]

    np.testing.assert_allclose(R @ down, [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.svd(R)[1], np.ones(3), atol=1e-5)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("toward", [0, 2])
def test_heading_is_continuous_close_to_antiparallel(toward):
    """Perturbing a near-anti-parallel pose by 2e-8 rad must not flip the scene heading."""
    tilt = np.sqrt(2e-6)  # 1 + cos(theta) ~ 1e-6, the cutoff used by the previous fix
    R_a = estimate_normalizing_transform(_poses_with_down(_down_tilted(tilt - 1e-8, toward)))[:3, :3]
    R_b = estimate_normalizing_transform(_poses_with_down(_down_tilted(tilt + 1e-8, toward)))[:3, :3]

    np.testing.assert_allclose(R_a, R_b, atol=1e-6)
    assert np.linalg.det(R_a) == pytest.approx(1.0, abs=1e-9)
