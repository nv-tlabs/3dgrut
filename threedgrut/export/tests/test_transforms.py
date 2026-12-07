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

from threedgrut.export.transforms import estimate_normalizing_transform


def _poses_with_down(down) -> np.ndarray:
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[:, :3, 1] = down
    poses[:, :3, 3] = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    return poses


@pytest.mark.parametrize(
    "down",
    [
        [0.0, 1.0, 0.0],  # already aligned
        [0.0, -1.0, 0.0],  # exactly anti-parallel
        [1e-7, -1.0, 0.0],  # nearly anti-parallel
        [1e-4, -1.0, 0.0],  # nearly anti-parallel, outside the s < 1e-6 branch
        [2e-3, -1.0, 0.0],  # just outside the anti-parallel branch (1 + c ~ 2e-6)
        [1.0, 0.0, 0.0],
        [0.3, -0.5, 0.8],
    ],
)
def test_normalizing_transform_aligns_down_with_y(down):
    T = estimate_normalizing_transform(_poses_with_down(down))
    R = T[:3, :3]
    d = np.asarray(down) / np.linalg.norm(down)

    np.testing.assert_allclose(R @ d, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
