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

import math

import pytest
import torch

from threedgrut.strategy.tailor.selection import select_rows


def test_strict_threshold_and_single_survivor():
    threshold = 1.0861312095724554e-5
    scores = torch.zeros(30, dtype=torch.float64)
    scores[1] = threshold
    scores[17] = math.nextafter(threshold, math.inf)
    rows, fallback = select_rows(scores)
    assert rows.tolist() == [17] and not fallback

    scores[8] = 2 * threshold
    scores[23] = 3 * threshold
    rows, fallback = select_rows(scores, threshold_scale=2)
    assert rows.tolist() == [23] and not fallback


def test_fallback_breaks_ties_then_restores_teacher_order():
    scores = torch.zeros(29)
    scores[[4, 9]] = 1e-6
    scores[22] = 2e-6
    rows, fallback = select_rows(scores)
    assert rows.tolist() == [4, 22] and fallback


@pytest.mark.parametrize("size,expected", [(1, 1), (9, 1), (19, 1), (30, 3)])
def test_zero_scores(size, expected):
    rows, fallback = select_rows(torch.zeros(size))
    assert rows.tolist() == list(range(expected)) and fallback


@pytest.mark.parametrize("scale", [0, -1, math.inf, math.nan])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="threshold_scale"):
        select_rows(torch.ones(1), scale)


@pytest.mark.parametrize("scores", [[], [[1]], [1j], [-1], [math.inf], [math.nan]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError, match="RGB scores"):
        select_rows(torch.tensor(scores))
