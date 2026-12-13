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

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from threedgrut.datasets.protocols import Batch
from threedgrut.strategy.tailor.rgb_score import score_training_views


def _dataset(names):
    return SimpleNamespace(
        split="train",
        cam_extrinsics=[SimpleNamespace(name=name) for name in names],
        get_poses=lambda: torch.eye(4).repeat(len(names), 1, 1),
        get_intrinsics_idx=lambda i: i,
        intrinsics={},
    )


def test_weighted_views():
    dataset = _dataset(["b/frame.png", "a/frame.png", "unused.png"])
    for index, width in enumerate([8, 2]):
        rays = torch.zeros(1, 2, width, 3)
        dataset.intrinsics[index] = ({"shutter_type": "GLOBAL"}, rays, rays, "OpenCVPinholeCameraModelParameters", None)
    widths = []

    def score_view(batch):
        widths.append(batch.rays_dir.shape[2])
        return torch.tensor([1, widths[-1]], dtype=torch.float64)

    model = SimpleNamespace(
        num_gaussians=2,
        positions=torch.zeros(2, 3),
        background=SimpleNamespace(background_color_type="black"),
        renderer=SimpleNamespace(rgb_removal_scorer=lambda model, white_background: score_view),
    )
    weights = {"b/frame.png": 0.25, "a/frame.png": 0.5, "unused.png": 0}
    scores = score_training_views(model, dataset, weights)
    assert widths == [2, 8]
    torch.testing.assert_close(scores, torch.tensor([0.3125, 1.0], dtype=torch.float64))


@pytest.mark.parametrize("weights", [{}, {"image": -1}, {"image": float("nan")}, {"other": 1}])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        score_training_views(None, _dataset(["image"]), weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="3DGUT requires CUDA")
@pytest.mark.parametrize("background,deep", [("black", False), ("white", False), ("black", True)])
@torch.no_grad()
def test_scores_against_removing_each_row(background, deep):
    from hydra import compose, initialize_config_dir

    from threedgrut.model.model import MixtureOfGaussians
    from threedgrut.utils.render import apply_background

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[4] / "configs"), version_base=None):
        conf = compose(config_name="apps/colmap_3dgut", overrides=[f"model.background.color={background}"])
    model = MixtureOfGaussians(conf)
    model.n_active_features = 0
    rays = torch.tensor([[[[0.0, 0, 1]]]], device="cuda")
    batch = Batch(
        rays_ori=torch.zeros_like(rays),
        rays_dir=rays,
        T_to_world=torch.eye(4)[None],
        intrinsics=[12, 12, 0.5, 0.5],
    )

    if deep:
        # Opposing channel changes across more than a warp of accepted hits.
        alpha = [0.04] * 34
        colors = [[1.0, 0, 0], [0, 1, 0]] * 17
    else:
        # The first three layers terminate the full ray. Omitting one reveals different colors behind it.
        alpha = [0.988, 0.98, 0.65, 0.95, 0.5, 0.75, 0.9]
        colors = [[0.2, 0.4, 0.6]] * 3 + [[1, 0, 1], [0, 1, 1], [0, 0, 1], [1, 0, 0]]
    n = len(alpha)
    fields = {
        "positions": torch.tensor([[0, 0, 2 + i * 0.1] for i in range(n)]),
        "density": torch.tensor(alpha).logit()[:, None],
        "rotation": torch.tensor([[1.0, 0, 0, 0]] * n),
        "scale": torch.full((n, 3), 0.22).log(),
        "features_albedo": (torch.tensor(colors) - 0.5) / 0.28209479177387814,
        "features_specular": torch.zeros(n, model.particle_feature_dim - 3),
    }

    def render(rows):
        for name, values in fields.items():
            setattr(model, name, torch.nn.Parameter(values[rows].cuda()))
        model.build_acc(rebuild=True)
        outputs = apply_background(model.background, model(batch), batch)
        return outputs["pred_features"].double()

    indices = torch.arange(n)
    full = render(indices)
    score = model.renderer.rgb_removal_scorer(model, white_background=background == "white")
    actual = score(batch)
    expected = torch.stack([(full - render(indices != i)).square().sum() for i in indices])
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-9)
    if deep:
        assert (actual[32:] > 0).all()
    else:
        assert actual[3:].count_nonzero() == 0
        assert (actual[:2] > 1e-5).all()
