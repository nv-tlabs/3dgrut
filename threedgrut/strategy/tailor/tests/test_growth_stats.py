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

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="3DGUT requires CUDA")


@pytest.fixture
def scene():
    from hydra import compose, initialize_config_dir

    from threedgrut.datasets.protocols import Batch
    from threedgrut.model.model import MixtureOfGaussians

    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[4] / "configs"), version_base=None):
        conf = compose(config_name="apps/colmap_3dgut")
    model = MixtureOfGaussians(conf)

    def parameter(values):
        return torch.nn.Parameter(torch.as_tensor(values, device="cuda", dtype=torch.float32))

    # Two overlapping footprints and one off-screen Gaussian. Use a partial tile.
    model.positions = parameter([[-0.1, 0, 2], [0.1, 0, 2.4], [8, 0, 2]])
    model.rotation = parameter([[1, 0, 0, 0]] * 3)
    model.scale = parameter(torch.full((3, 3), 0.21).log())
    model.density = parameter([[-0.8], [0.6], [0.1]])
    model.features_albedo = parameter([[1, 0, -1], [0, -1, 1], [0, 0, 0]])
    model.features_specular = parameter(torch.zeros(3, model.particle_feature_dim - 3))
    height, width, focal = 12, 13, 14
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    rays = torch.stack((x + 0.5 - width / 2, y + 0.5 - height / 2, torch.full_like(x, focal)), dim=-1)
    directions = torch.nn.functional.normalize(rays, dim=-1).unsqueeze(0).cuda()
    batch = Batch(
        rays_ori=torch.zeros_like(directions),
        rays_dir=directions,
        T_to_world=torch.eye(4).unsqueeze(0).cuda(),
        intrinsics=[focal, focal, width / 2, height / 2],
    )
    return model, batch


def _image_loss(rgb):
    from threedgrut.model.losses import l1_loss, ssim

    target = torch.linspace(0, 1, rgb.numel(), device=rgb.device).reshape_as(rgb)
    return 0.8 * l1_loss(rgb, target) + 0.2 * (1 - ssim(rgb.movedim(-1, 1), target.movedim(-1, 1)))


def _pixel_reference(model, outputs):
    rgb = outputs["pred_features"]
    opacity = outputs["pred_opacity"].flatten()
    # Mask the derivative after the full loss so SSIM neighborhoods and mean reductions stay intact.
    (upstream,) = torch.autograd.grad(_image_loss(rgb), rgb)
    density = model.get_density().detach()
    derivatives, hits = [], []
    for pixel in range(opacity.numel()):
        masked = torch.zeros_like(rgb)
        masked.view(-1, 3)[pixel] = upstream.reshape(-1, 3)[pixel]
        (grad,) = torch.autograd.grad(rgb, model.density, masked, retain_graph=True)
        derivatives.append((grad / (density * (1 - density))).flatten())
        # With unsaturated densities, opacity depends positively on every contributing particle.
        (visibility,) = torch.autograd.grad(opacity[pixel], model.density, retain_graph=True)
        hits.append(visibility.flatten() > 0)
    gradients = torch.stack(derivatives)
    counts = torch.stack(hits).sum(0)
    assert counts[0] > 0 and counts[1] > 0 and counts[2] == 0
    assert outputs["hits_count"].max() == 2
    assert counts.sum() == outputs["hits_count"].sum()
    return counts, gradients.sum(0), gradients.square().sum(0)


def test_growth_stats(scene):
    model, batch = scene
    assert model.renderer.growth_stats is None
    ordinary = model(batch, train=True)
    count, total, squares = _pixel_reference(model, ordinary)
    parameters = (
        model.positions,
        model.rotation,
        model.scale,
        model.density,
        model.features_albedo,
        model.features_specular,
    )
    expected = torch.autograd.grad(_image_loss(ordinary["pred_features"]), parameters)

    stats = torch.zeros(model.num_gaussians, 3, device="cuda")
    model.renderer.growth_stats = stats
    collected = model(batch, train=True)
    actual = torch.autograd.grad(_image_loss(collected["pred_features"]), parameters)
    for key, value in ordinary.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(collected[key], value, atol=0, rtol=0)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(stats[:, 0], count.float(), atol=0, rtol=0)
    torch.testing.assert_close(stats[:, 1], total, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(stats[:, 2], squares, atol=1e-10, rtol=1e-5)

    # A zero loss still counts hits. Evaluation must leave the accumulator untouched.
    before = stats.clone()
    for train in (False, True):
        rgb = model(batch, train=train)["pred_features"]
        torch.autograd.grad(rgb, model.density, torch.zeros_like(rgb))
        if train:
            before[:, 0] *= 2
        torch.testing.assert_close(stats, before, atol=0, rtol=0)


@pytest.mark.parametrize("previous_view", [False, True])
def test_empty_projection_backward(scene, previous_view):
    model, batch = scene
    if previous_view:
        assert model(batch)["hits_count"].any()

    # Move the camera past every Gaussian, with or without an existing tile list.
    batch.T_to_world[0, 2, 3] = 4.0
    stats = torch.ones_like(model.positions)
    model.renderer.growth_stats = stats
    empty = model(batch, train=True)
    assert not empty["hits_count"].any()
    empty["pred_features"].sum().backward()
    assert all(not param.grad.any() for param in model.parameters())
    assert (stats == 1).all()

    batch.T_to_world[0, 2, 3] = 0.0
    model(batch, train=True)["pred_features"].sum().backward()
    assert model.density.grad.any()


def test_backward_without_forward_context(scene, monkeypatch):
    from threedgut_tracer import Tracer

    model, batch = scene
    model.renderer.growth_stats = torch.zeros_like(model.positions)
    # Route backward to a fresh renderer that has no saved forward context.
    fresh = Tracer(model.conf).tracer_wrapper
    monkeypatch.setattr(type(fresh), "trace_bwd", fresh.trace_bwd)
    loss = model(batch, train=True)["pred_features"].sum()
    with pytest.raises(RuntimeError, match="3DGUT backward failed"):
        loss.backward()


def test_stale_particle_count(scene):
    model, batch = scene
    model.renderer.growth_stats = torch.zeros(model.num_gaussians - 1, 3, device="cuda")
    with pytest.raises(RuntimeError, match="growth_stats"):
        model(batch, train=True)["pred_features"].sum().backward()
