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

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from threedgrut.model.model import MixtureOfGaussians
from threedgrut.strategy.tailor.config import TrainingCoverage
from threedgrut.strategy.tailor.growth import (
    GrowthController,
    _growth_targets,
    _parent_weights,
    _sample,
)
from threedgrut.strategy.tailor.strategy import SelectionSummary, TailorStrategy


@pytest.fixture
def model(monkeypatch):
    # Use the native SH fields and optimizer on CPU. The renderer only supplies the stats buffer here.
    monkeypatch.setattr("threedgut_tracer.Tracer", lambda conf: SimpleNamespace(growth_stats=None))
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[4] / "configs"), version_base=None):
        conf = compose(
            config_name="apps/colmap_3dgut", overrides=["strategy=tailor", "model.background.name=skip-background"]
        )
    model = MixtureOfGaussians(conf, scene_extent=1000)
    model.positions = torch.nn.Parameter(torch.arange(18, dtype=torch.float32).reshape(6, 3))
    model.rotation = torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 1]] * 6))
    model.scale = torch.nn.Parameter(torch.tensor([[1.0, 1, 1], [2.0, 3, 4]] * 3).log())
    model.density = torch.nn.Parameter(torch.zeros(6, 1))
    model.features_albedo = torch.nn.Parameter(model.positions.detach().clone())
    model.features_specular = torch.nn.Parameter(torch.ones(6, model.particle_feature_dim - 3))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4114)
        yield model


def _start(model, cap, iterations):
    model.conf.n_iterations = iterations
    growth = GrowthController(model.conf, model, cap)
    growth.init_densification_buffer()
    return growth


def _step(model):
    for param in model.parameters():
        param.grad = torch.arange(1, param.numel() + 1, dtype=param.dtype).reshape_as(param)
    model.optimizer.step()
    model.optimizer.zero_grad()


def test_growth_schedule():
    targets = _growth_targets(10, 1010, 30000)
    assert list(targets) == list(range(500, 24000, 500))
    assert list(targets.values()) == [int(10 + 1000 * (2 * i / 47 - (i / 47) ** 2)) for i in range(1, 48)]
    for iterations in (3, 17, 91, 999):
        targets = _growth_targets(10, 30, iterations)
        assert 0 < min(targets) <= max(targets) < 4 * iterations // 5
        assert targets[max(targets)] == 30
    for args in ((1, 1, 2), (0, 1, 3), (1, 0, 3)):
        with pytest.raises(ValueError):
            _growth_targets(*args)


def test_parent_probabilities():
    stats = torch.tensor([[2, 3, 5], [1, -2, 4], [0, 0, 0], [1, 3, 1]], dtype=torch.float32)
    opacity = torch.tensor([[0.75], [0.5], [0.5], [1.0]])
    weights = _parent_weights(stats, opacity)
    expected = torch.tensor([0.75, 0.25, 1e-12, 1e-12])
    torch.testing.assert_close(weights / weights.sum(), expected, atol=1e-15, rtol=1e-6)
    assert _sample(weights, 0).shape == (0,)
    assert (_parent_weights(torch.zeros_like(stats), opacity) == 1e-12).all()
    assert (_parent_weights(torch.full_like(stats, torch.nan), opacity) == 1e-12).all()


@pytest.mark.parametrize("with_optimizer", [False, True])
def test_initial_cap(model, with_optimizer):
    if with_optimizer:
        model.setup_optimizer()
        _step(model)
    original = dict(model.named_parameters())
    growth = _start(model, 4, 30000)
    assert growth.consolidation_update == 24000
    assert model.renderer.growth_stats.shape == (4, 3)
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name][:4])
        if with_optimizer:
            assert original[name] not in model.optimizer.state
            assert model.optimizer.state[param]["exp_avg"].shape == param.shape
    if not with_optimizer:
        model.setup_optimizer()
    _step(model)


def test_seeded_clones_and_splits(model):
    growth = _start(model, 11, 3)
    model.setup_optimizer()
    stats = model.renderer.growth_stats
    stats[:, 0] = 1
    stats[:, 1] = torch.arange(1, 7)
    stats[:, 2] = stats[:, 1].square()
    # Replay the three draws independently. Even rows are clones, odd rows are splits.
    rng = torch.Generator().manual_seed(4114)
    weights = torch.arange(1, 7, dtype=torch.float32).square() / 16
    selected = torch.multinomial(weights, 5, generator=rng)
    clones = selected[selected % 2 == 0].sort().values
    splits = selected[selected % 2 == 1]
    torch.multinomial(weights * torch.isin(torch.arange(6), clones), len(clones), generator=rng)
    splits = torch.multinomial(weights * torch.isin(torch.arange(6), splits), len(splits), generator=rng)
    parents = torch.cat((clones, splits))
    # The non-unit quaternion rotates a local offset by 90 degrees about z.
    x, y, z = torch.randn(len(splits), 3, generator=rng).unbind(1)
    offsets = torch.stack((-3 * y, 2 * x, 4 * z), dim=1)
    original = dict(model.named_parameters())
    assert not growth.post_backward(0, 1000, None)
    assert growth.post_optimizer_step(0, 1000, None)
    for name, param in model.named_parameters():
        assert torch.equal(param[:6], original[name])
        if name not in ("scale", "positions"):
            assert torch.equal(param[6:], original[name][parents])
    first_split = 6 + len(clones)
    assert torch.equal(model.positions[6:first_split], model.positions[clones])
    assert torch.equal(model.scale[6:first_split], model.scale[clones])
    torch.testing.assert_close(model.positions[first_split:], model.positions[splits] + offsets)
    torch.testing.assert_close(model.get_scale()[first_split:], model.get_scale()[splits] / 1.6)
    assert model.renderer.growth_stats is None
    assert not growth.post_optimizer_step(1, 1000, None)


def test_prune_regrow_and_continue_adam(model):
    model.setup_optimizer()
    _step(model)
    growth = _start(model, 6, 4)
    with torch.no_grad():
        model.density.fill_(-10)
    stats = model.renderer.growth_stats
    stats[:, 0] = torch.arange(1, 7)
    original = dict(model.named_parameters())
    moments = {name: model.optimizer.state[p].copy() for name, p in original.items()}
    # Already at the target. Pruning alone keeps the surviving accumulation history.
    assert growth.post_optimizer_step(0, 1000, None)
    rows = model.renderer.growth_stats[:, 0].long() - 1
    assert len(rows) == 3 and torch.all(rows.diff() > 0)
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name][rows])
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(model.optimizer.state[param][key], moments[name][key][rows])

    # The last event replenishes the shortfall and skips pruning even at very low density.
    _step(model)
    original = dict(model.named_parameters())
    moments = {name: model.optimizer.state[p].copy() for name, p in original.items()}
    assert growth.post_optimizer_step(1, 1000, None)
    assert model.num_gaussians == 6
    for name, param in model.named_parameters():
        assert torch.equal(param[:3], original[name])
        state = model.optimizer.state[param]
        assert state["step"] == 2
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key][:3], moments[name][key])
            assert state[key][3:].count_nonzero() == 0
    _step(model)
    for param in model.parameters():
        assert model.optimizer.state[param]["step"] == 3
        assert model.optimizer.state[param]["exp_avg"][3:].count_nonzero() > 0


def test_short_horizon_limits_growth_to_one_child_per_parent(model):
    growth = _start(model, 100, 3)
    assert growth.targets == {1: 100}
    assert growth.post_optimizer_step(0, 1000, None)
    assert model.num_gaussians == 12


def test_size_pruning_starts_after_first_tenth(model):
    growth = _start(model, 6, 60)
    stats = model.renderer.growth_stats
    # A scene extent of 5 makes every row oversized. At update 6 this is still a no-op.
    assert not growth.post_optimizer_step(5, 5, None)
    assert model.renderer.growth_stats is stats
    assert growth.post_optimizer_step(6, 5, None)
    assert model.num_gaussians == 3
    assert growth.post_optimizer_step(7, 1000, None)
    assert model.renderer.growth_stats.shape == (6, 3)
    assert model.renderer.growth_stats.count_nonzero() == 0


def test_release_cache_only_after_resize(model, monkeypatch):
    # The first growth target stays at six rows. The second adds one.
    model.conf.n_iterations = 4
    coverage = TrainingCoverage(7, {"frame.png": 1.0}, "scene")
    strategy = TailorStrategy(model.conf, model, coverage)
    strategy.init_densification_buffer()
    releases = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: releases.append(model.num_gaussians))

    assert not strategy.post_optimizer_step(0, model.scene_extent, None)
    assert strategy.post_optimizer_step(1, model.scene_extent, None)
    assert releases == [7]


def test_invalid_scale_fails_before_growth(model):
    config = SimpleNamespace(n_iterations=10, strategy=SimpleNamespace(threshold_scale=0))
    with pytest.raises(ValueError, match="threshold_scale"):
        TailorStrategy(config, model, TrainingCoverage(4, {"frame.png": 1.0}, "scene"))
    assert model.num_gaussians == 6 and model.renderer.growth_stats is None


@pytest.mark.parametrize(
    "scores,rows,fallback",
    [
        ([0, 4e-5, 0, 1.5e-5, 3e-5, 0], [1, 4], False),
        ([0] * 6, [0], True),
        ([1] * 6, list(range(6)), False),
    ],
)
def test_select_once_and_refine(model, monkeypatch, scores, rows, fallback):
    config = SimpleNamespace(n_iterations=10, strategy=SimpleNamespace(threshold_scale=2.0))
    coverage = TrainingCoverage(6, {"frame.png": 1.0}, "scene")
    strategy = TailorStrategy(config, model, coverage)
    strategy.init_densification_buffer()
    model.setup_optimizer()
    events = []

    def score(teacher, dataset, weights):
        assert weights == coverage.weights_by_filename
        assert teacher.optimizer.state[teacher.positions]["step"] == 8
        assert not torch.is_grad_enabled()
        events.append("score")
        return torch.tensor(scores)

    monkeypatch.setattr("threedgrut.strategy.tailor.strategy.score_training_views", score)
    model.renderer.build_acc = lambda model, rebuild: events.append(("rebuild", model.num_gaussians))
    model.renderer.render = lambda model, *args: model.num_gaussians
    for step in range(8):
        assert model(None, train=True) == 6
        _step(model)
        assert not strategy.post_optimizer_step(step, model.scene_extent, None)

    # The scored teacher stays intact through validation, until the next training forward.
    assert strategy.teacher_scores is not None and strategy.selection is None
    assert model.renderer.growth_stats is None
    assert model(None, train=False) == 6
    assert events == ["score"]
    original = dict(model.named_parameters())
    moments = {name: model.optimizer.state[p].copy() for name, p in original.items()}

    assert model(None, train=True) == len(rows)
    assert strategy.teacher_scores is None
    assert strategy.selection == SelectionSummary(6, len(rows), fallback)
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name][rows])
        if len(rows) == 6:
            assert param is original[name]
        state = model.optimizer.state[param]
        assert state["step"] == 8
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key], moments[name][key][rows])

    for step in range(8, 10):
        _step(model)
        assert not strategy.post_optimizer_step(step, model.scene_extent, None)
        assert model(None, train=True) == len(rows)
    assert model.optimizer.state[model.positions]["step"] == 10
    assert events == (["score", ("rebuild", len(rows))] if len(rows) < 6 else ["score"])


def _snapshot(strategy):
    return deepcopy(
        {
            **strategy.model.get_model_parameters(),
            **strategy.get_strategy_parameters(),
            "global_step": strategy.completed,
        }
    )


def _resume(model, coverage, snapshot):
    resumed = MixtureOfGaussians(model.conf, scene_extent=model.scene_extent)
    resumed.init_from_checkpoint(snapshot)
    strategy = TailorStrategy(model.conf, resumed, coverage)
    strategy.init_densification_buffer(snapshot)
    return strategy


def test_resume_mid_growth(model):
    model.conf.n_iterations = 120  # First growth event after two updates.
    coverage = TrainingCoverage(90, {"frame.png": 1.0}, "scene")
    strategy = TailorStrategy(model.conf, model, coverage)
    strategy.init_densification_buffer()
    model.setup_optimizer()
    model.renderer.growth_stats[:, 0] = 1
    model.renderer.growth_stats[:, 2] = torch.arange(1, 7)
    _step(model)
    strategy.post_optimizer_step(0, model.scene_extent, None)
    snapshot = _snapshot(strategy)
    assert snapshot["tailor"]["next_event"] == 2
    assert snapshot["tailor"]["teacher_scores"] is None

    def grow(current):
        _step(current.model)
        assert current.post_optimizer_step(1, model.scene_extent, None)
        return _snapshot(current)

    expected = grow(strategy)
    torch.random.default_generator.manual_seed(9)
    resumed = _resume(model, coverage, snapshot)
    assert resumed.targets == strategy.targets
    assert resumed.model.renderer.growth_stats[:, 2].tolist() == [1, 2, 3, 4, 5, 6]
    actual = grow(resumed)
    assert actual["tailor"]["row_digest"] == expected["tailor"]["row_digest"]
    torch.testing.assert_close(actual["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0)


def test_resume_scored_teacher_and_refinement(model, monkeypatch):
    model.conf.n_iterations = 10
    coverage = TrainingCoverage(6, {"frame.png": 1.0}, "scene")
    strategy = TailorStrategy(model.conf, model, coverage)
    strategy.init_densification_buffer()
    model.setup_optimizer()
    scores = torch.tensor([0, 4e-5, 0, 1.5e-5, 3e-5, 0], dtype=torch.float64)
    monkeypatch.setattr("threedgrut.strategy.tailor.strategy.score_training_views", lambda *args: scores)
    for step in range(8):
        _step(model)
        strategy.post_optimizer_step(step, model.scene_extent, None)
    teacher = _snapshot(strategy)
    assert teacher["tailor"]["phase"] == "selection"
    assert teacher["tailor"]["growth_stats"] is None
    monkeypatch.setattr(
        "threedgrut.strategy.tailor.strategy.score_training_views", lambda *args: pytest.fail("rescored")
    )

    model.conf.strategy.threshold_scale = 2
    # A real branch loads its own tensors from disk. Adam updates its step tensor in place.
    resumed = _resume(model, coverage, deepcopy(teacher))
    resumed.model.renderer.render = lambda model, *args: model.num_gaussians
    resumed.model.renderer.build_acc = lambda model, rebuild: None
    assert resumed.model(None, train=False) == 6
    assert resumed.model(None, train=True) == 2
    assert torch.equal(resumed.model.positions, model.positions[[1, 4]])
    _step(resumed.model)
    resumed.post_optimizer_step(8, model.scene_extent, None)
    refined = _snapshot(resumed)
    assert refined["tailor"]["teacher_scores"] is None
    final = _resume(model, coverage, refined)
    assert final.selection == SelectionSummary(6, 2, False)
    assert final.model.num_gaussians == 2
    assert final.model.renderer.growth_stats is None
    assert final.teacher_scores is None

    for key, value, error in [
        ("version", 0, "version|supported"),
        ("completed", 7, "completed"),
        ("scene_id", "other", "scene"),
        ("teacher_scores", scores[:-1], "teacher score"),
        ("active_sh", 1, "SH"),
    ]:
        bad = deepcopy(teacher)
        bad["tailor"][key] = value
        with pytest.raises(ValueError, match=error):
            _resume(model, coverage, bad)

    reordered = deepcopy(teacher)
    reordered["positions"] = torch.nn.Parameter(reordered["positions"].flip(0))
    with pytest.raises(ValueError, match="row order"):
        _resume(model, coverage, reordered)
    model.conf.n_iterations = 20
    with pytest.raises(ValueError, match="n_iterations"):
        _resume(model, coverage, teacher)


def test_resume_after_worker_prefetch(model):
    dataset = list(range(3))
    coverage = TrainingCoverage(6, {"frame.png": 1.0}, "scene")
    strategy = TailorStrategy(model.conf, model, coverage)
    loader = strategy.make_train_dataloader(dataset, {"num_workers": 2, "multiprocessing_context": "spawn"})
    # Four prefetched batches already cross the epoch boundary. Only two were consumed.
    uninterrupted = [int(batch.item()) for _ in range(3) for batch in loader]
    strategy.completed = 2
    resumed = strategy.make_train_dataloader(dataset, {"num_workers": 0, "shuffle": True})
    assert [int(batch.item()) for _ in range(2) for batch in resumed] == uninterrupted[2:8]
