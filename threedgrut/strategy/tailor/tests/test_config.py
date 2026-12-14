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
from hydra import compose, initialize_config_dir

from threedgrut.strategy.tailor.config import validate_config


def _config(*overrides):
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[4] / "configs"), version_base=None):
        return compose(config_name="apps/colmap_3dgut", overrides=list(overrides))


def test_tailor_is_opt_in():
    assert _config().strategy.method == "GSStrategy"
    assert _config("strategy=mcmc").strategy.method == "MCMCStrategy"
    conf = _config("strategy=tailor")
    assert conf.strategy == {"method": "TailorStrategy", "threshold_scale": 1.0}
    validate_config(conf)
    validate_config(_config("strategy=tailor", "strategy.threshold_scale=2", "model.background.color=white"))


def test_model_can_clamp_sh_degree():
    validate_config(_config("strategy=tailor", "render.particle_radiance_sph_degree=2"))


def test_validation_loader_preserves_pruning_rng(monkeypatch):
    from threedgrut.trainer import Trainer3DGRUT

    monkeypatch.setattr("threedgrut.datasets.make", lambda **kwargs: ([0], [0]))
    monkeypatch.setattr("threedgrut.strategy.tailor.config.prepare_coverage", lambda dataset: None)
    trainer = Trainer3DGRUT.__new__(Trainer3DGRUT)
    trainer.init_dataloaders(_config("strategy=tailor", "num_workers=0"))

    # Even a single-process iterator draws a base seed on its first validation pass.
    before = torch.get_rng_state()
    next(iter(trainer.val_dataloader))
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    "override",
    [
        "dataset=nerf",
        "render=3dgrt",
        "model.feature_type=nht",
        "model.density_activation=none",
        "model.background.name=skip-background",
        "model.background.color=random",
        "optimizer.type=selective_adam",
        "post_processing.method=ppisp",
        "render.particle_feature_half=true",
        "render.feature_output_half=true",
        "model.progressive_training.max_n_features=2",
        "render.splat.k_buffer_size=4",
        "render.splat.global_z_order=false",
        "render.splat.fine_grained_load_balancing=true",
        "n_iterations=2",
        "strategy.threshold_scale=null",
        "strategy.threshold_scale=0",
    ],
)
def test_incompatible_setting(override):
    conf = _config("strategy=tailor", override)
    with pytest.raises(ValueError) as exc:
        validate_config(conf)
    assert override.split("=")[0] in str(exc.value)


def test_ply_cannot_skip_growth():
    conf = _config("strategy=tailor", "import_ply.enabled=true", "import_ply.init_global_step=24000")
    with pytest.raises(ValueError, match="import_ply.init_global_step"):
        validate_config(conf)
