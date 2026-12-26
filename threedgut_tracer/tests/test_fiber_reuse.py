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

"""3DGUT exact fiber-reuse forward tests (multiplicity, cache, fallbacks)."""

import gc
import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

if os.environ.get("THREEDGUT_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
    raise RuntimeError("THREEDGUT_REQUIRE_CUDA=1 requires a CUDA GPU, but torch.cuda.is_available() is False")

pytest.importorskip("omegaconf")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA GPU (3DGUT tracer)",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FEATURE_DIM = 48


def _make_conf(fiber_reuse: bool):
    from omegaconf import OmegaConf

    import threedgrut.utils.misc  # noqa: F401  (registers div/eq resolvers)

    base = OmegaConf.load(_REPO_ROOT / "configs" / "base_gs.yaml")
    render = OmegaConf.merge(
        OmegaConf.load(_REPO_ROOT / "configs" / "render" / "3dgrt.yaml"),
        OmegaConf.load(_REPO_ROOT / "configs" / "render" / "3dgut.yaml"),
    )
    base.pop("defaults", None)
    render.pop("defaults", None)
    conf = OmegaConf.merge(base, {"render": render})
    conf.model.progressive_training.init_n_features = 3
    conf.render.splat.fiber_reuse = bool(fiber_reuse)
    return conf


@pytest.fixture(scope="module")
def tracers():
    from threedgut_tracer import Tracer

    conf_on = _make_conf(True)
    conf_off = _make_conf(False)
    on = Tracer(conf_on)
    off = Tracer(conf_off)
    return on, off


@pytest.fixture(scope="module")
def batch_cls():
    from threedgrut.datasets.protocols import Batch

    return Batch


class _Gaussians:
    def __init__(self, positions, rotation, scale, density, features, n_active_features=3):
        self.positions = positions.contiguous()
        self.rotation = rotation.contiguous()
        self.scale = scale.contiguous()
        self.density = density.contiguous()
        self.features = features.contiguous()
        self.num_gaussians = int(self.positions.shape[0])
        self.n_active_features = int(n_active_features)
        self.ray_feature_dim = 3

    def get_rotation(self):
        return torch.nn.functional.normalize(self.rotation, dim=-1)

    def get_scale(self):
        return torch.exp(self.scale)

    def get_density(self):
        return torch.sigmoid(self.density)

    def get_features(self):
        return self.features


def _dc_features(colors, device="cuda"):
    colors = torch.as_tensor(colors, dtype=torch.float32, device=device)
    if colors.ndim == 1:
        colors = colors.unsqueeze(0)
    n = colors.shape[0]
    feats = torch.zeros((n, _FEATURE_DIM), dtype=torch.float32, device=device)
    feats[:, :3] = (colors - 0.5) / 0.28209479177387814
    return feats


def _activated_gaussians(pos, scale=0.6, density=0.3, colors=(0.8, 0.4, 0.1), n_active_features=3):
    n = pos.shape[0]
    rot = torch.zeros((n, 4), device="cuda")
    rot[:, 0] = 1.0
    scale_t = torch.full((n, 3), scale, device="cuda")
    density_t = torch.full((n, 1), density, device="cuda")
    feats = _dc_features(colors, device="cuda")
    if feats.shape[0] != n:
        feats = feats.expand(n, -1).contiguous()
    # Store activated values in raw parameters such that get_* returns them.
    raw_scale = torch.log(scale_t)
    raw_density = torch.log(density_t) - torch.log1p(-density_t)
    return _Gaussians(pos, rot, raw_scale, raw_density, feats, n_active_features=n_active_features)


def _make_batch(Batch, h=64, w=64, cam_rot=None, cam_pos=(0.0, 0.0, 4.0), fov_deg=45.0, cam_pos_end=None):
    fx = fy = 0.5 * w / np.tan(np.deg2rad(fov_deg) * 0.5)
    cx, cy = w * 0.5, h * 0.5
    u = torch.arange(w, dtype=torch.float32, device="cuda").view(1, w).expand(h, w)
    v = torch.arange(h, dtype=torch.float32, device="cuda").view(h, 1).expand(h, w)
    dirs = torch.stack([(u - cx + 0.5) / fx, (v - cy + 0.5) / fy, torch.ones_like(u)], dim=-1)
    dirs = torch.nn.functional.normalize(dirs, dim=-1).reshape(1, h, w, 3).contiguous()
    rays_o = torch.zeros((1, h, w, 3), dtype=torch.float32, device="cuda")
    T_to_world = torch.eye(4, dtype=torch.float32, device="cuda")
    if cam_rot is not None:
        T_to_world[:3, :3] = cam_rot.to("cuda")
    else:
        T_to_world[:3, :3] = torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float32)
    T_to_world[:3, 3] = torch.tensor(cam_pos, dtype=torch.float32)
    T_to_world_end = None
    if cam_pos_end is not None:
        T_end = T_to_world.clone()
        T_end[:3, 3] = torch.tensor(cam_pos_end, dtype=torch.float32)
        T_to_world_end = T_end.unsqueeze(0).contiguous()
    return Batch(
        rays_ori=rays_o,
        rays_dir=dirs,
        T_to_world=T_to_world.unsqueeze(0).contiguous(),
        T_to_world_end=T_to_world_end,
        intrinsics=[float(fx), float(fy), float(cx), float(cy)],
    )


def _yaw_basis(angle_deg):
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return torch.tensor([[c, 0.0, -s], [0.0, -1.0, 0.0], [-s, 0.0, -c]], dtype=torch.float32)


def _make_ftheta_batch(Batch, principal_point=(32.0, 32.0)):
    batch = _make_batch(Batch)
    batch.intrinsics = None
    batch.intrinsics_FThetaCameraModelParameters = {
        "resolution": np.array([64, 64], dtype=np.uint64),
        "shutter_type": "GLOBAL",
        "principal_point": np.array(principal_point, dtype=np.float32),
        "reference_poly": "ANGLE_TO_PIXELDIST",
        "pixeldist_to_angle_poly": np.array([0.0, 1.0 / 77.254833, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "angle_to_pixeldist_poly": np.array([0.0, 77.254833, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "max_angle": 1.0,
        "linear_cde": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    }
    return batch


def _make_rolling_batch(Batch, cam_pos_end=None):
    batch = _make_batch(Batch, cam_pos_end=cam_pos_end)
    fx, fy, cx, cy = batch.intrinsics
    batch.intrinsics = None
    batch.intrinsics_OpenCVPinholeCameraModelParameters = {
        "resolution": np.array([int(round(2 * cx)), int(round(2 * cy))], dtype=np.uint64),
        "shutter_type": "ROLLING_TOP_TO_BOTTOM",
        "principal_point": np.array([cx, cy], dtype=np.float32),
        "focal_length": np.array([fx, fy], dtype=np.float32),
        "radial_coeffs": np.zeros(6, dtype=np.float32),
        "tangential_coeffs": np.zeros(2, dtype=np.float32),
        "thin_prism_coeffs": np.zeros(4, dtype=np.float32),
    }
    return batch


def _stats(tracer):
    return dict(tracer.tracer_wrapper.last_fiber_stats())


def _assert_parity(on_out, off_out, atol_features=1e-5, atol_dist=2e-5):
    torch.testing.assert_close(on_out["pred_features"], off_out["pred_features"], atol=atol_features, rtol=0.0)
    torch.testing.assert_close(on_out["pred_opacity"], off_out["pred_opacity"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(on_out["pred_dist"], off_out["pred_dist"], atol=atol_dist, rtol=0.0)
    torch.testing.assert_close(on_out["hits_count"], off_out["hits_count"], atol=0.0, rtol=0.0)
    assert torch.equal(
        on_out["mog_visibility"].contiguous().view(torch.int32),
        off_out["mog_visibility"].contiguous().view(torch.int32),
    )


def _run(tracer, g, batch, fid=0):
    with torch.no_grad():
        return tracer.render(g, batch, train=False, frame_id=fid)


def test_multiplicity_analytic(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)
    base_pos = torch.zeros((1, 3), device="cuda")

    out_single = _run(off, _activated_gaussians(base_pos), batch)
    p1 = float(out_single["pred_opacity"][0, 32, 32, 0].item())
    assert 0.05 < p1 < 0.95

    for k in (1, 2, 3, 4, 16, 32):
        pos = torch.zeros((k, 3), device="cuda")
        g = _activated_gaussians(pos)
        out_on = _run(on, g, batch)
        out_off = _run(off, g, batch)
        _assert_parity(out_on, out_off)

        alpha = float(out_single["pred_opacity"][0, 32, 32, 0].item())
        t = 1.0
        processed = 0
        for _ in range(k):
            t *= 1.0 - alpha
            processed += 1
            if t < 0.0001:
                break
        center_opacity = float(out_on["pred_opacity"][0, 32, 32, 0].item())
        center_hits = float(out_on["hits_count"][0, 32, 32, 0].item())
        assert center_opacity == pytest.approx(1.0 - t, abs=2e-6)
        assert center_hits == float(processed)
        if k == 32:
            assert processed < k
        st = _stats(on)
        assert st["num_input"] == k
        assert st["num_fibers"] == 1
        if k > 1:
            assert st["enabled"] == 1


@pytest.mark.parametrize("seed", [11, 22, 33])
@pytest.mark.parametrize("layout", ["appended", "interleaved"])
@pytest.mark.parametrize("copies", [2, 3])
def test_duplicate_layouts_match_baseline(tracers, batch_cls, seed, layout, copies):
    on, off = tracers
    batch = _make_batch(batch_cls)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    half = 120
    pos = (torch.rand((half, 3), generator=gen, device="cuda") - 0.5) * 1.4
    pos[:, 2] = (torch.rand(half, generator=gen, device="cuda") - 0.8) * 1.0
    rot = torch.nn.functional.normalize(torch.randn((half, 4), generator=gen, device="cuda"), dim=-1)
    raw_scale = torch.log(torch.full((half, 3), 0.06, device="cuda"))
    raw_density = torch.full((half, 1), -0.7, device="cuda")
    feats = _dc_features(0.2 + 0.6 * torch.rand((half, 3), generator=gen, device="cuda"))
    fields = [pos, rot, raw_scale, raw_density, feats]
    n_groups = int(round(0.5 * half / copies))
    if layout == "appended":
        idx = torch.cat([torch.arange(half, device="cuda"), torch.arange(n_groups, device="cuda").repeat(copies - 1)])
        out_fields = [f[idx] for f in fields]
    else:
        idx = torch.cat(
            [
                torch.arange(n_groups, device="cuda").repeat_interleave(copies),
                torch.arange(n_groups, half, device="cuda"),
            ]
        )
        out_fields = [f[idx] for f in fields]
    g = _Gaussians(*out_fields)
    out_on = _run(on, g, batch)
    out_off = _run(off, g, batch)
    _assert_parity(out_on, out_off)
    st = _stats(on)
    assert st["enabled"] == 1
    assert st["num_input"] == g.num_gaussians
    assert st["num_fibers"] < g.num_gaussians
    out_hit = _run(on, g, batch, fid=1)
    assert _stats(on)["cache_hit"] == 1
    _assert_parity(out_hit, out_off)


def test_equivalence_keys_and_nonfinite(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)

    # q and -q (including signed-zero and zero-leading components) are the
    # same rotation. The +0/-0 combinations matter: assuming -q has only -0
    # components misses literal `-q` vectors such as (-1, +0, +0, +0).
    pos = torch.zeros((2, 3), device="cuda")
    raw_scale = torch.log(torch.full((2, 3), 0.35, device="cuda"))
    raw_density = torch.zeros((2, 1), device="cuda")
    feats = _dc_features([[0.8, 0.2, 0.2], [0.8, 0.2, 0.2]])
    for rot_pair in (
        [[1.0, 0.0, 0.0, 0.0], [-1.0, -0.0, -0.0, -0.0]],
        [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0, 0.0], [1.0, -0.0, -0.0, -0.0]],
        [[0.0, 1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]],
    ):
        rot = torch.tensor(rot_pair, device="cuda")
        g_q = _Gaussians(pos, rot, raw_scale, raw_density, feats)
        _assert_parity(_run(on, g_q, batch), _run(off, g_q, batch))
        assert _stats(on)["num_fibers"] == 1

    # Inactive SH coefficients are not part of the rendered answer at degrees
    # 0 and 1, but they are active at degree 3.
    feats_deg0 = feats.clone()
    feats_deg0[1, 3:] += 0.25  # degree 0 uses 3 floats
    g_deg0 = _Gaussians(pos, rot, raw_scale, raw_density, feats_deg0, n_active_features=0)
    _assert_parity(_run(on, g_deg0, batch), _run(off, g_deg0, batch))
    assert _stats(on)["num_fibers"] == 1
    feats_deg1 = feats.clone()
    feats_deg1[1, 12:] += 0.25  # degree 1 uses 12 floats
    g_deg1 = _Gaussians(pos, rot, raw_scale, raw_density, feats_deg1, n_active_features=1)
    _assert_parity(_run(on, g_deg1, batch), _run(off, g_deg1, batch))
    assert _stats(on)["num_fibers"] == 1
    g_deg3 = _Gaussians(pos, rot, raw_scale, raw_density, feats_deg1, n_active_features=3)
    _assert_parity(_run(on, g_deg3, batch), _run(off, g_deg3, batch))
    assert _stats(on)["num_fibers"] == 2

    # Non-finite particles must never merge.
    pos_nf = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]], device="cuda")
    g_nf = _Gaussians(
        pos_nf,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device="cuda"),
        torch.log(torch.full((3, 3), 0.35, device="cuda")),
        torch.zeros((3, 1), device="cuda"),
        _dc_features([[0.8, 0.2, 0.2]] * 3),
    )
    out_on = _run(on, g_nf, batch)
    out_off = _run(off, g_nf, batch)
    _assert_parity(out_on, out_off)
    assert _stats(on)["num_fibers"] == 2  # the two finite copies merge, NaN stays singleton

    # Identical non-finite particles stay split (two identical NaNs + one finite).
    pos_nf2 = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [float("nan"), 0.0, 0.0]], device="cuda")
    g_nf2 = _Gaussians(
        pos_nf2,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device="cuda"),
        torch.log(torch.full((3, 3), 0.35, device="cuda")),
        torch.zeros((3, 1), device="cuda"),
        _dc_features([[0.8, 0.2, 0.2]] * 3),
    )
    _run(on, g_nf2, batch)
    assert _stats(on)["num_fibers"] == 3

    # A non-finite active feature must keep otherwise-identical particles split.
    g_feat_nf = _Gaussians(
        torch.zeros((2, 3), device="cuda"),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device="cuda"),
        torch.log(torch.full((2, 3), 0.35, device="cuda")),
        torch.zeros((2, 1), device="cuda"),
        _dc_features([[0.8, 0.2, 0.2], [0.8, 0.2, 0.2]]),
    )
    g_feat_nf.features = g_feat_nf.features.clone()
    g_feat_nf.features[0, 0] = float("nan")
    g_feat_nf.features[1, 0] = float("nan")
    _run(on, g_feat_nf, batch)
    assert _stats(on)["num_fibers"] == 2


def test_cache_invalidation_inference_mode_and_active_degree(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)
    pos = torch.zeros((3, 3), device="cuda")
    g = _activated_gaussians(pos, colors=(0.7, 0.3, 0.2))

    _run(on, g, batch)
    _run(on, g, batch, fid=1)
    assert _stats(on)["cache_hit"] == 1

    # Mutating via .data does not bump _version; content fingerprint must miss.
    g.features.data.add_(0.05)
    out_mut = _run(on, g, batch, fid=2)
    assert _stats(on)["cache_hit"] == 0
    out_off = _run(off, g, batch)
    _assert_parity(out_mut, out_off)
    _run(on, g, batch, fid=3)
    assert _stats(on)["cache_hit"] == 1

    # In-place position mutation also invalidates.
    g.positions.data.add_(0.05)
    out_pos = _run(on, g, batch, fid=4)
    assert _stats(on)["cache_hit"] == 0
    _assert_parity(out_pos, _run(off, g, batch))

    # A replacement tensor object with identical content hits the cache; a
    # replacement with different content misses.
    g_same = _Gaussians(g.positions.clone(), g.rotation.clone(), g.scale.clone(), g.density.clone(), g.features.clone())
    out_same = _run(on, g_same, batch, fid=5)
    assert _stats(on)["cache_hit"] == 1
    _assert_parity(out_same, _run(off, g_same, batch))
    g2 = _activated_gaussians(pos, colors=(0.7, 0.3, 0.2))
    out_new = _run(on, g2, batch, fid=6)
    assert _stats(on)["cache_hit"] == 0
    _assert_parity(out_new, _run(off, g2, batch))
    _run(on, g2, batch, fid=7)
    assert _stats(on)["cache_hit"] == 1

    # Active SH degree is part of the cache metadata.
    g1 = _activated_gaussians(pos, colors=(0.7, 0.3, 0.2), n_active_features=1)
    _run(on, g1, batch, fid=7)
    _run(on, g1, batch, fid=8)
    assert _stats(on)["cache_hit"] == 1
    g3 = _activated_gaussians(pos, colors=(0.7, 0.3, 0.2), n_active_features=3)
    _run(on, g3, batch, fid=9)
    assert _stats(on)["cache_hit"] == 0

    with torch.inference_mode():
        _run(on, g3, batch, fid=10)
        assert _stats(on)["cache_hit"] == 1
        out_inf = _run(on, g3, batch, fid=11)
    assert _stats(on)["cache_hit"] == 1
    _assert_parity(out_inf, _run(off, g3, batch))


def test_depth_tie_camera_revalidation(tracers, batch_cls):
    on, off = tracers
    # A copies at x=-0.2, B at x=+0.2, all z=0: tie under the standard camera,
    # distinct depths under a yawed camera (A can compress there).
    pos = torch.tensor([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]], device="cuda")
    g = _activated_gaussians(pos, scale=0.35, density=0.45)
    batch_std = _make_batch(batch_cls)
    batch_rot = _make_batch(batch_cls, cam_rot=_yaw_basis(30.0))

    out_rot_on = _run(on, g, batch_rot)
    st = _stats(on)
    assert st["num_input"] == 3
    assert st["num_fibers"] == 2
    _assert_parity(out_rot_on, _run(off, g, batch_rot))
    _run(on, g, batch_rot, fid=1)
    assert _stats(on)["cache_hit"] == 1

    # A different camera with no depth tie must keep the R < N table without a
    # rebuild (successful camera revalidation, not just failure fallback).
    batch_rot2 = _make_batch(batch_cls, cam_rot=_yaw_basis(20.0))
    out_rot2_on = _run(on, g, batch_rot2, fid=3)
    st = _stats(on)
    assert st["cache_hit"] == 1
    assert st["num_fibers"] == 2
    _assert_parity(out_rot2_on, _run(off, g, batch_rot2))

    # Moving back to the tie camera must revalidate and split the copies.
    out_std_on = _run(on, g, batch_std, fid=2)
    st = _stats(on)
    assert st["num_fibers"] == 3
    _assert_parity(out_std_on, _run(off, g, batch_std))

    # Camera changes with no tie remain valid cached hits.
    _run(on, g, batch_rot, fid=3)
    assert _stats(on)["cache_hit"] == 1


def test_grad_and_train_fallback(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)

    for train_flag in (False, True):
        pos = torch.zeros((2, 3), device="cuda", requires_grad=True)
        rot = torch.zeros((2, 4), device="cuda")
        rot[:, 0] = 1.0
        rot.requires_grad_(True)
        raw_scale = torch.full((2, 3), np.log(0.5), device="cuda", requires_grad=True)
        raw_density = torch.zeros((2, 1), device="cuda", requires_grad=True)
        feats = _dc_features([[0.8, 0.4, 0.1], [0.8, 0.4, 0.1]]).requires_grad_(True)
        g_on = _Gaussians(pos, rot, raw_scale, raw_density, feats)
        g_off = _Gaussians(
            pos.detach().clone().requires_grad_(True),
            rot.detach().clone().requires_grad_(True),
            raw_scale.detach().clone().requires_grad_(True),
            raw_density.detach().clone().requires_grad_(True),
            feats.detach().clone().requires_grad_(True),
        )

        out_on = on.render(g_on, batch, train=train_flag, frame_id=0)
        out_off = off.render(g_off, batch, train=train_flag, frame_id=0)
        assert _stats(on)["enabled"] == 0
        _assert_parity(out_on, out_off)
        loss_on = out_on["pred_features"][0, 32, 32].sum() + out_on["pred_opacity"][0, 32, 32].sum()
        loss_off = out_off["pred_features"][0, 32, 32].sum() + out_off["pred_opacity"][0, 32, 32].sum()
        loss_on.backward()
        loss_off.backward()
        for a, b in (
            (g_on.positions.grad, g_off.positions.grad),
            (g_on.scale.grad, g_off.scale.grad),
            (g_on.density.grad, g_off.density.grad),
            (g_on.rotation.grad, g_off.rotation.grad),
            (g_on.features.grad, g_off.features.grad),
        ):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        on.render(_activated_gaussians(torch.zeros((2, 3), device="cuda")), batch, train=True, frame_id=1)
    assert _stats(on)["enabled"] == 0


def _make_grad_gaussians():
    pos = torch.zeros((2, 3), device="cuda", requires_grad=True)
    rot = torch.zeros((2, 4), device="cuda")
    rot[:, 0] = 1.0
    rot.requires_grad_(True)
    raw_scale = torch.full((2, 3), np.log(0.5), device="cuda", requires_grad=True)
    raw_density = torch.zeros((2, 1), device="cuda", requires_grad=True)
    feats = _dc_features([[0.8, 0.4, 0.1], [0.8, 0.4, 0.1]]).requires_grad_(True)
    return _Gaussians(pos, rot, raw_scale, raw_density, feats)


def test_pending_backward_survives_compressed_inference(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)
    g_on = _make_grad_gaussians()
    g_off = _make_grad_gaussians()

    out_on = on.render(g_on, batch, train=False, frame_id=0)
    out_off = off.render(g_off, batch, train=False, frame_id=0)
    assert _stats(on)["enabled"] == 0  # differentiable forward uses baseline state
    _assert_parity(out_on, out_off)
    loss_on = out_on["pred_features"][0, 32, 32].sum() + out_on["pred_opacity"][0, 32, 32].sum()
    loss_off = out_off["pred_features"][0, 32, 32].sum() + out_off["pred_opacity"][0, 32, 32].sum()

    # A no-grad inference render between the differentiable forward and its
    # backward must compress without overwriting the full-particle forward state.
    _run(on, g_on, batch, fid=1)
    _run(off, g_off, batch, fid=1)
    st = _stats(on)
    assert st["enabled"] == 1
    assert st["num_input"] == 2
    assert st["num_fibers"] == 1

    loss_on.backward()
    loss_off.backward()
    for a, b in (
        (g_on.positions.grad, g_off.positions.grad),
        (g_on.scale.grad, g_off.scale.grad),
        (g_on.density.grad, g_off.density.grad),
        (g_on.rotation.grad, g_off.rotation.grad),
        (g_on.features.grad, g_off.features.grad),
    ):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    assert g_on.features.grad[1].abs().sum().item() > 0.0


def test_stream_mismatch_raises(tracers, batch_cls):
    on, _ = tracers
    batch = _make_batch(batch_cls)
    g = _activated_gaussians(torch.zeros((2, 3), device="cuda"))
    out_ref = _run(on, g, batch, fid=0)
    other_stream = torch.cuda.Stream()
    g_other = _activated_gaussians(torch.zeros((3, 3), device="cuda"), colors=(0.2, 0.8, 0.3))
    torch.cuda.synchronize()
    with torch.cuda.stream(other_stream), pytest.raises(RuntimeError, match="renderForward failed"):
        _run(on, g_other, batch, fid=1)
    # Stream ownership is checked before shared parameter uploads: the fiber
    # context is immediately reusable without synchronizing the rejected stream.
    out_after = _run(on, g, batch, fid=2)
    _assert_parity(out_after, out_ref)
    other_stream.synchronize()


def test_default_path_stream_switching(tracers, batch_cls):
    _, off = tracers
    batch = _make_batch(batch_cls)
    g = _activated_gaussians(torch.zeros((2, 3), device="cuda"))
    out_default = _run(off, g, batch, fid=0)

    torch.cuda.synchronize()
    other_stream = torch.cuda.Stream()
    with torch.cuda.stream(other_stream), torch.no_grad():
        out_other = off.render(g, batch, train=False, frame_id=1)
    other_stream.synchronize()
    _assert_parity(out_other, out_default)

    torch.cuda.synchronize()
    out_back = _run(off, g, batch, fid=2)
    _assert_parity(out_back, out_default)


def test_base_group_cache_camera_resplit(tracers, batch_cls):
    on, off = tracers
    # Base fibers: A copies (2) and D copies (2) plus B singleton. Under the
    # rotated camera depths are distinct (R=3); under the standard camera A
    # ties B, so validation fails and only tied group A is split (R=4 < N=5).
    pos = torch.tensor(
        [
            [-0.25, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [-0.25, 0.0, 0.0],
            [0.0, 0.0, 0.3],
            [0.0, 0.0, 0.3],
        ],
        device="cuda",
    )
    g = _activated_gaussians(pos, scale=0.3, density=0.3, colors=(0.7, 0.35, 0.15))
    batch_rot = _make_batch(batch_cls, cam_rot=_yaw_basis(30.0))
    batch_std = _make_batch(batch_cls)

    out_rot = _run(on, g, batch_rot)
    assert _stats(on)["num_fibers"] == 3
    _assert_parity(out_rot, _run(off, g, batch_rot))

    out_std = _run(on, g, batch_std, fid=1)
    st_std = _stats(on)
    assert st_std["cache_hit"] == 0
    assert st_std["num_fibers"] == 4
    _assert_parity(out_std, _run(off, g, batch_std, fid=1))

    out_rot2 = _run(on, g, batch_rot, fid=2)
    _assert_parity(out_rot2, _run(off, g, batch_rot, fid=2))


def test_pipeline_cache_reuse_and_invalidation(tracers, batch_cls):
    on, off = tracers
    pos = torch.zeros((2, 3), device="cuda")
    g = _activated_gaussians(pos, scale=0.45, density=0.35, colors=(0.7, 0.3, 0.1))
    batch = _make_batch(batch_cls)

    out_build = _run(on, g, batch)
    assert _stats(on)["cache_hit"] == 0
    assert _stats(on)["num_fibers"] == 1
    _assert_parity(out_build, _run(off, g, batch))

    # Same camera and content reuse the compressed fiber table and cached
    # camera-dependent preprocessing; outputs stay exact.
    out_reuse = _run(on, g, batch, fid=1)
    assert _stats(on)["cache_hit"] == 1
    assert _stats(on)["num_fibers"] == 1
    _assert_parity(out_reuse, _run(off, g, batch))
    torch.testing.assert_close(out_reuse["pred_features"], out_build["pred_features"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_reuse["pred_opacity"], out_build["pred_opacity"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_reuse["pred_dist"], out_build["pred_dist"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_reuse["hits_count"], out_build["hits_count"], atol=0.0, rtol=0.0)

    # Same camera metadata with different per-pixel rays reuses preprocessing
    # but render must still use the current call's ray tensors.
    batch_alt_rays = _make_batch(batch_cls)
    batch_alt_rays.rays_dir = torch.nn.functional.normalize(
        batch_alt_rays.rays_dir + torch.tensor([0.05, 0.0, 0.0], device="cuda"), dim=-1
    )
    out_alt_rays = _run(on, g, batch_alt_rays, fid=2)
    _assert_parity(out_alt_rays, _run(off, g, batch_alt_rays))

    # Model-only change (64x64, same pose, global shutter): fov 45 -> 60 -> 45.
    batch_fov = _make_batch(batch_cls, fov_deg=60.0)
    out_fov = _run(on, g, batch_fov, fid=3)
    _assert_parity(out_fov, _run(off, g, batch_fov))
    out_back = _run(on, g, batch, fid=4)
    _assert_parity(out_back, _run(off, g, batch))

    # Rolling-shutter camera: end-pose-only change (start pose, model,
    # resolution, timestamps and content unchanged).
    batch_roll_base = _make_rolling_batch(batch_cls, cam_pos_end=None)
    off_roll_base = _run(off, g, batch_roll_base)
    out_roll_base = _run(on, g, batch_roll_base, fid=5)
    _assert_parity(out_roll_base, off_roll_base)
    batch_roll = _make_rolling_batch(batch_cls, cam_pos_end=(0.2, 0.0, 4.2))
    off_roll = _run(off, g, batch_roll)
    out_roll = _run(on, g, batch_roll, fid=6)
    _assert_parity(out_roll, off_roll)
    assert not torch.equal(off_roll["pred_features"], off_roll_base["pred_features"])
    out_roll2 = _run(on, g, batch_roll, fid=7)
    _assert_parity(out_roll2, _run(off, g, batch_roll))
    out_roll_back = _run(on, g, batch_roll_base, fid=8)
    _assert_parity(out_roll_back, _run(off, g, batch_roll_base))
    # Restore the pinhole/global base pipeline key before resolution-only test.
    out_back = _run(on, g, batch, fid=9)
    _assert_parity(out_back, _run(off, g, batch))

    # Resolution-only change: same pinhole camera model as the base batch but
    # a 96x64 ray tensor.
    batch_res = _make_batch(batch_cls, w=96, h=64)
    batch_res.intrinsics = list(batch.intrinsics)
    out_res = _run(on, g, batch_res, fid=8)
    _assert_parity(out_res, _run(off, g, batch_res))
    assert out_res["pred_features"].shape[2] == 96
    out_back = _run(on, g, batch, fid=9)
    _assert_parity(out_back, _run(off, g, batch))

    # FTheta principal-point-only change: pp0 -> pp1 -> pp1 -> pp0.
    batch_ft0 = _make_ftheta_batch(batch_cls, principal_point=(32.0, 32.0))
    out_ft0 = _run(on, g, batch_ft0, fid=10)
    _assert_parity(out_ft0, _run(off, g, batch_ft0))
    batch_ft1 = _make_ftheta_batch(batch_cls, principal_point=(35.0, 28.0))
    out_ft1 = _run(on, g, batch_ft1, fid=11)
    _assert_parity(out_ft1, _run(off, g, batch_ft1))
    assert not torch.equal(out_ft1["pred_features"], out_ft0["pred_features"])
    out_ft1b = _run(on, g, batch_ft1, fid=12)
    _assert_parity(out_ft1b, _run(off, g, batch_ft1))
    out_ft0b = _run(on, g, batch_ft0, fid=13)
    _assert_parity(out_ft0b, _run(off, g, batch_ft0))

    # Camera start-pose-only change from the pinhole/global base batch.
    out_back = _run(on, g, batch, fid=14)
    _assert_parity(out_back, _run(off, g, batch))
    batch_rot = _make_batch(batch_cls, cam_rot=_yaw_basis(30.0))
    out_rot = _run(on, g, batch_rot, fid=15)
    _assert_parity(out_rot, _run(off, g, batch_rot))

    # Content mutation invalidates both the fiber table and preprocessing cache.
    out_back = _run(on, g, batch, fid=16)
    _assert_parity(out_back, _run(off, g, batch))
    g.features.data.add_(0.05)
    out_mut = _run(on, g, batch, fid=17)
    assert _stats(on)["cache_hit"] == 0
    _assert_parity(out_mut, _run(off, g, batch))
    out_mut2 = _run(on, g, batch, fid=18)
    assert _stats(on)["cache_hit"] == 1
    _assert_parity(out_mut2, _run(off, g, batch))


def test_unique_scene_and_cache_hit(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)
    gen = torch.Generator(device="cuda").manual_seed(123)
    n = 192
    pos = (torch.rand((n, 3), generator=gen, device="cuda") - 0.5) * 1.5
    pos[:, 2] = (torch.rand(n, generator=gen, device="cuda") - 0.5) * 0.8
    rot = torch.nn.functional.normalize(torch.randn((n, 4), generator=gen, device="cuda"), dim=-1)
    raw_scale = torch.log(torch.full((n, 3), 0.05, device="cuda"))
    raw_density = torch.full((n, 1), -1.5, device="cuda")
    feats = _dc_features(0.2 + 0.6 * torch.rand((n, 3), generator=gen, device="cuda"))
    g = _Gaussians(pos, rot, raw_scale, raw_density, feats)
    out_on = _run(on, g, batch)
    out_off = _run(off, g, batch)
    _assert_parity(out_on, out_off)
    st = _stats(on)
    assert st["enabled"] == 1
    assert st["num_fibers"] == n
    _run(on, g, batch, fid=1)
    assert _stats(on)["cache_hit"] == 1
    assert _stats(off)["enabled"] == 0

    # Same-camera unique calls skip the digest in a bounded window, while still
    # rendering the current full tensors correctly.
    for fid in range(2, 5):
        out_skip = _run(on, g, batch, fid=fid)
        assert _stats(on)["cache_hit"] == 1
        assert _stats(on)["num_fibers"] == n
        _assert_parity(out_skip, _run(off, g, batch, fid=fid))

    # Switching to a different gaussians object (new tensors) forces an
    # immediate check even inside the unique skip window; duplicates compress.
    g_dup = _Gaussians(g.positions.clone(), g.rotation.clone(), g.scale.clone(), g.density.clone(), g.features.clone())
    for tensor in (g_dup.positions, g_dup.rotation, g_dup.scale, g_dup.density, g_dup.features):
        tensor.data[1].copy_(tensor.data[0])
    out_new_obj = _run(on, g_dup, batch, fid=5)
    st = _stats(on)
    assert st["cache_hit"] == 0
    assert st["num_fibers"] == n - 1
    _assert_parity(out_new_obj, _run(off, g_dup, batch, fid=5))

    # Switching back to the original unique object rebuilds the unique cache.
    out_back_unique = _run(on, g, batch, fid=6)
    st = _stats(on)
    assert st["cache_hit"] == 0
    assert st["num_fibers"] == n
    _assert_parity(out_back_unique, _run(off, g, batch, fid=6))

    # Turn particle 1 into an exact copy of particle 0 via .data (no PyTorch
    # version bump). Skipped calls still render the current mutated tensors
    # correctly, then the periodic digest check detects the duplicate.
    for tensor in (g.positions, g.rotation, g.scale, g.density, g.features):
        tensor.data[1].copy_(tensor.data[0])
    out_mut_skip = _run(on, g, batch, fid=10)
    assert _stats(on)["cache_hit"] == 1
    assert _stats(on)["num_fibers"] == n
    _assert_parity(out_mut_skip, _run(off, g, batch, fid=10))

    for fid in range(11, 26):
        _run(on, g, batch, fid=fid)
        st = _stats(on)
        assert st["cache_hit"] == 1
        assert st["num_fibers"] == n
    # 16 skipped calls after the last check (fid=10 + 11..25); the 17th checks.
    out_mut = _run(on, g, batch, fid=26)
    st = _stats(on)
    assert st["cache_hit"] == 0
    assert st["num_fibers"] == n - 1
    _assert_parity(out_mut, _run(off, g, batch, fid=26))
    out_dup_hit = _run(on, g, batch, fid=60)
    st = _stats(on)
    assert st["cache_hit"] == 1
    assert st["num_fibers"] == n - 1
    _assert_parity(out_dup_hit, _run(off, g, batch, fid=60))


def test_unique_fallback_and_tie_split_shortcut(tracers, batch_cls):
    on, off = tracers
    batch = _make_batch(batch_cls)
    gen = torch.Generator(device="cuda").manual_seed(321)
    n = 32
    pos = (torch.rand((n, 3), generator=gen, device="cuda") - 0.5) * 1.5
    pos[:, 2] = (torch.rand(n, generator=gen, device="cuda") - 0.5) * 0.8
    rot = torch.nn.functional.normalize(torch.randn((n, 4), generator=gen, device="cuda"), dim=-1)
    raw_scale = torch.log(torch.full((n, 3), 0.05, device="cuda"))
    raw_density = torch.full((n, 1), -1.5, device="cuda")
    feats = _dc_features(0.2 + 0.6 * torch.rand((n, 3), generator=gen, device="cuda"))
    g = _Gaussians(pos, rot, raw_scale, raw_density, feats)
    _run(on, g, batch)
    _run(on, g, batch, fid=1)  # skip window active
    assert _stats(on)["cache_hit"] == 1

    # A fallback (train/grad) call clears the unique shortcut; an in-place
    # mutation to a duplicate is detected on the very next inference call.
    with torch.no_grad():
        on.render(g, batch, train=True, frame_id=2)
    assert _stats(on)["enabled"] == 0
    for tensor in (g.positions, g.rotation, g.scale, g.density, g.features):
        tensor.data[1].copy_(tensor.data[0])
    out_mut = _run(on, g, batch, fid=3)
    st = _stats(on)
    assert st["cache_hit"] == 0
    assert st["num_fibers"] == n - 1
    _assert_parity(out_mut, _run(off, g, batch, fid=3))

    # A tie-split R == N cache entry (not an originally unique scene) also
    # takes the unique shortcut safely, including across a camera change.
    pos_tie = torch.tensor([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]], device="cuda")
    g_tie = _activated_gaussians(pos_tie, scale=0.35, density=0.45)
    out_tie = _run(on, g_tie, batch, fid=4)
    st = _stats(on)
    assert st["cache_hit"] == 0
    assert st["num_fibers"] == 3
    _assert_parity(out_tie, _run(off, g_tie, batch, fid=4))
    out_tie2 = _run(on, g_tie, batch, fid=5)
    st = _stats(on)
    assert st["cache_hit"] == 1
    assert st["num_fibers"] == 3
    _assert_parity(out_tie2, _run(off, g_tie, batch, fid=5))
    batch_rot = _make_batch(batch_cls, cam_rot=_yaw_basis(30.0))
    out_tie_rot = _run(on, g_tie, batch_rot, fid=6)
    assert _stats(on)["cache_hit"] == 1
    _assert_parity(out_tie_rot, _run(off, g_tie, batch_rot, fid=6))


def test_fiber_identity_cache_releases_dropped_model(tracers, batch_cls):
    on, _ = tracers
    batch = _make_batch(batch_cls)
    g = _activated_gaussians(torch.zeros((2, 3), device="cuda"))
    g.renderer = on  # mimic MixtureOfGaussians owning its tracer
    _run(on, g, batch, fid=0)
    st = _stats(on)
    assert st["enabled"] == 1
    assert st["num_fibers"] == 1

    ref = weakref.ref(g)
    del g
    gc.collect()
    assert ref() is None

    # The tracer remains live and usable after the cached model is released.
    out = _run(on, _activated_gaussians(torch.zeros((2, 3), device="cuda")), batch, fid=1)
    assert _stats(on)["num_fibers"] == 1
    assert out["pred_features"].shape[0] == 1


_CLEAN_COMMON = textwrap.dedent(r"""
    import os
    import sys

    root = os.environ["THREEDGUT_REPO_ROOT"]
    sys.path.insert(0, root)

    import torch  # noqa: F401
    import threedgrut.utils.misc  # noqa: F401
    from omegaconf import OmegaConf


    def _conf(fiber_reuse):
        base = OmegaConf.load(os.path.join(root, "configs", "base_gs.yaml"))
        render = OmegaConf.merge(
            OmegaConf.load(os.path.join(root, "configs", "render", "3dgrt.yaml")),
            OmegaConf.load(os.path.join(root, "configs", "render", "3dgut.yaml")),
        )
        base.pop("defaults", None)
        render.pop("defaults", None)
        conf = OmegaConf.merge(base, {"render": render})
        conf.model.progressive_training.init_n_features = 3
        conf.render.splat.fiber_reuse = bool(fiber_reuse)
        return conf
    """)

_REAL_PLUGIN_PREFIX = textwrap.dedent(r"""
    import importlib.util

    import threedgut_tracer

    spec = importlib.util.spec_from_file_location(
        "threedgut_tracer.lib3dgut_cc", os.environ["THREEDGUT_PLUGIN_PATH"]
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules["threedgut_tracer.lib3dgut_cc"] = plugin
    spec.loader.exec_module(plugin)
    threedgut_tracer.lib3dgut_cc = plugin
    """)

_REAL_PLUGIN_ORDER_BODY = textwrap.dedent(r"""
    from threedgut_tracer.tracer import Tracer

    support = bool(plugin.fiber_reuse_compiled())
    order = os.environ["THREEDGUT_ORDER"]
    conf_off = _conf(False)
    conf_on = _conf(True)


    def expect_rejected():
        try:
            Tracer(conf_on)
        except RuntimeError as exc:
            assert "compiled without fiber-reuse support" in str(exc), str(exc)
        else:
            raise SystemExit("compile-off plugin accepted fiber_reuse=true")


    if order == "on_then_off":
        if support:
            assert Tracer(conf_on)._fiber_reuse_enabled is True
            assert Tracer(conf_off)._fiber_reuse_enabled is False
        else:
            expect_rejected()
            assert Tracer(conf_off)._fiber_reuse_enabled is False
    else:
        assert order == "off_then_on"
        assert Tracer(conf_off)._fiber_reuse_enabled is False
        if support:
            assert Tracer(conf_on)._fiber_reuse_enabled is True
        else:
            expect_rejected()
    print("ORDER_OK", order, support)
    """)

_FAKE_OFF_PLUGIN_PREFIX = textwrap.dedent(r"""
    import types

    import threedgut_tracer

    fake = types.ModuleType("threedgut_tracer.lib3dgut_cc")
    fake.fiber_reuse_compiled = lambda: False


    class _DummySplatRaster:
        def __init__(self, conf):
            self.conf = conf


    fake.SplatRaster = _DummySplatRaster
    sys.modules["threedgut_tracer.lib3dgut_cc"] = fake
    threedgut_tracer.lib3dgut_cc = fake
    """)

_COMPILE_OFF_ORDER_BODY = textwrap.dedent(r"""
    from threedgut_tracer.tracer import Tracer

    off = Tracer(_conf(False))
    assert off._fiber_reuse_enabled is False
    try:
        Tracer(_conf(True))
    except RuntimeError as exc:
        assert "compiled without fiber-reuse support" in str(exc), str(exc)
    else:
        raise SystemExit("compile-off plugin accepted fiber_reuse=true")
    print("COMPILE_OFF_ORDER_OK")
    """)

_REAL_PLUGIN_ORDER_SCRIPT = _CLEAN_COMMON + _REAL_PLUGIN_PREFIX + _REAL_PLUGIN_ORDER_BODY
_COMPILE_OFF_ORDER_SCRIPT = _CLEAN_COMMON + _FAKE_OFF_PLUGIN_PREFIX + _COMPILE_OFF_ORDER_BODY


def _run_clean_python(script, extra_env=None):
    env = os.environ.copy()
    env["THREEDGUT_REPO_ROOT"] = str(_REPO_ROOT)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert (
        proc.returncode == 0
    ), f"clean-process check failed (exit {proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return proc.stdout


@pytest.mark.parametrize("order", ["on_then_off", "off_then_on"])
def test_plugin_construction_order_in_clean_process(tracers, order):
    from threedgut_tracer import tracer as tracer_mod

    plugin_path = os.path.abspath(tracer_mod._3dgut_plugin.__file__)
    out = _run_clean_python(
        _REAL_PLUGIN_ORDER_SCRIPT,
        extra_env={"THREEDGUT_ORDER": order, "THREEDGUT_PLUGIN_PATH": plugin_path},
    )
    assert "ORDER_OK" in out


def test_loader_rejects_compile_off_plugin_off_then_on_in_clean_process():
    out = _run_clean_python(_COMPILE_OFF_ORDER_SCRIPT)
    assert "COMPILE_OFF_ORDER_OK" in out
