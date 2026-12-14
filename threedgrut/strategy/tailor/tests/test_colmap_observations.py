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

import struct

import numpy as np
import pytest
from PIL import Image

from threedgrut.datasets.dataset_colmap import ColmapDataset
from threedgrut.datasets.utils import (
    read_colmap_points3D_binary,
    read_colmap_points3D_text,
)
from threedgrut.strategy.tailor.colmap_observations import read_training_observations
from threedgrut.strategy.tailor.config import prepare_coverage

# Cameras store (width, height, fx, fy). Images have identity rotation and lie on the x axis.
CAMERAS = {7: (19, 13, 20, 16), 10: (12, 8, 8, 10), 23: (8, 6, 8, 6)}
LARGE_ID = 2**53 + 1
POINTS = {LARGE_ID: (0.5, 2, 4), 42: (5, 5, 2), 7: (-3, 0, 6), 900: (1, 1, 5)}
IMAGES = [
    # image ID, camera ID, name, center x, observed point IDs
    (19, 10, "right/z.png", 3, ()),
    (115, 7, "left/shared.png", 1, (900, -1, LARGE_ID, 900)),
    (321, 23, "aux/only.png", -1, (42,)),
    (71, 7, "left/held.png", 0, (7,)),
    (25, 7, "right/shared.png", 2, (LARGE_ID,)),
]


def _track(point_id):
    return [
        (image_id, index)
        for image_id, _, _, _, observations in IMAGES
        for index, observed in enumerate(observations)
        if observed == point_id
    ]


def _write_text(sparse):
    with (sparse / "cameras.txt").open("w") as f:
        for camera, (w, h, fx, fy) in CAMERAS.items():
            print(camera, "PINHOLE", w, h, fx, fy, w / 2, h / 2, file=f)
    with (sparse / "images.txt").open("w") as f:
        for image_id, camera, name, x, ids in IMAGES:
            print(image_id, 1, 0, 0, 0, -x, 0, 0, camera, name, file=f)
            print(" ".join(f"0 0 {point_id}" for point_id in ids), file=f)
    with (sparse / "points3D.txt").open("w") as f:
        for point_id, xyz in POINTS.items():
            track = " ".join(f"{image_id} {index}" for image_id, index in _track(point_id))
            print(point_id, *xyz, 31, 32, 33, 0.25, track, file=f)


def _write_binary(sparse):
    with (sparse / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(CAMERAS)))
        for camera, (w, h, fx, fy) in CAMERAS.items():
            f.write(struct.pack("<iiQQ4d", camera, 1, w, h, fx, fy, w / 2, h / 2))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(IMAGES)))
        for image_id, camera, name, x, ids in IMAGES:
            f.write(struct.pack("<i7di", image_id, 1, 0, 0, 0, -x, 0, 0, camera))
            f.write(name.encode() + b"\0")
            f.write(struct.pack("<Q", len(ids)))
            for point_id in ids:
                f.write(struct.pack("<ddq", 0, 0, point_id))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(POINTS)))
        for point_id, xyz in POINTS.items():
            track = _track(point_id)
            f.write(struct.pack("<Q3d3BdQ", point_id, *xyz, 31, 32, 33, 0.25, len(track)))
            for image_id, index in track:
                f.write(struct.pack("<ii", image_id, index))


@pytest.fixture(params=["txt", "bin"])
def scene(tmp_path, request):
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    if request.param == "txt":
        _write_text(sparse)
    else:
        _write_binary(sparse)
    for _, camera, name, _, _ in IMAGES:
        w, h, _, _ = CAMERAS[camera]
        path = tmp_path / "images_2" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", ((w + 1) // 2, (h + 1) // 2)).save(path)
    return tmp_path


def test_training_observations(scene):
    dataset = ColmapDataset(scene, device="cpu", downsample_factor=2, camera_ids=[7, 10], test_split_interval=4)
    obs = read_training_observations(dataset)

    assert obs.image_names == ("left/shared.png", "right/shared.png", "right/z.png")
    assert obs.image_ids == (115, 25, 19)
    assert obs.point_ids.tolist() == [LARGE_ID, 900]
    np.testing.assert_array_equal(obs.xyz, [POINTS[LARGE_ID], POINTS[900]])
    assert [rows.tolist() for rows in obs.point_rows_by_view] == [[0, 1], [0], []]
    np.testing.assert_array_equal(obs.image_sizes, [(10, 7), (10, 7), (6, 4)])
    np.testing.assert_array_equal(obs.focal_lengths, [(10, 8), (10, 8), (4, 5)])
    np.testing.assert_array_equal(obs.centers, [(1, 0, 0), (2, 0, 0), (3, 0, 0)])


def test_normalized_scene_without_holdout(scene):
    dataset = ColmapDataset(
        scene, device="cpu", downsample_factor=2, camera_ids=[7, 10], test_split_interval=-1, normalize_world_space=True
    )
    obs = read_training_observations(dataset)
    assert obs.image_ids == (71, 115, 25, 19)
    assert obs.point_ids.tolist() == [LARGE_ID, 7, 900]
    assert [rows.tolist() for rows in obs.point_rows_by_view] == [[1], [0, 2], [0], []]

    transform = dataset.get_world_normalization_transform()
    assert not np.allclose(transform, np.eye(4))
    points = np.array([POINTS[LARGE_ID], POINTS[7], POINTS[900]])
    centers = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)])
    np.testing.assert_allclose(obs.xyz, points @ transform[:3, :3].T + transform[:3, 3])
    np.testing.assert_allclose(obs.centers, centers @ transform[:3, :3].T + transform[:3, 3], atol=1e-6)


def test_no_training_observations(scene):
    dataset = ColmapDataset(scene, device="cpu", downsample_factor=2, camera_ids=[10], test_split_interval=0)
    with pytest.raises(ValueError, match="No COLMAP point observations in the training split"):
        read_training_observations(dataset)


def test_coverage_uses_training_cameras(scene):
    dataset = ColmapDataset(scene, device="cpu", downsample_factor=2, camera_ids=[7, 10], test_split_interval=4)
    coverage = prepare_coverage(dataset)
    assert coverage.exploration_cap > 0
    assert set(coverage.weights_by_filename) == {"left/shared.png", "right/shared.png", "right/z.png"}
    assert coverage.weights_by_filename["right/z.png"] == 0

    params = dataset.intrinsics[7][0]
    params["radial_coeffs"][0] = 0.1
    with pytest.raises(ValueError, match="camera 7.*radial_coeffs"):
        prepare_coverage(dataset)
    params["radial_coeffs"][0] = 0.0
    params["shutter_type"] = "ROLLING"
    with pytest.raises(ValueError, match="global-shutter.*camera 7"):
        prepare_coverage(dataset)


def test_default_point_reader(scene):
    (path,) = (scene / "sparse" / "0").glob("points3D.*")
    reader = read_colmap_points3D_binary if path.suffix == ".bin" else read_colmap_points3D_text
    xyz, rgb, errors = reader(path)
    np.testing.assert_array_equal(xyz, list(POINTS.values()))
    np.testing.assert_array_equal(rgb, [[31, 32, 33]] * len(POINTS))
    np.testing.assert_array_equal(errors, [[0.25]] * len(POINTS))
