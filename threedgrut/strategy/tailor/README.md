# TailorGS for 3DGUT

Use `strategy=tailor` to train without choosing a Gaussian count. [TailorGS](https://arxiv.org/abs/2609.31248)
sets a growth cap from the coverage and resolution of the training views. It then scores each Gaussian
by how much removing it changes the rendered RGB images. You can reuse the scores to try a smaller model.

## Train on Garden

On a machine with a CUDA-capable NVIDIA GPU, clone with `--recursive` and follow the
[3DGRUT installation instructions](../../../README.md#-1-dependencies-and-installation).
Activate the environment and run the commands from the repository root.

Use undistorted, global-shutter pinhole cameras with sparse COLMAP point tracks. Keep the
`apps/colmap_3dgut` defaults for splat ordering, spherical harmonics, sigmoid density and Adam.
The background must be fixed black or white. Leave post-processing off.

Set `SCENE` to the [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) Garden directory containing
`images_4/` and `sparse/0/`. Set `RUN` to a new output directory.

```bash
python train.py --config-name apps/colmap_3dgut strategy=tailor \
  path="$SCENE" out_dir="$RUN" experiment_name=garden dataset.downsample_factor=4 \
  'checkpoint.iterations=[24000,30000]'
```

Look for `Coverage cap` and `consolidation update=24000` at startup. At 80% of the default
30,000 updates, TailorGS scores the model and saves it before pruning. This checkpoint is the
**teacher**. The next update logs `Tailor selection` with the teacher count, retained count and
fallback status. The final 6,000 updates refine the retained Gaussians at a fixed count.

## Evaluate the final model

Set these variables to the full paths printed by `Saved checkpoint to`. Both files are under
`$RUN/garden/garden-<timestamp>/`.

| Variable | File relative to the run directory |
| --- | --- |
| `FINAL_CKPT` | `ckpt_last.pt` |
| `TEACHER_CKPT` | `ours_24000/ckpt_24000.pt` |

```bash
python render.py --checkpoint "$FINAL_CKPT" --out-dir "$RUN/eval"
```

The evaluator writes `metrics.json` and `ours_30000/renders/` under
`$RUN/eval/garden/garden-<timestamp>/`.

## Try a smaller model

Resume the teacher with a new experiment name. Keep the same scene files, paths, resolution and
training schedule. Only the scored teacher lets you change `strategy.threshold_scale`.

```bash
python train.py --config-name apps/colmap_3dgut strategy=tailor \
  path="$SCENE" out_dir="$RUN" experiment_name=garden_compact dataset.downsample_factor=4 \
  resume="$TEACHER_CKPT" strategy.threshold_scale=2
```

The scale must be finite and positive. Increasing it from the default `1` to `2` doubles the
RGB score threshold and usually keeps fewer Gaussians. If none pass, TailorGS keeps the
highest-scoring 10% (at least one).

This run skips growth and scoring. To evaluate it, set `FINAL_CKPT` to the new `ckpt_last.pt`
under `$RUN/garden_compact/` and repeat the render command.
