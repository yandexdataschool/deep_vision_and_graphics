# Adaptive Density in Gaussian Splatting

**Open [assignment.ipynb](assignment.ipynb).** Fit the supplied photograph first. Then reuse the same adaptive density policy to turn an unmasked multi-view studio reconstruction into a goat you can render on any background.

## Start here

**Colab:** Extract `assignment.ipynb` from `splat-lab-student.zip` and open the notebook in Colab. Select a GPU runtime. The first cell checks for CUDA. The second installs gsplat; the next cell reuses the extracted lab folder or prompts for the same ZIP. No individual scripts or images need uploading. Download your completed notebook and any results you want to keep before the runtime expires.

**Local alternative:** Extract the entire ZIP. From the folder containing `assignment.ipynb`, on Linux x86-64 with Python 3.10 and a compatible NVIDIA GPU:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-cu124.txt
python -m pip install jupyterlab
python -m jupyterlab assignment.ipynb
```

With the local environment installed, run the CUDA check, skip only the Colab installation cell, then run the data cell; it uses the extracted folder beside the notebook. The suggested wheels target CUDA 12.4 and `gsplat==1.5.3`. For other PyTorch/CUDA builds use a [matching gsplat wheel](https://docs.gsplat.studio/whl/gsplat/). The assignment requires CUDA; the supplied tensor exercises can still use CPU tensors. No external data download, segmentation model or SfM software is needed.

## What to do

1. **Inspect one fixed-density training step.** Inspect the projected-center gradients, visibility, sizes and opacity logits. Then fit 768 planar ellipses to `input_bg.png` (1448×1086). Inspect the reconstruction and error map, then pick a feature and record a native-pixel crop before viewing the adaptive result.
2. **Try pruning first.** Implement `prune_mask`, predict which of five example rows survive, and inspect how many splats your trained baseline would lose. This does not change the baseline.
3. **Build the growth rule.** Implement `observe` and follow three splats through two views. Use those observations in `select_growth` and compare the decisions with two slots versus one. Finally implement `children` to turn those decisions into new rows. The scaffold handles the rasterizer, Adam moments, opacity resets and tensor resizing.
4. **Compare the three controlled fits.** Compare `fixed-small` (768 throughout), `adaptive` (same sparse start, cap 16,384), and `fixed-dense` (16,384 from the beginning). Use the same 30,000 updates, image, seed, learning rates and reset schedule. Report image-fit PSNR, active training seconds, initial/final splat counts, and edit counts. Compare the same crop and show the actual parent-selection overlay. What does the same-start control test? What does the similar-final-size control test instead? An optional uncapped fit is not required.
5. **Transfer to 3D.** First run the short RGB-only training example with fixed density and a white background. Restart independently from the same sparse checkpoint for each scored run. Implement `masked_loss` using premultiplied training cutouts, shared random RGB backgrounds, foreground-aware RGB L1 and explicit opacity L1. Run `masked-only` (fixed topology) and `adaptive` (clone, split and prune) with the same masked loss from `inputs/init/studio-8192.pt` (a fixed uniform subset of 8,192 of the original 50,416 splats) at native 768px. Use 16,000 matched steps and a 65,536 adaptive cap by default. Optionally compare 4,000 vs 16,000 matched steps or, separately, 16,384 vs 65,536 adaptive splats (CLI: `--steps` and `--cap-3d`). Keep the seed fixed, then compare the two final navy renders, goat PSNR, silhouette IoU and outside opacity on nine held-out frames. Report time and splat count; inspect the same unscored novel pose.

**Submit:** the completed notebook with five implementations, the measured 2D table, matched crop, edit overlay, paired final 3D scores and renders and brief answers to the interpretation prompts. Answer the questions in the notebook and state any changed budgets. There is no score threshold to beat. Use a fresh work directory for each experiment.

## Script alternative

Use either notebook cells **or** `student.py` (no need to do both). The fixed controls need no solution. In a shell:

```bash
python train.py 2d fixed-small --out work/fixed-small
# Fill the TODOs in student.py
python train.py 2d adaptive --out work/adaptive
python train.py 2d fixed-dense --out work/fixed-dense
python train.py 3d masked-only --out work/masked-only
python train.py 3d adaptive --out work/masked-adaptive
```

Each run writes `config.json`, `result.json`, and `splats.pt`. Image fits also save the reconstruction and amplified absolute error; the adaptive run saves pre-edit parent centers/masks. The 3D fit saves per-frame scores under `before/` and `after/`, the raw scored PLY, and `novel.png`. Use the gathered measurements and figures for the same submission as the notebook. A short `--steps 600` is useful for debugging, but match budgets for the actual comparison.

**What the scores mean:** 2D PSNR is in-sample on the known image. 3D goat PSNR is computed within a separate held-out matte per observed frame, then averaged in dB. Hold out frames 4,12,20,28,36,44,52,60,68 before calibration; only the remaining 63 views and their own training mattes enter training. The held-out poses are interpolated. Evaluation masks never mask the rendered model, and there is no post-export cleanup in the reported scores.
