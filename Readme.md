# Brain Tumor Segmentation with a 3D U-Net

A PyTorch project that segments three tumor regions from multimodal brain MRI
and reconstructs the predicted masks as interactive 3D surfaces. It compares
U-Net depth, activation functions, patch sizes, and training schedules on a
fixed case-level split of the Medical Segmentation Decathlon brain tumor task.

The selected model is a **two-level 3D U-Net with SiLU**, trained from scratch
on `96³` patches with a 60-epoch cosine learning-rate schedule. Its epoch-50
checkpoint reached **0.8765 mean Dice on 48 validation cases** after
region-specific threshold tuning.

## Interactive 3D demos

Each demo overlays the **ground-truth mask**, the **30-epoch SiLU baseline**,
and the **final tuned model** for the same held-out MRI case. Separate panels
show whole tumor, tumor core, and enhancing tumor. The meshes use marching
cubes, and vertices are mapped into physical coordinates in millimeters using
the label volume’s affine.

![Ground truth, 30-epoch baseline, and final tuned tumor surfaces](figures/demo/tumor_comparison_01.png)

The static preview uses the same camera and scale across each row. Zoom varies
between tumor regions. Download an HTML demo and open it locally to rotate,
zoom, and toggle the surfaces.

- [Interactive 3D demo · case 1]([figures/demo/tumor_comparison_01.html](https://devanshmayatra.github.io/brain-tumor-segmentation-3d/figures/demo/tumor_comparison_01.html))
- [Interactive 3D demo · case 2]([figures/demo/tumor_comparison_02.html](https://devanshmayatra.github.io/brain-tumor-segmentation-3d/figures/demo/tumor_comparison_02.html))
- [Interactive 3D demo · case 3]([figures/demo/tumor_comparison_03.html](https://devanshmayatra.github.io/brain-tumor-segmentation-3d/figures/demo/tumor_comparison_03.html))

## Dataset

This project uses **Medical Segmentation Decathlon Task 01 — Brain Tumour**,
a BraTS-derived dataset. The 484 labeled cases are sorted by case ID and split
before patch sampling. All patches from a case stay in the same split.

| Split | Cases | Purpose |
|---|---:|---|
| Training | 387 | Fit model weights |
| Validation | 48 | Select checkpoints, inference settings, and mask thresholds |
| Held-out test | 49 | Evaluate the frozen configuration |

The project split uses labeled cases from `imagesTr/` and `labelsTr/`. The
dataset’s separate `imagesTs/` directory is outside this evaluation.

Each scan has four channels in this order: FLAIR, T1-weighted,
contrast-enhanced T1-weighted, and T2-weighted MRI. The label map is converted
into three overlapping binary targets.

| Tumor region | Source mask labels |
|---|---|
| Whole tumor | 1, 2, 3 |
| Tumor core | 2, 3 |
| Enhancing tumor | 3 |

## Model and training

The pipeline matches scans and labels by filename, checks spatial alignment,
and normalizes each MRI modality over its nonzero voxels. Training uses aligned
3D crops of the scan and target masks. The patch sampler uses tumor-centered
and uniform random crops, with a uniform fallback for empty masks.

The selected U-Net has two encoder levels with 16 and 32 channels, a
64-channel bottleneck, and skip connections to the decoder. The output head
produces three voxel-wise logits. With batch size 2 and `96³` patches, the
input shape is `(2, 4, 96, 96, 96)` and the output shape is
`(2, 3, 96, 96, 96)`.

| Setting | Value |
|---|---|
| Architecture | Two-level 3D U-Net with SiLU |
| Training patch | `96 × 96 × 96` voxels |
| Batch size | 2 |
| Loss | Binary cross-entropy with logits + soft Dice |
| Optimizer | AdamW |
| Learning-rate schedule | 60-epoch cosine decay from `3e-4` to `1e-5` |
| Checkpoint selection | Mean validation Dice using `64³` windows, stride `32`, and threshold `0.50` |
| Selected checkpoint | Epoch 50 |
| Final sliding-window inference | `96³` windows, stride `48` |
| Final thresholds | Whole `0.70`, core `0.75`, enhancing `0.35` |

Final thresholds are applied independently to the three probability maps.

## Validation results

The table reports the mean of the three region Dice scores across the same
48 validation cases. Each row specifies the inference settings used to
score its selected checkpoint.

| Model | Training patch | Inference window / stride | Mean Dice |
|---|---:|---:|---:|
| Three-level ReLU, 30 epochs | `64³` | `64³` / `32` | 0.8352 |
| Two-level ReLU, 30 epochs | `64³` | `64³` / `32` | 0.8494 |
| Two-level ReLU, 30 epochs | `96³` | `64³` / `32` | 0.8556 |
| Two-level ReLU, 30 epochs | `96³` | `96³` / `48` | 0.8588 |
| Two-level SiLU, 30 epochs | `96³` | `64³` / `32` | 0.8641 |
| Two-level SiLU, 30 epochs | `96³` | `96³` / `48` | 0.8667 |
| Four-level SiLU, 30 epochs | `96³` | `96³` / `48` | 0.8632 |
| Two-level SiLU, 60 epochs | `96³` | `64³` / `32` | 0.8728 |
| Two-level SiLU, 60 epochs | `96³` | `96³` / `48` | 0.8746 |
| **Two-level SiLU, 60 epochs + tuned thresholds** | **`96³`** | **`96³` / `48`** | **0.8765** |

At the matched `96³` / stride `48` inference setting, the two-level SiLU
model scored **0.35 Dice points** above the four-level model in the
30-epoch comparison. Extending the two-level model’s training schedule from
30 to 60 epochs improved mean Dice by **0.79 points** before threshold tuning.

### Final validation Dice by region

| Region | Threshold `0.50` | Selected threshold | Tuned Dice |
|---|---:|---:|---:|
| Whole tumor | 0.9045 | 0.70 | 0.9064 |
| Tumor core | 0.8739 | 0.75 | 0.8769 |
| Enhancing tumor | 0.8453 | 0.35 | 0.8461 |
| **Mean** | **0.8746** | | **0.8765** |

## Held-out evaluation

The held-out evaluation uses the same 49 cases and `96³` / stride `48`
inference for all four configurations.

| Configuration | Checkpoint | Whole / core / enhancing thresholds |
|---|---|---|
| 30-epoch baseline | Epoch 26 of the 30-epoch run | `0.50 / 0.50 / 0.50` |
| Last epoch | Epoch 60 of the 60-epoch run | `0.50 / 0.50 / 0.50` |
| Best checkpoint | Epoch 50 of the 60-epoch run | `0.50 / 0.50 / 0.50` |
| Final tuned model | Epoch 50 of the 60-epoch run | `0.70 / 0.75 / 0.35` |

The evaluation reports Dice by tumor region and writes per-case scores to
`runs/unet3d_2level_silu_patch96_cosine60/heldout_dice_per_case.csv`. A case is
excluded from that region’s mean when both the reference and predicted masks
for the region are empty. The three demo cases are selected by position in
the sorted test split before scoring.

## Setup

The project was developed in WSL with Python 3.11 and the CUDA 12.8 build of
PyTorch.

```bash
conda create -n brats-seg python=3.11
conda activate brats-seg

conda install -c conda-forge nibabel matplotlib ipykernel scikit-image plotly tensorboard
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Download and extract the dataset from the repository root.

```bash
mkdir -p data/raw
curl -fL -C - \
  -o data/raw/Task01_BrainTumour.tar \
  https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
tar -xf data/raw/Task01_BrainTumour.tar -C data/raw
```

The code expects `imagesTr/`, `labelsTr/`, and `dataset.json` under
`data/raw/Task01_BrainTumour/`. To inspect MRI slices, label overlays, and
sampled patches, open `01_inspect_data.ipynb` with the `brats-seg` kernel.

## Reproduce the final training run

From the repository root, run:

```bash
python -u train_2level_silu_patch96_cosine60.py --epochs 60
```

The script saves the split and training configuration, metrics, TensorBoard
logs, `last.pt`, and `best.pt` under
`runs/unet3d_2level_silu_patch96_cosine60/`. If `last.pt` exists, the script
resumes that run. `--epochs` sets the stopping epoch within the fixed
60-epoch cosine schedule.

To compare training curves across runs:

```bash
tensorboard --logdir runs --port 6006
```

Open [TensorBoard](http://localhost:6006).

## Dataset reference

Antonelli et al., [The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9),
*Nature Communications*, 2022.
