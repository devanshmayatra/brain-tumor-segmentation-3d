# Brain Tumor Segmentation with a 3D U-Net

A work-in-progress PyTorch project for segmenting tumor regions in multimodal
brain MRI. The data pipeline is implemented and verified through batched 3D
patches. The 3D U-Net, training loop, and evaluation are next.

## Dataset

This project uses **Medical Segmentation Decathlon Task 01 — Brain Tumour**,
a BraTS-derived dataset. The 484 labeled cases are split by case with seed 42:
387 training, 48 validation, and 49 test. Patches are sampled after splitting,
so all patches from a case stay in the same split.

Each scan contains four MRI channels in this order: FLAIR, T1w,
contrast-enhanced T1w, and T2w. The segmentation labels are combined into
three overlapping binary targets.

| Target | Mask labels |
|---|---|
| Whole tumor | 1, 2, 3 |
| Tumor core | 2, 3 |
| Enhancing tumor | 3 |

## What works

- Pair scans and masks by filename and check their spatial shapes and affines.
- Inspect MRI slices with tumor mask overlays.
- Normalize each MRI modality over its nonzero voxels.
- Sample aligned 3D patches using a mix of tumor-centered and uniform random
  crops, with a uniform fallback for empty masks.
- Batch `64 × 64 × 64` patches. A batch of two has scan shape
  `(2, 4, 64, 64, 64)` and target shape `(2, 3, 64, 64, 64)`.

## Setup

The notebook has been run in WSL with Python 3.11 in a Conda environment.

```bash
conda create -n brats-seg python=3.11
conda activate brats-seg
conda install -c conda-forge nibabel matplotlib ipykernel
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

The PyTorch command uses the CUDA 12.8 build used during development.

Download and extract the dataset from the project root:

```bash
mkdir -p data/raw
curl -fL -C - \
  -o data/raw/Task01_BrainTumour.tar \
  https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
tar -xf data/raw/Task01_BrainTumour.tar -C data/raw
```

Open `01_inspect_data.ipynb`, select the `brats-seg` kernel, and run the
cells in order. The notebook expects `imagesTr/`, `labelsTr/`, and
`dataset.json` under `data/raw/Task01_BrainTumour/`.

## Next milestone

Implement the 3D U-Net and verify that it maps four MRI input channels to
three voxel-wise output logits while preserving the patch’s spatial shape.
Then train on patches and evaluate Dice per region on full validation volumes.

## Dataset reference

Antonelli et al., [The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9),
*Nature Communications*, 2022.