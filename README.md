<div align="center">

# Multi-Person 3D Human Mesh Reconstruction from mmWave Radar

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg?logo=pytorch&logoColor=white)](#installation)

<img src="assets/teaser.gif" width="100%">

</div>

We reconstruct the 3D meshes (SMPL-X) of **multiple people (1–3)** from the radar tensor of a single
commodity mmWave radar (TI IWR6843ISK), without any camera at test time.

The repository contains the full pipeline:

- **Radar processing**: raw ADC data → radar tensor (range FFT, Doppler, beamforming, Cartesian grid).
- **Pseudo ground truth**: radar–camera synchronization and RGB-D pseudo-GT meshes with Multi-HMR.
- **Model**: person heatmap detection with a per-person mesh branch, plus RT-Mesh and other radar HMR baselines.

## Contents

- [Installation](#installation)
- [External Code and Models](#external-code-and-models)
- [Data](#data)
- [Preprocessing](#preprocessing)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Acknowledgements](#acknowledgements)

## Installation

Tested on Ubuntu 24.04 with PyTorch 2.11 and CUDA 12.8 (Python 3.13 for the main environment, 3.10 for Multi-HMR).

```bash
git clone https://github.com/AILAB-RADAR/MultiPerson-3DHMR-mmWaveRadar.git
cd MultiPerson-3DHMR-mmWaveRadar

# Main environment: preprocessing, training, evaluation
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Multi-HMR is only needed to build the pseudo-GT. It uses a separate environment because of its
`numpy` version:

```bash
python -m venv .venv-hmr
.venv-hmr/bin/pip install -r requirements-hmr.txt
```

## External Code and Models

The following are **not included** in this repository. Please download them from the original
sources and follow their licenses.

```bash
# M4Human (RT-Mesh backbone and loss), tested with commit e01b8fe
git clone https://github.com/FanJunqiao/M4Human.git third_party/M4Human

# Multi-HMR (pseudo-GT only); download a checkpoint as described in its README
git clone https://github.com/naver/multi-hmr.git third_party/multi-hmr

# Baselines only
git clone https://github.com/HavocFiXer/mmMesh.git third_party/mmMesh
git clone https://github.com/Andy-Cheng/RT-POSE.git third_party/RT-POSE
```

Download `SMPLX_NEUTRAL.npz` from the [SMPL-X website](https://smpl-x.is.tue.mpg.de) (registration required).

The expected layout is:

```text
body_models/
└── smplx/
    └── SMPLX_NEUTRAL.npz
third_party/
├── M4Human/
├── multi-hmr/
├── mmMesh/      (baselines only)
└── RT-POSE/     (baselines only)
```

## Data

The dataset will be released soon. Place it (or a symlink to it) at `data/` in the repository root.
All commands below are run from the repository root.

```text
data/
├── raw_radar/<session>/<clip>/   # DCA1000 .bin files and the mmWave Studio config
├── raw_rgb/<session>/<clip>/     # color.mp4, depth/, frames.csv, camera_matrix.csv
└── processed/<session>/          # created by the steps below
```

| File | Content |
|---|---|
| `configs/radar_iwr6843isk.yaml` | Radar profile and antenna layout |
| `configs/rt_grid.yaml` | Radar tensor grid (121 × 111 × 34) |
| `configs/rig_extrinsic.yaml` | Camera-to-radar transform |
| `configs/sessions_*.yaml` | Clip list, train / val / test split (`fold`) and person IDs |
| `metadata/people.csv` | Anonymized person IDs and heights |

## Preprocessing

Steps 1 and 2 are shown for the `1107` session; run them the same way for `1012`.

**1. Radar tensor, synchronization and pseudo-GT**

```bash
python build_paired_dataset.py --sessions configs/sessions_1107.yaml \
    --out data/processed/1107 --manifest-out data/processed/1107/manifest.json
```

**2. Refine the pseudo-GT** (depth correction, per-person body shape and height, smoothing)

```bash
python scripts/refine_gt.py --stage positions \
    --processed data/processed/1107 --rgb-root data/raw_rgb/1107
python scripts/refine_gt.py --stage shape_smooth \
    --processed data/processed/1107 --rgb-root data/raw_rgb/1107 \
    --sessions configs/sessions_1107.yaml --heights metadata/people.csv
```

**3. Build the training manifest** and merge sessions

```bash
python scripts/make_manifest_v2.py --inputs data/processed/1107/manifest.json \
    --sessions configs/sessions_1107.yaml --out data/processed/1107/manifest_v2.json
python scripts/make_manifest_v2.py \
    --inputs data/processed/1012/manifest_v2.json data/processed/1107/manifest_v2.json \
    --sessions configs/sessions_1012.yaml configs/sessions_1107.yaml \
    --out data/manifest.json
```

**4. Pseudo-GT quality check** (optional; flagged frames can be excluded with `--exclude-flagged`)

```bash
python scripts/gt_quality.py --manifest data/manifest.json --out data/processed/gt_quality
```

## Training

```bash
python train_multi.py --manifest data/manifest.json \
    --damage-csv data/processed/1012/radar_damage.csv \
    --position final --min-delta 0.1 --train-stride 2 \
    --fill-holes 1 --seed 42 --exp-dir experiments/ours
```

`radar_damage.csv` lists radar frames with packet loss and will be provided with the dataset.
Baselines are trained with the same command and `--model`:

| `--model` | Method |
|---|---|
| `multi` | Ours (default) |
| `rtmesh_oracle` | RT-Mesh, cropped at each ground-truth person |
| `mmmesh_oracle`, `p4trans_oracle`, `rtpose_oracle` | mmMesh, P4Transformer, RT-Pose with the same head |
| `retr_multi` | RETR |

## Evaluation

Test results are saved to `<exp-dir>/test_metrics.json` at the end of training
(MVE, MPJPE, PA-MPJPE, rotation and position error, by number of people and distance).
To evaluate a trained model again:

```bash
python scripts/eval_multi.py --exp experiments/ours --manifest data/manifest.json \
    --position final --folds 2 --name test
```

## Visualization

```bash
# Radar top view next to the camera frame
python scripts/view_rt_bev.py --processed data/processed/1107 --rgb-root data/raw_rgb/1107 \
    --clips <clip> --out vis/rt --video

# Predicted meshes next to the camera frame and the pseudo-GT
python scripts/predict_video.py --exp experiments/ours --manifest data/manifest.json \
    --processed data/processed/1107 --clips <clip>
```

## Repository Structure

```text
├── assets/           # README figure
├── configs/          # radar, grid, extrinsics, sessions
├── metadata/         # person IDs and heights
├── preprocessing/    # raw data reader, signal chain, sync
├── dataset_code/     # datasets and coordinate frames
├── models/           # our model, RT-Mesh backbone, baselines, loss
├── scripts/          # pseudo-GT, evaluation, visualization
├── tests/            # unit tests
├── build_paired_dataset.py
└── train_multi.py
```

## Acknowledgements

This code builds on [M4Human](https://github.com/FanJunqiao/M4Human),
[Multi-HMR](https://github.com/naver/multi-hmr) and [SMPL-X](https://smpl-x.is.tue.mpg.de).
The baselines use [mmMesh](https://github.com/HavocFiXer/mmMesh) and [RT-POSE](https://github.com/Andy-Cheng/RT-POSE).
The raw data reader follows the data layout of TI's mmWave Studio `rawDataReader.m`.
We thank the authors for releasing their code.
