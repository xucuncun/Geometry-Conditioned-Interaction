# GCI: Geometry-Conditioned Interaction

Remote sensing promptable segmentation enables flexible human-machine interaction in complex Earth observation scenes, but its efficiency can degrade for targets with extreme aspect ratio (Ar) or coverage (Cov). These geometric states destabilize prompt-target correspondence, while current promptable segmentation models do not explicitly represent target geometry.

This repository provides the reproduction code for **Geometry-Conditioned Interaction (GCI)**, a lightweight and interpretable framework for remote sensing interactive test-time adaptation (TTA). GCI estimates Ar and Cov from internal prompt-image interactions, supervises lightweight adaptation with pseudo targets derived from final interaction masks, and converts geometry estimates into geometry-conditioned mask prompts for subsequent decoder refinement.

The GCI code will be publicly released after the paper is accepted.

The repository also includes the **Geometry-Stratified Interactive Evaluation Protocol (GSIEP)**, which evaluates segmentation quality and interaction efficiency across Ar and Cov regimes under a fixed interaction budget.

## Highlights

- Geometry perception estimates target Ar and Cov during interaction.
- Geometry supervision adapts lightweight modules using pseudo geometry targets from final interaction masks.
- Geometry regulation converts geometry estimates into mask prompts for decoder refinement.
- GSIEP reports interactive performance across geometry-stratified Ar and Cov regimes.
- The reproduction path uses a fixed five-interaction budget.

## Repository Structure

```text
.
├── TTA_GSIEP.py          # Main TTA / GSIEP evaluation entry point
├── args.py               # Runtime arguments, excluding fixed GCI settings
├── utils.py              # Dataset, metric, interaction, and TTA utilities
├── boundary_iou.py       # Boundary IoU metric
├── transforms.py         # Image transforms
├── data/                 # Dataset loader code only
├── GCI/                  # GCI model code adapted from SAM2
├── requirements.txt      # Minimal Python dependencies
└── README.md
```

## Installation

Create an environment with Python 3.10 or newer, then install dependencies:

```bash
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA version if the default wheel is not suitable. See the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

## Model Weights

Model weights are not included.

Download SAM2 checkpoints from:

https://github.com/facebookresearch/sam2

Place the SAM2.1 Hiera-L checkpoint at:

```text
GCI/sam2.1_hiera_large.pt
```

If you have a fine-tuned GCI checkpoint, pass it through `--resume`:

```bash
python TTA_GSIEP.py --resume checkpoints/gci_finetuned.pth
```

## Datasets

Datasets are not included. Download them from the official sources:

- iSAID: https://captain-whu.github.io/iSAID/dataset
- RefSegRS: https://huggingface.co/datasets/JessicaYuan/RefSegRS
- RRSIS-D: https://github.com/Lsan2401/RMSIN
- RISBench: https://github.com/HIT-SIRS/CroBIM

Place preprocessed data under:

```text
data/cross_domian_data/
```

Expected evaluation layout:

```text
data/cross_domian_data/
├── RRSIS-D_ar_cov_test/
│   ├── JPEGImages/
│   ├── mask/
│   └── ar_cov.txt
├── RISBench_ar_cov_test/
│   ├── JPEGImages/
│   ├── mask/
│   └── ar_cov.txt
├── RefSegRS_ar_cov_test/
│   ├── JPEGImages/
│   ├── mask/
│   └── ar_cov.txt
└── iSAID_ar_cov_val/
    ├── JPEGImages/
    ├── mask/
    └── ar_cov.txt
```

Each `ar_cov.txt` row should start with the sample identifier and end with the aspect-ratio and coverage values used by GSIEP.

## Usage

Run GCI with GSIEP:

```bash
python TTA_GSIEP.py \
  --img_size 1024 \
  --batch-size 1 \
  --workers 4 \
  --lr 1e-5 \
  --resume checkpoints/gci_finetuned.pth
```

The following settings are fixed in `TTA_GSIEP.py` for reproducibility:

```python
TTA_MODEL_FAMILY = "GCI"
TTA_SAM_TYPE = "sam2.1_hiera_l"
TTA_MODEL_NAME = "GCI"
TTA_SAVE_NAME = "GCI"
TTA_SEED = 0
INTERACTIVE_STEPS = 5
```

You can choose how Ar/Cov values are used during TTA:

```bash
python TTA_GSIEP.py --ar-cov-use pred --ar-cov-choice all
```

Options:

- `--ar-cov-use pred`: use geometry predicted by GCI.
- `--ar-cov-use random`: use random geometry values for ablation.
- `--ar-cov-use target`: use ground-truth geometry values for ablation.
- `--ar-cov-choice all`: use both Ar and Cov heads.
- `--ar-cov-choice ar`: use only Ar.
- `--ar-cov-choice cov`: use only Cov.

The script prints per-dataset and overall interaction metrics to stdout. CSV export, visualization saving, and heat-map export are intentionally removed from the released reproduction path.

## Notes

- This repository contains code only. Checkpoints, datasets, logs, and generated outputs should remain outside version control.
- The default evaluation order is `RRSIS-D`, `RISBench`, `RefSegRS`, and `iSAID`.
- `GCI/sam2.1_hiera_large.pt` is required unless you provide an equivalent checkpoint path through the model-loading code.
