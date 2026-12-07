<div align="center">

# Progressive Multi-Scale Context-aware Hybrid Framework for 3D Lung Nodule Segmentation

**Official PyTorch implementation of PMSCA**

<img src="Graphical Abstract.png" width="95%"/>

**A hybrid CNN–Transformer architecture with a SAFA multi-scale fusion module and an adaptive CT preprocessing pipeline for segmenting small lung nodules (3–6 mm)**

[![Paper](https://img.shields.io/badge/Paper-Biomed.%20Signal%20Process.%20Control-green)](https://www.sciencedirect.com/science/article/abs/pii/S1746809426024523)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-orange)](https://pytorch.org/)

</div>

---

## 📰 News

- **[2026]** The paper is published in **Biomedical Signal Processing and Control** (Elsevier). [Read the paper](https://www.sciencedirect.com/science/article/abs/pii/S1746809426024523)
- **[2025]** Code released: model architecture and preprocessing pipeline.

---

## 📄 Paper

> **Progressive Multi-Scale Context-aware Hybrid Framework for 3D Lung Nodule Segmentation**
> Faizan Ahmad, *et al.* <!-- TODO: full author list -->
> *Biomedical Signal Processing and Control*, 2026.
> [[Paper]](https://www.sciencedirect.com/science/article/abs/pii/S1746809426024523) · [[Code]](https://github.com/ahmadfaizan1990/PMSCA) · DOI: [10.1016/j.bspc.2026.XXXXXX](https://doi.org/10.1016/j.bspc.2026.XXXXXX) <!-- TODO: DOI -->

---

## 🔍 Overview

Small pulmonary nodules (3–6 mm) are hard to segment in CT. They take up only a few voxels, have low contrast against the surrounding tissue and often touch vessels or the pleura. **PMSCA** tackles this with two parts that work together:

1. **An adaptive preprocessing pipeline.** It standardises resolution and intensity across scanners and enhances faint nodule boundaries before the network sees the data.
2. **A hybrid CNN–Transformer segmentation network.** It combines local convolutional features with global self-attention. A **SAFA** module fuses context from several scales progressively.

### Key components

| Component | Description |
|---|---|
| **ConvNeXt-style encoder** | Four hierarchical stages (depths `[3, 3, 9, 3]`, widths `96 → 768`). Each block uses 7×7 depthwise convolutions, LayerNorm, an inverted-bottleneck MLP and stochastic depth (DropPath). |
| **SAFA module** | Spatial-Attention Feature Aggregation. Projects multi-scale encoder features (stages 2–4) to a common resolution, concatenates them and re-weights them with a spatial attention map (average + max pooling) before fusion. |
| **Transformer bottleneck** | Multi-head self-attention layers on the fused features. They capture long-range anatomical context that convolutions alone miss. |
| **Progressive decoder** | Upsampling path with skip connections that restores spatial detail step by step. |
| **Deep supervision** | Auxiliary segmentation heads at the intermediate decoder stages. They give extra gradient signal, which helps training for very small targets. |

### Preprocessing pipeline

| Step | Operation | Setting |
|---|---|---|
| 1 | Isotropic resampling (B-spline for CT, nearest-neighbour for masks) | 0.5 × 0.5 × 0.5 mm |
| 2 | HU windowing | [−1000, 400] HU |
| 3 | 3D CLAHE (adaptive contrast enhancement) | kernel 8×8×8, clip limit 2.0 |
| 4 | Edge-preserving bilateral filtering | σ<sub>s</sub> = 1.0 mm, σ<sub>r</sub> = 50 HU |
| 5 | Light Gaussian smoothing | σ = 0.5 mm |
| 6 | Robust z-score normalisation | 5th–95th percentile statistics |
| 7 | Augmentation (training only) | random 3D rotation ±15°, intensity shift ΔI ~ N(0, 0.25²) |

---

## 📁 Repository Structure

```
PMSCA/
├── model.py               # Hybrid CNN–Transformer network (encoder, SAFA, Transformer, decoder, deep supervision)
├── preprocessing.py       # Adaptive CT preprocessing and augmentation pipeline (LIDC-IDRI / LNDb)
├── Graphical Abstract.png # Graphical abstract of the paper
├── LICENSE                # MIT License
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/ahmadfaizan1990/PMSCA.git
cd PMSCA

# 2. (Recommended) create an environment
conda create -n pmsca python=3.10 -y
conda activate pmsca

# 3. Install PyTorch (choose the build that matches your CUDA version: https://pytorch.org/get-started/locally/)
pip install torch==2.1.0 torchvision==0.16.0

# 4. Install the remaining dependencies
pip install "numpy<2.0" scipy SimpleITK scikit-image tqdm
```

> **Note:** `preprocessing.py` uses `ndarray.ptp()`, which was removed in NumPy 2.0. Install `numpy<2.0` as shown above.

**Tested environment:** Python 3.9–3.10, PyTorch 2.1, CUDA 11.8 / 12.1.

---

## 🗂️ Datasets

The framework was developed and evaluated on two public chest CT datasets:

| Dataset | Description | Access |
|---|---|---|
| **LIDC-IDRI** | 1,018 thoracic CT scans with nodule annotations from up to four radiologists | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/) |
| **LNDb** | Chest CT scans from the LNDb challenge, with radiologist nodule segmentations | [LNDb Grand Challenge](https://lndb.grand-challenge.org/) |

Download the datasets from their official sources and agree to their data-use terms. Convert the CT volumes and the nodule masks to a SimpleITK-readable format (e.g. `.nii.gz` or `.mhd`). One way to lay them out:

```
data/
├── LIDC-IDRI/
│   ├── CT_scans/       # LIDC-IDRI-0001.nii.gz, ...
│   └── Annotations/    # LIDC-IDRI-0001_mask.nii.gz, ...
└── LNDb/
    ├── CT/
    └── masks/
```

---

## 🚀 Usage

### 1. Preprocess CT scans

Process a single scan:

```python
from preprocessing import preprocess_lidc_lndb_scan

ct, mask, spacing = preprocess_lidc_lndb_scan(
    ct_path="data/LIDC-IDRI/CT_scans/LIDC-IDRI-0001.nii.gz",
    label_path="data/LIDC-IDRI/Annotations/LIDC-IDRI-0001_mask.nii.gz",
    save_dir="preprocessed_05mm/LIDC-IDRI-0001",
    apply_augmentation=False,   # set True only when generating training samples
)
# Writes ct_preprocessed.nii.gz and label_preprocessed.nii.gz to save_dir
```

To process a whole dataset, edit the paths in the `__main__` block of `preprocessing.py`, fill `all_ct_paths` with your scan paths and run:

```bash
python preprocessing.py
```

All preprocessing settings are constants at the top of `preprocessing.py` (`TARGET_SPACING`, `CROP_INTENSITY_RANGE`, `CLAHE_CLIP_LIMIT`, …). You can change them there.

### 2. Build the model

```python
import torch
from model import LungNoduleSegmentationModel

model = LungNoduleSegmentationModel(
    in_channels=1,
    out_channels=1,
    base_dim=96,                  # encoder widths: 96, 192, 384, 768
    layer_nums=[3, 3, 9, 3],      # blocks per encoder stage
    drops=[0.1, 0.1, 0.2, 0.2],   # stochastic-depth rates per stage
)

x = torch.rand(1, 1, 512, 512)    # (batch, channel, H, W) CT input

model.train()
out, aux_outputs = model(x)       # main prediction + deep-supervision outputs

model.eval()
with torch.no_grad():
    logits = model(x)             # (1, 1, 512, 512)
    prob = torch.sigmoid(logits)
```

During training, the model returns the main prediction and a list of auxiliary deep-supervision outputs. In evaluation mode it returns only the main prediction.

---

## 📊 Results

Quantitative results on **LIDC-IDRI** and **LNDb**, the comparisons with state-of-the-art methods and the ablation studies are reported in the [paper](https://www.sciencedirect.com/science/article/abs/pii/S1746809426024523).

<!--
TODO: add the main results table from the paper, e.g.

| Dataset   | Dice (%) | IoU (%) | Sensitivity (%) | HD95 (mm) |
|-----------|---------:|--------:|----------------:|----------:|
| LIDC-IDRI |          |         |                 |           |
| LNDb      |          |         |                 |           |
-->

---

## 📝 Citation

If you find this work or code useful, please cite our paper:

```bibtex
@article{ahmad2026pmsca,
  title   = {Progressive Multi-Scale Context-aware Hybrid Framework for 3D Lung Nodule Segmentation},
  author  = {Ahmad, Faizan and others},
  journal = {Biomedical Signal Processing and Control},
  volume  = {XXX},
  pages   = {XXXXXX},
  year    = {2026},
  publisher = {Elsevier},
  doi     = {10.1016/j.bspc.2026.XXXXXX}
}
```

---

## 📜 License

This project is released under the [MIT License](LICENSE).

The LIDC-IDRI and LNDb datasets are subject to their own licences and data-use agreements. Please follow them when you use the data.

---

## 🙏 Acknowledgements

- The **LIDC-IDRI** consortium and **The Cancer Imaging Archive (TCIA)** for making the dataset public.
- The organisers of the **LNDb** challenge.
- The authors of [ConvNeXt](https://github.com/facebookresearch/ConvNeXt), [SimpleITK](https://simpleitk.org/) and [scikit-image](https://scikit-image.org/), whose work this implementation builds on.

---

## 📬 Contact

For questions or issues, please [open an issue](https://github.com/ahmadfaizan1990/PMSCA/issues) or contact **Faizan Ahmad** <!-- TODO: email -->.

<div align="center">

⭐ If this repository helps your research, please consider giving it a star!

</div>
