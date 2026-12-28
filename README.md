<div align="center">

# SCID-VAD

### Radar-Inspired Clutter Cancellation and Calibrated CFAR Supervision for Weakly Supervised Video Anomaly Detection

**Shilong Du**<sup>1</sup>, **Shifeng Li**<sup>1,\*</sup>, **Drukdron Tsomo**<sup>2</sup>, **Zhenshuo Chen**<sup>1</sup>, **Yuhang Xie**<sup>1</sup>

<sup>1</sup>Bohai University &nbsp;&nbsp; <sup>2</sup>Minzu University of China  
*Submitted to IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*

[![Status](https://img.shields.io/badge/Status-Under%20Review%20(TCSVT)-blue)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20%7C%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<br>

<img src="assets/fig2_framework.png" width="96%" alt="SCID-VAD Framework">

</div>

> **Abstract (TL;DR):** Drawing a variable-level isomorphism to pulsed radar signal processing, **SCID-VAD** attaches four lightweight mechanisms—*(M1) log-Doppler calibration*, *(M2) zero-parameter adaptive innovation graph*, *(M3) radar-calibrated CFAR supervision*, and *(M4) empirical-Bayes STAP null-steering*—to a compact dual-branch frozen CLIP (`ViT-B/16`) backbone with only **+1,028 active trainable parameters** (+0.008% on UCF-Crime, +0.011% on XD-Violence).

---

## News

- **[2026-12]** Code, evaluation scripts, pre-trained best checkpoints, and paper submission prepared for *IEEE TCSVT*.

---

## Highlights

- **Tiny Overhead:** Only **+1,028 active parameters** over the matched VadCLIP baseline; no extra backbone or optical flow.
- **Unified Hyperparameters:** A **single hyperparameter configuration** across both surveillance (UCF-Crime) and cinematic (XD-Violence) benchmarks.
- **Strong Localization & Bleeding Suppression:** Cuts GCN background bleeding roughly in half on both benchmarks while sharply improving short-event (<10%) and low-FPR recall.
- **Domain-Invariant Transfer:** Improves **7 of 8** zero-shot cross-domain transfer metrics with 0% target adaptation.

---

## Model Zoo & Main Results

### In-Domain Performance

| Dataset | Model | AUC (%) | AP (%) | W-AUC (%) | Short-AUC (%) | Bleeding (%) ↓ | Params | Checkpoint |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **UCF-Crime** | Baseline | 87.89 | 30.97 | 68.45 | 60.79 | 76.6 | 12,642,306 | — |
| **UCF-Crime** | **SCID-VAD** | **88.65** | **34.98** | **71.80** | **67.84** | **38.4** | 12,643,334 (+1,028) | [Quark](https://pan.quark.cn/s/f307b93ef11d) (`fxkc`) |
| **XD-Violence** | Baseline | 94.49 | 83.99 | 72.18 | 72.01 | 58.2 | 9,489,922 | — |
| **XD-Violence** | **SCID-VAD** | **95.14** | **85.90** | **75.42** | **78.40** | **28.1** | 9,490,950 (+1,028) | [Quark](https://pan.quark.cn/s/f307b93ef11d) (`fxkc`) |

- **Best Pre-trained Checkpoints (UCF-Crime & XD-Violence):** [Quark Netdisk](https://pan.quark.cn/s/f307b93ef11d) (Extraction code: **`fxkc`**)
- *Statistical significance (2,000× video-clustered paired bootstrap):* XD-Violence ΔAP = **+1.91 pp** (`p < 0.0005`, 100.0% win rate); UCF-Crime ΔAUC = **+0.76 pp** (89.8% win rate), ΔAP = **+4.01 pp** (93.4% win rate).

### Zero-Shot Cross-Domain Transfer (0% Target Adaptation)

| Transfer | Model | AUC<sup>C</sup> (%) | AP<sup>C</sup> (%) | AUC<sup>A</sup> (%) | AP<sup>A</sup> (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| UCF → XD | Baseline | 85.84 | 60.47 | 87.56 | 67.68 |
| UCF → XD | **SCID-VAD** | **86.89** | 59.89 | **88.83** | **71.29** |
| XD → UCF | Baseline | 79.21 | 21.09 | 79.72 | 21.41 |
| XD → UCF | **SCID-VAD** | **80.60** | **23.07** | **80.67** | **22.03** |

---

## Installation

Verified environment: **Python 3.10 / 3.11**, **PyTorch 2.6.0 (CUDA 12.4)**, **NVIDIA RTX 3090 Ti**.

```bash
git clone https://github.com/SVIL2024/SCID-VAD.git
cd SCID-VAD

# 1. Install PyTorch matching your CUDA runtime, e.g.:
# pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Install remaining dependencies
pip install -r requirements.txt
```

---

## Dataset Preparation

We use pre-extracted **CLIP `ViT-B/16`** clip features following [VadCLIP](https://github.com/nwpu-zxr/VadCLIP). Raw videos and features are not committed to Git.

| Resource | Link | Note |
| --- | --- | --- |
| **UCF-Crime & XD-Violence Features (Mirror)** | [Quark Netdisk](https://pan.quark.cn/s/bb4c76198400) (code: **`VDZT`**) | Pre-extracted CLIP `ViT-B/16` features mirror |
| **UCF-Crime (Official)** | [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) | Upstream dataset page |
| **XD-Violence (Official)** | [XD-Violence](https://roc-ng.github.io/XD-Violence/) | Upstream dataset page |
| **VadCLIP Upstream Features** | [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) | Baidu Netdisk (`7yzp` / `v8tw`) & OneDrive |

### Option A: Use the Packed Features Directly

If you download the ready-to-use `packed_features` archive, extract it and point `SCID_PACKED_CACHE_DIR` to the folder containing `ucf_train/`, `ucf_test/`, `xd_train/`, `xd_test/`, and the four `*_prior.pt` files:

```bash
export SCID_PACKED_CACHE_DIR=/path/to/packed_features
export CLIP_CACHE_DIR=/path/to/clip_cache   # will cache ViT-B-16.pt
```

### Option B: Build from Raw VadCLIP `.npy` Features

Place the VadCLIP features under the layout below (or update paths inside `list/*.csv`):

```text
datasets/vadclip/
├── UCF-Crime/UCFClipFeatures/...
└── XD-Violence/
    ├── XDTrainClipFeatures/...
    └── XDTestClipFeatures/...
```

Then pack the features into a bit-exact memory-mapped store and compute **training-normal-only** priors (zero test data used):

```bash
export SCID_PACKED_CACHE_DIR=/path/to/packed_features
export CLIP_CACHE_DIR=/path/to/clip_cache

python scripts/build_packed_cache.py --cache-dir "$SCID_PACKED_CACHE_DIR"
python scripts/compute_doppler_prior.py
```

---

## Quick Start

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SCID_PACKED_CACHE_DIR=/path/to/packed_features
```

### Training (Unified Hyperparameters, 10 Epochs)

**UCF-Crime**
```bash
python src/scid_train.py \
  --dataset ucf --tag r4a_w10_st025_n0 --protocol clean \
  --epoch-restore --eval-step-style orig --deterministic \
  --prior-dir "$SCID_PACKED_CACHE_DIR" \
  --scid-doppler-head gated --adapter-lr-mult 5.0 \
  --scid-innov-graph --scid-graph-mode adapt_mean \
  --scid-rcfar --rcfar-mode and --rcfar-use-zdop \
  --rcfar-weight 1.00 --rcfar-z-thr 2.5 \
  --rcfar-normal-weight 0.5 --rcfar-pos-weight 1.0 --rcfar-ctx-weight 0.25 \
  --scid-stap-null --stap-weight 0.25 --stap-normal-weight 0.0 --stap-null-weight 1.0 \
  --out-dir artifacts/round4_v2 --max-epoch 10
```

**XD-Violence**
```bash
python src/scid_train.py \
  --dataset xd --tag full_10ep --protocol clean \
  --epoch-restore --eval-cadence 50 --eval-step-style orig --deterministic \
  --prior-dir "$SCID_PACKED_CACHE_DIR" \
  --scid-doppler-head gated --adapter-lr-mult 5.0 \
  --scid-innov-graph --scid-graph-mode adapt_mean \
  --scid-rcfar --rcfar-mode and --rcfar-use-zdop \
  --rcfar-weight 1.00 --rcfar-z-thr 2.5 \
  --rcfar-normal-weight 0.5 --rcfar-pos-weight 1.0 --rcfar-ctx-weight 0.25 \
  --scid-stap-null --stap-weight 0.25 --stap-normal-weight 0.0 --stap-null-weight 1.0 \
  --out-dir artifacts/final_5d_v2 --max-epoch 10
```

*(Drop `--epoch-restore` and set `--eval-cadence 99999` for the zero-leakage epoch-end protocol, or omit one `--scid-*` flag for leave-one-out ablations.)*

### Verification & Unit Tests

```bash
# Gate unit tests (mathematical invariants & zero-leakage checks)
pytest tests/test_scid_gates.py tests/test_scid_v2_gates.py

# Standalone 5D verification (SHA-256 of official evaluators, strict reload, latency, cross-domain)
python scripts/verify_5d_official_v2.py
```

---

## Reproducibility Notes

- Unmodified official evaluators (`src/ucf_test.py` and `src/xd_test.py`) are SHA-256 verified inside `scripts/verify_5d_official_v2.py`.
- All normal and Doppler prior statistics are computed **strictly on pure-normal training clips** (`0%` test data).
- Deterministic CUDA execution is enabled via `--deterministic` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Cross-platform scripts honor `SCID_PACKED_CACHE_DIR`, `CLIP_CACHE_DIR`, `SCID_ROOT`, `SCID_REF_CKPT_DIR`, and `SCID_EBH_REF_CKPT`.

---

## Acknowledgements

This codebase builds upon [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) and [OpenAI CLIP](https://github.com/openai/CLIP). We thank the authors for their open-source contributions.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{du2026scidvad,
  title   = {Radar-Inspired Clutter Cancellation and Calibrated CFAR Supervision for Weakly Supervised Video Anomaly Detection},
  author  = {Du, Shilong and Li, Shifeng and Tsomo, Drukdron and Chen, Zhenshuo and Xie, Yuhang},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology (under review)},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE) for academic and research purposes. The UCF-Crime and XD-Violence datasets remain subject to their respective original licenses.
