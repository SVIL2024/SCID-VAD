<div align="center">

# SCID-VAD: Radar-Inspired Clutter Cancellation and Calibrated CFAR Supervision for Weakly Supervised Video Anomaly Detection

<p align="center">
  <b>Shilong Du</b><sup>1</sup>, <b>Shifeng Li</b><sup>1,*</sup>, <b>Drukdron Tsomo</b><sup>2</sup>, <b>Zhenshuo Chen</b><sup>1</sup>, and <b>Yuhang Xie</b><sup>1</sup><br>
  <sup>1</sup>Bohai University &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>2</sup>Minzu University of China &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>*</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.6%20%7C%20CUDA%2012.4-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <a href="#weights"><img src="https://img.shields.io/badge/Weights-Quark_Drive-1E88E5.svg" alt="Weights"></a>
  <a href="#datasets"><img src="https://img.shields.io/badge/Dataset-Quark_Drive-1E88E5.svg" alt="Dataset"></a>
  <a href="https://github.com/nwpu-zxr/VadCLIP"><img src="https://img.shields.io/badge/Backbone-VadCLIP-2E7D32.svg" alt="VadCLIP"></a>
</p>

<p align="center">
  <a href="#results">Results</a> &bull;
  <a href="#weights">Weights</a> &bull;
  <a href="#datasets">Datasets</a> &bull;
  <a href="#usage">Usage</a> &bull;
  <a href="#structure">Structure</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

Official PyTorch implementation of **SCID-VAD** (*Shrinkage Clutter-Cancelled Innovation and CFAR Detection*) for weakly supervised video anomaly detection. Attaching four lightweight radar-inspired modules (log-Doppler calibration, adaptive innovation graph, R-CFAR supervision, and EB-STAP null-steering) to a dual-branch frozen CLIP (`ViT-B/16`) backbone adds only **+1,028 active trainable parameters** (+0.008% on UCF-Crime, +0.011% on XD-Violence) under a single unified hyperparameter configuration.

<p align="center">
  <img src="./assets/fig2_framework.png" width="96%" alt="SCID-VAD Framework">
</p>

---

## Results

### In-Domain Performance

| Dataset | Model | AUC (%) | AP (%) | W-AUC (%) | Short-AUC (%) | Bleeding (%) ↓ | Params |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCF-Crime | Baseline | 87.89 | 30.97 | 68.45 | 60.79 | 76.6 | 12,642,306 |
| UCF-Crime | **SCID-VAD** | **88.65** | **34.98** | **71.80** | **67.84** | **38.4** | 12,643,334 (+1,028) |
| XD-Violence | Baseline | 94.49 | 83.99 | 72.18 | 72.01 | 58.2 | 9,489,922 |
| XD-Violence | **SCID-VAD** | **95.14** | **85.90** | **75.42** | **78.40** | **28.1** | 9,490,950 (+1,028) |

### Zero-Shot Cross-Domain Transfer (0% Target Adaptation)

| Transfer | Model | AUC<sup>C</sup> (%) | AP<sup>C</sup> (%) | AUC<sup>A</sup> (%) | AP<sup>A</sup> (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| UCF → XD | Baseline | 85.84 | 60.47 | 87.56 | 67.68 |
| UCF → XD | **SCID-VAD** | **86.89** | 59.89 | **88.83** | **71.29** |
| XD → UCF | Baseline | 79.21 | 21.09 | 79.72 | 21.41 |
| XD → UCF | **SCID-VAD** | **80.60** | **23.07** | **80.67** | **22.03** |

---

## Weights

The two best **SCID-VAD** checkpoints (UCF-Crime and XD-Violence) are available on Quark Drive:

- **Link:** https://pan.quark.cn/s/f307b93ef11d
- **Extraction Code:** `fxkc`

---

## Datasets

We use pre-extracted CLIP `ViT-B/16` features for **UCF-Crime** and **XD-Violence** following [VadCLIP](https://github.com/nwpu-zxr/VadCLIP).

| Resource | Link | Note |
| --- | --- | --- |
| **CLIP Features (Quark Drive)** | [Quark Drive](https://pan.quark.cn/s/bb4c76198400) (`VDZT`) | UCF-Crime & XD-Violence features |
| **UCF-Crime** | [Official Page](https://www.crcv.ucf.edu/projects/real-world/) | Upstream dataset |
| **XD-Violence** | [Official Page](https://roc-ng.github.io/XD-Violence/) | Upstream dataset |
| **VadCLIP** | [GitHub](https://github.com/nwpu-zxr/VadCLIP) | Original feature release |

Point `SCID_PACKED_CACHE_DIR` to the packed feature directory (containing `ucf_train/`, `ucf_test/`, `xd_train/`, `xd_test/`, and the four `*_prior.pt` files). If starting from raw `.npy` features (update paths in `list/*.csv` if needed):

```bash
export SCID_PACKED_CACHE_DIR=/path/to/packed_features
export CLIP_CACHE_DIR=/path/to/clip_cache

python scripts/build_packed_cache.py --cache-dir "$SCID_PACKED_CACHE_DIR"
python scripts/compute_doppler_prior.py
```

---

## Usage

Verified with **Python 3.10 / 3.11**, **PyTorch 2.6.0 (CUDA 12.4)**, **RTX 3090 Ti**.

```bash
git clone https://github.com/SVIL2024/SCID-VAD.git
cd SCID-VAD
pip install -r requirements.txt

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export SCID_PACKED_CACHE_DIR=/path/to/packed_features
```

### Training

```bash
# UCF-Crime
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

# XD-Violence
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

### Evaluation & Tests

```bash
pytest tests/test_scid_gates.py tests/test_scid_v2_gates.py
python scripts/verify_5d_official_v2.py
```

---

## Structure

```text
SCID-VAD/
├── assets/fig2_framework.png      # Framework overview
├── list/                          # Split CSVs and GT .npy files
├── scripts/
│   ├── build_packed_cache.py      # Pack CLIP features + normal priors
│   ├── compute_doppler_prior.py   # Train-normal-only Doppler statistics
│   ├── export_fig_data.py         # Export evaluation bundles for figures
│   └── verify_5d_official_v2.py   # Standalone 5D verification
├── src/
│   ├── clip/                      # CLIP ViT-B/16 wrapper
│   ├── utils/                     # Dataset, clutter cancellation, R-CFAR, metrics
│   ├── model.py                   # CLIPVAD with SCID-VAD modules
│   ├── scid_train.py              # Unified training script
│   ├── ucf_test.py                # Official UCF-Crime evaluator
│   └── xd_test.py                 # Official XD-Violence evaluator
├── tests/                         # Unit and gate tests
├── LICENSE
└── requirements.txt
```

---

## Citation

```bibtex
@article{du2026scidvad,
  title={Radar-Inspired Clutter Cancellation and Calibrated CFAR Supervision for Weakly Supervised Video Anomaly Detection},
  author={Du, Shilong and Li, Shifeng and Tsomo, Drukdron and Chen, Zhenshuo and Xie, Yuhang},
  journal={IEEE Transactions on Circuits and Systems for Video Technology (Under Review)},
  year={2026}
}
```

## Acknowledgements

Built upon [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) and [OpenAI CLIP](https://github.com/openai/CLIP). Released under the [MIT License](./LICENSE).
