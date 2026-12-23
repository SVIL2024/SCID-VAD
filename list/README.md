# Dataset metadata

This directory contains small metadata files; downloaded CLIP feature arrays
live outside the repository.

## Runtime inputs

| Dataset | Train manifest | Test manifest | Frame ground truth |
| --- | --- | --- | --- |
| UCF-Crime | `ucf_CLIP_rgb.csv` | `ucf_CLIP_rgbtest.csv` | `gt_ucf.npy` |
| XD-Violence | `xd_CLIP_rgb.csv` | `xd_CLIP_rgbtest.csv` | `gt.npy` |

The CSV first column contains an absolute path to each local `.npy` feature.
The checked-in manifests retain the upstream metadata format but their paths are
machine-specific. On another machine, regenerate them or update only that
first column before launching a run. The list builders accept a feature root:

```bash
python list/make_list_ucf.py --feature-root /path/to/UCFClipFeatures
python list/make_list_xd.py --feature-root /path/to/XDTrainClipFeatures
```

The same values can be supplied through `VADCLIP_UCF_FEATURE_ROOT` and
`VADCLIP_XD_FEATURE_ROOT`.

## Labels and generation helpers

- `Anomaly_Train.txt`, `Anomaly_Test.txt`, and
  `Temporal_Anomaly_Annotation.txt` are UCF split/annotation metadata.
- `annotations.txt` and `annotations_multiclasses.txt` are XD annotations.
- `gt_label*.npy` and `gt_segment*.npy` hold evaluation labels/segments used by
  the dataset-specific test paths.
- `make_gt_*.py` and `make_list_*.py` are one-off metadata-generation helpers;
  they are not part of normal training.

The exact defaults used at runtime are declared in `src/ucf_option.py` and
`src/xd_option.py`; the loaders are in `src/utils/dataset.py`.
