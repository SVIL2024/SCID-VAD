"""Build the UCF-Crime training feature manifest.

The feature arrays are downloaded separately from the repository. Supply
their root with ``--feature-root`` or ``VADCLIP_UCF_FEATURE_ROOT``.
"""

import argparse
import csv
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-root",
        default=os.environ.get("VADCLIP_UCF_FEATURE_ROOT"),
        help="directory containing the UCFClipFeatures tree",
    )
    parser.add_argument(
        "--split-file", default="list/Anomaly_Train.txt",
        help="UCF training split file",
    )
    parser.add_argument(
        "--output", default="list/ucf_CLIP_rgb.csv",
        help="output CSV manifest",
    )
    parser.add_argument(
        "--crops", type=int, default=10,
        help="number of feature crops per video",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.feature_root:
        raise SystemExit(
            "set --feature-root or VADCLIP_UCF_FEATURE_ROOT before running"
        )
    if args.crops <= 0:
        raise SystemExit("--crops must be positive")

    root_path = Path(args.feature_root).expanduser()
    files = Path(args.split_file).read_text().splitlines()
    normal = []
    missing = 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        for file in files:
            if not file:
                continue
            relative = file[:-5]
            feature = root_path / f"{relative}__0.npy"
            label = Path(file).parts[0]
            if feature.exists():
                stem = str(feature)[:-5]
                crops = [f"{stem}{index}.npy" for index in range(args.crops)]
                if "Normal" in label:
                    normal.extend(crops)
                else:
                    for crop in crops:
                        writer.writerow([crop, label])
            else:
                missing += 1
                print(feature)

        for feature in normal:
            writer.writerow([feature, "Normal"])

    print(f"missing feature groups: {missing}")


if __name__ == "__main__":
    main()
