"""Build the XD-Violence training feature manifest."""

import argparse
import csv
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-root",
        default=os.environ.get("VADCLIP_XD_FEATURE_ROOT"),
        help="directory containing XDTrainClipFeatures",
    )
    parser.add_argument(
        "--output", default="list/xd_CLIP_rgb.csv",
        help="output CSV manifest",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.feature_root:
        raise SystemExit(
            "set --feature-root or VADCLIP_XD_FEATURE_ROOT before running"
        )

    root_path = Path(args.feature_root).expanduser()
    files = sorted(root_path.glob("*.npy"))
    normal = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        for feature in files:
            name = feature.name
            if "_label_A" in name:
                normal.append(feature)
            else:
                label = name.split("_label_", 1)[1].split("__", 1)[0]
                writer.writerow([feature, label])

        for feature in normal:
            writer.writerow([feature, "A"])


if __name__ == "__main__":
    main()
