"""Generate a sample job of grayscale crops for the re-scoring service.

Usage:
    python samples/make_crops.py OUT_DIR [--count N] [--seed S]

Writes N PNG crops of varying sizes plus a ``manifest.json`` listing them in
submission order.  Use ``samples/call_api.sh`` to submit the directory.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = []
    for i in range(args.count):
        # Deliberately varied sizes so a tight PIXEL_LIMIT forces splits.
        height = int(rng.integers(120, 480))
        width = int(rng.integers(120, 480))
        y, x = np.mgrid[0:height, 0:width]
        base = rng.integers(0, 256)
        # A smooth gradient plus noise looks like a plausible defect crop.
        crop = (base + 40 * np.sin(x / 17.0) + 30 * np.cos(y / 23.0))
        crop = np.clip(crop + rng.normal(0, 12, (height, width)), 0, 255)
        name = f"crop_{i:03d}.png"
        Image.fromarray(crop.astype(np.uint8), mode="L").save(
            os.path.join(args.out_dir, name), format="PNG"
        )
        manifest.append({"id": name, "height": height, "width": width})

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {len(manifest)} crops to {args.out_dir}")


if __name__ == "__main__":
    main()
