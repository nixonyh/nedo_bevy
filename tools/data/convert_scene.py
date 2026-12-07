"""Convert an example scene from the authors' NPZ files to one safetensors file.

Usage: python -I convert_scene.py SCENE_DIRECTORY OUTPUT

The Two layers SHA-256 digests match the ones NeDO-Metal checks.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

DIGESTS = {
    "garment.npz": "3639d915e4cf8151824861cb35c64115df00b0397e658979e59e21ee2a1edbf0",
    "body.npz": "7d284b373f863434647eee6f8ec833e4fc57ef18a90a08714efab79a208372cf",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check = args.scene.name in ("two-layers", "two_layers")
    for name, expected in DIGESTS.items():
        digest = hashlib.sha256((args.scene / name).read_bytes()).hexdigest()
        if not check:
            print(f"{name} SHA-256 {digest}")
        elif digest != expected:
            raise SystemExit(f"{name} has SHA-256 {digest}, expected {expected}")
    out = {}
    with np.load(args.scene / "garment.npz") as garment:
        for key in garment.files:
            out[f"garment.{key}"] = garment[key]
    with np.load(args.scene / "body.npz") as body:
        for key in body.files:
            out[f"body.{key}"] = body[key]
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(args.output))
    for key, value in out.items():
        print(key, value.dtype, value.shape)


if __name__ == "__main__":
    main()
