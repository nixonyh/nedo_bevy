"""Count intersecting triangle pairs in saved Two layers frames.

Adapted from NeDO-Metal benchmarks/audit_two_layers.py (Apache-2.0, see
NOTICE). Categories: garment pairs within one layer ("self"), between the
two layers ("layer"), and garment against body ("body").

Usage: python -I audit_two_layers.py SCENE ROLLOUT OUTPUT_JSON
"""

import argparse
import json
from pathlib import Path

from igl.copyleft.cgal import intersect_other, remesh_self_intersections
import numpy as np
from safetensors import safe_open


def load(path):
    with safe_open(str(path), "np") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def body_at(bodies, times, step, dt):
    t = times[0] + step * dt
    index = int(np.searchsorted(times, t, side="right")) - 1
    index = min(max(index, 0), len(times) - 2)
    span = times[index + 1] - times[index]
    w = 0.0 if span <= 0 else min(max((t - times[index]) / span, 0.0), 1.0)
    return bodies[index] + np.float32(w) * (bodies[index + 1] - bodies[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scene, _ = load(args.scene)
    rollout, meta = load(args.rollout)
    dt = float(meta["dt"])
    faces = rollout["faces"].astype(np.int64)
    body_faces = scene["body.body_triangles"].astype(np.int64)
    layer = rollout["components"].astype(np.int64)[faces[:, 0]]
    counts = []
    for step, cloth in zip(rollout["steps"], rollout["positions"]):
        cloth = cloth.astype(np.float64)
        body = body_at(scene["body.vertices"], scene["body.timestamps"], int(step), dt).astype(np.float64)
        pairs = remesh_self_intersections(cloth, faces, detect_only=True)[2]
        cross = int(np.count_nonzero(layer[pairs[:, 0]] != layer[pairs[:, 1]])) if len(pairs) else 0
        body_pairs = intersect_other(cloth, faces, body, body_faces, detect_only=True)[0]
        counts.append([len(pairs) - cross, cross, len(body_pairs)])
    counts = np.asarray(counts)
    result = dict(
        frames=len(counts),
        steps=[int(rollout["steps"][0]), int(rollout["steps"][-1])],
        categories=["self", "layer", "body"],
        mean_pairs_per_frame=counts.mean(axis=0).tolist(),
        max_pairs_per_frame=counts.max(axis=0).tolist(),
        frames_with_pairs=(counts > 0).sum(axis=0).tolist(),
        per_frame=counts.tolist(),
    )
    args.output.write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}, indent=2))


if __name__ == "__main__":
    main()
