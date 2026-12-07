"""Make a lower-resolution copy of a converted garment scene.

Simplifies the garment in its initial pose with quadric decimation (borders
kept), then gives every new vertex the rest position, component and
velocity interpolated at its closest point on the original posed mesh. The
body is copied unchanged.

Usage: python -I decimate_scene.py INPUT OUTPUT TARGET_TRIANGLES
"""

import argparse
from pathlib import Path

import numpy as np
import pyfqmr
from safetensors.numpy import load_file, save_file


def closest_on_triangles(points, a, b, c):
    """Closest point barycentric weights of each point on each triangle,
    returned for the nearest triangle (brute force in chunks)."""
    best_d = np.full(len(points), np.inf)
    best_f = np.zeros(len(points), dtype=np.int64)
    best_w = np.zeros((len(points), 3))
    ab, ac = b - a, c - a
    for start in range(0, len(points), 256):
        p = points[start:start + 256, None, :]
        ap = p - a[None]
        d1 = (ab[None] * ap).sum(-1)
        d2 = (ac[None] * ap).sum(-1)
        bp = p - b[None]
        d3 = (ab[None] * bp).sum(-1)
        d4 = (ac[None] * bp).sum(-1)
        cp = p - c[None]
        d5 = (ab[None] * cp).sum(-1)
        d6 = (ac[None] * cp).sum(-1)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        denom = np.where(va + vb + vc == 0, 1e-30, va + vb + vc)
        v = vb / denom
        w = vc / denom
        # Clamp into the triangle by projecting onto the edges where needed.
        v = np.clip(v, 0, 1)
        w = np.clip(w, 0, 1)
        s = v + w
        over = s > 1
        v = np.where(over, v / s, v)
        w = np.where(over, w / s, w)
        u = 1 - v - w
        q = u[..., None] * a[None] + v[..., None] * b[None] + w[..., None] * c[None]
        d = ((q - p) ** 2).sum(-1)
        f = d.argmin(1)
        rows = np.arange(len(f))
        best_d[start:start + 256] = d[rows, f]
        best_f[start:start + 256] = f
        best_w[start:start + 256] = np.stack((u[rows, f], v[rows, f], w[rows, f]), 1)
    return best_f, best_w, np.sqrt(best_d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("target", type=int)
    args = parser.parse_args()
    data = load_file(str(args.input))
    posed = data["garment.cloth_positions"].astype(np.float64)
    faces = data["garment.triangles"].astype(np.int64)
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(posed, faces)
    simplifier.simplify_mesh(target_count=args.target, aggressiveness=5, preserve_border=True, verbose=False)
    new_points, new_faces, _ = simplifier.getMesh()
    # Drop unused vertices.
    used = np.unique(new_faces)
    remap = np.full(len(new_points), -1)
    remap[used] = np.arange(len(used))
    new_points = new_points[used]
    new_faces = remap[new_faces]
    a, b, c = (posed[faces[:, k]] for k in range(3))
    f, w, dist = closest_on_triangles(new_points, a, b, c)

    def interpolate(field):
        return (w[:, :, None] * field[faces[f]]).sum(1)

    rest = interpolate(data["garment.rest"].astype(np.float64))
    velocities = interpolate(data["garment.cloth_velocities"].astype(np.float64))
    corner = faces[f, w.argmax(1)]
    components = data["garment.component_id"][corner]
    out = {k: v for k, v in data.items() if k.startswith("body.")}
    out["garment.rest"] = rest.astype(np.float32)
    out["garment.cloth_positions"] = new_points.astype(np.float32)
    out["garment.cloth_velocities"] = velocities.astype(np.float32)
    out["garment.triangles"] = new_faces.astype(np.int32)
    out["garment.component_id"] = components.astype(np.int32)
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(args.output))
    edges = np.concatenate([new_faces[:, [0, 1]], new_faces[:, [1, 2]], new_faces[:, [2, 0]]])
    lengths = np.linalg.norm(new_points[edges[:, 0]] - new_points[edges[:, 1]], axis=1)
    print(f"{len(posed)} -> {len(new_points)} vertices, {len(faces)} -> {len(new_faces)} triangles")
    print(f"edge length mean {lengths.mean():.4f} m, min {lengths.min():.4f} m; "
          f"largest distance to the original surface {dist.max() * 1000:.2f} mm")


if __name__ == "__main__":
    main()
