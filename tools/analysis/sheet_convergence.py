"""Energy gap per iteration on the hanging sheet test step (paper Fig. 29b).

Reads the output of `hanging_sheet`, finds the minimum of the step's
incremental potential with Newton's method in float64, and reports the
energy above it after each NeDO iteration relative to the start.

Usage: python -I sheet_convergence.py INPUT OUTPUT_DIRECTORY
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open
import torch

torch.set_default_dtype(torch.float64)


def load(path):
    with safe_open(str(path), "np") as f:
        data = {k: f.get_tensor(k) for k in f.keys()}
        data["faces"] = data["faces"].astype(np.int64)
        meta = f.metadata()
    return data, {k: float(v) for k, v in meta.items()}


class Energy:
    """Upstream nedo/energy/kernels.py without contact, in float64."""

    def __init__(self, rest, faces, pinned, inertial, meta):
        self.faces = torch.tensor(faces.astype(np.int64))
        self.pinned = torch.tensor(pinned.astype(bool))
        self.inertial = torch.tensor(inertial.astype(np.float64))
        rest = torch.tensor(rest)
        tri = rest[self.faces]
        first, second = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = torch.linalg.cross(first, second)
        self.area = 0.5 * normal.norm(dim=1)
        basis0 = first / first.norm(dim=1, keepdim=True)
        unit = normal / normal.norm(dim=1, keepdim=True)
        basis1 = torch.linalg.cross(unit, basis0)
        basis1 = basis1 / basis1.norm(dim=1, keepdim=True)
        dm = torch.stack((basis0, basis1), dim=1) @ torch.stack((first, second), dim=-1)
        self.dm_inv = torch.linalg.inv(dm)
        mass = torch.zeros(len(rest))
        for corner in range(3):
            mass.index_add_(0, self.faces[:, corner], self.area / 3)
        self.mass = mass * meta["density"]
        adjacent = {}
        for f, (a, b, c) in enumerate(faces.tolist()):
            for p, q in ((a, b), (b, c), (c, a)):
                adjacent.setdefault((min(p, q), max(p, q)), []).append(f)
        hinges = []
        for (p, q), pair in adjacent.items():
            if len(pair) == 2:
                opposite = [next(v for v in faces[f] if v not in (p, q)) for f in pair]
                hinges.append((*opposite, p, q))
        self.hinges = torch.tensor(hinges)
        self.bend_weight = meta["edge_ke"] * (rest[self.hinges[:, 3]] - rest[self.hinges[:, 2]]).norm(dim=1)
        self.mu = meta["tri_ke"]
        self.bulk = meta["tri_ka"] + meta["tri_ke"]
        self.slope = (self.bulk * (1e-10 - 1) - self.mu) / 2e-10
        self.dt = meta["dt"]
        self.gravity = meta["gravity"]
        self.free = (~self.pinned).nonzero().flatten()

    def full(self, free_x):
        x = self.inertial.clone()
        x[self.free] = free_x.reshape(-1, 3)
        return x

    def terms(self, x):
        d = x - self.inertial
        inertia = (self.mass * (d * d).sum(1)).sum() / (2 * self.dt ** 2)
        gravity = self.gravity * (self.mass * x[:, 1]).sum()
        tri = x[self.faces]
        ds = torch.stack((tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=-1)
        deformation = ds @ self.dm_inv
        f0, f1 = deformation[:, :, 0], deformation[:, :, 1]
        c = torch.linalg.cross(f0, f1)
        det = (c * c).sum(1)
        ratio = det.clamp_min(1e-20).sqrt()
        invariant = (f0 * f0).sum(1) + (f1 * f1).sum(1)
        density = 0.5 * self.mu * (invariant - 2 * ratio) + 0.5 * self.bulk * (ratio - 1) ** 2
        density = density + torch.where(det < 1e-20, self.slope * (det - 1e-20), 0.0)
        stretching = (self.area * density).sum()
        q = x[self.hinges]
        x0, x1, x2, x3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        first = torch.linalg.cross(x2 - x0, x3 - x0)
        second = torch.linalg.cross(x3 - x1, x2 - x1)
        edge = x3 - x2
        n1 = first / first.norm(dim=1, keepdim=True)
        n2 = second / second.norm(dim=1, keepdim=True)
        tangent = edge / edge.norm(dim=1, keepdim=True)
        sine = (tangent * torch.linalg.cross(n1, n2)).sum(1)
        cosine = (n1 * n2).sum(1)
        angle = torch.atan2(sine, cosine)
        bending = (0.5 * self.bend_weight * angle ** 2).sum()
        return inertia, stretching, bending, gravity

    def __call__(self, free_x):
        return sum(self.terms(self.full(free_x)))


def newton(energy, start, tolerance=1e-12, max_steps=100):
    x = start.clone()
    for step in range(max_steps):
        value = energy(x)
        gradient = torch.func.grad(energy)(x)
        norm = gradient.norm().item()
        if norm < tolerance:
            break
        hessian = torch.func.hessian(energy)(x)
        shift = 0.0
        while True:
            try:
                factor = torch.linalg.cholesky(hessian + shift * torch.eye(len(x)))
                break
            except RuntimeError:
                shift = max(2 * shift, 1e-6)
        direction = -torch.cholesky_solve(-(-gradient)[:, None], factor)[:, 0]
        t = 1.0
        while energy(x + t * direction) > value + 1e-4 * t * gradient.dot(direction) and t > 1e-12:
            t *= 0.5
        x = x + t * direction
        print(f"  newton {step}: energy {value.item():.15e} |g| {norm:.3e} shift {shift:.1e} t {t}")
    return x, hessian


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, meta = load(args.input)
    energy = Energy(data["rest"], data["faces"], data["pinned"], data["inertial"], meta)
    iterates = torch.tensor(data["iterates"].astype(np.float64))
    free = energy.free
    flat = [it[free].reshape(-1) for it in iterates]
    print("Newton from the last NeDO iterate")
    best, hessian = newton(energy, flat[-1])
    minimum = energy(best).item()
    eigenvalues = torch.linalg.eigvalsh(hessian)
    condition = (eigenvalues[-1] / eigenvalues[0]).item()
    rounded = energy(best.float().double()).item()
    values = [energy(x).item() for x in flat]
    gap = [(v - minimum) / (values[0] - minimum) for v in values]
    floor = (rounded - minimum) / (values[0] - minimum)
    result = {
        "frames": meta["frames"],
        "minimum": minimum,
        "initial_gap": values[0] - minimum,
        "relative_gap": gap,
        "float32_floor": floor,
        "condition_number": condition,
        "smallest_eigenvalue": eigenvalues[0].item(),
        "largest_eigenvalue": eigenvalues[-1].item(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "sheet_convergence.json").write_text(json.dumps(result, indent=2))
    print(f"condition number {condition:.1f}; initial gap {values[0] - minimum:.6e} J")
    print(f"float32 rounding of the minimum leaves {floor:.2e} of the gap")
    for k in (0, 1, 2, 5, 10, 15, 20, 25, 30):
        print(f"  iteration {k:2d}: {gap[k]:.3e}")

    fig, ax = plt.subplots(figsize=(5, 3.4), dpi=150)
    ax.semilogy(range(len(gap)), np.maximum(gap, 1e-12), color="#2a6fdb", marker="o", ms=3, label="nedo_bevy (WGSL)")
    ax.axhline(9.7e-6, color="#d1495b", ls="--", lw=1, label="paper, NeDO after 30 iterations")
    ax.axhline(max(floor, 1e-12), color="#888888", ls=":", lw=1, label="float32 rounding floor")
    ax.set_xlabel("iteration")
    ax.set_ylabel("energy above minimum / at start")
    ax.set_title(f"Hanging sheet, 1,024 vertices (condition {condition:.0f})", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output / "sheet_convergence.png")

    fig = plt.figure(figsize=(5, 4), dpi=150)
    ax = fig.add_subplot(projection="3d")
    faces = data["faces"]
    rest = data["rest"]
    final = data["iterates"][-1]
    ax.plot_trisurf(rest[:, 0], rest[:, 2], rest[:, 1], triangles=faces, color="#bbbbbb", alpha=0.25, linewidth=0)
    ax.plot_trisurf(final[:, 0], final[:, 2], final[:, 1], triangles=faces, color="#2a6fdb", alpha=0.9, linewidth=0.1, edgecolor="#1b4a94")
    pins = data["pinned"].astype(bool)
    ax.scatter(final[pins, 0], final[pins, 2], final[pins, 1], color="#d1495b", s=20)
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y")
    ax.set_box_aspect((1, 1, 0.8))
    ax.view_init(elev=20, azim=-60)
    ax.set_title(f"After {int(meta['frames']) + 1} steps ({(meta['frames'] + 1) * meta['dt']:.2f} s)", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output / "sheet_state.png")


if __name__ == "__main__":
    main()
