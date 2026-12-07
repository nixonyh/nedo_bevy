"""Write per-layer reference tensors from the unmodified upstream NeDO network on the CPU.

Usage: python -I make_reference.py UPSTREAM_CHECKOUT CHECKPOINT_SAFETENSORS OUTPUT
"""

import argparse
import copy
from importlib import import_module
from pathlib import Path
import sys
import types

import numpy as np
from safetensors.numpy import load_file, save_file
import torch


def upstream_network(root):
    # Load nedo/nn/network.py without running the package initializers (CUDA, Warp).
    for name, path in [("nedo_reference", root / "nedo"), ("nedo_reference.nn", root / "nedo/nn")]:
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(path)]
        sys.modules[name] = namespace
    return import_module("nedo_reference.nn.network")


def load_network(original, root, safetensors_path):
    state = torch.load(root / "checkpoints/2026-12-05.pt", weights_only=True, map_location="cpu")
    network = original.LearnedOptimizer().eval()
    network.load_state_dict(state["network"])
    converted = load_file(str(safetensors_path))
    if sorted(converted) != sorted(state["network"]):
        raise SystemExit("safetensors and checkpoint tensor names differ")
    for name, value in converted.items():
        if not np.array_equal(value, state["network"][name].numpy()):
            raise SystemExit(f"safetensors tensor {name} differs from the checkpoint")
    return network


class Capture:
    """Forward hooks that record every intermediate layer of one call."""

    def __init__(self, network):
        self.values = {}
        block = network.blocks[0]
        self._out(network.input_encoder, "h0")
        self._out(block.norm1, "norm1")
        self._in(block.projection, "mean")
        self._out(block.projection, "projection")
        self._out(block.norm2, "norm2")
        self._out(block.mlp, "mlp")
        self._out(block, "block")
        self._out(network.output_norm, "hidden")
        self._out(network.direction_head, "direction_pre")
        self._in(network.scale_head, "pooled")
        self._out(network.scale_head, "scale_pre")

    def _out(self, module, name):
        module.register_forward_hook(lambda _m, _i, out: self.values.__setitem__(name, out.detach().clone()))

    def _in(self, module, name):
        module.register_forward_pre_hook(lambda _m, inp: self.values.__setitem__(name, inp[0].detach().clone()))


def unique_edges(faces):
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0).astype(np.int32)


def sheet(side):
    faces = []
    for r in range(side - 1):
        for c in range(side - 1):
            a = r * side + c
            faces.append((a, a + 1, a + side + 1))
            faces.append((a, a + side + 1, a + side))
    faces = np.array(faces, dtype=np.int32)
    pinned = np.zeros(side * side, dtype=bool)
    pinned[[side * (side - 1), side * side - 1]] = True
    return faces, unique_edges(faces), pinned


def call(original, network, capture, gradient, history, pins, graph):
    with torch.no_grad():
        features, _ = original.node_features(gradient=gradient, history=history, pinned=pins)
        capture.values.clear()
        update, next_history = network(gradient=gradient, history=history, pinned=pins, graph=graph)
    layers = {name: value.reshape(value.shape[-2], value.shape[-1]) for name, value in capture.values.items()}
    layers["features"] = features[0]
    layers["direction"] = torch.tanh(layers["direction_pre"])
    return layers, update, next_history


def run_case(original, networks, out, case, edges, pinned, gradients, accept, full_steps):
    network, exact = networks
    count = len(pinned)
    loops = np.stack([np.arange(count)] * 2)
    directed = np.concatenate([edges.T, edges.T[::-1], loops], axis=1)
    graph = original.MeshGraph.build(torch.tensor(directed, dtype=torch.int64), count)
    out[f"{case}.edges"] = edges.astype(np.int32)
    out[f"{case}.pinned"] = pinned.astype(np.uint8)
    out[f"{case}.neighbors"] = graph.neighbors.numpy().astype(np.int32)
    out[f"{case}.row_ptr"] = graph.row_ptr.numpy().astype(np.int32)
    pins = torch.from_numpy(pinned)
    history = network.initial_history(torch.zeros((1, count, 3)))
    capture = Capture(network)
    capture_exact = Capture(exact)
    for step, gradient in enumerate(gradients):
        g = torch.from_numpy(gradient.astype(np.float32))[None]
        key = f"{case}.{step}"
        out[f"{key}.gradient"] = g[0].numpy()
        out[f"{key}.last_gradient"] = history.last_gradient[0].numpy()
        out[f"{key}.last_update"] = history.last_update[0].numpy()
        out[f"{key}.log_scale"] = history.log_scale[0, 0].numpy()
        layers, update, next_history = call(original, network, capture, g, history, pins, graph)
        if step in full_steps:
            history64 = original.History(*(v.double() for v in (
                history.last_gradient, history.last_update, history.log_scale)))
            layers64, _, _ = call(original, exact, capture_exact, g.double(), history64, pins, graph)
            for name, value in layers.items():
                out[f"{key}.{name}"] = value.numpy()
                # Float64 run of the same inputs, rounded to float32.
                out[f"{key}.{name}.exact"] = layers64[name].float().numpy()
        else:
            for name in ["pooled", "scale_pre", "direction"]:
                out[f"{key}.{name}"] = layers[name].numpy()
        out[f"{key}.update"] = update[0].numpy()
        out[f"{key}.raw"] = next_history.last_gradient[0].numpy()
        out[f"{key}.next_log_scale"] = next_history.log_scale[0, 0].numpy()
        if accept:
            accepted = next_history.last_update.masked_fill(pins[None, :, None], 0.0)
            history = original.History(next_history.last_gradient, accepted, next_history.log_scale)
        else:
            history = next_history
    out[f"{case}.steps"] = np.array([len(gradients)], dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    original = upstream_network(args.upstream.resolve())
    network = load_network(original, args.upstream.resolve(), args.checkpoint)
    networks = (network, copy.deepcopy(network).double())
    out = {}
    rng = np.random.default_rng(42)

    tiny_edges = np.array([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)], dtype=np.int32)
    for case, pins in [("tiny_free", []), ("tiny_pins", [1, 3])]:
        pinned = np.zeros(6, dtype=bool)
        pinned[pins] = True
        gradients = []
        for step in range(16):
            gradient = rng.standard_normal((6, 3)).astype(np.float32)
            if step in {0, 5}:
                gradient.fill(0)
            gradients.append(gradient)
        run_case(original, networks, out, case, tiny_edges, pinned, gradients, False, {0, 1, 6, 15})

    faces, edges, pinned = sheet(10)
    out["sheet.faces"] = faces
    scales = [1e2, 1.0, 1e-3, 5.0, 0.0, 1e-2]
    gradients = []
    for scale in scales:
        gradient = rng.standard_normal((len(pinned), 3)) + np.array([0.0, 2.0, 0.0])
        gradients.append((scale * gradient).astype(np.float32))
    run_case(original, networks, out, "sheet", edges, pinned, gradients, True, {3})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(args.output),
              metadata={"torch": torch.__version__, "source": "upstream nedo/nn/network.py"})
    print(f"wrote {len(out)} tensors to {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
