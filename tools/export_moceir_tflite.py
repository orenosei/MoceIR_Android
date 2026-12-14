"""Export the MoCE-IR-S AIO5 checkpoint for 256x256 RGB restoration."""

import argparse
import importlib.util
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MethodType

import torch
import torch.nn.functional as F

from sparsify_moceir_tflite import sparsify


def load_checkpoint(source, checkpoint):
    architecture = source / "src/net/moce_ir.py"
    spec = importlib.util.spec_from_file_location("moceir_source", architecture)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load architecture from {architecture}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.MoCEIR(
        dim=32,
        num_blocks=[4, 6, 6, 8],
        num_dec_blocks=[2, 4, 4],
        levels=4,
        heads=[1, 2, 4, 8],
        num_refinement_blocks=4,
        topk=1,
        num_experts=4,
        rank=2,
        depth_type="constant",
        stage_depth=[1, 1, 1],
        rank_type="spread",
        complexity_scale="max",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    weights = {key.removeprefix("net."): value for key, value in state.items()
               if key.startswith("net.")}
    model.load_state_dict(weights, strict=True)
    return model.eval(), module


def routing_score(router, image, frequency):
    # The mobile graph uses deterministic eval routing, even if training adds noise.
    logits = router.gate(image) + router.freq_gate(frequency)
    weights, indices = logits.softmax(dim=-1).topk(1, dim=-1)
    return weights.reshape(()), indices.reshape(())


def selected_expert(adapter, image, frequency, shared):
    weight, index = routing_score(adapter.routing, image, frequency)
    adapter.loss = 0
    return adapter.proj_out(adapter.experts[int(index)](image, shared) * weight)


def dense_experts(adapter, image, frequency, shared):
    weight, index = routing_score(adapter.routing, image, frequency)
    adapter.loss = 0
    expert_outputs = [expert(image, shared) for expert in adapter.experts]
    gates = [(index == i).to(weight.dtype) * weight for i in range(len(expert_outputs))]
    combined = torch.stack([result * gate for result, gate in zip(expert_outputs, gates)]).sum(dim=0)
    return adapter.proj_out(combined)


def configure_matrix_fft(attention):
    size = attention.patch_size
    half = size // 2 + 1
    positions = torch.arange(size, dtype=torch.float64)
    angles = (2 * math.pi / size) * positions[:, None] * positions[None, :]
    cosine, sine = angles.cos(), angles.sin()
    half_cosine, half_sine = cosine[:half], sine[:half]
    scale = torch.full((half,), 2.0 / size, dtype=torch.float64)
    scale[[0, -1]] = 1.0 / size
    matrices = {
        "horizontal_forward": torch.cat((half_cosine, -half_sine), dim=0),
        "vertical_forward": torch.cat((
            torch.cat((cosine, sine), dim=1),
            torch.cat((-sine, cosine), dim=1),
        ), dim=0),
        "vertical_inverse": torch.cat((
            torch.cat((cosine, -sine), dim=1),
            torch.cat((sine, cosine), dim=1),
        ), dim=0) / size,
        "horizontal_inverse": torch.cat((
            half_cosine.T * scale, -half_sine.T * scale,
        ), dim=1),
    }
    for name, matrix in matrices.items():
        attention.register_buffer(name, matrix.float().contiguous(), persistent=False)
    attention.forward = MethodType(matrix_fft, attention)


def matrix_fft(attention, image):
    height, width = image.shape[-2:]
    size = attention.patch_size
    half = size // 2 + 1
    q = attention.pad_and_rearrange(attention.q_dwconv(attention.q(image)))
    k, v = attention.kv_dwconv(attention.kv(image)).chunk(2, dim=1)
    k = attention.pad_and_rearrange(k)

    def transform(tiles):
        rows = F.linear(tiles.reshape(-1, size), attention.horizontal_forward)
        real, imaginary = rows.reshape(-1, size, 2 * half).split(half, dim=-1)
        columns = torch.cat((real.transpose(1, 2), imaginary.transpose(1, 2)), dim=-1)
        spectrum = F.linear(columns.reshape(-1, 2 * size), attention.vertical_forward)
        return spectrum.split(size, dim=-1)

    q_real, q_imaginary = transform(q)
    k_real, k_imaginary = transform(k)
    real = q_real * k_real - q_imaginary * k_imaginary
    imaginary = q_real * k_imaginary + q_imaginary * k_real
    columns = F.linear(torch.cat((real, imaginary), dim=-1), attention.vertical_inverse)
    real, imaginary = columns.reshape(-1, half, 2 * size).split(size, dim=-1)
    rows = torch.cat((real.transpose(1, 2), imaginary.transpose(1, 2)), dim=-1)
    tiles = F.linear(rows.reshape(-1, 2 * half), attention.horizontal_inverse).reshape(q.shape)
    spatial = attention.rearrange_to_original(tiles, (height, width))
    return attention.proj_out(attention.norm(spatial) * v)


def configure(model, architecture, routing, fft_layout):
    forward = {"reference": selected_expert, "dense": dense_experts}[routing]
    for stage in model.dec:
        for layer in stage.modules():
            if isinstance(layer, architecture.AdapterLayer):
                layer.forward = MethodType(forward, layer)
            if fft_layout == "matrix" and isinstance(layer, architecture.FFTAttention):
                configure_matrix_fft(layer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("MoCE-IR"))
    parser.add_argument("--dense", action="store_true", help="Keep the intermediate all-experts graph")
    args = parser.parse_args()

    import litert_torch

    torch.set_num_threads(4)
    model, architecture = load_checkpoint(args.source, args.checkpoint)
    configure(model, architecture, "dense", "matrix")
    sample = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    converted = litert_torch.convert(model, (sample,), strict_export=True)
    if args.dense:
        converted.export(str(args.output))
    else:
        with TemporaryDirectory(prefix="moceir-export-") as directory:
            dense_path = Path(directory) / "dense.tflite"
            converted.export(str(dense_path))
            sparsify(dense_path, args.output)


if __name__ == "__main__":
    main()
