#!/usr/bin/env python3
"""Create a fixed CPU ONNX Runtime input/output reference for the MoCE-IR model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "tools" / "rollback_models" / "moce_ir_s_aio5.onnx"
DEFAULT_OUTPUT = ROOT / "tools" / "baselines" / "moce_ir_s_aio5_ort_1.27.0.npz"
EXPECTED_SHAPE = (1, 3, 256, 256)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_baseline(model_path: Path, output_path: Path, seed: int) -> None:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"Expected one model input and output, got {len(inputs)} and {len(outputs)}.")
    if inputs[0].type != "tensor(float)" or tuple(inputs[0].shape) != EXPECTED_SHAPE:
        raise ValueError(f"Expected Float32 input {EXPECTED_SHAPE}, got {inputs[0].type} {inputs[0].shape}.")

    fixed_input = np.random.default_rng(seed).random(EXPECTED_SHAPE, dtype=np.float32)
    reference_output = session.run([outputs[0].name], {inputs[0].name: fixed_input})[0]
    if reference_output.dtype != np.float32 or reference_output.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Expected Float32 output {EXPECTED_SHAPE}, got {reference_output.dtype} {reference_output.shape}."
        )

    external_data_path = model_path.with_name(model_path.name + ".data")
    metadata = {
        "model": model_path.name,
        "model_sha256": sha256_file(model_path),
        "external_data": external_data_path.name if external_data_path.is_file() else None,
        "external_data_sha256": sha256_file(external_data_path) if external_data_path.is_file() else None,
        "input_name": inputs[0].name,
        "output_name": outputs[0].name,
        "shape": list(EXPECTED_SHAPE),
        "dtype": "float32",
        "seed": seed,
        "input_generator": "numpy.default_rng(PCG64).random",
        "onnxruntime_version": ort.__version__,
        "providers": session.get_providers(),
        "intra_op_num_threads": session_options.intra_op_num_threads,
        "inter_op_num_threads": session_options.inter_op_num_threads,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary_path.open("wb") as destination:
            np.savez_compressed(
                destination,
                input=fixed_input,
                output=reference_output,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(json.dumps({
        "output": str(output_path),
        "metadata": metadata,
        "output_sha256": hashlib.sha256(reference_output.tobytes()).hexdigest(),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261210)
    arguments = parser.parse_args()
    create_baseline(arguments.model, arguments.output, arguments.seed)


if __name__ == "__main__":
    main()
