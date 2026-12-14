"""Compare TFLite patch outputs with the deterministic PyTorch checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter

from export_moceir_tflite import configure, load_checkpoint


def load_inputs(directory):
    shape = (1, 3, 256, 256)
    images = {path.stem: np.fromfile(path, dtype="<f4").reshape(shape)
              for path in sorted(directory.glob("*.input"))}
    if not images:
        raise ValueError(f"No Float32 NCHW patches in {directory}")
    images["black"] = np.zeros(shape, dtype=np.float32)
    images["random"] = np.random.default_rng(23).random(shape, dtype=np.float32)
    return images


def compare(expected, actual):
    difference = actual.astype(np.float64) - expected
    image_error = np.clip(actual, 0, 1).astype(np.float64) - np.clip(expected, 0, 1)
    mse = np.mean(np.square(image_error))
    return {
        "finite": bool(np.isfinite(actual).all()),
        "max_error": float(np.max(np.abs(difference))),
        "mae": float(np.mean(np.abs(difference))),
        "psnr_db": None if mse == 0 else float(-10 * np.log10(mse)),
        "allclose": bool(np.allclose(actual, expected, atol=1e-4, rtol=1e-4)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--source", type=Path, default=Path("MoCE-IR"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)

    inputs = load_inputs(args.inputs)
    model, architecture = load_checkpoint(args.source, args.checkpoint)
    configure(model, architecture, "reference", "original")
    with torch.inference_mode():
        references = {name: model(torch.from_numpy(image)).numpy() for name, image in inputs.items()}
    del model
    print(f"Loaded checkpoint and produced {len(references)} PyTorch references", flush=True)

    results = {}
    for path in args.models:
        interpreter = Interpreter(model_path=str(path), num_threads=4)
        interpreter.allocate_tensors()
        input_info, = interpreter.get_input_details()
        output_info, = interpreter.get_output_details()
        for info in (input_info, output_info):
            assert tuple(info["shape"]) == (1, 3, 256, 256)
            assert info["dtype"] == np.float32
        model_results = {}
        for name, image in inputs.items():
            interpreter.set_tensor(input_info["index"], image)
            interpreter.invoke()
            score = compare(references[name], interpreter.get_tensor(output_info["index"]))
            model_results[name] = score
            print(path.name, name, score, flush=True)
        results[path.name] = model_results
    if args.report:
        args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
