#!/usr/bin/env python3
"""Generate small ONNX/LiteRT fixtures for native custom DFT parity tests."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "app" / "src" / "androidTest" / "assets" / "litert-dft-parity"
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

from convert_litert_model import DFT_VARIANTS, _prepare_model


CASES = (
    {
        "name": "axis4_forward",
        "variant": (4, False, False),
        "input_shape": [1, 1, 1, 1, 4, 2],
        "dft_length": 6,
        "output_shape": [1, 1, 1, 1, 6, 2],
    },
    {
        "name": "axis4_inverse",
        "variant": (4, True, False),
        "input_shape": [1, 1, 1, 1, 6, 2],
        "dft_length": 4,
        "output_shape": [1, 1, 1, 1, 4, 2],
    },
    {
        "name": "axis5_forward_onesided",
        "variant": (5, False, True),
        "input_shape": [1, 1, 1, 1, 1, 6, 1],
        "dft_length": 8,
        "output_shape": [1, 1, 1, 1, 1, 5, 2],
    },
    {
        "name": "axis5_inverse_onesided",
        "variant": (5, True, True),
        "input_shape": [1, 1, 1, 1, 1, 5, 2],
        "dft_length": 8,
        "output_shape": [1, 1, 1, 1, 1, 8, 1],
    },
)


def _create_source_model() -> onnx.ModelProto:
    inputs = []
    outputs = []
    nodes = []
    initializers = []
    for case in CASES:
        input_name = f"{case['name']}_input"
        output_name = f"{case['name']}_output"
        length_name = f"{case['name']}_length"
        axis, inverse, onesided = case["variant"]
        inputs.append(
            helper.make_tensor_value_info(
                input_name, TensorProto.FLOAT, case["input_shape"]
            )
        )
        outputs.append(
            helper.make_tensor_value_info(
                output_name, TensorProto.FLOAT, case["output_shape"]
            )
        )
        initializers.append(
            numpy_helper.from_array(
                np.asarray(case["dft_length"], dtype=np.int64),
                name=length_name,
            )
        )
        nodes.append(
            helper.make_node(
                "DFT",
                [input_name, length_name],
                [output_name],
                name=f"dft_{case['name']}",
                axis=axis,
                inverse=int(inverse),
                onesided=int(onesided),
            )
        )

    model = helper.make_model(
        helper.make_graph(
            nodes,
            "moceir_custom_dft_parity",
            inputs,
            outputs,
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="MoCE-IR custom DFT parity fixtures",
    )
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=False)
    return model


def _extract_case(
    model: onnx.ModelProto,
    case: dict,
) -> onnx.ModelProto:
    result = deepcopy(model)
    node_name = f"dft_{case['name']}"
    node = next(node for node in result.graph.node if node.name == node_name)
    input_name = node.input[0]
    output_name = node.output[0]
    length_name = node.input[1]
    input_info = next(value for value in result.graph.input if value.name == input_name)
    output_info = next(value for value in result.graph.output if value.name == output_name)
    length = next(
        value for value in result.graph.initializer if value.name == length_name
    )

    result.graph.ClearField("node")
    result.graph.node.add().CopyFrom(node)
    result.graph.ClearField("input")
    result.graph.input.add().CopyFrom(input_info)
    result.graph.ClearField("output")
    result.graph.output.add().CopyFrom(output_info)
    result.graph.ClearField("initializer")
    result.graph.initializer.add().CopyFrom(length)
    result.graph.ClearField("value_info")
    onnx.checker.check_model(result, full_check=False)
    return result


def _convert_case(
    prepared_path: Path,
    output_dir: Path,
    custom_op_name: str,
) -> Path:
    command = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(prepared_path),
        "-o",
        str(output_dir),
        "-tb",
        "flatbuffer_direct",
        "-fdaco",
        "-fdcoa",
        custom_op_name,
        "-roc",
        "-nuonag",
        "-nuo",
    ]
    subprocess.run(command, check=True)
    models = list(output_dir.glob("*_float32.tflite"))
    if len(models) != 1:
        raise RuntimeError(
            f"Expected one Float32 LiteRT fixture in {output_dir}, found {len(models)}."
        )
    return models[0]


def create_fixtures(output_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="moceir_dft_parity_") as temporary:
        temporary_dir = Path(temporary)
        source_path = temporary_dir / "all_dft_variants.onnx"
        prepared_path = temporary_dir / "all_dft_variants_prepared.onnx"
        onnx.save_model(_create_source_model(), str(source_path))
        variants = _prepare_model(source_path, prepared_path)
        if variants != {case["variant"]: 1 for case in CASES}:
            raise RuntimeError(f"Unexpected DFT variants in fixture graph: {variants}.")
        prepared_model = onnx.load(str(prepared_path), load_external_data=True)
        generated = []
        for case in CASES:
            source_case = _extract_case(onnx.load(str(source_path)), case)
            prepared_case = _extract_case(prepared_model, case)
            source_fixture = temporary_dir / f"{case['name']}.onnx"
            prepared_fixture = temporary_dir / f"{case['name']}_prepared.onnx"
            converter_dir = temporary_dir / f"{case['name']}_converter"
            onnx.save_model(source_case, str(source_fixture))
            onnx.save_model(prepared_case, str(prepared_fixture))
            custom_op_name = DFT_VARIANTS[case["variant"]]
            tflite_fixture = _convert_case(
                prepared_fixture,
                converter_dir,
                custom_op_name,
            )
            generated.append(
                (
                    source_fixture,
                    output_dir / f"{case['name']}.onnx",
                    tflite_fixture,
                    output_dir / f"{case['name']}.tflite",
                )
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        for source, onnx_destination, tflite, tflite_destination in generated:
            shutil.copyfile(source, onnx_destination)
            shutil.copyfile(tflite, tflite_destination)

    print(json.dumps({
        "output_dir": str(output_dir),
        "fixtures": [
            {
                "name": case["name"],
                "custom_op": f"ONNX_{DFT_VARIANTS[case['variant']]}",
                "input_shape": case["input_shape"],
                "output_shape": case["output_shape"],
                "dft_length": case["dft_length"],
            }
            for case in CASES
        ],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    create_fixtures(arguments.output_dir)


if __name__ == "__main__":
    main()
