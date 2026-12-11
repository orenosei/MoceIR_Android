#!/usr/bin/env python3
"""Parity tests for the LiteRT GatherElements and Expand lowerings."""
import sys
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from ai_edge_litert.interpreter import Interpreter

from convert_litert_model import (
    _install_compact_lowerings,
    _rewrite_gather_elements_to_gather_nd,
)


class GatherElementsRewriteTest(unittest.TestCase):
    def test_rank_two_indices_match_onnx_runtime_including_negative_indices(self) -> None:
        self._assert_parity(
            data_shape=(1, 4),
            indices_shape=(1, 1),
            indices=np.asarray([[-1]], dtype=np.int64),
            axis=1,
        )

    def test_rank_five_indices_match_onnx_runtime_including_negative_indices(self) -> None:
        self._assert_parity(
            data_shape=(1, 4, 2, 3, 2),
            indices_shape=(1, 1, 2, 3, 2),
            indices=np.asarray([-1, 2, 0, -4, 3, 1, 1, 0, -2, 3, -3, 2],
                               dtype=np.int64).reshape(1, 1, 2, 3, 2),
            axis=1,
        )

    def _assert_parity(
        self,
        data_shape: tuple[int, ...],
        indices_shape: tuple[int, ...],
        indices: np.ndarray,
        axis: int,
    ) -> None:
        data = helper.make_tensor_value_info("data", TensorProto.FLOAT, data_shape)
        gather_indices = helper.make_tensor_value_info("indices", TensorProto.INT64, indices_shape)
        output = helper.make_tensor_value_info("output", TensorProto.FLOAT, indices_shape)
        gather = helper.make_node(
            "GatherElements",
            ["data", "indices"],
            ["output"],
            name="gather_elements",
            axis=axis,
        )
        original = helper.make_model(
            helper.make_graph([gather], "gather_elements", [data, gather_indices], [output]),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        converted = onnx.ModelProto()
        converted.CopyFrom(original)
        self.assertEqual(1, _rewrite_gather_elements_to_gather_nd(converted))
        onnx.checker.check_model(converted, full_check=False)

        data_values = np.arange(np.prod(data_shape), dtype=np.float32).reshape(data_shape)
        original_result = ort.InferenceSession(
            original.SerializeToString(),
            providers=["CPUExecutionProvider"],
        ).run(["output"], {"data": data_values, "indices": indices})[0]
        converted_result = ort.InferenceSession(
            converted.SerializeToString(),
            providers=["CPUExecutionProvider"],
        ).run(["output"], {"data": data_values, "indices": indices})[0]
        np.testing.assert_array_equal(converted_result, original_result)


class LiteRTLoweringParityTest(unittest.TestCase):
    def test_expand_and_gather_elements_match_onnx_runtime(self) -> None:
        expand_data = helper.make_tensor_value_info(
            "expand_data", TensorProto.FLOAT, [1, 3]
        )
        gather_data = helper.make_tensor_value_info(
            "gather_data", TensorProto.FLOAT, [2, 3]
        )
        indices = helper.make_tensor_value_info(
            "indices", TensorProto.INT64, [2, 1]
        )
        gather_data_rank_five = helper.make_tensor_value_info(
            "gather_data_rank_five", TensorProto.FLOAT, [1, 3, 2, 4, 5]
        )
        indices_rank_five = helper.make_tensor_value_info(
            "indices_rank_five", TensorProto.INT64, [1, 1, 2, 4, 5]
        )
        expanded = helper.make_tensor_value_info(
            "expanded", TensorProto.FLOAT, [2, 3]
        )
        gathered = helper.make_tensor_value_info(
            "gathered", TensorProto.FLOAT, [2, 1]
        )
        gathered_rank_five = helper.make_tensor_value_info(
            "gathered_rank_five", TensorProto.FLOAT, [1, 1, 2, 4, 5]
        )
        target_shape = numpy_helper.from_array(
            np.asarray([2, 3], dtype=np.int64),
            name="target_shape",
        )
        original = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Expand",
                        ["expand_data", "target_shape"],
                        ["expanded"],
                        name="expand",
                    ),
                    helper.make_node(
                        "GatherElements",
                        ["gather_data", "indices"],
                        ["gathered"],
                        name="gather_elements",
                        axis=1,
                    ),
                    helper.make_node(
                        "GatherElements",
                        ["gather_data_rank_five", "indices_rank_five"],
                        ["gathered_rank_five"],
                        name="gather_elements_rank_five",
                        axis=1,
                    ),
                ],
                "litert_lowering_parity",
                [
                    expand_data,
                    gather_data,
                    indices,
                    gather_data_rank_five,
                    indices_rank_five,
                ],
                [expanded, gathered, gathered_rank_five],
                [target_shape],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        prepared = onnx.ModelProto()
        prepared.CopyFrom(original)
        self.assertEqual(2, _rewrite_gather_elements_to_gather_nd(prepared))
        prepared = onnx.shape_inference.infer_shapes(prepared)

        inputs = {
            "expand_data": np.asarray([[5.0, 7.0, 9.0]], dtype=np.float32),
            "gather_data": np.arange(6, dtype=np.float32).reshape(2, 3),
            "indices": np.asarray([[-1], [1]], dtype=np.int64),
            "gather_data_rank_five": np.arange(120, dtype=np.float32).reshape(
                1, 3, 2, 4, 5
            ),
            "indices_rank_five": np.arange(40, dtype=np.int64).reshape(
                1, 1, 2, 4, 5
            )
            % 3,
        }
        inputs["indices_rank_five"].reshape(-1)[0] = -1
        inputs["indices_rank_five"].reshape(-1)[-1] = -3
        expected = ort.InferenceSession(
            original.SerializeToString(),
            providers=["CPUExecutionProvider"],
        ).run(None, inputs)

        with tempfile.TemporaryDirectory(prefix="moceir_litert_parity_") as temp_dir:
            root = Path(temp_dir)
            input_path = root / "parity.onnx"
            output_dir = root / "converter"
            onnx.save_model(prepared, str(input_path))

            import onnx2tf

            op_registry, original_entries = _install_compact_lowerings()
            previous_argv = sys.argv
            try:
                sys.argv = [
                    "onnx2tf",
                    "-i",
                    str(input_path),
                    "-o",
                    str(output_dir),
                    "-tb",
                    "flatbuffer_direct",
                    "-nuonag",
                    "-nuo",
                ]
                onnx2tf.main()
            finally:
                op_registry._DISPATCH_REGISTRY.update(original_entries)
                sys.argv = previous_argv

            models = list(output_dir.glob("*_float32.tflite"))
            self.assertEqual(1, len(models))
            interpreter = Interpreter(model_path=str(models[0]), num_threads=1)
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            for detail in input_details:
                input_array = inputs[detail["name"]]
                input_array = self._match_runtime_shape(
                    input_array,
                    tuple(int(dimension) for dimension in detail["shape"]),
                    detail["name"],
                )
                interpreter.set_tensor(detail["index"], input_array)
            interpreter.invoke()
            actual = [
                interpreter.get_tensor(detail["index"])
                for detail in interpreter.get_output_details()
            ]

        self.assertEqual(len(expected), len(actual))
        for output_index, (actual_output, expected_output) in enumerate(
            zip(actual, expected)
        ):
            expected_output = self._match_runtime_shape(
                expected_output,
                actual_output.shape,
                "model output",
            )
            np.testing.assert_array_equal(
                actual_output.reshape(-1),
                expected_output.reshape(-1),
                err_msg=f"LiteRT output {output_index} differs from ONNX Runtime.",
            )

    def _match_runtime_shape(
        self,
        array: np.ndarray,
        target_shape: tuple[int, ...],
        tensor_name: str,
    ) -> np.ndarray:
        if array.shape == target_shape:
            return array
        matching_permutations = [
            order
            for order in permutations(range(array.ndim))
            if tuple(array.shape[axis] for axis in order) == target_shape
        ]
        if not matching_permutations:
            self.fail(
                f"LiteRT shape {target_shape} for {tensor_name} is not a permutation "
                f"of ONNX shape {array.shape}."
            )
        order = min(
            matching_permutations,
            key=lambda candidate: sum(
                source_axis != target_axis
                for target_axis, source_axis in enumerate(candidate)
            ),
        )
        return np.transpose(array, order)


if __name__ == "__main__":
    unittest.main()
