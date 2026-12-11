#!/usr/bin/env python3
"""Prepare and convert the MoCE-IR ONNX graph into a LiteRT candidate model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "tools" / "rollback_models" / "moce_ir_s_aio5.onnx"
DEFAULT_OUTPUT = ROOT / "tools" / "generated" / "litert_candidate"
DFT_VARIANTS = {
    (4, False, False): "MOCEIR_DFT_A4_I0_O0",
    (4, True, False): "MOCEIR_DFT_A4_I1_O0",
    (5, False, True): "MOCEIR_DFT_A5_I0_O1",
    (5, True, True): "MOCEIR_DFT_A5_I1_O1",
}


def _tensor_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    values = [*model.graph.input, *model.graph.value_info, *model.graph.output]
    return {
        value.name: [int(dim.dim_value) for dim in value.type.tensor_type.shape.dim]
        for value in values
        if value.type.HasField("tensor_type") and value.type.tensor_type.HasField("shape")
        and all(dim.HasField("dim_value") for dim in value.type.tensor_type.shape.dim)
    }


def _read_scalar(model: onnx.ModelProto, name: str) -> int:
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    if name in initializers:
        value = numpy_helper.to_array(initializers[name])
    else:
        producer = next(
            (node for node in model.graph.node if name in node.output and node.op_type == "Constant"),
            None,
        )
        if producer is None:
            raise ValueError(f"DFT parameter {name!r} is not a constant.")
        attributes = {attribute.name: attribute for attribute in producer.attribute}
        if "value" in attributes:
            value = numpy_helper.to_array(attributes["value"].t)
        elif "value_int" in attributes:
            value = np.asarray(attributes["value_int"])
        else:
            raise ValueError(f"Unsupported DFT Constant parameter {name!r}.")
    if np.asarray(value).size != 1:
        raise ValueError(f"DFT parameter {name!r} must be scalar.")
    return int(np.asarray(value).reshape(-1)[0])


def _set_tensor_shape(
    model: onnx.ModelProto,
    name: str,
    shape: list[int],
    element_type: int,
) -> None:
    values = [*model.graph.input, *model.graph.value_info, *model.graph.output]
    value_info = next((value for value in values if value.name == name), None)
    if value_info is None:
        value_info = model.graph.value_info.add()
        value_info.name = name
    tensor_type = value_info.type.tensor_type
    tensor_type.elem_type = element_type
    tensor_type.shape.Clear()
    for dimension in shape:
        tensor_type.shape.dim.add().dim_value = dimension


def _rewrite_gather_elements_to_gather_nd(model: onnx.ModelProto) -> int:
    shapes = _tensor_shapes(model)
    rewritten_nodes = []
    rewrite_count = 0

    for node in model.graph.node:
        if node.op_type != "GatherElements":
            rewritten_nodes.append(node)
            continue

        data_shape = shapes.get(node.input[0])
        indices_shape = shapes.get(node.input[1])
        if (
            data_shape is None
            or indices_shape is None
            or len(data_shape) != len(indices_shape)
            or len(data_shape) == 0
        ):
            raise ValueError(f"GatherElements requires static matching ranks at {node.name}.")

        rank = len(data_shape)
        axis = int(next(
            (helper.get_attribute_value(attribute)
             for attribute in node.attribute if attribute.name == "axis"),
            0,
        ))
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"GatherElements axis {axis} is invalid at {node.name}.")
        for dimension, (data_size, index_size) in enumerate(zip(data_shape, indices_shape)):
            if dimension != axis and index_size != data_size:
                raise ValueError(
                    f"GatherElements batch dimensions must match at {node.name}, dimension {dimension}."
                )
        if indices_shape[axis] != 1:
            raise ValueError(
                f"GatherElements axis dimension must be 1 for the compact GATHER_ND rewrite at {node.name}."
            )

        def add_constant(suffix: str, values: np.ndarray) -> str:
            name = f"{node.name}_litert_{suffix}"
            model.graph.initializer.append(numpy_helper.from_array(values, name=name))
            return name

        prefix = f"{node.name}_litert"
        indices_i32 = f"{prefix}_indices_i32"
        negative_mask = f"{prefix}_negative_mask"
        wrapped_indices = f"{prefix}_wrapped_indices"
        normalized_indices = f"{prefix}_normalized_indices"
        indices_i64 = f"{prefix}_indices_i64"
        transposed_data = f"{prefix}_data_transposed"
        transposed_indices = f"{prefix}_indices_transposed"
        gathered = f"{prefix}_gathered"
        zero_i32 = add_constant("zero", np.asarray(0, dtype=np.int32))
        axis_size_i32 = add_constant("axis_size", np.asarray(data_shape[axis], dtype=np.int32))
        axes = add_constant("unsqueeze_axis", np.asarray([axis], dtype=np.int64))
        permutation = [dimension for dimension in range(rank) if dimension != axis] + [axis]
        helper_nodes = [
            helper.make_node(
                "Cast",
                [node.input[1]],
                [indices_i32],
                name=f"{prefix}_cast",
                to=TensorProto.INT32,
            ),
            helper.make_node(
                "Less",
                [indices_i32, zero_i32],
                [negative_mask],
                name=f"{prefix}_negative_test",
            ),
            helper.make_node(
                "Add",
                [indices_i32, axis_size_i32],
                [wrapped_indices],
                name=f"{prefix}_wrap_negative",
            ),
            helper.make_node(
                "Where",
                [negative_mask, wrapped_indices, indices_i32],
                [normalized_indices],
                name=f"{prefix}_normalize",
            ),
            helper.make_node(
                "Transpose",
                [node.input[0]],
                [transposed_data],
                name=f"{prefix}_transpose_data",
                perm=permutation,
            ),
            helper.make_node(
                "Cast",
                [normalized_indices],
                [indices_i64],
                name=f"{prefix}_cast_indices_i64",
                to=TensorProto.INT64,
            ),
            helper.make_node(
                "Transpose",
                [indices_i64],
                [transposed_indices],
                name=f"{prefix}_transpose_indices",
                perm=permutation,
            ),
            helper.make_node(
                "GatherND",
                [transposed_data, transposed_indices],
                [gathered],
                name=f"{prefix}_gather_nd",
                batch_dims=rank - 1,
            ),
            helper.make_node(
                "Unsqueeze",
                [gathered, axes],
                list(node.output),
                name=f"{prefix}_restore_axis",
            ),
        ]
        rewritten_nodes.extend(helper_nodes)
        rewrite_count += 1

    if rewrite_count:
        model.graph.ClearField("node")
        model.graph.node.extend(rewritten_nodes)
    return rewrite_count


def _prepare_model(model_path: Path, prepared_path: Path) -> Counter:
    model = onnx.load(str(model_path), load_external_data=True)
    model = onnx.shape_inference.infer_shapes(
        model,
        check_type=True,
        strict_mode=False,
        data_prop=True,
    )
    shapes = _tensor_shapes(model)
    variants: Counter = Counter()
    renamed_nodes = {}

    for node in model.graph.node:
        if node.op_type != "DFT":
            continue
        attributes = {
            attribute.name: helper.get_attribute_value(attribute)
            for attribute in node.attribute
        }
        input_shape = shapes.get(node.input[0])
        if input_shape is None or len(input_shape) < 2:
            raise ValueError(f"DFT input shape is unknown for {node.name}.")

        axis = int(attributes.get("axis", -2))
        if len(node.input) > 2 and node.input[2]:
            axis = _read_scalar(model, node.input[2])
        if axis < 0:
            axis += len(input_shape) - 1
        if axis < 0 or axis >= len(input_shape) - 1:
            raise ValueError(f"DFT axis {axis} is invalid for {node.name} shape {input_shape}.")

        inverse = bool(attributes.get("inverse", 0))
        onesided = bool(attributes.get("onesided", 0))
        variant = (axis, inverse, onesided)
        if variant not in DFT_VARIANTS:
            raise ValueError(f"Unsupported DFT variant {variant} at {node.name}.")
        variants[variant] += 1

        input_components = input_shape[-1]
        if input_components not in (1, 2):
            raise ValueError(f"DFT complex dimension is invalid at {node.name}: {input_shape}.")
        if inverse and onesided and input_components != 2:
            raise ValueError(f"Inverse one-sided DFT requires complex input at {node.name}.")
        if not inverse and onesided and input_components != 1:
            raise ValueError(f"Forward one-sided DFT requires real input at {node.name}.")

        dft_length = (
            _read_scalar(model, node.input[1])
            if len(node.input) > 1 and node.input[1]
            else (2 * (input_shape[axis] - 1) if inverse and onesided else input_shape[axis])
        )
        if dft_length <= 0:
            raise ValueError(f"DFT length must be positive at {node.name}.")
        output_shape = list(input_shape)
        output_shape[axis] = (
            dft_length
            if inverse and onesided
            else (dft_length // 2 + 1 if onesided else dft_length)
        )
        output_shape[-1] = 1 if inverse and onesided else 2
        input_info = next(
            value for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]
            if value.name == node.input[0]
        )
        _set_tensor_shape(
            model,
            node.output[0],
            output_shape,
            input_info.type.tensor_type.elem_type,
        )
        renamed_nodes[node.name] = DFT_VARIANTS[variant]

    if set(variants) != set(DFT_VARIANTS):
        raise ValueError(f"Expected all four DFT variants, found {dict(variants)}.")

    model = onnx.shape_inference.infer_shapes(
        model,
        check_type=True,
        strict_mode=False,
        data_prop=True,
    )
    shapes = _tensor_shapes(model)
    for node in model.graph.node:
        if node.op_type != "GatherElements":
            continue
        data_shape = shapes.get(node.input[0])
        indices_shape = shapes.get(node.input[1])
        output_shape = shapes.get(node.output[0])
        if (
            data_shape is None
            or indices_shape is None
            or output_shape is None
            or len(data_shape) != len(indices_shape)
            or output_shape != indices_shape
        ):
            raise ValueError(
                f"GatherElements shape inference failed at {node.name}: "
                f"data={data_shape}, indices={indices_shape}, output={output_shape}."
            )

    _rewrite_gather_elements_to_gather_nd(model)
    model = onnx.shape_inference.infer_shapes(
        model,
        check_type=True,
        strict_mode=False,
        data_prop=True,
    )
    if any(node.op_type == "GatherElements" for node in model.graph.node):
        raise ValueError("GatherElements rewrite left ONNX GatherElements nodes in the graph.")

    for node in model.graph.node:
        custom_op_type = renamed_nodes.get(node.name)
        if custom_op_type is not None:
            node.op_type = custom_op_type
            node.domain = "moceir.litert"
    if not any(domain.domain == "moceir.litert" for domain in model.opset_import):
        model.opset_import.add(domain="moceir.litert", version=1)

    onnx.checker.check_model(model, full_check=False)
    prepared_path.parent.mkdir(parents=True, exist_ok=True)
    external_data_name = prepared_path.name + ".data"
    onnx.save_model(
        model,
        str(prepared_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=external_data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    return variants


def _builtin_operator_names(schema) -> dict[int, str]:
    return {
        value: name
        for name, value in vars(schema.BuiltinOperator).items()
        if isinstance(value, int)
    }


def _install_compact_lowerings():
    from copy import deepcopy
    from dataclasses import replace

    from onnx2tf.tflite_builder.ir import OperatorIR
    import onnx2tf.tflite_builder.op_registry as op_registry

    gather_entry = op_registry.get_dispatch_entry("GatherND")
    expand_entry = op_registry.get_dispatch_entry("Expand")
    if gather_entry is None or gather_entry.builder is None:
        raise RuntimeError("onnx2tf 2.6.9 has no GatherND lowering entry.")
    if expand_entry is None or expand_entry.builder is None:
        raise RuntimeError("onnx2tf 2.6.9 has no Expand lowering entry.")
    original_gather_builder = gather_entry.builder
    original_expand_builder = expand_entry.builder

    def set_static_shape(ctx, name: str, shape: list[int]) -> None:
        ctx.ensure_tensor(name, shape=shape)
        tensor = ctx.model_ir.tensors[name]
        tensor.shape = list(shape)
        tensor.shape_signature = list(shape)

    def compact_expand_builder(node, ctx) -> None:
        input_name = node.inputs[0].name
        shape_name = node.inputs[1].name
        output_name = node.outputs[0].name
        shape_const = ctx.get_constant_array(shape_name)
        if shape_const is None:
            original_expand_builder(node, ctx)
            return

        target_shape_array = np.asarray(shape_const)
        if target_shape_array.ndim != 1 or not np.issubdtype(target_shape_array.dtype, np.integer):
            original_expand_builder(node, ctx)
            return
        target_shape = [int(value) for value in target_shape_array.tolist()]
        input_shape = [int(value) for value in ctx.get_tensor_shape(input_name)]
        if (
            not target_shape
            or any(dimension <= 0 for dimension in target_shape)
            or any(dimension <= 0 for dimension in input_shape)
            or len(target_shape) < len(input_shape)
            or any(dimension > np.iinfo(np.int32).max for dimension in target_shape)
        ):
            original_expand_builder(node, ctx)
            return

        aligned_input_shape = [1] * (len(target_shape) - len(input_shape)) + input_shape
        if any(
            source_dim != 1 and source_dim != target_dim
            for source_dim, target_dim in zip(aligned_input_shape, target_shape)
        ):
            raise ValueError(
                f"Expand shape is not broadcast-compatible at {node.name}: "
                f"input={input_shape}, target={target_shape}."
            )

        ctx.ensure_tensor(input_name)
        ctx.ensure_tensor(output_name, shape=target_shape)
        input_tensor = ctx.model_ir.tensors[input_name]
        output_tensor = ctx.model_ir.tensors[output_name]
        output_tensor.shape = target_shape
        output_tensor.shape_signature = target_shape.copy()
        output_tensor.dtype = str(ctx.get_tensor_dtype(input_name)).upper()
        output_tensor.quantization = deepcopy(input_tensor.quantization)
        if hasattr(ctx, "dtype_map") and isinstance(ctx.dtype_map, dict):
            ctx.dtype_map[output_name] = output_tensor.dtype
        aligned_input_name = input_name
        if aligned_input_shape != input_shape:
            aligned_input_name = ctx.add_intermediate_tensor(
                f"{output_name}_expand_input_reshape",
                dtype=output_tensor.dtype,
                shape=aligned_input_shape,
            )
            input_shape_name = ctx.add_const_tensor(
                f"{output_name}_expand_input_shape",
                np.asarray(aligned_input_shape, dtype=np.int32),
            )
            ctx.add_operator(
                OperatorIR(
                    op_type="RESHAPE",
                    inputs=[input_name, input_shape_name],
                    outputs=[aligned_input_name],
                    options={"newShape": aligned_input_shape},
                )
            )
        multiples = [
            target_dim if input_dim == 1 else 1
            for input_dim, target_dim in zip(aligned_input_shape, target_shape)
        ]
        multiples_name = ctx.add_const_tensor(
            f"{output_name}_expand_multiples",
            np.asarray(multiples, dtype=np.int32),
        )
        ctx.add_operator(
            OperatorIR(
                op_type="TILE",
                inputs=[aligned_input_name, multiples_name],
                outputs=[output_name],
                onnx_node_name=node.name,
                onnx_op_type=node.op,
            )
        )

    def compact_builder(node, ctx) -> None:
        batch_dims = int(node.attrs.get("batch_dims", 0))
        params_shape = node.inputs[0].shape
        indices_shape = node.inputs[1].shape
        if (
            batch_dims <= 0
            or not isinstance(params_shape, list)
            or not isinstance(indices_shape, list)
            or batch_dims != len(params_shape) - 1
            or len(indices_shape) != len(params_shape)
            or indices_shape[-1] != 1
            or params_shape[:-1] != indices_shape[:-1]
            or any(not isinstance(dim, int) or dim <= 0 for dim in params_shape)
            or any(not isinstance(dim, int) or dim <= 0 for dim in indices_shape)
        ):
            if "_litert_gather_nd" in node.name:
                raise ValueError(
                    f"Compact GatherND shape contract failed at {node.name}: "
                    f"batch_dims={batch_dims}, params={params_shape}, indices={indices_shape}."
                )
            original_builder(node, ctx)
            return

        params_name = node.inputs[0].name
        indices_name = node.inputs[1].name
        output_name = node.outputs[0].name
        params_dtype = str(node.inputs[0].dtype or ctx.get_tensor_dtype(params_name)).upper()
        indices_dtype = str(node.inputs[1].dtype or ctx.get_tensor_dtype(indices_name)).upper()
        for name, shape in ((params_name, params_shape), (indices_name, indices_shape)):
            set_static_shape(ctx, name, shape)

        gather_indices_name = indices_name
        if indices_dtype != "INT32":
            gather_indices_name = ctx.add_intermediate_tensor(
                f"{output_name}_compact_indices_i32",
                dtype="INT32",
                shape=indices_shape,
            )
            ctx.add_operator(
                OperatorIR(
                    op_type="CAST",
                    inputs=[indices_name],
                    outputs=[gather_indices_name],
                    options={"inDataType": indices_dtype, "outDataType": "INT32"},
                )
            )

        gather_output_name = ctx.add_intermediate_tensor(
            f"{output_name}_compact_gather",
            dtype=params_dtype,
            shape=indices_shape,
        )
        ctx.add_operator(
            OperatorIR(
                op_type="GATHER",
                inputs=[params_name, gather_indices_name],
                outputs=[gather_output_name],
                options={"axis": batch_dims, "batchDims": batch_dims},
                onnx_node_name=node.name,
                onnx_op_type=node.op,
            )
        )
        set_static_shape(ctx, output_name, indices_shape[:-1])
        ctx.model_ir.tensors[output_name].dtype = params_dtype
        ctx.add_operator(
            OperatorIR(
                op_type="SQUEEZE",
                inputs=[gather_output_name],
                outputs=[output_name],
                options={"squeezeDims": [batch_dims]},
                onnx_node_name=node.name,
                onnx_op_type=node.op,
            )
        )

    registry = op_registry._DISPATCH_REGISTRY
    registry["GatherND"] = replace(
        gather_entry,
        builder=compact_builder,
        tflite_ops=list(dict.fromkeys([*gather_entry.tflite_ops, "GATHER", "SQUEEZE"])),
    )
    registry["Expand"] = replace(
        expand_entry,
        builder=compact_expand_builder,
        tflite_ops=list(dict.fromkeys([*expand_entry.tflite_ops, "TILE"])),
    )
    return op_registry, {"GatherND": gather_entry, "Expand": expand_entry}


def _run_onnx2tf(command: list[str]) -> None:
    import onnx2tf

    op_registry, original_entries = _install_compact_lowerings()
    previous_argv = sys.argv
    try:
        sys.argv = ["onnx2tf", *command[3:]]
        onnx2tf.main()
    finally:
        op_registry._DISPATCH_REGISTRY.update(original_entries)
        sys.argv = previous_argv


def _audit_litert_model(model_path: Path) -> Counter:
    from ai_edge_litert import schema_py_generated as schema

    model_buffer = model_path.read_bytes()
    model = schema.Model.GetRootAsModel(model_buffer, 0)
    builtin_names = _builtin_operator_names(schema)
    opcode_names = []
    compact_batch_gathers = 0
    for index in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(index)
        builtin_code = int(code.BuiltinCode())
        if builtin_code == int(schema.BuiltinOperator.CUSTOM):
            opcode_names.append(code.CustomCode().decode("utf-8"))
        else:
            opcode_names.append(builtin_names.get(builtin_code, f"BUILTIN_{builtin_code}"))

    operators: Counter = Counter()
    for subgraph_index in range(model.SubgraphsLength()):
        subgraph = model.Subgraphs(subgraph_index)
        for operator_index in range(subgraph.OperatorsLength()):
            operator = subgraph.Operators(operator_index)
            opcode_name = opcode_names[operator.OpcodeIndex()]
            operators[opcode_name] += 1
            if (
                opcode_name == "GATHER"
                and operator.BuiltinOptionsType() == schema.BuiltinOptions.GatherOptions
            ):
                options = schema.GatherOptions()
                table = operator.BuiltinOptions()
                options.Init(table.Bytes, table.Pos)
                if options.BatchDims() > 0:
                    compact_batch_gathers += 1

    expected_custom_codes = {f"ONNX_{name}" for name in DFT_VARIANTS.values()}
    missing_custom_codes = expected_custom_codes - set(operators)
    if missing_custom_codes:
        raise ValueError(f"LiteRT model is missing custom DFT opcodes: {sorted(missing_custom_codes)}.")
    if operators["GATHER_ND"] != 0:
        raise ValueError(f"Expected no GATHER_ND operators; found {operators['GATHER_ND']}.")
    if compact_batch_gathers != 20:
        raise ValueError(
            f"Expected 20 compact batch GATHER operators; found {compact_batch_gathers}."
        )
    if operators["TILE"] < 106:
        raise ValueError(
            f"Expected at least 106 TILE operators for static Expand nodes; found {operators['TILE']}."
        )
    if "ONNX_GATHERELEMENTS" in operators:
        raise ValueError("GatherElements unexpectedly remained a custom operator.")
    return operators


def _cleanup_prepared_model(prepared_path: Path) -> None:
    for path in (prepared_path, prepared_path.with_name(prepared_path.name + ".data")):
        if path.exists():
            path.unlink()


def convert(model_path: Path, output_dir: Path) -> None:
    prepared_path = output_dir / "prepared" / "moce_ir_s_aio5_litert.onnx"
    converter_output = output_dir / "converter"
    converter_output.mkdir(parents=True, exist_ok=True)
    variants = _prepare_model(model_path, prepared_path)

    custom_op_names = ",".join(DFT_VARIANTS.values())
    command = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(prepared_path),
        "-o",
        str(converter_output),
        "-tb",
        "flatbuffer_direct",
        "-fdaco",
        "-fdcoa",
        custom_op_names,
        "-roc",
        "-nuonag",
        "-nuo",
    ]
    _run_onnx2tf(command)

    coverage_reports = list(converter_output.glob("*_op_coverage_report.json"))
    if len(coverage_reports) != 1:
        raise FileNotFoundError(f"Expected one operator coverage report in {converter_output}.")
    coverage = json.loads(coverage_reports[0].read_text(encoding="utf-8"))
    if coverage["graph_summary"]["unsupported_nodes"] != 0:
        raise ValueError(
            f"LiteRT conversion left unsupported nodes: {coverage['graph_summary']}."
        )

    models = list(converter_output.glob("*_float32.tflite"))
    if len(models) != 1:
        raise FileNotFoundError(f"Expected one float32 LiteRT model in {converter_output}.")
    operators = _audit_litert_model(models[0])
    _cleanup_prepared_model(prepared_path)
    audit = {
        "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "onnx2tf_version": "2.6.9",
        "dft_variant_counts": {
            f"axis={axis},inverse={int(inverse)},onesided={int(onesided)}": count
            for (axis, inverse, onesided), count in sorted(variants.items())
        },
        "operator_counts": dict(sorted(operators.items())),
        "tflite_model": str(models[0]),
    }
    audit_path = output_dir / "litert_operator_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    convert(arguments.model, arguments.output_dir)


if __name__ == "__main__":
    main()
