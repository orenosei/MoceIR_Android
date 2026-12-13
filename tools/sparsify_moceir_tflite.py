"""Keep one active expert per decoder block in a MoCE-IR-S AIO5 FlatBuffer."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

OP = schema.BuiltinOperator
F32 = schema.TensorType.FLOAT32
I32 = schema.TensorType.INT32
BOOL = schema.TensorType.BOOL


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(path.read_bytes(), 0))


def op_name(model, op):
    return model.operatorCodes[op.opcodeIndex].builtinCode


def remove_dft_broadcasts(model):
    graph = model.subgraphs[0]
    producer = {int(t): i for i, op in enumerate(graph.operators) for t in op.outputs}
    removable = set()
    for op in graph.operators:
        if op_name(model, op) != OP.BATCH_MATMUL:
            continue
        for slot, weight in enumerate(op.inputs):
            weight = int(weight)
            if weight not in producer:
                continue
            reshape_index = producer[weight]
            reshape = graph.operators[reshape_index]
            if op_name(model, reshape) != OP.RESHAPE or reshape.inputs[0] not in producer:
                continue
            broadcast_index = producer[int(reshape.inputs[0])]
            broadcast = graph.operators[broadcast_index]
            if op_name(model, broadcast) != OP.BROADCAST_TO:
                continue
            first = int(broadcast.inputs[0])
            tensor = graph.tensors[first]
            shape = tuple(tensor.shape)
            expanded = tuple(graph.tensors[int(reshape.inputs[0])].shape)
            packed = tuple(graph.tensors[weight].shape)
            if (tensor.type != F32 or len(shape) != 2 or len(packed) != 3
                    or model.buffers[tensor.buffer].data is None
                    or expanded[-2:] != shape or packed[-2:] != shape
                    or np.prod(expanded[:-2]) != packed[0]
                    or b"FFT" not in graph.tensors[weight].name):
                continue
            op.inputs = list(op.inputs)
            op.inputs[slot] = first
            removable.update((reshape_index, broadcast_index))
    users = Counter(int(t) for op in graph.operators for t in op.inputs)
    dead = set()
    for index in sorted(removable, reverse=True):
        op = graph.operators[index]
        if all(users[int(t)] == 0 and t not in graph.outputs for t in op.outputs):
            dead.add(index)
            for t in op.inputs:
                users[int(t)] -= 1
    graph.operators = [op for i, op in enumerate(graph.operators) if i not in dead]
    return len(dead)


class RoutingRewrite:
    def __init__(self, model):
        self.model = model
        self.main = model.subgraphs[0]
        self.ops = self.main.operators
        self.producer = {int(t): i for i, op in enumerate(self.ops) for t in op.outputs}
        self.consumer = Counter(int(t) for op in self.ops for t in op.inputs)
        self.codes = {code.builtinCode: i for i, code in enumerate(model.operatorCodes)}

    def kind(self, index):
        return op_name(self.model, self.ops[index])

    def add_graph(self, graph):
        index = len(self.model.subgraphs)
        self.model.subgraphs.append(graph)
        return index

    def add_tensor(self, graph, name, shape, dtype, constant=None):
        tensor = schema.TensorT()
        tensor.name = name.encode()
        tensor.shape = np.asarray(shape, dtype=np.int32)
        tensor.type = dtype
        if constant is not None:
            buf = schema.BufferT()
            buf.data = np.frombuffer(np.asarray(constant, dtype="<i4").tobytes(), dtype=np.uint8)
            tensor.buffer = len(self.model.buffers)
            self.model.buffers.append(buf)
        index = len(graph.tensors)
        graph.tensors.append(tensor)
        return index

    def operator(self, code, inputs, output, options=None):
        if code not in self.codes:
            entry = schema.OperatorCodeT()
            entry.builtinCode = code
            entry.deprecatedBuiltinCode = min(code, 127)
            entry.version = 1
            self.codes[code] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(entry)
        op = schema.OperatorT()
        op.opcodeIndex = self.codes[code]
        op.inputs = list(inputs)
        op.outputs = [output]
        if options is not None:
            op.builtinOptionsType = getattr(schema.BuiltinOptions, type(options).__name__[:-1])
            op.builtinOptions = options
        return op

    def subgraph(self, name, operands):
        graph = schema.SubGraphT()
        graph.name = name.encode()
        graph.tensors = [deepcopy(self.main.tensors[t]) for t in operands]
        graph.inputs = list(range(len(operands)))
        graph.operators = []
        return graph

    def dependencies(self, start, tensor):
        indices = set()
        external = set()

        def visit(t):
            if t < 0:
                return
            parent = self.producer.get(t, -1)
            if parent < start:
                if self.model.buffers[self.main.tensors[t].buffer].data is None:
                    external.add(t)
            elif parent not in indices:
                indices.add(parent)
                for operand in self.ops[parent].inputs:
                    visit(int(operand))

        visit(tensor)
        return indices, external

    def clone_expert(self, name, operands, indices, result):
        graph = self.subgraph(name, operands)
        mapping = {t: i for i, t in enumerate(operands)}

        def remap(t):
            if t < 0:
                return t
            if t not in mapping:
                mapping[t] = len(graph.tensors)
                graph.tensors.append(deepcopy(self.main.tensors[t]))
            return mapping[t]

        for index in sorted(indices):
            op = deepcopy(self.ops[index])
            op.inputs = [remap(int(t)) for t in op.inputs]
            op.outputs = [remap(int(t)) for t in op.outputs]
            graph.operators.append(op)
        graph.outputs = [remap(result)]
        return self.add_graph(graph)

    def decision(self, graph, operands, split, left, right, output):
        route_shape = graph.tensors[operands[-1]].shape
        threshold = self.add_tensor(graph, f"route_split_{split}", (), I32, split)
        condition = self.add_tensor(graph, f"route_condition_{split}", route_shape, BOOL)
        branch = schema.IfOptionsT()
        branch.thenSubgraphIndex = left
        branch.elseSubgraphIndex = right
        return [
            self.operator(OP.LESS, [operands[-1], threshold], condition),
            self.operator(OP.IF, [condition, *operands], output, branch),
        ]

    def legacy_group(self, reduce):
        multiply = self.producer[int(self.ops[reduce].inputs[0])]
        reshape = self.producer[int(self.ops[multiply].inputs[1])]
        transpose = self.producer[int(self.ops[reshape].inputs[0])]
        concat = self.producer[int(self.ops[transpose].inputs[0])]
        require([self.kind(i) for i in (multiply, reshape, transpose, concat)] ==
                [OP.MUL, OP.RESHAPE, OP.TRANSPOSE, OP.CONCATENATION],
                f"Unrecognized expert aggregation at node {reduce}")
        return list(map(int, self.ops[concat].inputs)), int(self.ops[transpose].inputs[1])

    def matrix_export_group(self, reduce, value, index):
        def scalar_source(tensor):
            node = self.producer.get(tensor)
            if node is not None and self.kind(node) == OP.RESHAPE:
                return int(self.ops[node].inputs[0])
            return tensor

        reshape = self.producer[int(self.ops[reduce].inputs[0])]
        require(self.kind(reshape) == OP.RESHAPE, "Expected stacked expert outputs")
        concat = self.producer[int(self.ops[reshape].inputs[0])]
        require(self.kind(concat) == OP.CONCATENATION, "Expected concatenated experts")
        experts = []
        for expert, weighted in enumerate(self.ops[concat].inputs):
            multiply = self.producer[int(weighted)]
            require(self.kind(multiply) == OP.MUL, "Expected a weighted expert")
            output, gate = map(int, self.ops[multiply].inputs)
            gate_multiply = self.producer[gate]
            require(self.kind(gate_multiply) == OP.MUL, "Expected a weighted gate")
            mask, weight = map(int, self.ops[gate_multiply].inputs)
            require(scalar_source(weight) == value, "Gate does not use the top-1 score")
            cast = self.producer[mask]
            require(self.kind(cast) == OP.CAST, "Expected a gate mask")
            equal = self.producer[int(self.ops[cast].inputs[0])]
            require(self.kind(equal) == OP.EQUAL, "Expected an expert index comparison")
            route, literal = map(int, self.ops[equal].inputs)
            require(scalar_source(route) == index, "Mask does not use the top-1 index")
            raw = self.model.buffers[self.main.tensors[literal].buffer].data
            require(raw is not None and int.from_bytes(raw.tobytes(), "little") == expert,
                    "Experts are not in routing index order")
            experts.append(output)
        return experts, None

    def group(self, number, topk, reduce):
        op = self.ops[topk]
        k = self.main.tensors[int(op.inputs[1])]
        raw_k = self.model.buffers[k.buffer].data
        require(raw_k is not None and int.from_bytes(raw_k.tobytes(), "little") == 1,
                f"Routing must select one expert at node {topk}")
        value, index = map(int, op.outputs)
        aggregation = self.producer[int(self.ops[reduce].inputs[0])]
        if self.kind(aggregation) == OP.RESHAPE:
            expert_outputs, permutation = self.matrix_export_group(reduce, value, index)
        else:
            expert_outputs, permutation = self.legacy_group(reduce)
        require(len(expert_outputs) == 4, "Expected four experts")
        internal_uses = Counter(int(t) for node in self.ops[topk + 1:reduce + 1] for t in node.inputs)
        require(all(self.consumer[int(t)] == internal_uses[int(t)]
                    for node in self.ops[topk + 1:reduce] for t in node.outputs),
                f"Expert tensor escapes the replaced group at node {reduce}")
        deps = [self.dependencies(topk + 1, out) for out in expert_outputs]
        require(all(ext == deps[0][1] for _, ext in deps), "Experts do not share the same inputs")
        require(len(set.union(*(idx for idx, _ in deps))) == sum(len(idx) for idx, _ in deps),
                "Experts share operators after routing")
        operands = sorted(deps[0][1]) + [index]
        leaves = [self.clone_expert(f"expert_{number}_{j}", operands, nodes, out)
                  for j, (out, (nodes, _)) in enumerate(zip(expert_outputs, deps, strict=True))]
        shape = self.main.tensors[expert_outputs[0]].shape
        branches = []
        for split, left, right in ((1, leaves[0], leaves[1]), (3, leaves[2], leaves[3])):
            graph = self.subgraph(f"routing_{number}_{split}", operands)
            result = self.add_tensor(graph, "selected_expert", shape, F32)
            graph.operators = self.decision(graph, graph.inputs, split, left, right, result)
            graph.outputs = [result]
            branches.append(self.add_graph(graph))
        selected = self.add_tensor(self.main, f"expert_{number}_selected", shape, F32)
        output = int(self.ops[reduce].outputs[0])
        operations = self.decision(self.main, operands, 2, *branches, selected)
        ordered = selected
        if permutation is not None:
            ordered = self.add_tensor(self.main, f"expert_{number}_ordered",
                                      self.main.tensors[output].shape, F32)
            operations.append(self.operator(OP.TRANSPOSE, [selected, permutation], ordered))
        operations.append(self.operator(OP.MUL, [ordered, value], output, schema.MulOptionsT()))
        return operations

    def rewrite(self):
        routers = [i for i, op in enumerate(self.ops) if op_name(self.model, op) == OP.TOPK_V2]
        reductions = [i for i, op in enumerate(self.ops) if op_name(self.model, op) == OP.SUM
                      and len(self.main.tensors[int(op.inputs[0])].shape) == 5]
        require(len(routers) == len(reductions) == 10, "Expected ten expert routers and reductions")
        cursor = 0
        rewritten = []
        for number, (topk, reduce) in enumerate(zip(routers, reductions, strict=True)):
            require(cursor <= topk < reduce, "Router/reduction order did not match")
            rewritten.extend(self.ops[cursor:topk + 1])
            rewritten.extend(self.group(number, topk, reduce))
            cursor = reduce + 1
        rewritten.extend(self.ops[cursor:])
        self.main.operators = rewritten
        return len(self.ops), len(rewritten)


def sparsify(source, output, fold_dft=False, sparse_routing=True):
    require(source.resolve() != output.resolve(), "Choose a separate output file")
    model = load(source)
    if fold_dft:
        print(f"Removed {remove_dft_broadcasts(model)} redundant DFT nodes")
    if sparse_routing:
        before, after = RoutingRewrite(model).rewrite()
        print(f"Main subgraph {before} to {after} operators, {len(model.subgraphs)} subgraphs")
    builder = flatbuffers.Builder(source.stat().st_size)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(builder.Output())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold-dft", action="store_true")
    mode.add_argument("--fold-dft-only", action="store_true")
    args = parser.parse_args()
    sparsify(args.source, args.output, args.fold_dft or args.fold_dft_only,
             sparse_routing=not args.fold_dft_only)


if __name__ == "__main__":
    main()
