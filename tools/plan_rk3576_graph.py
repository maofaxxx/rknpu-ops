#!/usr/bin/env python3
"""Specialize a fixed-shape ONNX inference graph for the RK3576 runner.

The resulting plan JSON + constants blob is consumed by
tools/emit_rk3576_graph_c.py. The fixed-shape lowering is chip-independent and
was shared with the RK2118 graph prototype.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort


DATA_OPERATORS = {
    "Add", "BatchNormalization", "Cast", "Concat", "Conv", "ConvTranspose",
    "Div", "Erf", "Expand", "Identity", "LSTM", "MatMul", "Mul", "Pad",
    "PRelu", "Reshape", "Sigmoid", "Slice", "Split", "Squeeze", "Tanh", "Tile",
    "Transpose",
}
STATIC_OPERATORS = DATA_OPERATORS | {
    "Constant", "ConstantOfShape", "Gather", "Mod", "Sub", "Unsqueeze",
}
CONTROL_FROM = {
    "Expand": 1, "Pad": 1, "Reshape": 1, "Slice": 1, "Split": 1,
    "Squeeze": 1, "Tile": 1,
}


def attribute_value(attribute):
    value = helper.get_attribute_value(attribute)
    return value.decode("ascii") if isinstance(value, bytes) else value


def align(value):
    return (value + 63) & ~63


def allocate(tensors, nodes, inputs, outputs):
    """Allocate an arena, keeping values live through their final consumers."""
    released = {}
    last = {name: len(nodes) for name in outputs}
    for index in reversed(range(len(nodes))):
        for name in nodes[index]["inputs"]:
            if name and "arena" in tensors[name]:
                last.setdefault(name, index)
        for name in nodes[index]["outputs"]:
            if name:
                last.setdefault(name, index)

    free = []
    peak = 0

    def take(name, index):
        nonlocal peak
        entry = tensors[name]
        length = align(entry["bytes"])
        for slot, (begin, available) in enumerate(free):
            if available >= length:
                entry["arena"] = begin
                free[slot:slot + 1] = [(begin + length, available - length)] if available > length else []
                break
        else:
            entry["arena"] = peak
            peak += length
        released.setdefault(last.get(name, index), []).append((entry["arena"], length))

    for name in inputs:
        take(name, -1)
    for index, node in enumerate(nodes):
        for name in node["outputs"]:
            if name:
                take(name, index)
        merged = []
        for begin, size in sorted(free + released.get(index, [])):
            if merged and merged[-1][0] + merged[-1][1] == begin:
                old_begin, old_size = merged.pop()
                merged.append((old_begin, old_size + size))
            else:
                merged.append((begin, size))
        free = merged
    return peak


def compile_graph(source):
    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph = model.graph
    initializers = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
    inputs = [v.name for v in graph.input if v.name not in initializers]
    outputs = [v.name for v in graph.output]
    fixed = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
             for v in graph.input if v.name in inputs}
    if any(not all(shape) for shape in fixed.values()):
        raise ValueError("this backend requires fixed input dimensions")

    const = set(initializers)
    nodes = []
    for node in graph.node:
        op = node.op_type
        if node.domain not in ("", "ai.onnx"):
            raise ValueError(f"{node.name}: unsupported custom domain {node.domain}")
        if op == "Shape" or (op in STATIC_OPERATORS and
                             all(not name or name in const for name in node.input)):
            const.update(name for name in node.output if name)
            continue
        if op not in DATA_OPERATORS:
            raise ValueError(f"{node.name}: unsupported runtime operator {op}")
        control = CONTROL_FROM.get(op)
        if control is not None and any(name and name not in const for name in node.input[control:]):
            raise ValueError(f"{node.name}: tensor shape or index depends on input data")
        if op == "LSTM" and len(node.input) > 4 and node.input[4]:
            raise ValueError(f"{node.name}: sequence-length control is not supported")
        nodes.append(dict(op=op, name=node.name, inputs=list(node.input),
                          outputs=list(node.output),
                          attributes={a.name: attribute_value(a) for a in node.attribute}))

    observable = set(outputs)
    for node in graph.node:
        for name in node.output:
            if name and name not in observable:
                graph.output.append(helper.make_empty_tensor_value_info(name))
                observable.add(name)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    dtypes = {"tensor(float)": np.float32, "tensor(int64)": np.int64}
    feed = {i.name: np.zeros(fixed[i.name], dtypes[i.type]) for i in session.get_inputs()}
    vals = dict(initializers)
    vals.update(feed)
    vals.update(zip((v.name for v in session.get_outputs()), session.run(None, feed)))
    needed = set(inputs + outputs)
    for node in nodes:
        needed.update(n for n in node["inputs"] + node["outputs"] if n)
    tensors = {}
    weights = bytearray()
    for name in sorted(needed):
        value = vals[name]
        entry = dict(shape=list(value.shape), dtype=value.dtype.name, bytes=value.nbytes)
        if name in const:
            offset = align(len(weights))
            weights.extend(bytes(offset - len(weights)))
            entry["constant"] = offset
            weights.extend(value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
        else:
            entry["arena"] = None
        tensors[name] = entry
    size = allocate(tensors, nodes, inputs, outputs)
    return dict(inputs=inputs, outputs=outputs, nodes=nodes, tensors=tensors,
                arena_bytes=size, constants_bytes=len(weights)), weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("constants", type=Path)
    args = parser.parse_args()
    plan, weights = compile_graph(args.model)
    args.plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    args.constants.write_bytes(weights)
    print(Counter(node["op"] for node in plan["nodes"]))
    print(f'{len(plan["nodes"])} runtime nodes, {plan["arena_bytes"]} arena bytes, '
          f'{len(weights)} constant bytes')


if __name__ == "__main__":
    main()
