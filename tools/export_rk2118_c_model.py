#!/usr/bin/env python3
"""Compile an ONNX chain of FP16/FP32 Conv and pointwise layers to RK2118 C data."""

import argparse
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import helper, numpy_helper


def require(condition, message):
    if not condition:
        raise ValueError(message)


def attributes(node):
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def pads_for(attrs, height, width, kernel, strides, dilations):
    auto_pad = attrs.get("auto_pad", b"NOTSET")
    if auto_pad in (b"SAME_UPPER", b"SAME_LOWER"):
        out_h = (height + strides[0] - 1) // strides[0]
        out_w = (width + strides[1] - 1) // strides[1]
        total_h = max(0, (out_h - 1) * strides[0] + (kernel[0] - 1) * dilations[0] + 1 - height)
        total_w = max(0, (out_w - 1) * strides[1] + (kernel[1] - 1) * dilations[1] + 1 - width)
        if auto_pad == b"SAME_LOWER":
            return [total_h - total_h // 2, total_w - total_w // 2,
                    total_h // 2, total_w // 2]
        return [total_h // 2, total_w // 2,
                total_h - total_h // 2, total_w - total_w // 2]
    require(auto_pad in (b"NOTSET", b"VALID"), "unsupported Conv auto_pad")
    if auto_pad == b"VALID":
        return [0, 0, 0, 0]
    pads = list(attrs.get("pads", [0, 0, 0, 0]))
    require(len(pads) == 4 and all(isinstance(value, int) and value >= 0 for value in pads),
            "expected four nonnegative Conv pads")
    return pads


def lower(graph):
    constants = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
    inputs = [value for value in graph.input if value.name not in constants]
    require(len(inputs) == len(graph.output) == 1, "expected one input and one output")
    inp = inputs[0]
    shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
    float_types = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16)
    require(all(dim > 0 for dim in shape) and len(shape) in (2, 4),
            "expected a static [M,K] or [N,C,H,W] input")
    require(inp.type.tensor_type.elem_type in float_types, "expected a floating input")

    spatial = len(shape) == 4
    if spatial:
        batch, channels, height, width = shape
        input_height, input_width = height, width
        input_rows = batch * height * width
    else:
        input_rows, channels = shape
        batch = height = width = input_height = input_width = None
    max_rows = input_rows
    edge = inp.name
    layers = []

    for node in graph.node:
        label = node.name or node.op_type
        require(node.domain in ("", "ai.onnx") and len(node.output) == 1 and
                bool(node.input) and node.input[0] == edge,
                f"{label}: expected a sequential data edge")
        edge = node.output[0]
        if node.op_type == "Relu":
            require(len(node.input) == 1 and layers and layers[-1]["activation"] == "NONE",
                    f"{label}: expected one ReLU after a weighted layer")
            layers[-1]["activation"] = "RELU"
            continue

        require(len(node.input) in (2, 3) and node.input[1] in constants,
                f"{label}: expected constant weights and optional bias")
        w = constants[node.input[1]]
        require(w.dtype in (np.dtype("float16"), np.dtype("float32")),
                f"{label}: expected float weights")
        attrs = attributes(node)
        if node.op_type == "Conv":
            require(spatial and w.ndim == 4, f"{label}: expected a 4D Conv filter")
            group = attrs.get("group", 1)
            require(isinstance(group, int) and group > 0 and
                    w.shape[0] % group == 0 and w.shape[1] * group == channels,
                    f"{label}: invalid Conv group/channel geometry")
            kernel = list(attrs.get("kernel_shape", w.shape[2:]))
            strides = list(attrs.get("strides", [1, 1]))
            dilations = list(attrs.get("dilations", [1, 1]))
            require(len(kernel) == len(strides) == len(dilations) == 2 and
                    kernel == list(w.shape[2:]) and all(value > 0 for value in
                    kernel + strides + dilations), f"{label}: invalid Conv geometry")
            pads = pads_for(attrs, height, width, kernel, strides, dilations)
            out_h = (height + pads[0] + pads[2] -
                     (kernel[0] - 1) * dilations[0] - 1) // strides[0] + 1
            out_w = (width + pads[1] + pads[3] -
                     (kernel[1] - 1) * dilations[1] - 1) // strides[1] + 1
            require(out_h > 0 and out_w > 0, f"{label}: empty Conv output")
            kind = "conv"
            geometry = {
                "kernel_h": kernel[0], "kernel_w": kernel[1],
                "stride_h": strides[0], "stride_w": strides[1],
                "dilation_h": dilations[0], "dilation_w": dilations[1],
                "pad_top": pads[0], "pad_left": pads[1],
                "pad_bottom": pads[2], "pad_right": pads[3],
                "groups": group,
            }
        elif node.op_type == "Gemm":
            require(not spatial and w.ndim == 2 and attrs.get("transA", 0) == 0
                    and attrs.get("transB", 0) in (0, 1)
                    and attrs.get("alpha", 1.0) == attrs.get("beta", 1.0) == 1.0,
                    f"{label}: expected rank-2 Gemm with unit alpha and beta")
            if not attrs.get("transB", 0):
                w = w.T
            require(w.shape[1] == channels, f"{label}: channel mismatch")
            kind = "linear"
            geometry = {}
        else:
            raise ValueError(f"{label}: unsupported operator {node.op_type}")

        outputs = w.shape[0]
        bias = None
        if len(node.input) == 3 and node.input[2]:
            require(node.input[2] in constants, f"{label}: expected constant bias")
            bias = constants[node.input[2]]
            require(bias.dtype in (np.dtype("float16"), np.dtype("float32"))
                    and bias.shape in ((outputs,), (1, outputs))
                    and (node.op_type != "Conv" or bias.ndim == 1),
                    f"{label}: expected a float bias per output channel")
            bias = bias.astype(np.float32).reshape(outputs)
            require(np.isfinite(bias).all(), f"{label}: non-finite bias")
        with np.errstate(over="ignore", invalid="ignore"):
            w = np.ascontiguousarray(w, dtype=np.float16)
        require(np.isfinite(w).all(), f"{label}: weights must be finite in FP16")
        layers.append({
            "kind": kind,
            "weights": w,
            "bias": bias,
            "activation": "NONE",
            **geometry,
        })
        channels = outputs
        if spatial and kind == "conv":
            height, width = out_h, out_w
            rows = batch * height * width
            max_rows = max(max_rows, rows)
        else:
            rows = batch * height * width if spatial else shape[0]
            max_rows = max(max_rows, rows)

    require(bool(layers) and edge == graph.output[0].name, "graph output must be the chain output")
    if spatial:
        expected = [batch, channels, height, width]
        output_rows = batch * height * width
    else:
        expected = [shape[0], channels]
        output_rows = shape[0]
    declared = graph.output[0].type.tensor_type
    require(declared.elem_type in float_types and
            len(declared.shape.dim) == len(expected) and
            all(not d.dim_value or d.dim_value == size
                for d, size in zip(declared.shape.dim, expected)), "inconsistent output shape")
    return {
        "shape": shape,
        "spatial": spatial,
        "batch": batch,
        "input_height": input_height,
        "input_width": input_width,
        "output_height": height,
        "output_width": width,
        "input_rows": input_rows,
        "max_rows": max_rows,
        "output_rows": output_rows,
        "inputs": shape[1] if spatial else shape[1],
        "outputs": channels,
        "layers": layers,
    }


def array_lines(values):
    values = list(values)
    return ["    " + ", ".join(values[i:i + 8]) + "," for i in range(0, len(values), 8)]


def emit(name, info):
    guard = name.upper() + "_RK2118_MODEL_H"
    lines = [f"#ifndef {guard}", f"#define {guard}", '#include "rk_npu_rk2118.h"', "",
             "/* Conv callers present [N,H,W,C] data flattened into rows. */",
             f"enum {{ {name}_rows = {info['max_rows']}, {name}_input_rows = {info['input_rows']},",
             f"       {name}_output_rows = {info['output_rows']},",
             f"       {name}_inputs = {info['inputs']}, {name}_outputs = {info['outputs']} }};"]
    if info["spatial"]:
        lines += [f"enum {{ {name}_batch = {info['batch']}, {name}_height = {info['input_height']},",
                  f"       {name}_width = {info['input_width']},",
                  f"       {name}_output_height = {info['output_height']},",
                  f"       {name}_output_width = {info['output_width']} }};"]
    lines.append("")
    descriptors = []
    for i, layer in enumerate(info["layers"]):
        w = layer["weights"]
        wn = f"{name}_weights_{i}"
        bn = f"{name}_bias_{i}" if layer["bias"] is not None else "0"
        lines += [f"static const uint16_t {wn}[] = {{"]
        lines += array_lines(f"0x{value:04x}" for value in w.view(np.uint16).ravel())
        lines += ["};", ""]
        if layer["bias"] is not None:
            lines += [f"static const float {bn}[] = {{"]
            lines += array_lines(float(value).hex() + "f" for value in layer["bias"])
            lines += ["};", ""]
        channels_in = layer['weights'].shape[1] * layer.get('groups', 1)
        channels_out = layer['weights'].shape[0]
        if layer["kind"] == "conv":
            descriptors.append(
                f"    {{.input_channels = {channels_in}, .output_channels = {channels_out},\n"
                f"     .weights = {wn}, .bias = {bn}, .activation = RK2118_ACT_{layer['activation']},\n"
                f"     .kind = RK2118_LAYER_CONV2D,\n"
                f"     .kernel_h = {layer['kernel_h']}, .kernel_w = {layer['kernel_w']},\n"
                f"     .stride_h = {layer['stride_h']}, .stride_w = {layer['stride_w']},\n"
                f"     .dilation_h = {layer['dilation_h']}, .dilation_w = {layer['dilation_w']},\n"
                f"     .pad_top = {layer['pad_top']}, .pad_left = {layer['pad_left']},\n"
                f"     .pad_bottom = {layer['pad_bottom']}, .pad_right = {layer['pad_right']},\n"
                f"     .groups = {layer['groups']}}},")
        else:
            descriptors.append(
                f"    {{.input_channels = {channels_in}, .output_channels = {channels_out},\n"
                f"     .weights = {wn}, .bias = {bn}, .activation = RK2118_ACT_{layer['activation']},\n"
                f"     .kind = RK2118_LAYER_LINEAR}},")
    lines += [f"static const rk2118_layer {name}_layers[] = {{", *descriptors, "};",
              f"enum {{ {name}_layer_count = sizeof({name}_layers) / sizeof({name}_layers[0]) }};",
              "", f"#endif /* {guard} */", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", default="pointwise")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.name):
        parser.error("--name must be a C identifier starting with a letter")
    try:
        model = onnx.load(args.model)
        onnx.checker.check_model(model)
        info = lower(model.graph)
        args.output.write_text(emit(args.name, info), encoding="utf-8")
    except (OSError, ValueError, onnx.checker.ValidationError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
