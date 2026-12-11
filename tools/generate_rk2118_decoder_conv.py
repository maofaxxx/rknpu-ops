#!/usr/bin/env python3
"""Generate an RK2118 decoder tile benchmark from the optimized ONNX graph."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

NODE = "/shared_decoder_layers.2.1/globalconv/globalconv.0/conv/conv.1/Conv"
PIXELS, INPUTS, OUTPUTS = 1536, 32, 64


def emit_array(out, name, values, c_type):
    out.write(f"static const {c_type} {name}[] __attribute__((aligned(64))) = {{\n")
    words = values.reshape(-1)
    for i in range(0, len(words), 12):
        out.write("    " + ", ".join(f"0x{word:04x}" for word in words[i:i + 12]) + ",\n")
    out.write("};\n")


def native_tiles(data, pixels):
    channels = data.shape[1]
    return data.reshape(-1, pixels, channels // 4, 4).transpose(0, 2, 1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimized_onnx", type=Path)
    parser.add_argument("reference_onnx", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.optimized_onnx)
    node = next(n for n in model.graph.node if n.name == NODE and n.op_type == "Conv")
    weights = {v.name: onnx.numpy_helper.to_array(v) for v in model.graph.initializer}
    w, bias = (weights[name] for name in node.input[1:])
    if w.shape != (16, 16, 1, 1) or bias.shape != (16,):
        raise ValueError("unexpected decoder parameters")
    optimized_nodes = len(model.graph.node)
    model = onnx.load(args.reference_onnx)
    ref_node = next(n for n in model.graph.node if n.name == NODE and n.op_type == "Conv")
    originals = {v.name: onnx.numpy_helper.to_array(v) for v in model.graph.initializer}
    if any(not np.array_equal(a, originals[name])
           for a, name in zip((w, bias), ref_node.input[1:])):
        raise ValueError("optimized and reference convolution weights differ")
    exits = [ref_node.input[0], ref_node.output[0]]
    for name in exits:
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, [1, 16, PIXELS, 1]))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(2118)
    feeds = {i.name: (rng.normal(0, 0.1, i.shape).astype(np.float32)
                      if i.name == "input" else np.zeros(i.shape, np.float32))
             for i in session.get_inputs()}
    x, reference = [v[0, :, :, 0].T for v in session.run(exits, feeds)]

    # Padding and bias folding happen offline. The last FP16 lane is a constant one.
    activations = np.zeros((PIXELS, INPUTS), dtype=np.float16)
    activations[:, :16] = x
    activations[:, -1] = 1
    kernel = np.zeros((OUTPUTS, INPUTS), dtype=np.float16)
    kernel[:16, :16] = w[:, :, 0, 0]
    kernel[:16, -1] = bias
    expected = (activations.astype(np.float32) @ kernel.astype(np.float32).T)[:, :16]
    if not all(np.isfinite(a).all() for a in (activations, kernel, reference, expected)):
        raise ValueError("non-finite decoder values")
    delta = expected.astype(np.float16).astype(np.float32) - reference
    print(f"optimized graph nodes={optimized_nodes}, Conv vs FP32 "
          f"max_abs={np.abs(delta).max():.8g}, rmse={np.sqrt(np.mean(delta**2)):.8g}")

    with args.fixture.open("w", encoding="ascii") as out:
        for pixels in (16, 32):
            emit_array(out, f"decoder_input_{pixels}",
                       native_tiles(activations, pixels).view(np.uint16), "uint16_t")
        emit_array(out, "decoder_kernel", kernel.view(np.uint16), "uint16_t")
        emit_array(out, "decoder_reference", expected.astype(np.float16).view(np.uint16), "uint16_t")


if __name__ == "__main__":
    main()
