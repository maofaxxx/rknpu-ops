#!/usr/bin/env python3
"""Run an exported RK2118 C model with a host CNA simulator and ONNX oracle."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from export_rk2118_c_model import emit, lower


def as_rows(values):
    if values.ndim == 4:
        values = values.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(values.reshape(-1, values.shape[-1]))


def simulate_tile(_device, inp, packed, out):
    tile_in = np.ctypeslib.as_array(inp, shape=(512,)).view(np.float16)
    channels_first = tile_in.reshape(8, 16, 4).transpose(1, 0, 2).reshape(16, 32)
    weight_ptr = ct.cast(packed, ct.POINTER(ct.c_uint16))
    kernel = np.ctypeslib.as_array(weight_ptr, shape=(2048,)).view(np.float16)
    kernel = kernel.reshape(8, 8, 8, 4).transpose(0, 2, 1, 3).reshape(64, 32)
    result = (channels_first.astype(np.float32) @ kernel.astype(np.float32).T).astype(np.float16)
    result = result.reshape(16, 16, 4).transpose(1, 0, 2).reshape(-1)
    np.ctypeslib.as_array(out, shape=(1024,))[:] = result.view(np.uint16)
    return 0


def run_c(model, source):
    root = Path(__file__).resolve().parents[1]
    info = lower(model.graph)
    shape = info["shape"]
    layers = info["layers"]
    if tuple(source.shape) != tuple(shape):
        raise ValueError(f"input shape {source.shape} differs from model shape {shape}")
    inputs = as_rows(source).astype(np.float16)
    outputs = np.empty((info["output_rows"], info["outputs"]), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="rk2118-model-check-") as tmp:
        work = Path(tmp)
        (work / "generated.h").write_text(emit("check", info), encoding="utf-8")
        if info["spatial"]:
            body = (
                '    size_t out_h = 0, out_w = 0;\n'
                '    int rc = rk2118_model_run_conv(model, check_batch, check_height, check_width,\n'
                '                                  input, check_input_rows * check_inputs,\n'
                '                                  output, check_output_rows * check_outputs,\n'
                '                                  &out_h, &out_w);\n')
        else:
            body = (
                '    int rc = rk2118_model_run(model, check_input_rows, input,\n'
                '                              check_input_rows * check_inputs, output,\n'
                '                              check_output_rows * check_outputs);\n')
        (work / "bridge.c").write_text(
            '#include "generated.h"\n'
            'int run(const uint16_t *input, float *output, rk2118_linear_submit submit) {\n'
            '    rk2118_model *model = rk2118_model_create(check_layers, check_layer_count,\n'
            '                                             check_rows, submit, 0);\n'
            '    if (!model) return -1;\n'
            + body +
            '    rk2118_model_destroy(model);\n'
            '    return rc;\n'
            '}\n', encoding="utf-8")
        lib = work / "model.so"
        subprocess.run([
            os.environ.get("CC", "cc"), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fPIC", "-shared", "-I", str(root / "include"), str(work / "bridge.c"),
            str(root / "src/rk_npu_rk2118_linear.c"), str(root / "src/rk_npu_rk2118_model.c"),
            str(root / "src/rk_npu_rk2118_conv.c"), "-lm", "-o", str(lib)
        ], check=True)
        half_ptr = ct.POINTER(ct.c_uint16)
        callback_type = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, half_ptr, ct.c_void_p, half_ptr)
        callback = callback_type(simulate_tile)
        run = ct.CDLL(str(lib)).run
        run.argtypes = [half_ptr, ct.POINTER(ct.c_float), callback_type]
        run.restype = ct.c_int
        if run(inputs.ctypes.data_as(half_ptr),
               outputs.ctypes.data_as(ct.POINTER(ct.c_float)), callback):
            raise RuntimeError("C inference failed")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--atol", type=float, default=0.003)
    parser.add_argument("--rtol", type=float, default=0.003)
    args = parser.parse_args()
    model = onnx.load(args.model)
    onnx.checker.check_model(model)
    info = lower(model.graph)
    shape = info["shape"]
    weights = {item.name for item in model.graph.initializer}
    input_info = next(item for item in model.graph.input if item.name not in weights)
    dtype = (np.float16 if input_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
             else np.float32)
    source = (np.load(args.input).astype(dtype) if args.input else
              np.random.default_rng(2118).normal(0, 0.4, shape).astype(dtype))
    actual = run_c(model, source)
    expected = as_rows(ReferenceEvaluator(model).run(None, {input_info.name: source})[0])
    delta = np.abs(actual - expected)
    np.testing.assert_allclose(actual, expected, rtol=args.rtol, atol=args.atol)
    print(f"{args.model.name}: {actual.size} outputs, max_abs={delta.max():.6g}, "
          f"rmse={np.sqrt(np.mean(delta ** 2)):.6g} (host CNA simulation)")


if __name__ == "__main__":
    main()
