#!/usr/bin/env python3
"""Compare the RK2118 generic Conv2D lowering with ONNX on a host CNA simulator."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from check_rk2118_c_model import simulate_tile


class ConvDesc(ct.Structure):
    _fields_ = [
        ("input_channels", ct.c_size_t),
        ("output_channels", ct.c_size_t),
        ("kernel_h", ct.c_size_t),
        ("kernel_w", ct.c_size_t),
        ("stride_h", ct.c_size_t),
        ("stride_w", ct.c_size_t),
        ("dilation_h", ct.c_size_t),
        ("dilation_w", ct.c_size_t),
        ("pad_top", ct.c_size_t),
        ("pad_left", ct.c_size_t),
        ("pad_bottom", ct.c_size_t),
        ("pad_right", ct.c_size_t),
        ("groups", ct.c_size_t),
        ("weights", ct.POINTER(ct.c_uint16)),
        ("bias", ct.POINTER(ct.c_float)),
        ("activation", ct.c_int),
    ]


def make_case(name, shape, out_channels, kernel, stride, pads, dilation, groups):
    batch, channels, height, width = shape
    kh, kw = kernel
    sh, sw = stride
    pt, pl, pb, pr = pads
    dh, dw = dilation
    rng = np.random.default_rng(2118 + len(name))
    weight = rng.normal(0.0, 0.08, (out_channels, channels // groups, kh, kw))
    weight = weight.astype(np.float16).astype(np.float32)
    bias = rng.normal(0.0, 0.02, (out_channels,)).astype(np.float32)
    source = rng.normal(0.0, 0.4, shape).astype(np.float16).astype(np.float32)
    out_h = (height + pt + pb - (kh - 1) * dh - 1) // sh + 1
    out_w = (width + pl + pr - (kw - 1) * dw - 1) // sw + 1

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)
    out = helper.make_tensor_value_info(
        "y", TensorProto.FLOAT, [batch, out_channels, out_h, out_w])
    graph = helper.make_graph(
        [helper.make_node(
            "Conv", ["x", "w", "b"], ["y"], kernel_shape=[kh, kw],
            strides=[sh, sw], pads=[pt, pl, pb, pr], dilations=[dh, dw],
            group=groups)],
        name, [inp], [out],
        initializer=[numpy_helper.from_array(weight, "w"),
                     numpy_helper.from_array(bias, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    expected = ReferenceEvaluator(model).run(None, {"x": source})[0]
    return model, source, weight, bias, expected


def run_c(desc_fields, source, weight, bias):
    root = Path(__file__).resolve().parents[1]
    batch, channels, height, width = source.shape
    output_channels = desc_fields["output_channels"]
    kh = desc_fields["kernel_h"]
    kw = desc_fields["kernel_w"]
    sh = desc_fields["stride_h"]
    sw = desc_fields["stride_w"]
    dh = desc_fields["dilation_h"]
    dw = desc_fields["dilation_w"]
    pt, pl, pb, pr = (desc_fields[key] for key in
                      ("pad_top", "pad_left", "pad_bottom", "pad_right"))
    out_h = (height + pt + pb - (kh - 1) * dh - 1) // sh + 1
    out_w = (width + pl + pr - (kw - 1) * dw - 1) // sw + 1

    with tempfile.TemporaryDirectory(prefix="rk2118-conv-check-") as tmp:
        work = Path(tmp)
        (work / "bridge.c").write_text(
            '#include "rk_npu_rk2118.h"\n'
            'int run(const rk2118_conv2d_desc *desc, size_t batch, size_t height,\n'
            '        size_t width, const uint16_t *input, float *output,\n'
            '        rk2118_linear_submit submit) {\n'
            '    rk2118_conv2d *plan = rk2118_conv2d_create(desc);\n'
            '    if (!plan) return -2;\n'
            '    int rc = rk2118_conv2d_run(plan, batch, height, width, input, output,\n'
            '                               submit, 0);\n'
            '    rk2118_conv2d_destroy(plan);\n'
            '    return rc;\n'
            '}\n', encoding="utf-8")
        lib = work / "conv.so"
        subprocess.run([
            os.environ.get("CC", "cc"), "-std=c99", "-O2", "-Wall", "-Wextra",
            "-Werror", "-fPIC", "-shared", "-I", str(root / "include"),
            str(work / "bridge.c"), str(root / "src/rk_npu_rk2118_conv.c"),
            str(root / "src/rk_npu_rk2118_linear.c"), "-lm", "-o", str(lib)
        ], check=True)
        half_ptr = ct.POINTER(ct.c_uint16)
        float_ptr = ct.POINTER(ct.c_float)
        callback_type = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, half_ptr, ct.c_void_p, half_ptr)
        jobs = 0

        def count_tile(*args):
            nonlocal jobs
            jobs += 1
            return simulate_tile(*args)

        callback = callback_type(count_tile)
        run = ct.CDLL(str(lib)).run
        run.argtypes = [ct.POINTER(ConvDesc), ct.c_size_t, ct.c_size_t, ct.c_size_t,
                        half_ptr, float_ptr, callback_type]
        run.restype = ct.c_int

        weight16 = np.ascontiguousarray(weight, dtype=np.float16)
        bias32 = np.ascontiguousarray(bias, dtype=np.float32)
        desc = ConvDesc(
            channels, output_channels, kh, kw, sh, sw, dh, dw, pt, pl, pb, pr,
            desc_fields["groups"],
            weight16.ctypes.data_as(half_ptr), bias32.ctypes.data_as(float_ptr),
            desc_fields["activation"])
        native = np.ascontiguousarray(source.transpose(0, 2, 3, 1), dtype=np.float16)
        output = np.empty((batch, out_h, out_w, output_channels), dtype=np.float32)
        rc = run(ct.byref(desc), batch, height, width,
                 native.ctypes.data_as(half_ptr), output.ctypes.data_as(float_ptr),
                 callback)
        if rc:
            raise RuntimeError(f"conv C inference failed: {rc}")
    return output.transpose(0, 3, 1, 2), jobs


def check(case, atol, rtol):
    name, shape, oc, kernel, stride, pads, dilation, groups = case
    model, source, weight, bias, expected = make_case(
        name, shape, oc, kernel, stride, pads, dilation, groups)
    desc = {
        "output_channels": oc,
        "kernel_h": kernel[0],
        "kernel_w": kernel[1],
        "stride_h": stride[0],
        "stride_w": stride[1],
        "dilation_h": dilation[0],
        "dilation_w": dilation[1],
        "pad_top": pads[0],
        "pad_left": pads[1],
        "pad_bottom": pads[2],
        "pad_right": pads[3],
        "groups": groups,
        "activation": 0,
    }
    actual, jobs = run_c(desc, source, weight, bias)
    if name in ("conv1x1", "decoder_pointwise", "pointwise_multibatch"):
        expected_jobs = {"conv1x1": 1, "decoder_pointwise": 96, "pointwise_multibatch": 8}
        assert jobs == expected_jobs[name], (name, jobs, expected_jobs[name])
    delta = np.abs(actual - expected)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    print(f"{name}: out={actual.shape}, max_abs={delta.max():.6g}, "
          f"rmse={np.sqrt(np.mean(delta ** 2)):.6g}, jobs={jobs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atol", type=float, default=0.004)
    parser.add_argument("--rtol", type=float, default=0.004)
    args = parser.parse_args()
    cases = [
        ("conv3x3_stride2", (1, 3, 7, 6), 5, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1),
        ("conv_dilated_group2", (1, 4, 8, 7), 6, (2, 3), (1, 2), (1, 0, 0, 1), (2, 1), 2),
        ("conv_depthwise", (1, 4, 6, 5), 4, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 4),
        ("conv1x1", (1, 8, 4, 4), 7, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        ("decoder_pointwise", (1, 16, 1536, 1), 16, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        ("pointwise_multibatch", (2, 33, 5, 3), 65, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
    ]
    for case in cases:
        check(case, args.atol, args.rtol)


if __name__ == "__main__":
    main()
