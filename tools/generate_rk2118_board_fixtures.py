#!/usr/bin/env python3
"""Generate the fixture header used by examples/rk2118_cna_onnx_check.c."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from check_rk2118_c_model import as_rows
from export_rk2118_c_model import array_lines, emit, lower


def fixture(name, model_path, sample_path):
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    info = lower(model.graph)
    shape = info["shape"]
    constants = {value.name for value in model.graph.initializer}
    inp = next(value for value in model.graph.input if value.name not in constants)
    dtype = np.float16 if inp.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 else np.float32
    values = (np.load(sample_path, allow_pickle=False) if sample_path else
              np.random.default_rng(2118).normal(0, 0.4, shape)).astype(dtype)
    if values.shape != tuple(shape) or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite input with shape {shape}")
    expected = ReferenceEvaluator(model).run(None, {inp.name: values})[0]
    if not np.isfinite(expected).all():
        raise ValueError(f"{name}: reference output is non-finite")
    native = as_rows(values).astype(np.float16).view(np.uint16).ravel()
    return [
        emit(name, info),
        f"static const uint16_t {name}_input[] = {{",
        *array_lines(f"0x{value:04x}" for value in native),
        "};",
        f"static const float {name}_reference[] = {{",
        *array_lines(float(value).hex() + "f" for value in as_rows(expected).ravel()),
        "};",
        "",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--small-input", type=Path)
    parser.add_argument("--large-input", type=Path)
    args = parser.parse_args()
    lines = ["#ifndef RK2118_ONNX_FIXTURES_H", "#define RK2118_ONNX_FIXTURES_H"]
    lines += fixture("small", args.small, args.small_input)
    lines += fixture("large", args.large, args.large_input)
    lines += ["#endif", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
