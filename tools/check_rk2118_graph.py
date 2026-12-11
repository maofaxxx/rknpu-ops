#!/usr/bin/env python3
"""Compare a generated RK2118 graph library against ONNX across recurrent frames."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from check_rk2118_c_model import simulate_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("constants", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--cna-sim", action="store_true")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    names, results = plan["inputs"], plan["outputs"]
    shapes = {name: spec["shape"] for name, spec in plan["tensors"].items()}
    if len(names) != 5 or len(results) != 5:
        parser.error("expected signal plus four state inputs and outputs")
    for name, result in zip(names[1:], results[1:]):
        if shapes[name] != shapes[result]:
            parser.error("state input/output pairs must have matching shapes")

    state = [np.zeros(shapes[name], np.float32) for name in names[1:]]
    oracle_state = [value.copy() for value in state]
    outputs = [np.empty(shapes[name], np.float32) for name in results]
    arena = np.empty(plan["arena_bytes"], np.uint8)
    constants = np.fromfile(args.constants, np.uint8)
    if constants.size != plan["constants_bytes"]:
        parser.error("constants file length mismatches the plan")

    f32 = ct.POINTER(ct.c_float)
    u16 = ct.POINTER(ct.c_uint16)
    submit_type = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, u16, ct.c_void_p, u16)
    jobs = 0

    def submit(*params):
        nonlocal jobs
        jobs += 1
        return simulate_tile(*params)

    callback = submit_type(submit) if args.cna_sim else submit_type()
    lib = ct.CDLL(str(args.library.resolve()))
    run = lib.rk2118_graph_run
    run.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                    ct.POINTER(f32), ct.POINTER(f32), submit_type, ct.c_void_p]
    run.restype = ct.c_int
    out = (f32 * len(outputs))(*(value.ctypes.data_as(f32) for value in outputs))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(2118)
    for frame in range(args.frames):
        signal = rng.normal(0, 0.1, shapes[names[0]]).astype(np.float32)
        items = [signal, *state]
        inputs = (f32 * len(items))(*(item.ctypes.data_as(f32) for item in items))
        status = run(arena.ctypes.data, arena.size, constants.ctypes.data, constants.size,
                     inputs, out, callback, None)
        if status:
            failed = plan["nodes"][status - 1]["name"] if status > 0 else "graph arguments"
            raise RuntimeError(f"frame {frame} failed at {failed}, status {status}")
        ref = session.run(results, dict(zip(names, [signal, *oracle_state])))
        for index, (name, actual, expected) in enumerate(zip(results, outputs, ref)):
            error = np.abs(actual - expected)
            max_abs, rms = float(error.max()), float(np.sqrt(np.mean(error ** 2)))
            limits = (0.035, 0.005) if index == 0 and args.cna_sim else (0.0002, 0.0001)
            if not (max_abs <= limits[0] and rms <= limits[1]):
                raise ValueError(f"frame {frame} {name}: max_abs={max_abs}, rmse={rms}")
            print(f"frame={frame} {name} max_abs={max_abs:.7g} rmse={rms:.7g}")
        state = [value.copy() for value in outputs[1:]]
        oracle_state = ref[1:]
    if args.cna_sim and not jobs:
        raise RuntimeError("CNA simulation selected but graph never submitted a tile")
    print(f"PASS: frames={args.frames}, simulated_tiles={jobs}")


if __name__ == "__main__":
    main()
