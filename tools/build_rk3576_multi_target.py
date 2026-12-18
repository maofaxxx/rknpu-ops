#!/usr/bin/env python3
"""Build the RK3576 multi_target graph artefacts from the ONNX model.

Outputs in --out-dir:
  rk3576_multi_target_graph.cpp    generated graph calls for tests/rk3576_multi_target_runtime.cpp
  multi_target_constants.bin       folded constants blob (plan aligned)
  multi_target_inputs.bin          deterministic five-input bundle (float32)
  multi_target_refs.bin            ONNX Runtime CPU reference output bundle

Requires numpy, onnx and onnxruntime (host/WSL Python).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_rk3576_graph import compile_graph  # noqa: E402
from emit_rk3576_graph_c import Emitter  # noqa: E402

INPUT_NAMES = ["input", "h0_1", "c0_1", "h0_2", "c0_2"]
INPUT_SHAPES = [(1, 6, 1536, 1), (1, 40, 160), (1, 40, 160), (1, 40, 160), (1, 40, 160)]
OUTPUT_NAMES = ["output", "hn_1", "cn_1", "hn_2", "cn_2"]
OUTPUT_SHAPES = [(1, 16, 1536, 1), (1, 40, 160), (1, 40, 160), (1, 40, 160), (1, 40, 160)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path,
                        default=Path(__file__).resolve().parents[1] / "onnx" /
                        "multi_target_0807_complex_ep100_ema_lstm_only.onnx",
                        nargs="?")
    parser.add_argument("--out-dir", type=Path, default=Path("build/rk3576_multi_target"))
    parser.add_argument("--graph-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plan, weights = compile_graph(args.model)
    (args.out_dir / "multi_target_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    graph_out = args.graph_out or (args.out_dir / "rk3576_multi_target_graph.cpp")
    graph_code, device_blob = Emitter(plan, bytes(weights)).build()
    (args.out_dir / "multi_target_constants.bin").write_bytes(device_blob)
    graph_out.write_text(graph_code, encoding="utf-8")

    if plan["inputs"] != INPUT_NAMES or plan["outputs"] != OUTPUT_NAMES:
        raise SystemExit("unexpected model input/output order")
    rng = np.random.default_rng(args.seed)
    feed = {}
    in_chunks = []
    for name, shape in zip(INPUT_NAMES, INPUT_SHAPES):
        scale = 0.1 if name == "input" else 0.05
        x = (rng.standard_normal(shape) * scale).astype(np.float32)
        feed[name] = x
        in_chunks.append(x.tobytes())
    (args.out_dir / "multi_target_inputs.bin").write_bytes(b"".join(in_chunks))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), options,
                                   providers=["CPUExecutionProvider"])
    outs = session.run(OUTPUT_NAMES, feed)
    out_chunks = []
    for name, shape, value in zip(OUTPUT_NAMES, OUTPUT_SHAPES, outs):
        if tuple(value.shape) != shape:
            raise SystemExit(f"unexpected output shape for {name}: {value.shape}")
        out_chunks.append(np.ascontiguousarray(value, dtype=np.float32).tobytes())
    (args.out_dir / "multi_target_refs.bin").write_bytes(b"".join(out_chunks))

    print(f"nodes={len(plan['nodes'])} arena={plan['arena_bytes']} "
          f"constants={len(weights)} bytes")
    print(f"graph: {graph_out}")
    print(f"data:  {args.out_dir / 'multi_target_constants.bin'} "
          f"{args.out_dir / 'multi_target_inputs.bin'} "
          f"{args.out_dir / 'multi_target_refs.bin'}")


if __name__ == "__main__":
    main()
