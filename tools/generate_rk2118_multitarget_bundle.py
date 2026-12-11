#!/usr/bin/env python3
"""Build the two-frame multi-target RK2118 board fixture and U-disk segments."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort


CHUNK = 512 * 1024
FRAMES = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "constants", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    inputs, outputs = plan["inputs"], plan["outputs"]
    tensors = plan["tensors"]
    if inputs != ["input", "h0_1", "c0_1", "h0_2", "c0_2"] or outputs != [
            "output", "hn_1", "cn_1", "hn_2", "cn_2"]:
        parser.error("unexpected multi-target signal/state I/O")
    state_shape = tensors[inputs[1]]["shape"]
    if any(tensors[name]["shape"] != state_shape for name in inputs[1:] + outputs[1:]):
        parser.error("state shapes must match")
    bundle = bytearray(args.constants.read_bytes())
    if len(bundle) != plan["constants_bytes"] or len(bundle) % 4:
        parser.error("constants size or alignment does not match the graph plan")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    states = [np.zeros(state_shape, np.float32) for _ in range(4)]
    rng = np.random.default_rng(2118)
    for _ in range(FRAMES):
        signal = rng.normal(0, 0.1, tensors[inputs[0]]["shape"]).astype(np.float32)
        ref = session.run(outputs, dict(zip(inputs, [signal, *states])))
        for name, data in zip(outputs, ref):
            if list(data.shape) != tensors[name]["shape"] or not np.isfinite(data).all():
                parser.error(f"unexpected reference output for {name}")
        for array in [signal, *ref]:
            bundle.extend(array.astype("<f4", copy=False).tobytes())
        states = ref[1:]

    digest = 2166136261
    for byte in bundle:
        digest = ((digest ^ byte) * 16777619) & 0xffffffff

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "rk2118_multitarget.bin").write_bytes(bundle)
    header = {
        "GRAPH_ARENA_BYTES": plan["arena_bytes"],
        "GRAPH_CONSTANT_BYTES": plan["constants_bytes"],
        "GRAPH_BUNDLE_BYTES": len(bundle),
        "GRAPH_BUNDLE_HASH": f"0x{digest:08x}U",
        "GRAPH_INPUT_ELEMENTS": math.prod(tensors[inputs[0]]["shape"]),
        "GRAPH_SIGNAL_ELEMENTS": math.prod(tensors[outputs[0]]["shape"]),
        "GRAPH_STATE_ELEMENTS": math.prod(state_shape),
        "GRAPH_FRAMES": FRAMES,
    }
    (args.output / "rk2118_multitarget_fixture.h").write_text(
        "".join(f"#define {key} {value}\n" for key, value in header.items()), encoding="ascii")

    parts = args.output / "parts"
    parts.mkdir()
    for index, offset in enumerate(range(0, len(bundle), CHUNK)):
        (parts / f"mt_{index:02}.bin").write_bytes(bundle[offset:offset + CHUNK].ljust(CHUNK, b"\0"))
    print(f"{len(bundle)} bytes, hash={digest:08x}")


if __name__ == "__main__":
    main()
