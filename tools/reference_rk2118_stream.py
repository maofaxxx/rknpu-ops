"""Generate closed-loop references from the complete pre-fusion ONNX."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

EDGES = (
    "/encoder.0/Concat_output_0",
    "/encoder.1/Concat_output_0",
    "/encoder.2/Concat_output_0",
    "/separation_net.3/inter_bn/BatchNormalization_output_0",
)


def open_stream(path, trace=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    source = str(path)
    if trace:
        model = onnx.load(path)
        for edge in EDGES:
            model.graph.output.append(onnx.helper.make_tensor_value_info(edge, onnx.TensorProto.FLOAT, None))
        source = model.SerializeToString()
    session = ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
    assert [port.name for port in session.get_inputs()] == ["input", "h0_1", "c0_1", "h0_2", "c0_2"]
    assert [port.name for port in session.get_outputs()][:5] == ["output", "hn_1", "cn_1", "hn_2", "cn_2"]
    return session


def run(session, frame, states):
    result = session.run(None, dict(zip(
        (port.name for port in session.get_inputs()), (frame, *states), strict=True,
    )))
    assert result[0].shape == (1, 16, 1536, 1)
    assert all(state.shape == (1, 40, 160) for state in result[1:5])
    assert all(np.isfinite(value).all() for value in result)
    return result


def main():
    original, optimized, fixture, destination = map(Path, sys.argv[1:])
    base, fused = open_stream(original, trace=True), open_stream(optimized)
    base_states = [np.zeros((1, 40, 160), dtype=np.float32) for _ in range(4)]
    fused_states = base_states
    references = []
    edges = {}
    with np.load(fixture) as data:
        if "inputs" in data:
            inputs = data["inputs"].astype(np.float32)
        else:
            inputs = np.stack([data[f"frame{frame}_input"].astype(np.float32) for frame in range(2)])
    for frame in range(16):
        values = run(base, inputs[frame & 1], base_states)
        reference, base_states = values[0], values[1:5]
        if frame < 2:
            edges.update({f"edge_{frame}_{index}": value for index, value in enumerate(values[5:])})
        optimized_output, *fused_states = run(fused, inputs[frame & 1], fused_states)
        difference = np.max(np.abs(reference-optimized_output))
        state_difference = max(np.max(np.abs(a-b)) for a,b in zip(base_states,fused_states,strict=True))
        print(f"frame={frame} fused_max={difference:.8g} fused_state_max={state_difference:.8g}")
        references.append(reference)
    assert not np.array_equal(references[0], references[2]), "Expected state-dependent repeated input"
    digest = sha256(original.read_bytes()).hexdigest()
    np.savez_compressed(destination, inputs=inputs, reference=np.stack(references), original_sha256=digest, **edges)
    print(f"original_sha256={digest}")


if __name__ == "__main__":
    main()
