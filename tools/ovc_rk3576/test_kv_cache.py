import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

root = Path(sys.argv[1]).resolve()
node = helper.make_node('NativeMatMul', ['a', 'b'], ['out'], domain='rknpu', constant_b=0)
graph = helper.make_graph([node], 'dynamic_weight_cache', [
    helper.make_tensor_value_info('a', TensorProto.FLOAT, [4, 3, 48]),
    helper.make_tensor_value_info('b', TensorProto.FLOAT, [4, 48, 35])],
    [helper.make_tensor_value_info('out', TensorProto.FLOAT, [4, 3, 35])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17), helper.make_opsetid('rknpu', 1)], ir_version=8)
options = ort.SessionOptions()
options.register_custom_ops_library(str(root / 'libovc_ort.so'))
session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
rng = np.random.default_rng(19)
a = rng.normal(0, .1, (4, 3, 48)).astype(np.float32)
b = rng.normal(0, .1, (4, 48, 35)).astype(np.float32)
changed = b.copy()
changed[2] = rng.normal(0, .1, (48, 35))
outputs = []
for weight in (b, b, changed, changed, b):
    actual = session.run(None, {'a': a, 'b': weight})[0]
    expected = a @ weight
    err = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert err < .002, err
    outputs.append(actual)
    print('rel_l2', err)
assert np.array_equal(outputs[0], outputs[1])
assert np.array_equal(outputs[2], outputs[3])
assert np.array_equal(outputs[0], outputs[4])
assert not np.array_equal(outputs[0], outputs[2])
assert np.array_equal(outputs[0][[0, 1, 3]], outputs[2][[0, 1, 3]])
print('PASS: K/V cache refresh and reuse')
