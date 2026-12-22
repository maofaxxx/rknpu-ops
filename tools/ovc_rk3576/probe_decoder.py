from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

root = Path(sys.argv[1])
model = onnx.load(root / 'separator_320ms_static.onnx')
node = next(n for n in model.graph.node if n.op_type == 'ConvTranspose')
weight = next(w for w in model.graph.initializer if w.name == node.input[1])
input = helper.make_tensor_value_info(node.input[0], TensorProto.FLOAT, [1, 256, 161])
output = helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT, [1, 1, 5184])
graph = helper.make_graph([node], 'decoder_probe', [input], [output], [weight])
probe = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
onnx.save(probe, root/'decoder_probe.onnx')
x = np.random.default_rng(109).normal(0, .1, (1, 256, 161)).astype(np.float32)
session = ort.InferenceSession(probe.SerializeToString(), providers=['CPUExecutionProvider'])
y = session.run(None, {input.name: x})[0]
np.savez(root/'decoder_probe.npz', x=x, y=y)
