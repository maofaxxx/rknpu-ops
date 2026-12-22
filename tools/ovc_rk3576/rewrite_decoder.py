from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

root = Path(sys.argv[1])
variants = [('320', 'chunk00_in.npz'), ('280', 'chunk21_in.npz')]
if '--probe' in sys.argv:
    variants = [('probe', 'decoder_probe.npz')]
for variant, feed_file in variants:
    path = root / ('decoder_probe.onnx' if variant == 'probe' else f'separator_{variant}ms_static.onnx')
    model = onnx.load(path)
    graph = model.graph
    node = next(n for n in graph.node if n.op_type == 'ConvTranspose')
    weight = next(w for w in graph.initializer if w.name == node.input[1])
    assert tuple(weight.dims) == (256, 1, 64)
    def const(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name
    const('decoder_gemm_weight', numpy_helper.to_array(weight).reshape(256, 64))
    const('decoder_split', np.array([32, 32], dtype=np.int64))
    const('decoder_zero', np.zeros((1, 1, 32), np.float32))
    const('decoder_shape', np.array([1, 1, -1], dtype=np.int64))
    replacement = [helper.make_node('Transpose', [node.input[0]], ['decoder_time_major'], perm=[0, 2, 1]),
                   helper.make_node('MatMul', ['decoder_time_major', 'decoder_gemm_weight'], ['decoder_frames']),
                   helper.make_node('Split', ['decoder_frames', 'decoder_split'], ['decoder_first', 'decoder_second'], axis=2),
                   helper.make_node('Concat', ['decoder_first', 'decoder_zero'], ['decoder_first_padded'], axis=1),
                   helper.make_node('Concat', ['decoder_zero', 'decoder_second'], ['decoder_second_padded'], axis=1),
                   helper.make_node('Add', ['decoder_first_padded', 'decoder_second_padded'], ['decoder_overlap']),
                   helper.make_node('Reshape', ['decoder_overlap', 'decoder_shape'], list(node.output))]
    i = list(graph.node).index(node)
    del graph.node[i]
    for j, new_node in enumerate(replacement):
        graph.node.insert(i+j, new_node)
    graph.initializer.remove(weight)
    feed = dict(np.load(root / feed_file))
    if variant == 'probe':
        feed = {graph.input[0].name: feed['x']}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    ref = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider']).run(None, feed)
    res = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider']).run(None, feed)
    print(variant, 'max_abs', max(float(np.max(np.abs(a-b))) for a,b in zip(ref,res)), flush=True)
    onnx.save(model, root / ('decoder_probe_gemm.onnx' if variant == 'probe' else f'separator_{variant}ms_gemm_decoder.onnx'))
