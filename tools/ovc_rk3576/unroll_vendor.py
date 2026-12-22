from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

root, data = map(Path, sys.argv[1:3])
variants = [('enrollment', 'enrollment-ref.npz', 'enrollment_static'),
            ('separator_320ms', 'chunk00_in.npz', 'separator_320ms_static'),
            ('separator_320ms', 'chunk21_in.npz', 'separator_280ms_static')]
if '--tail' in sys.argv:
    variants = variants[-1:]
for name, feed_file, output_name in variants:
    model = onnx.load(root / (name + '.onnx'))
    graph = model.graph
    feed_data = dict(np.load(data / feed_file))
    feed = {x.name: feed_data[x.name] for x in graph.input}
    for info in graph.input:
        for dimension, size in zip(info.type.tensor_type.shape.dim, feed[info.name].shape):
            dimension.dim_value = size
    loops = [node for node in graph.node if node.op_type == 'Loop']
    original_outputs = len(graph.output)
    for node in loops:
        for i, typ in [(0, TensorProto.INT64), (1, TensorProto.BOOL), (2, TensorProto.FLOAT), (4, TensorProto.INT64)]:
            graph.output.append(helper.make_tensor_value_info(node.input[i], typ, None))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    result = session.run(None, feed)
    del graph.output[original_outputs:]
    lengths = {}
    for i, node in enumerate(loops):
        trip, cond, a, step = result[original_outputs + 4*i:original_outputs + 4*i+4]
        assert int(step) == 1 and a.ndim == 3 and a.shape[0] == 1 and bool(cond)
        assert int(trip) >= (a.shape[1] - 1).bit_length()
        lengths[node.name] = a.shape[1]
    nodes = []
    constants = {}
    def constant(x):
        if x not in constants:
            const = f'ovc_scan_const_{len(constants)}'
            graph.initializer.append(numpy_helper.from_array(np.asarray([x], dtype=np.int64), const))
            constants[x] = const
        return constants[x]
    for node in graph.node:
        if node.op_type != 'Loop':
            nodes.append(node)
            continue
        prefix = 'ovc_' + node.name
        a, b = node.input[2:4]
        step = 1
        while step < lengths[node.name]:
            names = []
            for label, source in [('a', a), ('b', b)]:
                parts = []
                for tag, start, end in [('head', 0, step), ('prev', 0, -step), ('tail', step, 2**63-1)]:
                    dst = f'{prefix}_{step}_{label}_{tag}'
                    nodes.append(helper.make_node('Slice', [source, constant(start), constant(end), constant(1)], [dst], name=dst))
                    parts.append(dst)
                names.append(parts)
            ah, ap, at = names[0]
            bh, bp, bt = names[1]
            aa, ab, bb = [f'{prefix}_{step}_{s}' for s in ('aa', 'ab', 'bb')]
            out_a, out_b = [f'{prefix}_{step}_{s}' for s in ('out_a', 'out_b')]
            nodes.extend([helper.make_node('Mul', [at, ap], [aa], name=aa),
                          helper.make_node('Mul', [at, bp], [ab], name=ab),
                          helper.make_node('Add', [bt, ab], [bb], name=bb),
                          helper.make_node('Concat', [ah, aa], [out_a], axis=1, name=out_a),
                          helper.make_node('Concat', [bh, bb], [out_b], axis=1, name=out_b)])
            a, b = out_a, out_b
            step *= 2
        nodes.extend([helper.make_node('Identity', [a], [node.output[0]], name=prefix+'_a'),
                      helper.make_node('Identity', [b], [node.output[1]], name=prefix+'_b')])
        graph.initializer.append(numpy_helper.from_array(np.asarray(step, dtype=np.int64), node.output[2]))
    del graph.node[:]
    graph.node.extend(nodes)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(data / (output_name + '.onnx'))
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
    unroll = session.run(None, feed)
    error = max(float(np.max(np.abs(x-y))) for x, y in zip(result[:original_outputs], unroll))
    print(output_name, 'loop lengths', sorted(set(lengths.values())), 'max_abs', error, flush=True)
