from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort

model_dir, work = map(Path, sys.argv[1:3])
for model_name, feed_name in [('enrollment', 'enrollment-ref.npz'), ('separator_320ms', 'chunk00_in.npz'),
                              ('separator_320ms','chunk21_in.npz')]:
    model = onnx.load(model_dir/(model_name+'.onnx'))
    data = dict(np.load(work/feed_name))
    feed = {x.name:data[x.name] for x in model.graph.input}
    tracked = []
    outputs = {x.name for x in model.graph.output}
    for node in model.graph.node:
        kind = 'ln' if node.op_type == 'LayerNormalization' else 'rms' if node.op_type == 'Mul' and node.name.endswith('gated_norm/Mul') else 'softmax' if node.op_type == 'Softmax' else None
        if kind is None: continue
        name = node.input[0]
        if name not in outputs:
            model.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,None))
            outputs.add(name)
        tracked.append((kind,name))
    opts = ort.SessionOptions(); opts.intra_op_num_threads=4
    session = ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    values = dict(zip([x.name for x in session.get_outputs()],session.run(None,feed)))
    for kind in ('ln','rms','softmax'):
        samples=[]
        for k,name in tracked:
            if k!=kind: continue
            x=values[name].astype(np.float64)
            if k=='ln': samples.append(np.var(x,axis=-1).ravel())
            elif k=='rms': samples.append(np.mean(x*x,axis=-1).ravel())
            else: samples.append((x-x.max(axis=-1,keepdims=True)).ravel())
        if samples:
            x=np.concatenate(samples)
            print(model_name,feed_name,kind,'range',x.min(),x.max(),'percentile',np.percentile(x,[1,5,50,95,99]).tolist())
