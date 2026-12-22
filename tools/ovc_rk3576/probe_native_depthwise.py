from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto

root=Path(sys.argv[1]); target=Path(sys.argv[2])
original=onnx.load(root/'separator_320ms.onnx')
weights=numpy_helper.to_array(next(x for x in original.graph.initializer if x.name=='net.blocks.0.conv.weight')).reshape(768,1,1,7)
bias=numpy_helper.to_array(next(x for x in original.graph.initializer if x.name=='net.blocks.0.conv.bias'))
for time in (141,161,481):
    graph=helper.make_graph([helper.make_node('Conv',['x','w','b'],['y'],group=768,kernel_shape=[1,7],strides=[1,1],pads=[0,0,0,0])],
        'depthwise_probe',[helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,768,1,time+6])],
        [helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,768,1,time])],
        [numpy_helper.from_array(weights,'w'),numpy_helper.from_array(bias,'b')])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=8)
    onnx.save(model,target/f'dw_probe_{time}.onnx')
