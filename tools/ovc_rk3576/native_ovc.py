import ctypes as ct
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun


class Npu:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))
        p = ct.c_void_p
        self.lib.ovc_pack.argtypes = [ct.c_int, ct.c_int, p]
        self.lib.ovc_run.argtypes = [ct.c_int, ct.c_int, p, p]
        self.lib.ovc_dynamic.argtypes = [ct.c_int, ct.c_int, ct.c_int, p, p, p]
        self.lib.ovc_scan.argtypes = [ct.c_int, ct.c_int, p, p, p, p]
        self.lib.ovc_scan.restype = None
        self.lib.ovc_to_half.argtypes = [ct.c_int, ct.c_int, ct.c_int, p, p]
        self.lib.ovc_to_half.restype = None
        rc = self.lib.ovc_init()
        if rc:
            raise RuntimeError(f'NPU init: {rc}')
        self.cache = {}
        self.calls = 0
        self.seconds = 0.0

    def gemm(self, a, b, key=None):
        m, k = a.shape
        n = b.shape[1]
        kp, npad = (k + 31) // 32 * 32, (n + 15) // 16 * 16
        a = np.ascontiguousarray(a, dtype=np.float32)
        a16 = np.empty((m, kp), np.float16)
        self.lib.ovc_to_half(m, k, kp, a.ctypes.data, a16.ctypes.data)
        result = np.empty((m, npad), np.float32)
        if key is not None and key in self.cache:
            packed = self.cache[key]
            start = time.perf_counter()
            rc = self.lib.ovc_run(packed, m, a16.ctypes.data, result.ctypes.data)
        else:
            b16 = np.zeros((npad, kp), np.float16)
            b16[:n, :k] = b.T
            start = time.perf_counter()
            if key is None:
                rc = self.lib.ovc_dynamic(m, kp, npad, a16.ctypes.data,
                                          b16.ctypes.data, result.ctypes.data)
            else:
                packed = self.lib.ovc_pack(kp, npad, b16.ctypes.data)
                if packed < 0:
                    raise RuntimeError(f'pack {key}: {packed}')
                self.cache[key] = packed
                rc = self.lib.ovc_run(packed, m, a16.ctypes.data, result.ctypes.data)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        if rc:
            raise RuntimeError(f'GEMM {key} {m}x{k}x{n}: {rc}')
        return result[:, :n].copy()


ENGINE = None
INITIALIZERS = set()
MODEL_NAME = ''
PROFILE = defaultdict(float)


class MatMul(OpRun):
    onnx_domain = ''

    def _run(self, a, b):
        if b.ndim == 2:
            shape = a.shape[:-1] + (b.shape[-1],)
            key = (MODEL_NAME, self.onnx_node.name) if self.onnx_node.input[1] in INITIALIZERS else None
            return (ENGINE.gemm(a.reshape(-1, a.shape[-1]), b, key).reshape(shape),)
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = np.broadcast_to(a, batch + a.shape[-2:])
        b = np.broadcast_to(b, batch + b.shape[-2:])
        result = np.empty(batch + (a.shape[-2], b.shape[-1]), dtype=np.float32)
        for i in np.ndindex(batch):
            result[i] = ENGINE.gemm(a[i], b[i])
        return (result,)


class Conv(OpRun):
    onnx_domain = ''

    def _run(self, x, w, b=None, auto_pad=None, dilations=None, group=None,
             kernel_shape=None, pads=None, strides=None):
        assert x.ndim == 3 and (dilations is None or list(dilations) == [1])
        assert auto_pad in (None, 'NOTSET')
        group = group or 1
        pad = pads or [0, 0]
        s = (strides or [1])[0]
        x = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[1])))
        windows = np.lib.stride_tricks.sliding_window_view(x, w.shape[-1], axis=2)[:, :, ::s]
        if group == x.shape[1] == w.shape[0]:
            result = np.einsum('bctk,ck->bct', windows, w[:, 0, :], optimize=False)
        elif group == 1:
            a = windows.transpose(0, 2, 1, 3).reshape(-1, w.shape[1] * w.shape[2])
            key = (MODEL_NAME, self.onnx_node.name) if self.onnx_node.input[1] in INITIALIZERS else None
            result = ENGINE.gemm(a, w.reshape(w.shape[0], -1).T, key)
            result = result.reshape(x.shape[0], windows.shape[2], w.shape[0]).transpose(0, 2, 1)
        else:
            raise ValueError(f'unsupported Conv group {group}')
        if b is not None:
            result = result + b[None, :, None]
        return (result,)


class Loop(OpRun):
    onnx_domain = ''

    def _run(self, trip_count, condition, a, b, offset, body=None, attributes=None):
        # Every Loop in the supplied OVC graphs is a doubling associative scan.
        # Preserve its FP32 operation ordering and its returned offset.
        step = int(offset)
        if (condition and step == 1 and a.ndim == 3 and a.shape[0] == 1
                and a.shape == b.shape and int(trip_count) >= (a.shape[1]-1).bit_length()):
            a = np.ascontiguousarray(a, dtype=np.float32)
            b = np.ascontiguousarray(b, dtype=np.float32)
            aa, bb = np.empty_like(a), np.empty_like(b)
            ENGINE.lib.ovc_scan(a.shape[1], a.shape[2], a.ctypes.data, b.ctypes.data,
                                aa.ctypes.data, bb.ctypes.data)
            step = 1 << (a.shape[1] - 1).bit_length()
            return aa, bb, np.asarray(step, dtype=offset.dtype)
        iterations = 0
        while condition and iterations < int(trip_count):
            b = np.concatenate((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), axis=1)
            a = np.concatenate((a[:, :step], a[:, step:] * a[:, :-step]), axis=1)
            step *= 2
            iterations += 1
            condition = step < a.shape[1]
        return a, b, np.asarray(step, dtype=offset.dtype)


class Sigmoid(OpRun):
    onnx_domain = ''

    def _run(self, x):
        # Stable vectorized sigmoid, preserving FP32 and avoiding scalar Python exp.
        z = np.exp(-np.abs(x))
        return (np.where(x >= 0, 1 / (1 + z), z / (1 + z)),)


class ConvTranspose(OpRun):
    onnx_domain = ''

    def _run(self, x, w, b=None, auto_pad=None, dilations=None, group=None,
             kernel_shape=None, output_padding=None, output_shape=None, pads=None, strides=None):
        assert x.ndim == 3 and group in (None, 1) and dilations in (None, [1])
        assert auto_pad in (None, 'NOTSET') and output_shape is None
        stride = (strides or [1])[0]
        pad = pads or [0, 0]
        extra = (output_padding or [0])[0]
        kernel = w.shape[-1]
        key = (MODEL_NAME, self.onnx_node.name)
        columns = ENGINE.gemm(x.transpose(0, 2, 1).reshape(-1, x.shape[1]),
                              w.reshape(w.shape[0], -1), key)
        columns = columns.reshape(x.shape[0], x.shape[2], w.shape[1], kernel)
        full = np.zeros((x.shape[0], w.shape[1], (x.shape[2] - 1) * stride + kernel + extra), np.float32)
        for tap in range(kernel):
            full[:, :, tap:tap + x.shape[2] * stride:stride] += columns[:, :, :, tap].transpose(0, 2, 1)
        result = full[:, :, pad[0]:full.shape[2] - pad[1]]
        if b is not None:
            result += b[None, :, None]
        return (result,)


def metrics(a, b):
    diff = np.asarray(a, dtype=np.float64) - b
    return {'max_abs': float(np.max(np.abs(diff))), 'rms': float(np.sqrt(np.mean(diff**2))),
            'rel_l2': float(np.linalg.norm(diff) / max(np.linalg.norm(b), 1e-20))}


def lower_audio_convolutions(graph):
    """Express the three bias-free audio Conv/ConvTranspose nodes as GEMMs."""
    from onnx import helper, numpy_helper
    initializers = {x.name: x for x in graph.initializer}
    def const(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name
    def scalar(name, value):
        return const(name, np.asarray(value, np.int64))
    def vector(name, value):
        return const(name, np.asarray(value, np.int64))
    nodes = []
    for node in graph.node:
        if node.op_type not in ('Conv', 'ConvTranspose') or len(node.input) != 2:
            nodes.append(node)
            continue
        weight = initializers.get(node.input[1])
        if weight is None or tuple(weight.dims) != (256, 1, 64):
            nodes.append(node)
            continue
        p = 'ovc_audio_' + ('enc' if node.op_type == 'Conv' else 'dec')
        weights = numpy_helper.to_array(weight).reshape(256, 64)
        if node.op_type == 'Conv':
            nodes.extend([
                helper.make_node('Shape', [node.input[0]], [p+'_shape']),
                helper.make_node('Gather', [p+'_shape', scalar(p+'_last', 2)], [p+'_length'], axis=0),
                helper.make_node('Sub', [p+'_length', scalar(p+'_kernel', 64)], [p+'_valid']),
                helper.make_node('Div', [p+'_valid', scalar(p+'_stride', 32)], [p+'_steps']),
                helper.make_node('Add', [p+'_steps', scalar(p+'_one', 1)], [p+'_frames']),
                helper.make_node('Range', [scalar(p+'_zero', 0), p+'_frames', p+'_one'], [p+'_index']),
                helper.make_node('Mul', [p+'_index', p+'_stride'], [p+'_starts']),
                helper.make_node('Unsqueeze', [p+'_starts', vector(p+'_ax1', [1])], [p+'_starts2']),
                helper.make_node('Add', [p+'_starts2', vector(p+'_taps', list(range(64)))], [p+'_indices']),
                helper.make_node('Squeeze', [node.input[0], p+'_ax1'], [p+'_wave']),
                helper.make_node('Gather', [p+'_wave', p+'_indices'], [p+'_windows'], axis=1),
                helper.make_node('MatMul', [p+'_windows', const(p+'_weight', weights.T.copy())], [p+'_features']),
                helper.make_node('Transpose', [p+'_features'], list(node.output), perm=[0, 2, 1]),
            ])
        else:
            nodes.extend([
                helper.make_node('Transpose', [node.input[0]], [p+'_time'], perm=[0, 2, 1]),
                helper.make_node('MatMul', [p+'_time', const(p+'_weight', weights.copy())], [p+'_frames']),
                helper.make_node('Split', [p+'_frames', vector(p+'_split', [32, 32])], [p+'_first', p+'_second'], axis=2),
                helper.make_node('Concat', [p+'_first', const(p+'_zero', np.zeros((1, 1, 32), np.float32))], [p+'_first_pad'], axis=1),
                helper.make_node('Concat', [p+'_zero', p+'_second'], [p+'_second_pad'], axis=1),
                helper.make_node('Add', [p+'_first_pad', p+'_second_pad'], [p+'_overlap']),
                helper.make_node('Reshape', [p+'_overlap', vector(p+'_shape', [1, 1, -1])], list(node.output)),
            ])
    del graph.node[:]
    graph.node.extend(nodes)


def fuse_bidirectional_scan(graph, enrollment):
    from onnx import helper, numpy_helper
    original = list(graph.node)
    by_name = {n.name: n for n in original}
    replacements = {}
    remove = set()
    if enrollment:
        graph.initializer.append(numpy_helper.from_array(np.zeros((1, 384), np.float32), 'ovc_scan_initial_zero'))
    for i in range(5 if enrollment else 15):
        prefix = f'/aux_blocks.{i}' if enrollment else f'/blocks.{i}'
        a = by_name[prefix + '/Sub']
        b = by_name[prefix + ('/Mul_5' if enrollment else '/Mul_3')]
        add = by_name[prefix + '/Add_1']
        initial = 'ovc_scan_initial_zero' if enrollment else f'state_{i:02d}_hidden'
        hidden = f'ovc_enroll_hidden_{i}' if enrollment else f'next_{i:02d}_hidden'
        assert a.op_type == 'Sub' and b.op_type == 'Mul' and add.op_type == 'Add'
        replacements[add.name] = helper.make_node('OvcBidirScan', [a.output[0], b.output[0], initial],
            [add.output[0], hidden], domain='rknpu', name=prefix+'/BidirScan')
        if not enrollment:
            gather = by_name[prefix + '/Gather_1']
            assert gather.op_type == 'Gather' and list(gather.output) == [hidden]
            remove.add(gather.name)
    nodes = [replacements.get(n.name, n) for n in original if n.name not in remove]
    producers = {output: i for i, n in enumerate(nodes) for output in n.output}
    live = set()
    needed = [x.name for x in graph.output]
    while needed:
        i = producers.get(needed.pop())
        if i is not None and i not in live:
            live.add(i)
            needed.extend(nodes[i].input)
    nodes = [n for i,n in enumerate(nodes) if i in live]
    assert not any(n.op_type == 'Loop' for n in nodes)
    del graph.node[:]
    graph.node.extend(nodes)


def convert_activation_fp16(graph):
    from onnx import TensorProto, numpy_helper, helper
    def convert_tensor(tensor):
        if tensor.data_type==TensorProto.FLOAT:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16),tensor.name))
    for tensor in graph.initializer:
        convert_tensor(tensor)
    for info in list(graph.input)+list(graph.output)+list(graph.value_info):
        if info.type.HasField('tensor_type') and info.type.tensor_type.elem_type==TensorProto.FLOAT:
            info.type.tensor_type.elem_type=TensorProto.FLOAT16
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField('t'):
                convert_tensor(attr.t)
            if node.op_type=='Cast' and attr.name=='to' and attr.i==TensorProto.FLOAT:
                attr.i=TensorProto.FLOAT16
        if node.op_type=='Constant':
            for attr in list(node.attribute):
                if attr.name in ('value_float','value_floats'):
                    value=np.asarray(attr.f if attr.name=='value_float' else list(attr.floats),np.float16)
                    node.ClearField('attribute')
                    node.attribute.append(helper.make_attribute('value',numpy_helper.from_array(value)))
                    break


def run_model(root, native, ort_npu=False, ort_scan=False, ort_audio=False, ort_dw=False, ort_bidir=False,
              dpu=(), half=False):
    global INITIALIZERS
    data = dict(np.load(root / 'audio.npz'))
    state = dict(np.load(root / 'initial_state.npz'))
    def model(name):
        global INITIALIZERS, MODEL_NAME
        MODEL_NAME = name
        path = root / (name + '.onnx')
        if native:
            graph = onnx.load(path)
            INITIALIZERS = {x.name for x in graph.graph.initializer}
            evaluator = ReferenceEvaluator(graph, new_ops=[MatMul, Conv, Loop, Sigmoid, ConvTranspose])
            for node in evaluator.rt_nodes_:
                original = node.run
                def timed(*args, _run=original, _type=node.op_type, **kwargs):
                    start = time.perf_counter()
                    try:
                        return _run(*args, **kwargs)
                    finally:
                        PROFILE[_type] += time.perf_counter() - start
                node.run = timed
            return evaluator, [x.name for x in graph.graph.output]
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        if '--profile' in sys.argv:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(root / (name + '_profile'))
        if ort_npu:
            graph = onnx.load(path)
            float_outputs = set()
            if 'ew' in dpu:
                inferred=onnx.shape_inference.infer_shapes(graph)
                float_outputs={x.name for x in list(inferred.graph.value_info)+list(inferred.graph.output)
                               if x.type.tensor_type.elem_type==onnx.TensorProto.FLOAT}
                if name=='separator_320ms':
                    # The attention head width is fixed at 48; the original
                    # Where mask is an all-true mask and therefore all zero.
                    constants={'/Sqrt_1':np.asarray([48.0**-.25],np.float32),
                               '/Sqrt_2':np.asarray([48.0**-.25],np.float32),
                               '/Where':np.asarray([0.0],np.float32)}
                    nodes=[]
                    for node in graph.graph.node:
                        if node.name in constants:
                            graph.graph.initializer.append(onnx.numpy_helper.from_array(constants[node.name],node.output[0]))
                        else:
                            nodes.append(node)
                    del graph.graph.node[:]
                    graph.graph.node.extend(nodes)
            if ort_audio:
                lower_audio_convolutions(graph.graph)
            if ort_bidir:
                fuse_bidirectional_scan(graph.graph, name == 'enrollment')
            initializers = {x.name for x in graph.graph.initializer}
            by_name = {n.name:n for n in graph.graph.node}
            producers = {output:n for n in graph.graph.node for output in n.output}
            fuse_dpu=half and '--no-fuse' not in sys.argv
            for node in graph.graph.node:
                if half and node.op_type=='Pad':
                    attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
                    assert attrs.get('mode',b'constant')==b'constant' and len(node.input) in (2,3)
                    if len(node.input)==3:
                        assert not node.input[2]
                        del node.input[2:]
                    node.ClearField('attribute');node.op_type='OvcHalfPad';node.domain='rknpu'
                elif node.op_type=='OvcBidirScan' and fuse_dpu:
                    prefix=node.name.rsplit('/',1)[0]
                    enrollment=prefix.startswith('/aux_blocks.')
                    sub=by_name[prefix+'/Sub']
                    product=by_name[prefix+('/Mul_5' if enrollment else '/Mul_3')]
                    gate=by_name[prefix+'/Sigmoid_1']
                    assert node.input[0]==sub.output[0] and node.input[1]==product.output[0]
                    if enrollment:
                        mask=by_name['/ConstantOfShape_1']
                        assert float(onnx.numpy_helper.to_array(mask.attribute[0].t).reshape(-1)[0])==1.0
                    state=node.input[2]
                    del node.input[:];node.input.extend([gate.input[0],product.input[1],state])
                    node.op_type='OvcDpuGatedBidir'
                elif node.op_type == 'OvcBidirScan' and 'scan' in dpu:
                    node.op_type = 'OvcDpuBidirScan'
                elif node.op_type == 'Sigmoid' and 'sigmoid' in dpu:
                    node.op_type = 'OvcDpuSigmoid'
                    node.domain = 'rknpu'
                elif node.op_type == 'Softmax' and 'softmax' in dpu:
                    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
                    assert attrs.get('axis', -1) in (-1, 3), attrs
                    node.ClearField('attribute')
                    node.op_type = 'OvcDpuSoftmax'
                    node.domain = 'rknpu'
                elif node.op_type == 'LayerNormalization' and 'norm' in dpu:
                    attrs = {a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
                    assert attrs.get('axis',-1)==-1 and abs(attrs.get('epsilon',1e-5)-1e-5)<1e-9
                    assert len(node.input)==3 and len(node.output)==1 and all(x in initializers for x in node.input[1:])
                    node.ClearField('attribute')
                    node.op_type='OvcDpuLayerNorm'
                    node.domain='rknpu'
                elif node.op_type == 'Mul' and 'norm' in dpu and node.name.endswith('/gated_norm/Mul_2'):
                    prefix=node.name.rsplit('/',1)[0]
                    source=by_name[prefix+'/Cast']
                    epsilon=by_name[prefix+'/Constant']
                    assert abs(float(onnx.numpy_helper.to_array(epsilon.attribute[0].t))-1e-5)<1e-9
                    assert node.input[1] in initializers and source.op_type=='Cast'
                    node.input[0]=source.output[0]
                    node.op_type='OvcDpuRmsNorm'
                    node.domain='rknpu'
                elif fuse_dpu and node.op_type=='Add' and node.name.endswith('/Add_3') and (
                        node.name.startswith('/blocks.') or node.name.startswith('/aux_blocks.')):
                    prefix=node.name.rsplit('/',1)[0]
                    enrollment=prefix.startswith('/aux_blocks.')
                    mul=by_name[prefix+('/Mul_6' if enrollment else '/Mul_4')]
                    bias=by_name[prefix+'/Add_2']
                    assert mul.input[1] in initializers and bias.input[1] in initializers
                    scan=node.input[0]
                    scan_node=producers.get(scan)
                    del node.input[:]
                    if scan_node is not None and scan_node.op_type=='OvcDpuGatedBidir':
                        node.input.extend(list(scan_node.input)+[mul.input[1],bias.input[1]])
                        node.output.append(scan_node.output[1])
                        node.op_type='OvcDpuGatedDiagonal'
                    else:
                        node.input.extend([mul.input[0],scan,mul.input[1],bias.input[1]])
                        node.op_type='OvcDpuDiagonal'
                    node.domain='rknpu'
                elif fuse_dpu and node.op_type=='Mul' and node.name.endswith('/gated_norm/Mul_4'):
                    prefix=node.name.rsplit('/',1)[0]
                    normalized=by_name[prefix+'/Mul_2']
                    source=by_name[prefix+'/Cast']
                    gate=by_name[prefix+'/Cast_1']
                    assert normalized.input[1] in initializers
                    del node.input[:];node.input.extend([source.output[0],gate.output[0],normalized.input[1]])
                    node.op_type='OvcDpuGatedNorm';node.domain='rknpu'
                elif 'ew' in dpu and node.op_type in ('Add','Mul','Sub','Relu') and (
                    node.output[0] in float_outputs or node.output[0]=='ovc_audio_dec_overlap'):
                    silu_input=None
                    if fuse_dpu and node.op_type=='Mul':
                        for i in range(2):
                            sig=producers.get(node.input[i])
                            if sig is not None and sig.op_type in ('Sigmoid','OvcDpuSigmoid') and sig.input[0]==node.input[1-i]:
                                silu_input=node.input[1-i];break
                    if silu_input is not None:
                        transpose=producers.get(silu_input)
                        conv=producers.get(transpose.input[0]) if transpose is not None and transpose.op_type=='Transpose' else None
                        if conv is not None and conv.op_type=='OvcDpuDepthwise':
                            conv_inputs=list(conv.input)
                            del node.input[:];node.input.extend(conv_inputs);node.op_type='OvcDpuDepthwiseSilu'
                        else:
                            del node.input[:];node.input.append(silu_input);node.op_type='OvcDpuSilu'
                    else:
                        node.op_type='OvcDpu'+node.op_type.title()
                    node.domain='rknpu'
                elif node.op_type == 'MatMul':
                    node.op_type = 'OvcHalfMatMul' if half else 'NativeMatMul'
                    node.domain = 'rknpu'
                    node.attribute.append(onnx.helper.make_attribute('constant_b', int(node.input[1] in initializers)))
                elif ort_scan and node.op_type == 'Loop':
                    body = node.attribute[0].g
                    assert len(body.node) == 74 and len(node.input) == 5 and len(node.output) == 3
                    assert sum(n.op_type == 'Mul' for n in body.node) == 3
                    node.ClearField('attribute')
                    node.op_type = 'MinGruScan'
                    node.domain = 'rknpu'
                elif ort_dw and node.op_type == 'Conv' and len(node.input) == 3:
                    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
                    if (attrs.get('group') == 768 and attrs.get('kernel_shape') == [7]
                            and attrs.get('pads') == [0, 0] and attrs.get('strides') == [1]
                            and attrs.get('dilations') == [1]):
                        node.ClearField('attribute')
                        node.op_type = 'OvcDpuDepthwise' if 'dw' in dpu else 'OvcDepthwise'
                        node.domain = 'rknpu'
            if 'ew' in dpu and 'norm' in dpu:
                from collections import Counter
                nodes=list(graph.graph.node)
                if half and fuse_dpu and name=='enrollment' and '--reference-plan' not in sys.argv:
                    mask=by_name['/ConstantOfShape_1']
                    assert mask.op_type=='ConstantOfShape' and float(onnx.numpy_helper.to_array(mask.attribute[0].t).reshape(-1)[0])==1.0
                    mask_output=mask.output[0]
                    aliases={n.output[0]:n.input[1-list(n.input).index(mask_output)]
                             for n in nodes if n.op_type=='OvcDpuMul' and mask_output in n.input}
                    for node in nodes:
                        for i,value in enumerate(node.input):
                            while value in aliases:
                                value=aliases[value]
                            node.input[i]=value
                    nodes=[n for n in nodes if n.output[0] not in aliases]
                if half and fuse_dpu and ('--reference-plan' not in sys.argv or '--fuse-gemm-bias' in sys.argv):
                    weights={x.name:x for x in graph.graph.initializer}
                    sources={o:n for n in nodes for o in n.output}
                    for node in nodes:
                        if node.op_type!='OvcDpuAdd': continue
                        for i in range(2):
                            gemm=sources.get(node.input[i])
                            bias=weights.get(node.input[1-i])
                            if gemm is None or gemm.op_type!='OvcHalfMatMul' or bias is None:
                                continue
                            weight=weights.get(gemm.input[1])
                            if weight is None or len(weight.dims)!=2 or list(bias.dims)!=[weight.dims[-1]]:
                                continue
                            args=list(gemm.input)+[bias.name]
                            del node.input[:]
                            node.input.extend(args)
                            node.op_type='OvcHalfMatMulBias'
                            break
                    if '--reference-plan' not in sys.argv or '--fuse-gemm-residual' in sys.argv:
                        shapes={x.name:tuple(d.dim_value or d.dim_param for d in x.type.tensor_type.shape.dim)
                                for x in list(inferred.graph.input)+list(inferred.graph.value_info)+list(inferred.graph.output)
                                if x.type.HasField('tensor_type') and x.type.tensor_type.HasField('shape')}
                        for node in nodes:
                            if node.op_type!='OvcDpuAdd': continue
                            for i in range(2):
                                gemm=sources.get(node.input[i])
                                residual=node.input[1-i]
                                shape=shapes.get(node.output[0])
                                if gemm is None or gemm.op_type!='OvcHalfMatMulBias':
                                    continue
                                known_residual=gemm.name.endswith('/out_proj/Add') and node.name==gemm.name.rsplit('/out_proj/',1)[0]+'/Add_4'
                                if not known_residual and (not shape or shapes.get(residual)!=shape or shapes.get(gemm.output[0])!=shape):
                                    continue
                                args=list(gemm.input)+[residual]
                                del node.input[:]
                                node.input.extend(args)
                                node.op_type='OvcHalfMatMulBiasResidual'
                                break
                fuse_blocks=half and fuse_dpu and name in ('separator_320ms','enrollment') and '--reference-plan' not in sys.argv and '--reference-blocks' not in sys.argv
                fuse_norm_projection=fuse_blocks or '--fuse-norm-projection' in sys.argv
                fuse_recurrent_output=fuse_blocks or '--fuse-recurrent-output' in sys.argv
                if half and fuse_dpu and name in ('separator_320ms','enrollment') and (fuse_norm_projection or fuse_recurrent_output):
                    sources={o:n for n in nodes for o in n.output}
                    def floating_source(value):
                        producer=sources.get(value)
                        while producer is not None and producer.op_type in ('Cast','Identity'):
                            if producer.op_type=='Cast' and next(a.i for a in producer.attribute if a.name=='to') not in (onnx.TensorProto.FLOAT,onnx.TensorProto.FLOAT16):
                                break
                            producer=sources.get(producer.input[0])
                        return producer
                    for node in nodes:
                        if fuse_norm_projection and node.op_type=='OvcHalfMatMulBias' and node.name.endswith('/in_proj/Add'):
                            norm=floating_source(node.input[0])
                            if norm is not None and norm.op_type=='OvcDpuLayerNorm':
                                args=list(norm.input)+list(node.input[1:])
                                assert len(args)==5
                                del node.input[:]
                                node.input.extend(args)
                                node.op_type='OvcDpuNormProjection'
                                continue
                        if not fuse_recurrent_output: continue
                        if node.op_type!='OvcHalfMatMulBiasResidual': continue
                        norm=floating_source(node.input[0])
                        if norm is None or norm.op_type!='OvcDpuGatedNorm': continue
                        scan=floating_source(norm.input[0])
                        if scan is None or scan.op_type!='OvcDpuGatedDiagonal' or len(scan.output)!=2:
                            continue
                        args=list(scan.input)+list(norm.input[1:])+list(node.input[1:])
                        assert len(args)==10
                        del node.input[:]
                        node.input.extend(args)
                        node.output.append(scan.output[1])
                        node.op_type='OvcDpuRecurrentOutput'
                # Enrollment has a longer sequence; its tree scan is faster
                # with the two-plan layout, while Separator benefits from the
                # fully resident chronological scan.
                full_blocks=fuse_blocks and name=='separator_320ms' and '--reference-layout' not in sys.argv and '--fuse-projection-depthwise' not in sys.argv
                if fuse_blocks and '--reference-layout' not in sys.argv:
                    sources={o:n for n in nodes for o in n.output}
                    dead=set()
                    for node in nodes:
                        if node.op_type!='OvcDpuDepthwiseSilu' or not node.name.startswith(('/blocks.','/aux_blocks.')): continue
                        pad=sources.get(node.input[0])
                        if pad is None or pad.op_type!='OvcHalfPad': continue
                        concat=sources.get(pad.input[0])
                        if concat is None or concat.op_type!='Concat' or len(concat.input)!=2: continue
                        transpose=sources.get(concat.input[1])
                        if transpose is None or transpose.op_type!='Transpose': continue
                        split=sources.get(transpose.input[0])
                        if split is None or split.op_type!='Split' or len(split.output)!=2 or transpose.input[0]!=split.output[0]: continue
                        proj=sources.get(split.input[0])
                        if proj is None or proj.op_type!='OvcDpuNormProjection': continue
                        prefix=node.name.rsplit('/',1)[0]
                        state=by_name.get(prefix+'/Slice') if name=='separator_320ms' else None
                        if name=='separator_320ms' and (state is None or state.op_type!='Slice' or state.input[0]!=concat.output[0]): continue
                        history=concat.input[0]
                        if name=='enrollment':
                            zero=sources.get(history)
                            if zero is None or zero.op_type!='ConstantOfShape' or float(onnx.numpy_helper.to_array(zero.attribute[0].t).reshape(-1)[0])!=0.0:
                                continue
                            history='ovc_enroll_conv_zero'
                            if not any(t.name==history for t in graph.graph.initializer):
                                graph.graph.initializer.append(onnx.numpy_helper.from_array(np.zeros((1,768,3),np.float32),history))
                        args=list(proj.input)+[history]+list(node.input[1:])
                        assert len(args)==8
                        del node.input[:]
                        node.input.extend(args)
                        node.output.extend([split.output[1],state.output[0] if state is not None else prefix+'/resident_conv_state'])
                        node.op_type='OvcDpuNormProjectionDepthwise'
                        if state is not None: dead.add(state.name)
                    nodes=[n for n in nodes if n.name not in dead]
                    if full_blocks or '--fuse-full-block' in sys.argv:
                        sources={o:n for n in nodes for o in n.output}
                        for node in nodes:
                            if node.op_type!='OvcDpuRecurrentOutput': continue
                            left=floating_source(node.input[0]);right=floating_source(node.input[1])
                            if left is None or right is None or left.op_type!='Slice' or right.op_type!='Slice' or left.input[0]!=right.input[0]: continue
                            dw=floating_source(left.input[0])
                            gate=floating_source(node.input[5])
                            if dw is None or dw.op_type!='OvcDpuNormProjectionDepthwise' or gate is not dw or node.input[9]!=dw.input[0]: continue
                            args=list(dw.input)+[node.input[i] for i in (2,3,4,6,7,8)]
                            assert len(args)==14
                            del node.input[:]
                            node.input.extend(args)
                            node.output.append(dw.output[2])
                            node.op_type='OvcDpuFullBlock'
                producers={output:i for i,n in enumerate(nodes) for output in n.output}
                live=set()
                needed=[o.name for o in graph.graph.output]
                while needed:
                    i=producers.get(needed.pop())
                    if i is not None and i not in live:
                        live.add(i); needed.extend(nodes[i].input)
                nodes=[n for i,n in enumerate(nodes) if i in live]
                numeric={'MatMul','Conv','ConvTranspose','LayerNormalization','Softmax','Sigmoid',
                         'Add','Sub','Mul','Div','Sqrt','Relu','ReduceMean','ReduceSum','Exp','Pow'}
                remaining=[(n.name,n.op_type) for n in nodes if n.domain!='rknpu' and
                           n.op_type in numeric and n.output[0] in float_outputs]
                if remaining:
                    raise RuntimeError(f'OVC activation math still on CPU: {remaining}')
                print(name,'DPU coverage',dict(Counter(n.op_type for n in nodes if n.domain=='rknpu' and n.op_type!='OvcHalfPad')),
                      'host layout/meta',dict(Counter(n.op_type for n in nodes if n.domain!='rknpu' or n.op_type=='OvcHalfPad')),flush=True)
                used={i for n in nodes for i in n.input}
                used.update(x.name for x in graph.graph.output)
                constants=[x for x in graph.graph.initializer if x.name in used]
                del graph.graph.node[:]; graph.graph.node.extend(nodes)
                del graph.graph.initializer[:]; graph.graph.initializer.extend(constants)
            graph.opset_import.append(onnx.helper.make_opsetid('rknpu', 1))
            if half:
                convert_activation_fp16(graph.graph)
                if '--dump-graph' in sys.argv:
                    opts.optimized_model_filepath=str(root/(name+'_fp16_optimized.onnx'))
            opts.register_custom_ops_library(str(root / ('libovc_ort_fp16.so' if half else 'libovc_ort_dpu.so' if dpu else 'libovc_ort.so')))
            path = graph.SerializeToString()
        sess = ort.InferenceSession(path if isinstance(path, bytes) else str(path), opts, providers=['CPUExecutionProvider'])
        return sess, [x.name for x in sess.get_outputs()]

    enrollment, _ = model('enrollment')
    dpu_prof=None
    if dpu and '--dpu-profile' in sys.argv:
        dpu_prof=ct.CDLL(str(root/('libovc_ort_fp16.so' if half else 'libovc_ort_dpu.so')))
        dpu_prof.mt_prof_reset()
    if half:
        state={k:v.astype(np.float16) for k,v in state.items()}
    enrollment_times = []
    warmup=max(0,int(os.environ.get('OVC_BENCH_ENROLLMENT_WARMUP','1')))
    measured=max(1,int(os.environ.get('OVC_BENCH_ENROLLMENT_RUNS','3')))
    for _ in range(warmup+measured):
        start = time.perf_counter()
        key, value = enrollment.run(None, {'reference': data['reference'].astype(np.float16) if half else data['reference']})
        enrollment_times.append((time.perf_counter() - start) * 1000)
    elapsed = float(np.median(enrollment_times[warmup:]))
    ref = dict(np.load(root / 'enrollment-ref.npz'))
    print('enrollment', elapsed, enrollment_times, metrics(key, ref['key']), metrics(value, ref['value']), flush=True)
    if dpu_prof is not None:
        print('Enrollment DPU submissions and hardware time',flush=True)
        dpu_prof.mt_prof_dump();ct.CDLL(None).fflush(None);dpu_prof.mt_prof_reset()
    if native:
        print('enrollment profile', sorted(PROFILE.items(), key=lambda x: -x[1])[:10], 'npu_seconds', ENGINE.seconds, flush=True)
        PROFILE.clear()
    sep, names = model('separator_320ms')
    wave, times = [], []
    for i, offset in enumerate(range(0, data['mixture'].shape[-1], 5120)):
        chunk=data['mixture'][:, offset:offset + 5120]
        feed = {'mixture': chunk.astype(np.float16) if half else chunk, 'key': key,
                'value': value, **state}
        start = time.perf_counter()
        vals = sep.run(None, feed)
        duration = (time.perf_counter() - start) * 1000
        times.append(duration)
        wave.append(vals[0].ravel())
        state = {k.replace('next_', 'state_', 1): v for k, v in zip(names[1:], vals[1:])}
        expected = data['onnx'][offset:offset + len(wave[-1])]
        print('chunk', i, duration, metrics(wave[-1], expected), flush=True)
        if native and i == 0:
            print('separator profile', sorted(PROFILE.items(), key=lambda x: -x[1])[:10], 'npu_seconds', ENGINE.seconds, flush=True)
    output = np.concatenate(wave)
    result = {'enrollment_ms': elapsed, 'enrollment_times': enrollment_times, 'separator_ms': times,
              'separator_median_ms': float(np.median(times)), 'waveform': metrics(output, data['onnx'])}
    if (root / 'ort_final_state.npz').exists():
        expected_state = dict(np.load(root / 'ort_final_state.npz'))
        assert set(state) == set(expected_state)
        errors = {name: metrics(value, expected_state[name]) for name, value in state.items()}
        result['state_worst_abs'] = max(e['max_abs'] for e in errors.values())
        result['state_errors'] = errors
    if native:
        result.update(npu_calls=ENGINE.calls, npu_seconds=ENGINE.seconds)
    print(json.dumps(result), flush=True)
    if dpu_prof is not None:
        print('Separator DPU submissions and hardware time',flush=True)
        dpu_prof.mt_prof_dump();ct.CDLL(None).fflush(None)
    if '--profile' in sys.argv and not native:
        print('profiles', enrollment.end_profiling(), sep.end_profiling(), flush=True)
    np.save(root / ('ort_global_fp16_out.npy' if half else ('ort_dpu_' + '_'.join(dpu) + '_out.npy') if dpu else 'native_out.npy' if native else 'ort_bidir_out.npy' if ort_bidir else 'ort_dw_out.npy' if ort_dw else 'ort_audio_out.npy' if ort_audio else 'ort_scan_out.npy' if ort_scan else 'ort_npu_out.npy' if ort_npu else 'board_ort_out.npy'), output)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    native = sys.argv[2] == 'native'
    if native:
        ENGINE = Npu(root / 'libovc_gemm.so')
    try:
        mode = sys.argv[2]
        if mode=='ort-npu-fp16' and '--no-fuse' not in sys.argv and '--reference-plan' not in sys.argv:
            # These model-specific plans have been measured for both the full-size
            # streaming chunk and the short final chunk on RK3576.
            for name,value in {
                'OVC_DENSE_EW':'1','OVC_TREE_SCAN':'1','OVC_FAST_SOFTMAX':'1',
                'OVC_FAST_RSQRT':'1','OVC_NORM_NEWTON_STEPS':'4',
            }.items():
                os.environ.setdefault(name,value)
            if '--fast-rms' in sys.argv and '--robust-norm' not in sys.argv:
                os.environ.setdefault('OVC_FAST_RMS','1')
            if '--reference-blocks' not in sys.argv:
                for name,value in {'OVC_SCALAR_NORM':'1','OVC_POWER2_VARIANCE':'1','OVC_NORM_BALANCED':'1'}.items():
                    os.environ.setdefault(name,value)
                if '--keep-dw-barrier' not in sys.argv:
                    os.environ.setdefault('OVC_DW_CHAIN','1')
                if '--reference-layout' not in sys.argv and '--fuse-projection-depthwise' not in sys.argv:
                    os.environ.setdefault('MT_CHUNK','512')
        dpu_modes = {'ort-npu-dpu-dw': ('dw',), 'ort-npu-dpu-scan': ('scan',),
                     'ort-npu-dpu-sigmoid': ('sigmoid',), 'ort-npu-dpu-softmax': ('softmax',),
                     'ort-npu-dpu-norm': ('norm',),
                     'ort-npu-dpu-ew': ('ew',),
                     'ort-npu-dpu': ('dw', 'scan', 'sigmoid', 'softmax', 'norm'),
                     'ort-npu-dpu-full': ('dw','scan','sigmoid','softmax','norm','ew'),
                     'ort-npu-fp16': ('dw','scan','sigmoid','softmax','norm','ew')}
        if mode in dpu_modes:
            run_model(root, False, True, True, mode in ('ort-npu-dpu','ort-npu-dpu-full','ort-npu-fp16'), True, True, dpu_modes[mode], mode=='ort-npu-fp16')
        else:
            run_model(root, native, mode in ('ort-npu', 'ort-npu-scan', 'ort-npu-audio', 'ort-npu-scan-dw', 'ort-npu-bidir'),
                  mode in ('ort-npu-scan', 'ort-npu-audio', 'ort-npu-scan-dw', 'ort-npu-bidir'), mode == 'ort-npu-audio',
                  mode in ('ort-npu-scan-dw', 'ort-npu-bidir'), mode == 'ort-npu-bidir')
    finally:
        if ENGINE:
            ENGINE.lib.ovc_close()
