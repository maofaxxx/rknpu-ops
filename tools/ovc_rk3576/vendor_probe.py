from pathlib import Path
import sys

import onnx
from rknn.api import RKNN

root = Path(sys.argv[1])
names = ('enrollment_static', 'separator_320ms_static') if '--static' in sys.argv else ('enrollment', 'separator_320ms')
if '--tail' in sys.argv:
    names = ('separator_280ms_static',)
if '--gemm-decoder' in sys.argv:
    names = ('separator_320ms_gemm_decoder', 'separator_280ms_gemm_decoder')
if '--decoder-probe' in sys.argv:
    names = ('decoder_probe',)
if '--decoder-probe-gemm' in sys.argv:
    names = ('decoder_probe_gemm',)
for name in names:
    path = root / (name + '.onnx')
    graph = onnx.load(path)
    input_names = [x.name for x in graph.graph.input]
    shapes = []
    for x in graph.graph.input:
        dims = []
        for d in x.type.tensor_type.shape.dim:
            if d.dim_value:
                dims.append(d.dim_value)
            elif d.dim_param == 'reference_samples':
                dims.append(15360)
            elif d.dim_param == 'chunk_samples':
                dims.append(5120)
            elif d.dim_param == 'reference_tokens':
                dims.append(481)
            else:
                raise ValueError((x.name, d))
        shapes.append(dims)
    r = RKNN(verbose=False)
    try:
        options = {'target_platform': 'rk3576'}
        if '--opt0' in sys.argv:
            options['optimization_level'] = 0
        r.config(**options)
        rc = r.load_onnx(str(path), inputs=input_names, input_size_list=shapes)
        print(name, 'load', rc, flush=True)
        if rc == 0:
            rc = r.build(do_quantization=False)
            print(name, 'build', rc, flush=True)
            if rc == 0:
                suffix = '_opt0' if '--opt0' in sys.argv else ''
                r.export_rknn(str(Path(sys.argv[2]) / (name + suffix + '.rknn')))
    except Exception as error:
        print(name, 'failed', repr(error), flush=True)
    finally:
        r.release()
