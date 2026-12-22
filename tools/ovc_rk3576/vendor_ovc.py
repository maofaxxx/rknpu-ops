import ctypes as ct
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx

from native_ovc import metrics


class VendorModel:
    def __init__(self, lib, path, onnx_path):
        self.lib = lib
        self.ctx = lib.vendor_open(str(path).encode())
        if not self.ctx:
            raise RuntimeError(f'cannot open {path}')
        self.io = []
        for output in (0, 1):
            attrs = []
            for i in range(lib.vendor_count(self.ctx, output)):
                name = lib.vendor_name(self.ctx, output, i).decode()
                dims, fmt = (ct.c_int * 16)(), ct.c_int()
                rank = lib.vendor_shape(self.ctx, output, i, dims, ct.byref(fmt))
                attrs.append((name, tuple(dims[:rank]), fmt.value))
            self.io.append(attrs)
        self.graph = onnx.load(onnx_path).graph
        self.input_names = [x.name for x in self.graph.input]
        self.output_names = [x.name for x in self.graph.output]
        print(path.name, 'inputs', self.io[0], 'outputs', self.io[1], flush=True)

    def run(self, feed):
        ins, outs = self.io
        input_names = [a[0] for a in ins]
        if set(input_names) != set(feed):
            assert len(ins) == len(self.input_names)
            input_names = self.input_names
        inputs = []
        for name, attr in zip(input_names, ins):
            value = feed[name]
            if attr[2] == 1 and value.ndim == 4:
                value = value.transpose(0, 2, 3, 1)
            inputs.append(np.ascontiguousarray(value, dtype=np.float32))
        for x, attr in zip(inputs, ins):
            assert x.size == np.prod(attr[1]), (x.shape, attr)
        outputs = [np.empty(attr[1], dtype=np.float32) for attr in outs]
        ip = (ct.c_void_p * len(inputs))(*(x.ctypes.data for x in inputs))
        op = (ct.c_void_p * len(outputs))(*(x.ctypes.data for x in outputs))
        run_ms = ct.c_double()
        start = time.perf_counter()
        rc = self.lib.vendor_run(self.ctx, ip, op, ct.byref(run_ms))
        elapsed = (time.perf_counter() - start) * 1000
        if rc:
            raise RuntimeError(f'RKNN run: {rc}')
        output_names = [a[0] for a in outs]
        if set(output_names) != set(self.output_names):
            output_names = self.output_names
        return dict(zip(output_names, outputs)), elapsed, run_ms.value

    def close(self):
        if self.ctx:
            self.lib.vendor_close(self.ctx)
            self.ctx = None


def main(root):
    lib = ct.CDLL(str(root / 'libovc_vendor.so'))
    ptr = ct.c_void_p
    lib.vendor_open.argtypes = [ct.c_char_p]
    lib.vendor_open.restype = ptr
    lib.vendor_count.argtypes = [ptr, ct.c_int]
    lib.vendor_name.argtypes = [ptr, ct.c_int, ct.c_int]
    lib.vendor_name.restype = ct.c_char_p
    lib.vendor_shape.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr]
    lib.vendor_run.argtypes = [ptr, ptr, ptr, ptr]
    lib.vendor_close.argtypes = [ptr]
    lib.vendor_close.restype = None
    if '--decoder-probe' in sys.argv or '--decoder-probe-gemm' in sys.argv:
        probe = 'decoder_probe_gemm' if '--decoder-probe-gemm' in sys.argv else 'decoder_probe'
        model = VendorModel(lib, root/f'{probe}.rknn', root/f'{probe}.onnx')
        try:
            data = dict(np.load(root/'decoder_probe.npz'))
            out, _, _ = model.run({model.input_names[0]: data['x']})
            y = out[model.output_names[0]].reshape(data['y'].shape)
            print('decoder probe', metrics(y, data['y']), flush=True)
        finally:
            model.close()
        return
    variant = 'gemm_decoder' if '--gemm-decoder' in sys.argv else 'static'
    if '--probe' in sys.argv:
        model = VendorModel(lib, root/f'separator_320ms_{variant}.rknn', root/'separator_320ms.onnx')
        try:
            for index in (0, 1):
                feed = dict(np.load(root/f'chunk{index:02d}_in.npz'))
                expected = dict(np.load(root/f'chunk{index:02d}_ref.npz'))
                result, _, _ = model.run(feed)
                for name, ref in expected.items():
                    print(index, name, metrics(result[name].reshape(ref.shape), ref), flush=True)
        finally:
            model.close()
        return
    data = dict(np.load(root / 'audio.npz'))
    state = dict(np.load(root / 'initial_state.npz'))
    enrollment = VendorModel(lib, root/'enrollment_static.rknn', root/'enrollment.onnx')
    try:
        times = []
        warmup=max(0,int(os.environ.get('OVC_BENCH_ENROLLMENT_WARMUP','1')))
        measured=max(1,int(os.environ.get('OVC_BENCH_ENROLLMENT_RUNS','3')))
        for _ in range(warmup+measured):
            result, total, run_ms = enrollment.run({'reference': data['reference']})
            times.append(total)
        ref = dict(np.load(root / 'enrollment-ref.npz'))
        key, value = [result[n].reshape(ref[n].shape) for n in ('key', 'value')]
        enrollment_times=times.copy()
        enrollment_ms = float(np.median(times[warmup:]))
        print('enrollment', times, metrics(key, ref['key']), metrics(value, ref['value']), flush=True)
    finally:
        enrollment.close()
    if not (root/f'separator_320ms_{variant}.rknn').exists():
        return
    sep = VendorModel(lib, root/f'separator_320ms_{variant}.rknn', root/'separator_320ms.onnx')
    tail = None
    wave, times, device_times = [], [], []
    try:
        for i, start in enumerate(range(0, data['mixture'].shape[-1], 5120)):
            chunk = data['mixture'][:, start:start+5120]
            if chunk.shape[-1] != 5120:
                if not (root/f'separator_280ms_{variant}.rknn').exists():
                    break
                tail = VendorModel(lib, root/f'separator_280ms_{variant}.rknn', root/'separator_320ms.onnx')
            runner = tail if tail is not None else sep
            result, elapsed, device = runner.run({'mixture': chunk, 'key': key, 'value': value, **state})
            wave.append(result['waveform'].reshape(-1))
            assert len(wave[-1]) == chunk.shape[-1]
            state = {name: result[name.replace('state_', 'next_', 1)].reshape(old.shape) for name, old in state.items()}
            times.append(elapsed)
            device_times.append(device)
            print('chunk', i, elapsed, device, metrics(wave[-1], data['onnx'][start:start+len(wave[-1])]), flush=True)
    finally:
        sep.close()
        if tail:
            tail.close()
    output = np.concatenate(wave)
    report = {'enrollment_ms': enrollment_ms, 'enrollment_times': enrollment_times,
              'chunks': len(wave), 'separator_median_ms': float(np.median(times)),
              'run_outputs_median_ms': float(np.median(device_times)),
              'waveform': metrics(output, data['onnx'][:len(output)])}
    if len(output) == data['mixture'].shape[-1] and (root/'ort_final_state.npz').exists():
        expected = dict(np.load(root/'ort_final_state.npz'))
        assert set(state) == set(expected)
        report['state_worst_abs'] = max(metrics(value, expected[name])['max_abs'] for name, value in state.items())
    print(json.dumps(report), flush=True)
    np.save(root/f'vendor_{variant}_output.npy', output)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
