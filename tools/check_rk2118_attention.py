#!/usr/bin/env python3
"""Compare the RK2118 CNA attention primitive with a NumPy reference."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_rk2118_c_model import simulate_tile


class AttentionDesc(ct.Structure):
    _fields_ = [
        ("heads", ct.c_size_t),
        ("head_dim", ct.c_size_t),
        ("max_query_rows", ct.c_size_t),
        ("max_key_rows", ct.c_size_t),
        ("causal", ct.c_int),
        ("scale", ct.c_float),
    ]


def reference(q, k, v, causal, query_start, scale):
    q = q.astype(np.float32)
    k = k.astype(np.float32)
    v = v.astype(np.float32)
    scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
    rows, keys = scores.shape[1:]
    for row in range(rows):
        limit = min(keys, query_start + row + 1) if causal else keys
        scores[:, row, limit:] = -np.inf
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    probabilities = probabilities.astype(np.float16).astype(np.float32)
    return np.matmul(probabilities, v)


def run_c(desc, query, key, value, query_start):
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="rk2118-attention-check-") as tmp:
        work = Path(tmp)
        (work / "bridge.c").write_text(
            '#include "rk_npu_rk2118.h"\n'
            'int run(const rk2118_attention_desc *desc, size_t query_rows,\n'
            '        size_t key_rows, size_t query_start, const uint16_t *query,\n'
            '        const uint16_t *key, const uint16_t *value, float *output,\n'
            '        rk2118_linear_submit submit) {\n'
            '    rk2118_attention *plan = rk2118_attention_create(desc);\n'
            '    if (!plan) return -2;\n'
            '    int rc = rk2118_attention_run(plan, query_rows, key_rows, query_start,\n'
            '                                  query, key, value, output, submit, 0);\n'
            '    rk2118_attention_destroy(plan);\n'
            '    return rc;\n'
            '}\n', encoding="utf-8")
        lib = work / "attention.so"
        subprocess.run([
            os.environ.get("CC", "cc"), "-std=c99", "-O2", "-Wall", "-Wextra",
            "-Werror", "-fPIC", "-shared", "-I", str(root / "include"),
            str(work / "bridge.c"), str(root / "src/rk_npu_rk2118_attention.c"),
            str(root / "src/rk_npu_rk2118_linear.c"), "-lm", "-o", str(lib)
        ], check=True)
        half_ptr = ct.POINTER(ct.c_uint16)
        float_ptr = ct.POINTER(ct.c_float)
        callback_type = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, half_ptr, ct.c_void_p, half_ptr)
        callback = callback_type(simulate_tile)
        run = ct.CDLL(str(lib)).run
        run.argtypes = [ct.POINTER(AttentionDesc), ct.c_size_t, ct.c_size_t,
                        ct.c_size_t, half_ptr, half_ptr, half_ptr, float_ptr,
                        callback_type]
        run.restype = ct.c_int

        q16 = np.ascontiguousarray(query, dtype=np.float16)
        k16 = np.ascontiguousarray(key, dtype=np.float16)
        v16 = np.ascontiguousarray(value, dtype=np.float16)
        output = np.empty_like(q16, dtype=np.float32)
        cdesc = AttentionDesc(desc["heads"], desc["head_dim"],
                              desc["max_query_rows"], desc["max_key_rows"],
                              int(desc["causal"]), desc["scale"])
        rc = run(ct.byref(cdesc), query.shape[1], key.shape[1], query_start,
                 q16.ctypes.data_as(half_ptr), k16.ctypes.data_as(half_ptr),
                 v16.ctypes.data_as(half_ptr), output.ctypes.data_as(float_ptr),
                 callback)
        if rc:
            raise RuntimeError(f"attention C inference failed: {rc}")
    return output


def check(name, heads, head_dim, query_rows, key_rows, query_start, causal,
          atol, rtol):
    rng = np.random.default_rng(2118 + len(name))
    query = rng.normal(0.0, 0.3, (heads, query_rows, head_dim)).astype(np.float16)
    key = rng.normal(0.0, 0.3, (heads, key_rows, head_dim)).astype(np.float16)
    value = rng.normal(0.0, 0.3, (heads, key_rows, head_dim)).astype(np.float16)
    scale = 0.0 if head_dim % 2 else 0.37
    actual = run_c({
        "heads": heads,
        "head_dim": head_dim,
        "max_query_rows": query_rows,
        "max_key_rows": key_rows,
        "causal": causal,
        "scale": scale,
    }, query, key, value, query_start)
    effective_scale = 1.0 / np.sqrt(head_dim) if scale == 0.0 else scale
    expected = reference(query, key, value, causal, query_start, effective_scale)
    delta = np.abs(actual - expected)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    print(f"{name}: q={query_rows} k={key_rows} start={query_start} causal={causal} "
          f"max_abs={delta.max():.6g} rmse={np.sqrt(np.mean(delta ** 2)):.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atol", type=float, default=0.004)
    parser.add_argument("--rtol", type=float, default=0.004)
    args = parser.parse_args()
    check("mha_causal", 2, 8, 4, 4, 0, 1, args.atol, args.rtol)
    check("mha_nomask", 1, 33, 3, 7, 0, 0, args.atol, args.rtol)
    check("decode", 2, 16, 1, 6, 5, 1, args.atol, args.rtol)
    check("short_keys", 1, 5, 5, 3, 0, 0, args.atol, args.rtol)


if __name__ == "__main__":
    main()
