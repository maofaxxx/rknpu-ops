#!/usr/bin/env python3
"""Lower the fixed-shape ONNX multi_target graph to an all-NPU RK3576 runner.

Every runtime operator is executed by static PC-chained NPU submissions over
one device-resident arena. Activations use an expanded FP16 layout (4 valid
half lanes then 4 zero gap lanes per 8-lane atom). GEMM writes this layout
directly using interleaved zero rows in its packed weights. Weights and biases are packed on
the host into device-ready buffers stored in the constants blob.
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def align64(v):
    return (v + 63) & ~63


def pos_of(c):
    return 8 * (c // 4) + (c % 4)


def f2h_bits(x):
    return int(np.array([x], dtype=np.float16).view(np.uint16)[0])


def f2h_array(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def pack_gemm_weight(Bnk, K, N):
    """Pack [N][K] uint16 row-major into RK3576 native (N/16,K/32,16,32)."""
    assert K % 32 == 0 and N % 16 == 0
    Bnk = np.asarray(Bnk, dtype=np.uint16).reshape(N, K)
    d = np.zeros((N, K), dtype=np.uint16)
    for nn in range(N):
        for kk in range(0, K, 32):
            # flat offset is the same formula for both source/dest views
            doff = (nn // 16) * 16 * K + (kk // 32) * 32 * 16 + (nn % 16) * 32
            d.reshape(-1)[doff:doff + 32] = Bnk[nn, kk:kk + 32]
    return d.reshape(-1).tobytes()


META_OPS = {"Transpose", "Reshape", "Squeeze", "Expand", "Cast", "Identity"}


class Emitter:
    def __init__(self, plan, constants):
        self.plan = plan
        self.constants = constants
        self.nodes = plan["nodes"]
        self.tensors = plan["tensors"]
        self.producer = {}
        self.consumers = {}
        for i, n in enumerate(self.nodes):
            for o in n["outputs"]:
                if o:
                    self.producer[o] = i
            for x in n["inputs"]:
                if x and x in self.tensors and "constant" not in self.tensors[x]:
                    self.consumers.setdefault(x, []).append(i)

        self.arena_cursor = 0
        self.blob = bytearray()
        self.const_copies = []
        self.code = []
        self.ten = {}
        self.alias = {}
        self.view = {}
        self.slice_kind = {}
        self.slice_view = {}
        self.padbuf_offsets = {}
        self.stride_conv_info = {}
        self.padbuf_info = {}
        self.skip = set()
        self.gelu_at = {}
        self.gelu_nodes = {}
        self.split_of_conv = {}
        self.split_info = {}
        self.conv_bn_fold = {}
        self.channel_bn = set()
        self.rowwise_bn = set()
        self.matmul_bn_fold = {}
        self.add_bn_fold = {}
        self.switch_astype_ops = set()
        self.inputs_desc = []
        self.outputs_desc = []
        self.cur_table = None
        self.scalar_slots = {}
        self.total_macs = 0
        self.num_gemm = 0
        self.concat_placements = {}
        self.placed_concats = set()
        self.dense_gather_weights = {}
        self.dense_expand_weights = {}

        # reserved zero and scalar arenas
        self.zero_off = self.arena_alloc(4096)
        self.scalar_off = self.arena_alloc(4096)

        self._make_lut_tables()
        self._preprocess()

    # ---------------------------------------------------------------- storage
    def arena_alloc(self, nbytes, align=64):
        off = (self.arena_cursor + align - 1) // align * align
        self.arena_cursor = off + nbytes
        return off

    def blob_alloc_only(self, data):
        off = align64(len(self.blob))
        if off > len(self.blob):
            self.blob.extend(b"\0" * (off - len(self.blob)))
        self.blob.extend(data)
        return off

    def const_buf(self, data):
        if len(data) == 0:
            raise ValueError("empty constant buffer")
        arena_off = self.arena_alloc(len(data), 64)
        blob_off = self.blob_alloc_only(data)
        self.const_copies.append((arena_off, blob_off, len(data)))
        return arena_off

    def new_tensor(self, name, T, C, guards=1):
        if name in self.ten:
            raise ValueError(f"duplicate tensor allocation {name}")
        if name in self.concat_placements:
            parent_name, start = self.concat_placements[name]
            shape = self.shape(parent_name)
            if parent_name not in self.ten:
                self.new_tensor(parent_name, shape[2], shape[1])
            parent = self.ten[parent_name]
            assert C == parent["C"] and start + T <= parent["T"]
            rec = dict(parent, name=name, T=T,
                       off=parent["off"] + start * parent["row_bytes"])
            self.ten[name] = rec
            return rec
        P = ((C + 15) // 16) * 16
        row_halfs = 2 * P
        row_bytes = row_halfs * 2
        total = (T + 2 * guards) * row_bytes
        base = self.arena_alloc(max(total, row_bytes), 64)
        off = base + guards * row_bytes
        rec = dict(name=name, T=T, C=C, P=P, row_halfs=row_halfs,
                   row_bytes=row_bytes, off=off, base=base)
        self.ten[name] = rec
        return rec

    def raw_bytes(self, nbytes):
        return self.arena_alloc(max(nbytes, 64), 64)

    def raw_halfs(self, n_halfs):
        return self.raw_bytes(n_halfs * 2)

    # --------------------------------------------------------------- constants
    def shape(self, name):
        return list(self.tensors[name]["shape"])

    def dtype(self, name):
        return self.tensors[name]["dtype"]

    def const_array(self, name):
        e = self.tensors[name]
        dt = np.dtype(e["dtype"]).newbyteorder("<")
        n = math.prod(e["shape"]) if e["shape"] else 1
        return np.frombuffer(self.constants, dt, count=n,
                             offset=e["constant"]).reshape(e["shape"])

    def scalar(self, name):
        return float(self.const_array(name).ravel()[0])

    def is_const(self, name):
        return bool(name) and "constant" in self.tensors.get(name, {})

    # ------------------------------------------------------------------- LUTs
    def _make_lut_tables(self):
        K = 2000.0
        sig_le, sig_lo = [], []
        phi_le, phi_lo = [], []
        for i in range(513):
            g_le = -16384.0 + 32.0 * i
            g_lo = 32.0 * i
            for g, dst in ((g_le, sig_le), (g_lo, sig_lo)):
                y = 1.0 / (1.0 + math.exp(-g / K))
                q = int(round(32768.0 * y))
                dst.append(max(0, min(32767, q)))
            for g, dst in ((g_le, phi_le), (g_lo, phi_lo)):
                # g = 4096*x (exact power-of-two pre-scale); phi(x)=0.5*(1+erf(x/sqrt2))
                y = 0.5 * (1.0 + math.erf(g / (4096.0 * math.sqrt(2.0))))
                q = int(round(32768.0 * y))
                dst.append(max(0, min(32767, q)))
        self.sig_table_blob = self.blob_alloc_only(
            np.asarray(sig_le + sig_lo, dtype=np.uint16).tobytes())
        self.phi_table_blob = self.blob_alloc_only(
            np.asarray(phi_le + phi_lo, dtype=np.uint16).tobytes())
        self.sig_table = np.asarray(sig_le + sig_lo, dtype=np.uint16)
        self.phi_table = np.asarray(phi_le + phi_lo, dtype=np.uint16)

    # ------------------------------------------------------------- preprocessing
    def resolve_meta(self, name):
        while name in self.meta_alias:
            name = self.meta_alias[name]
        return name

    def resolve(self, name):
        while name in self.alias:
            name = self.alias[name]
        return name

    def _preprocess(self):
        # metadata aliases and single-input concat
        self.meta_alias = {}
        for n in self.nodes:
            op = n["op"]
            if op in META_OPS or (op == "Concat" and len([x for x in n["inputs"] if x]) == 1):
                ins = [x for x in n["inputs"] if x]
                for o in n["outputs"]:
                    if o:
                        self.meta_alias[o] = ins[0]

        # GELU groups
        for i, n in enumerate(self.nodes):
            if n["op"] != "Erf":
                continue
            d_idx = self.producer[n["inputs"][0]]
            d = self.nodes[d_idx]
            assert d["op"] == "Div"
            x = d["inputs"][0]
            a_idx = self.consumers[n["outputs"][0]][0]
            assert self.nodes[a_idx]["op"] == "Add"
            m_idx = self.consumers[self.nodes[a_idx]["outputs"][0]][0]
            assert self.nodes[m_idx]["op"] == "Mul"
            m = self.nodes[m_idx]
            assert x in m["inputs"]
            m2_idx = self.consumers[m["outputs"][0]][0]
            m2 = self.nodes[m2_idx]
            assert m2["op"] == "Mul"
            members = [d_idx, i, a_idx, m_idx, m2_idx]
            grp = dict(x=x, out=m2["outputs"][0], members=members)
            start = min(members)
            self.gelu_at[start] = grp
            for k in members:
                self.gelu_nodes[k] = grp
                self.skip.add(k)

        # Split producers
        for i, n in enumerate(self.nodes):
            if n["op"] != "Split":
                continue
            pi = self.producer[n["inputs"][0]]
            assert self.nodes[pi]["op"] == "Conv"
            self.split_of_conv[pi] = i
            self.split_info[i] = dict(conv_idx=pi, outputs=list(n["outputs"]))
            self.skip.add(i)

        # BatchNorm classification
        for i, n in enumerate(self.nodes):
            if n["op"] != "BatchNormalization":
                continue
            out = n["outputs"][0]
            cons = self.consumers.get(out, [])
            if any(self.nodes[c]["op"] == "Conv" for c in cons):
                assert len(cons) == 1
                self.channel_bn.add(i)
                continue
            shp = self.shape(n["inputs"][0])
            plen = int(self.shape(n["inputs"][1])[0])
            if plen == 40 and len(shp) == 4 and shp[1] == 40:
                self.rowwise_bn.add(i)
                continue
            # per-channel BN after MatMul+Add: fold into MatMul and Add bias
            resolved = self.resolve_meta(n["inputs"][0])
            add_idx = self.producer[resolved]
            assert self.nodes[add_idx]["op"] == "Add"
            act = [x for x in self.nodes[add_idx]["inputs"]
                   if not self.is_const(x)]
            assert len(act) == 1
            mm_idx = self.producer[act[0]]
            assert self.nodes[mm_idx]["op"] == "MatMul"
            self.matmul_bn_fold[mm_idx] = i
            self.add_bn_fold[add_idx] = i
            self.skip.add(i)
            self.alias[out] = resolved

        # Slice/Pad chains
        self.slice_kind = {}
        self.slice_view = {}
        self.stride_conv_info = {}
        self.pad_alias = {}
        for i, n in enumerate(self.nodes):
            if n["op"] != "Slice":
                continue
            src = n["inputs"][0]
            start = int(self.const_array(n["inputs"][1]).ravel()[0])
            so = self.shape(n["outputs"][0])
            Tsl = so[2] * so[3]
            out = n["outputs"][0]
            cons = self.consumers.get(out, [])
            assert len(cons) == 1, (i, cons)
            c = cons[0]
            cn = self.nodes[c]
            if cn["op"] == "Pad":
                pads = [int(v) for v in self.const_array(cn["inputs"][1]).ravel()]
                ph_b = pads[2] if len(pads) == 8 else 0
                ph_a = pads[6] if len(pads) == 8 else 0
                pad_out = cn["outputs"][0]
                cons2 = self.consumers.get(pad_out, [])
                assert len(cons2) == 1
                d = cons2[0]
                dn = self.nodes[d]
                assert dn["op"] == "Conv"
                stride = int(dn["attributes"].get("strides", [1, 1])[0])
                if stride > 1:
                    Tpad = Tsl + ph_b + ph_a
                    assert Tpad % stride == 0
                    self.slice_kind[i] = dict(kind="padbuf", src=src, start=start,
                                              T=Tsl, p_before=ph_b, Tpad=Tpad,
                                              stride=stride, conv_idx=d)
                    self.stride_conv_info[d] = i
                else:
                    self.slice_kind[i] = dict(kind="materialize", src=src,
                                              start=start, T=Tsl)
                    self.pad_alias[pad_out] = out
                self.skip.add(c)
            elif cn["op"] == "Conv":
                self.slice_kind[i] = dict(kind="materialize", src=src,
                                          start=start, T=Tsl)
            elif cn["op"] == "ConvTranspose":
                self.slice_kind[i] = dict(kind="view", src=src, start=start,
                                          T=Tsl)
                self.slice_view[out] = (src, start, Tsl)
            else:
                raise ValueError(f"Slice {i} unexpected consumer {cn['op']}")

        for i, n in enumerate(self.nodes):
            if n["op"] == "Pad":
                out = n["outputs"][0]
                if out in self.pad_alias:
                    self.alias[out] = self.pad_alias[out]
                elif n["inputs"][0] not in self.slice_view:
                    # W-pad etc: metadata alias to input
                    self.alias[out] = n["inputs"][0]
                self.skip.add(i)

        # Decoder branch outputs have a single concat consumer and can be
        # written directly into its contiguous, guarded output allocation.
        for i, n in enumerate(self.nodes):
            if not n["name"].startswith("/shared_decoder_layers.") or n["op"] != "Concat":
                continue
            ins = n["inputs"]
            if len(ins) < 2 or int(n["attributes"]["axis"]) != 2:
                continue
            if any(self.consumers.get(name) != [i] or
                   self.nodes[self.producer[name]]["op"] not in ("Conv", "PRelu")
                   for name in ins):
                continue
            out = n["outputs"][0]
            shape = self.shape(out)
            shapes = [self.shape(name) for name in ins]
            if len(shape) != 4 or shape[0] != 1 or shape[3] != 1:
                continue
            if any(len(x) != 4 or x[0] != 1 or x[1] != shape[1] or x[3] != 1 for x in shapes):
                continue
            if sum(x[2] for x in shapes) != shape[2]:
                continue
            start = 0
            for name, shp in zip(ins, shapes):
                self.concat_placements[name] = (out, start)
                start += shp[2]
            self.placed_concats.add(out)

        # metadata aliases into live alias table
        for k, v in self.meta_alias.items():
            self.alias[k] = v

    # ------------------------------------------------------------- emit helpers
    def C(self, s):
        self.code.append("    " + s)

    def emit_gemm(self, M, K, N, a, w, c):
        assert K % 32 == 0 and N % 16 == 0 and N >= 16
        assert M * (K // 32) <= 4096, (M, K)
        self.total_macs += M * K * N
        self.num_gemm += 1
        self.C(f"rc |= mt_emit_gemm(rt, {M}, {K}, {N}, {a}u, {w}u, {c}u);")

    def emit_convert(self, nf, src, dst):
        assert nf % 8 == 0 and nf <= 65536 and (nf // 8) <= 8192, nf
        self.C(f"rc |= mt_emit_convert(rt, {nf}, {src}u, {dst}u);")

    def emit_copy(self, nh, src, dst):
        assert nh % 8 == 0, nh
        self.C(f"rc |= mt_emit_copy(rt, {nh}, {src}u, {dst}u);")

    def emit_ew(self, op, nh, a, b, d):
        assert op in (0, 1, 2, 3)
        assert nh % 8 == 0, nh
        self.C(f"rc |= mt_emit_ew(rt, {op}, {nh}, {a}u, {b}u, {d}u);")

    def emit_scale(self, nh, src, bits, dst):
        assert nh % 8 == 0, nh
        self.C(f"rc |= mt_emit_scale(rt, {nh}, {src}u, 0x{bits:04x}u, {dst}u);")

    def emit_lut(self, mode, nh, src, dst):
        assert mode in (0, 1, 2)
        assert nh % 8 == 0, nh
        self.C(f"rc |= mt_emit_lut(rt, {mode}, {nh}, {src}u, {dst}u);")

    def add_weight(self, Bnk, K, N):
        data = pack_gemm_weight(Bnk, K, N)
        return self.const_buf(data)

    def make_bias_repeat(self, T, C, P, bias):
        row_halfs = 2 * P
        row = np.zeros(row_halfs, dtype=np.uint16)
        for c in range(min(C, len(bias))):
            row[pos_of(c)] = f2h_bits(float(bias[c]))
        return self.const_buf(row.tobytes() * T)

    def make_dw_weight_repeat(self, T, C, P, w_ch):
        row_halfs = 2 * P
        row = np.zeros(row_halfs, dtype=np.uint16)
        for c in range(C):
            row[pos_of(c)] = f2h_bits(float(w_ch[c]))
        return self.const_buf(row.tobytes() * T)

    def bn_affine(self, bn_idx):
        n = self.nodes[bn_idx]
        eps = float(n["attributes"].get("epsilon", 1e-5))
        scale = self.const_array(n["inputs"][1]).astype(np.float64)
        bias = self.const_array(n["inputs"][2]).astype(np.float64)
        mean = self.const_array(n["inputs"][3]).astype(np.float64)
        var = self.const_array(n["inputs"][4]).astype(np.float64)
        factor = scale / np.sqrt(var + eps)
        shift = bias - mean * factor
        return factor, shift

    # ------------------------------------------------------------ tensor access
    def rec_of(self, name):
        r = self.resolve(name)
        if r in self.view:
            src, start, Tsl = self.view[r]
            sr = self.ten[self.resolve(src)]
            out = dict(sr)
            out["name"] = r
            out["off"] = sr["off"] + start * sr["row_bytes"]
            out["T"] = Tsl
            return out
        if r not in self.ten:
            raise KeyError(f"tensor {name} -> {r} not allocated")
        return self.ten[r]

    def off_of(self, name):
        return self.rec_of(name)["off"]

    def len_halfs(self, rec):
        return rec["T"] * rec["row_halfs"]

    def alloc_from_shape(self, name, T, C):
        return self.new_tensor(name, T, C)

    # ----------------------------------------------------------- graph lowering
    def lower_graph(self):
        # allocate graph inputs eagerly
        input_meta = {
            "input": (1536, 6, True),
            "h0_1": (40, 160, False),
            "c0_1": (40, 160, False),
            "h0_2": (40, 160, False),
            "c0_2": (40, 160, False),
        }
        for name in self.plan["inputs"]:
            T, C, tr = input_meta[name]
            self.new_tensor(name, T, C)
            self.inputs_desc.append((name, self.ten[name], tr))

        for i, n in enumerate(self.nodes):
            op = n["op"]
            if i in (330, 380):  # Encoder and Enhance boundaries in this model
                self.C("rt->stage_ends.push_back(rt->tasks.size());")
            # GELU group starts here
            if i in self.gelu_at:
                self.emit_gelu(self.gelu_at[i])
                continue
            if i in self.skip:
                # handle Slice nodes even if marked? skip set does not include Slice
                continue
            if op in META_OPS or (op == "Concat" and len([x for x in n["inputs"] if x]) == 1):
                continue
            if op == "Slice":
                self.emit_slice(i, n)
                continue
            if op == "Pad":
                continue
            if op == "Conv":
                self.emit_conv(i, n)
            elif op == "ConvTranspose":
                self.emit_convtranspose(i, n)
            elif op == "MatMul":
                self.emit_matmul(i, n)
            elif op == "Tile":
                self.emit_tile(i, n)
            elif op == "Add":
                self.emit_add(i, n)
            elif op == "Mul":
                self.emit_mul(i, n)
            elif op == "Sigmoid":
                self.emit_sigmoid(i, n)
            elif op == "Tanh":
                self.emit_tanh(i, n)
            elif op == "PRelu":
                self.emit_prelu(i, n)
            elif op == "Concat":
                self.emit_concat(i, n)
            elif op == "BatchNormalization":
                if i in self.rowwise_bn:
                    self.emit_rowwise_bn(i, n)
                elif i in self.channel_bn:
                    self.emit_channel_bn(i, n)
                else:
                    raise ValueError(f"unhandled BN {i}")
            elif op == "LSTM":
                self.emit_lstm(i, n)
            else:
                raise ValueError(f"unhandled op {op} at {i} {n['name']}")

        self.C("rt->stage_ends.push_back(rt->tasks.size());")
        # graph outputs
        out_meta = {
            "output": True, "hn_1": False, "cn_1": False,
            "hn_2": False, "cn_2": False,
        }
        for name in self.plan["outputs"]:
            rname = self.resolve(name)
            rec = self.ten[rname]
            self.outputs_desc.append((name, rname, rec, out_meta[name]))

    def emit_gelu(self, grp):
        x = grp["x"]
        out_name = grp["out"]
        xr = self.rec_of(x)
        T, C, P = xr["T"], xr["C"], xr["P"]
        out = self.new_tensor(out_name, T, C)
        nh = T * xr["row_halfs"]
        scaled = self.raw_halfs(nh)
        phi = self.raw_halfs(nh)
        self.emit_scale(nh, xr["off"], f2h_bits(4096.0), scaled)
        self.emit_lut(2, nh, scaled, phi)
        self.emit_ew(1, nh, phi, xr["off"], out["off"])

    def emit_slice(self, i, n):
        info = self.slice_kind[i]
        sr = self.rec_of(info["src"])
        Tsl, start = info["T"], info["start"]
        nh = Tsl * sr["row_halfs"]
        src_off = sr["off"] + start * sr["row_bytes"]
        if info["kind"] == "view":
            return
        if info["kind"] == "materialize":
            out = self.new_tensor(n["outputs"][0], Tsl, sr["C"])
            self.emit_copy(nh, src_off, out["off"])
            return
        if info["kind"] == "padbuf":
            pbuf = self.raw_bytes(info["Tpad"] * sr["row_bytes"])
            self.emit_copy(nh, src_off, pbuf + info["p_before"] * sr["row_bytes"])
            self.padbuf_info[i] = dict(off=pbuf, Tpad=info["Tpad"],
                                       row_bytes=sr["row_bytes"], row_halfs=sr["row_halfs"],
                                       C=sr["C"], p_before=info["p_before"],
                                       stride=info["stride"], Tslice=Tsl)
            return
        raise ValueError(info)

    def _conv_attrs_and_pack(self, node, input_rec, W_eff, b_eff, out_T, split_rows=None):
        """Emit direct FP16 GEMM and bias for a dense 1x1 conv."""
        raise NotImplementedError

    def add_expanded_weight(self, K, P, Bnp):
        # Native FP16 writeback is dense. Interleave zero weight rows to match the downstream layout.
        expanded = np.zeros((2 * P, K), dtype=np.uint16)
        expanded[8 * (np.arange(P) // 4) + np.arange(P) % 4, :] = Bnp
        return self.add_weight(expanded, K, 2 * P)

    def emit_expanded_half(self, M, K, P, A_off, Bnp, dst_off):
        w_off = self.add_expanded_weight(K, P, Bnp)
        self.emit_packed_half(M, K, P, A_off, w_off, dst_off)

    def emit_packed_half(self, M, K, P, A_off, w_off, dst_off):
        self.emit_dense_half(M, K, 2 * P, A_off, w_off, dst_off)

    def emit_dense_half(self, M, K, N, A_off, w_off, dst_off):
        assert M > 0 and K >= 32 and K % 32 == 0 and N >= 16 and N % 16 == 0
        self.total_macs += M * K * N
        self.num_gemm += 1
        self.C(f"rc |= mt_emit_gemm_half(rt, {M}, {K}, {N}, {A_off}u, {w_off}u, {dst_off}u);")

    def _emit_gemm_to_tensor(self, M, K, N, A_off, Bnp, bias, T_out, C_out,
                             out_name, dst_off=None, nf=None, pre_fp32=None):
        """Pack Bnp [N][K], write expanded FP16 directly and add bias in-place.
        Output tensor layout must have P=round_up(C_out,16), N=P. Returns rec."""
        P = ((C_out + 15) // 16) * 16
        assert N == P, (N, C_out, P)
        assert M == T_out
        if dst_off is None:
            if out_name not in self.ten:
                self.new_tensor(out_name, T_out, C_out)
            rec = self.ten[out_name]
            dst_off = rec["off"]
        else:
            rec = None
        self.emit_expanded_half(M, K, P, A_off, Bnp, dst_off)
        if bias is not None:
            bias_buf = self.make_bias_repeat(T_out, C_out, P, bias)
            nh = T_out * 2 * P
            self.emit_ew(0, nh, dst_off, bias_buf, dst_off)
        return rec

    def emit_conv(self, i, n):
        # fused stride depthwise + dense handled at depthwise node
        if i in self.stride_conv_info:
            self.emit_stride_fused(i, n)
            return
        # dense conv after ConvTranspose handled at ConvTranspose; after stride handled above
        # if skipped via another mechanism? main loop skip covers dense nodes only if marked
        # (we mark them at emit time in skip? need skip check before loop; see preprocessing)
        a = n["attributes"]
        ins = n["inputs"]
        out_names = n["outputs"]
        g = int(a.get("group", 1))
        sw = self.shape(ins[1])
        so = self.shape(out_names[0])
        ir = self.rec_of(ins[0])
        if g == 1:
            assert sw[2:] == [1, 1] and a.get("strides", [1, 1]) == [1, 1]
            assert a.get("pads", [0, 0, 0, 0]) == [0, 0, 0, 0]
            T, Cin = ir["T"], ir["C"]
            O = so[1]
            Worig = self.const_array(ins[1]).reshape(O, Cin).astype(np.float64)
            W = Worig
            b = (self.const_array(ins[2]).astype(np.float64).ravel()
                 if len(ins) > 2 and ins[2] else np.zeros(O))
            if i in self.conv_bn_fold:
                fac, shf = self.bn_affine(self.conv_bn_fold[i])
                W = Worig * fac[None, :]
                b = b + Worig @ shf
            K = ir["row_halfs"]
            assert K % 32 == 0
            def build_B(rows, base_o, Nout):
                B = np.zeros((Nout, K), dtype=np.uint16)
                for r in range(rows):
                    o = base_o + r
                    for c in range(Cin):
                        B[r, pos_of(c)] = f2h_bits(W[o, c])
                return B
            if i in self.split_of_conv:
                si = self.split_of_conv[i]
                outs = self.split_info[si]["outputs"]
                H = so[1] // 2
                assert len(outs) == 2
                for half, oname in enumerate(outs):
                    T_out = T
                    rec_out = self.new_tensor(oname, T_out, H)
                    Pout = rec_out["P"]
                    B = build_B(H, half * H, Pout)
                    self._emit_gemm_to_tensor(T_out, K, Pout, ir["off"], B,
                                              b[half * H:(half + 1) * H], T_out, H,
                                              oname, dst_off=rec_out["off"])
                return
            rec_out = self.new_tensor(out_names[0], T, O)
            Pout = rec_out["P"]
            B = build_B(O, 0, Pout)
            self._emit_gemm_to_tensor(T, K, Pout, ir["off"], B, b, T, O,
                                      out_names[0], dst_off=rec_out["off"])
            return

        # depthwise convs
        C = ir["C"]
        T = ir["T"]
        O = so[1]
        assert C == O
        sw = self.shape(ins[1])
        kh, kw = sw[2], sw[3]
        stride = int(a.get("strides", [1, 1])[0])
        if stride > 1:
            raise ValueError("stride depthwise should be fused")
        Wraw = self.const_array(ins[1]).astype(np.float64)
        b = (self.const_array(ins[2]).astype(np.float64).ravel()
             if len(ins) > 2 and ins[2] else np.zeros(C))
        if kh == 1 and kw == 1:
            w = Wraw.reshape(C)
            if i in self.conv_bn_fold:
                fac, shf = self.bn_affine(self.conv_bn_fold[i])
                Worig = self.const_array(ins[1]).reshape(C).astype(np.float64)
                w = Worig * fac
                b = b + Worig * shf
            out = self.new_tensor(out_names[0], T, C)
            nh = T * ir["row_halfs"]
            wbuf = self.make_dw_weight_repeat(T, C, ir["P"], w)
            bbuf = self.make_dw_weight_repeat(T, C, ir["P"], b)
            self.emit_ew(1, nh, ir["off"], wbuf, out["off"])
            self.emit_ew(0, nh, out["off"], bbuf, out["off"])
            return
        if kh == 3:
            # regular k3 or W-pad trick (only kw=0 contributes)
            w = np.zeros((C, 3), dtype=np.float64)
            kw_idx = kw - 1  # W-begin pad before globalconv is kw-1
            for c in range(C):
                for t in range(3):
                    w[c, t] = Wraw[c, 0, t, kw_idx]
            if i in self.conv_bn_fold:
                fac, shf = self.bn_affine(self.conv_bn_fold[i])
                Worig = w.copy()
                w = Worig * fac[:, None]
                b = b + shf * Worig.sum(axis=1)
            out = self.new_tensor(out_names[0], T, C)
            nh = T * ir["row_halfs"]
            wbufs = [self.make_dw_weight_repeat(T, C, ir["P"], w[:, t]) for t in range(3)]
            bbuf = self.make_dw_weight_repeat(T, C, ir["P"], b)
            tmpA = self.raw_halfs(nh)
            tmpB = self.raw_halfs(nh)
            xm = ir["off"] - ir["row_bytes"]
            x0 = ir["off"]
            xp = ir["off"] + ir["row_bytes"]
            self.emit_ew(1, nh, xm, wbufs[0], tmpA)
            self.emit_ew(1, nh, x0, wbufs[1], tmpB)
            self.emit_ew(0, nh, tmpA, tmpB, tmpA)
            self.emit_ew(1, nh, xp, wbufs[2], tmpB)
            self.emit_ew(0, nh, tmpA, tmpB, tmpA)
            self.emit_ew(0, nh, tmpA, bbuf, out["off"])
            return
        raise ValueError(f"unhandled depthwise conv {i} kh={kh} kw={kw}")

    def emit_stride_fused(self, i, n):
        slice_idx = self.stride_conv_info[i]
        sinfo = self.padbuf_info[slice_idx]
        skind = self.slice_kind[slice_idx]
        dense_idx = self.consumers[n["outputs"][0]][0]
        dn = self.nodes[dense_idx]
        assert dn["op"] == "Conv"
        assert dense_idx not in self.skip
        self.skip.add(dense_idx)
        # dense weight / bias
        dins = dn["inputs"]
        ds = self.shape(dn["outputs"][0])
        T_out = ds[2] * ds[3]
        O = ds[1]
        assert dense_idx not in self.conv_bn_fold
        Wd = self.const_array(dins[1]).reshape(O, sinfo["C"]).astype(np.float64)
        bd = (self.const_array(dins[2]).astype(np.float64).ravel()
              if len(dins) > 2 and dins[2] else np.zeros(O))
        # depthwise weight / bias
        a = n["attributes"]
        sw = self.shape(n["inputs"][1])
        S = sw[2]
        assert str(sw[3]) == "1"
        cin = sinfo["C"]
        Wdw = self.const_array(n["inputs"][1]).astype(np.float64)
        bdw = (self.const_array(n["inputs"][2]).astype(np.float64).ravel()
               if len(n["inputs"]) > 2 and n["inputs"][2] else np.zeros(cin))
        b_eff = bd + Wd @ bdw
        K = sinfo["stride"] * sinfo["row_halfs"]
        Ncap = ((O + 15) // 16) * 16
        assert Ncap == O
        B = np.zeros((O, K), dtype=np.uint16)
        for o in range(O):
            for c in range(cin):
                pc = pos_of(c)
                for tap in range(S):
                    v = Wd[o, c] * Wdw[c, 0, tap, 0]
                    B[o, tap * sinfo["row_halfs"] + pc] = f2h_bits(v)
        rec_out = self.new_tensor(dn["outputs"][0], T_out, O)
        assert rec_out["P"] == O
        self.emit_expanded_half(T_out, K, O, sinfo["off"], B, rec_out["off"])
        bias_buf = self.make_bias_repeat(T_out, O, rec_out["P"], b_eff)
        nh = T_out * rec_out["row_halfs"]
        self.emit_ew(0, nh, rec_out["off"], bias_buf, rec_out["off"])

    def emit_convtranspose(self, i, n):
        a = n["attributes"]
        ins = n["inputs"]
        # dense consumer
        ct_out = n["outputs"][0]
        cons = self.consumers[ct_out]
        assert len(cons) == 1
        dense_idx = cons[0]
        dn = self.nodes[dense_idx]
        assert dn["op"] == "Conv" and int(dn["attributes"].get("group", 1)) == 1
        self.skip.add(dense_idx)
        ds = self.shape(dn["outputs"][0])
        T_out = ds[2] * ds[3]
        O = ds[1]
        # input slice view
        sl_out = ins[0]
        assert sl_out in self.slice_view
        src_name, start, T_in = self.slice_view[sl_out]
        sr = self.rec_of(src_name)
        C = sr["C"]
        K = sr["row_halfs"]
        S = int(a["strides"][0])
        p_begin = int(a["pads"][0])
        N = S * O
        Ncap = ((N + 15) // 16) * 16
        assert Ncap == N
        P_out = ((O + 15) // 16) * 16
        assert P_out == O
        Wtr = self.const_array(ins[1]).astype(np.float64)  # [C,1,S,1]
        btr = (self.const_array(ins[2]).astype(np.float64).ravel()
               if len(ins) > 2 and ins[2] else np.zeros(C))
        Wd = self.const_array(dn["inputs"][1]).reshape(O, C).astype(np.float64)
        bd = (self.const_array(dn["inputs"][2]).astype(np.float64).ravel()
              if len(dn["inputs"]) > 2 and dn["inputs"][2] else np.zeros(O))
        B = np.zeros((N, K), dtype=np.uint16)
        for tap in range(S):
            for o in range(O):
                for c in range(C):
                    B[tap * O + o, pos_of(c)] = f2h_bits(
                        Wd[o, c] * Wtr[c, 0, tap, 0])
        b_eff = bd + Wd @ btr
        A_off = sr["off"] + start * sr["row_bytes"]
        raw_exp = self.raw_halfs(T_in * 2 * N)
        self.emit_expanded_half(T_in, K, N, A_off, B, raw_exp)
        rec_out = self.new_tensor(dn["outputs"][0], T_out, O)
        bias_buf = self.make_bias_repeat(T_out, O, P_out, b_eff)
        crop_off = raw_exp + p_begin * rec_out["row_bytes"]
        nh = T_out * rec_out["row_halfs"]
        self.emit_ew(0, nh, crop_off, bias_buf, rec_out["off"])

    def emit_matmul(self, i, n):
        ins = n["inputs"]
        si = self.shape(ins[0])
        so = self.shape(n["outputs"][0])
        ir = self.rec_of(ins[0])
        T = math.prod(si[:-1])
        K_in = si[-1]
        N = so[-1]
        assert ir["T"] == T
        W = self.const_array(ins[1]).astype(np.float64)  # [K_in, N]
        assert W.shape == (K_in, N), (W.shape, K_in, N)
        if i in self.matmul_bn_fold:
            fac, _ = self.bn_affine(self.matmul_bn_fold[i])
            W = W * fac[None, :]
        Kexp = ir["row_halfs"]
        Pout = ((N + 15) // 16) * 16
        assert Pout == N
        B = np.zeros((N, Kexp), dtype=np.uint16)
        for nn in range(N):
            for c in range(K_in):
                B[nn, pos_of(c)] = f2h_bits(W[c, nn])
        rec_out = self.new_tensor(n["outputs"][0], T, N)
        self._emit_gemm_to_tensor(T, Kexp, N, ir["off"], B, None, T, N,
                                  n["outputs"][0], dst_off=rec_out["off"])

    def emit_tile(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        T = ir["T"]
        C = ir["C"]
        K = ir["row_halfs"]
        N = 2 * C
        Pout = ((N + 15) // 16) * 16
        assert Pout == N
        one = 0x3C00  # half 1.0
        B = np.zeros((N, K), dtype=np.uint16)
        for c in range(C):
            p = pos_of(c)
            B[c, p] = one
            B[C + c, p] = one
        rec_out = self.new_tensor(n["outputs"][0], T, N)
        self._emit_gemm_to_tensor(T, K, N, ir["off"], B, None, T, N,
                                  n["outputs"][0], dst_off=rec_out["off"])

    def emit_add(self, i, n):
        ins = [x for x in n["inputs"] if x]
        consts = [x for x in ins if self.is_const(x)]
        acts = [x for x in ins if not self.is_const(x)]
        out_name = n["outputs"][0]
        if len(consts) == 0:
            r0 = self.rec_of(acts[0])
            r1 = self.rec_of(acts[1])
            assert r0["T"] == r1["T"] and r0["C"] == r1["C"]
            out = self.new_tensor(out_name, r0["T"], r0["C"])
            nh = self.len_halfs(out)
            self.emit_ew(0, nh, r0["off"], r1["off"], out["off"])
            return
        # bias vector add
        assert len(consts) == 1 and len(acts) == 1
        ar = self.rec_of(acts[0])
        cname = consts[0]
        bias = self.const_array(cname).astype(np.float64).ravel()
        if i in self.add_bn_fold:
            fac, shf = self.bn_affine(self.add_bn_fold[i])
            bias = bias * fac + shf
        out = self.new_tensor(out_name, ar["T"], ar["C"])
        if bias.size == 1:
            # scalar add
            unsigned = self.scalar_bits(float(bias[0]))
            nh = self.len_halfs(out)
            tmp = self.raw_halfs(nh)
            # scalar broadcast add via EW scalar not supported; use scale? implement
            raise ValueError("scalar add not expected")
        else:
            assert bias.size == ar["C"]
            bbuf = self.make_bias_repeat(ar["T"], ar["C"], ar["P"], bias)
            nh = self.len_halfs(out)
            self.emit_ew(0, nh, ar["off"], bbuf, out["off"])

    def emit_mul(self, i, n):
        ins = [x for x in n["inputs"] if x]
        consts = [x for x in ins if self.is_const(x)]
        acts = [x for x in ins if not self.is_const(x)]
        out_name = n["outputs"][0]
        if len(consts) == 0:
            r0 = self.rec_of(acts[0])
            r1 = self.rec_of(acts[1])
            assert r0["T"] == r1["T"] and r0["C"] == r1["C"]
            out = self.new_tensor(out_name, r0["T"], r0["C"])
            nh = self.len_halfs(out)
            self.emit_ew(1, nh, r0["off"], r1["off"], out["off"])
            return
        # scalar mul
        assert len(consts) == 1 and len(acts) == 1
        ar = self.rec_of(acts[0])
        val = self.scalar(consts[0])
        out = self.new_tensor(out_name, ar["T"], ar["C"])
        nh = self.len_halfs(out)
        self.emit_scale(nh, ar["off"], f2h_bits(val), out["off"])

    def emit_sigmoid(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        out = self.new_tensor(n["outputs"][0], ir["T"], ir["C"])
        nh = self.len_halfs(out)
        scaled = self.raw_halfs(nh)
        self.emit_scale(nh, ir["off"], f2h_bits(2000.0), scaled)
        self.emit_lut(0, nh, scaled, out["off"])

    def emit_tanh(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        out = self.new_tensor(n["outputs"][0], ir["T"], ir["C"])
        nh = self.len_halfs(out)
        scaled = self.raw_halfs(nh)
        self.emit_scale(nh, ir["off"], f2h_bits(4000.0), scaled)
        self.emit_lut(1, nh, scaled, out["off"])

    def emit_prelu(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        slope = self.scalar(n["inputs"][1])
        out = self.new_tensor(n["outputs"][0], ir["T"], ir["C"])
        nh = self.len_halfs(out)
        if n["name"].startswith("/shared_decoder_layers.") and slope <= 1:
            self.C(f"rc |= mt_emit_prelu(rt, {nh}, {ir['off']}u, "
                   f"0x{f2h_bits(slope):04x}u, {out['off']}u);")
        else:
            tmp = self.raw_halfs(nh)
            self.emit_scale(nh, ir["off"], f2h_bits(slope), tmp)
            self.emit_ew(2, nh, ir["off"], tmp, out["off"])

    def emit_concat(self, i, n):
        ins = [x for x in n["inputs"] if x]
        recs = [self.rec_of(x) for x in ins]
        C = recs[0]["C"]
        P = recs[0]["P"]
        for r in recs:
            assert r["C"] == C and r["P"] == P
        T = sum(r["T"] for r in recs)
        if n["outputs"][0] in self.placed_concats:
            out = self.ten[n["outputs"][0]]
            cur = out["off"]
            for r in recs:
                assert r["off"] == cur
                cur += r["T"] * out["row_bytes"]
            assert cur == out["off"] + T * out["row_bytes"]
            return
        out = self.new_tensor(n["outputs"][0], T, C)
        row_bytes = out["row_bytes"]
        cur = out["off"]
        for r in recs:
            nh = r["T"] * r["row_halfs"]
            self.emit_copy(nh, r["off"], cur)
            cur += r["T"] * row_bytes

    def emit_channel_bn(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        T, C, P = ir["T"], ir["C"], ir["P"]
        fac, shf = self.bn_affine(i)
        assert fac.size == C and shf.size == C, (fac.size, shf.size, C)
        out = self.new_tensor(n["outputs"][0], T, C)
        fbuf = self.make_bias_repeat(T, C, P, fac)
        sbuf = self.make_bias_repeat(T, C, P, shf)
        nh = T * ir["row_halfs"]
        self.emit_ew(1, nh, ir["off"], fbuf, out["off"])
        self.emit_ew(0, nh, out["off"], sbuf, out["off"])

    def emit_rowwise_bn(self, i, n):
        ir = self.rec_of(n["inputs"][0])
        T, C, P = ir["T"], ir["C"], ir["P"]
        fac, shf = self.bn_affine(i)
        assert fac.size == T, (fac.size, T)
        out = self.new_tensor(n["outputs"][0], T, C)
        row_halfs = ir["row_halfs"]
        fb = bytearray()
        sb = bytearray()
        for t in range(T):
            fb.extend(np.full(row_halfs, f2h_bits(float(fac[t])), dtype=np.uint16).tobytes())
            sb.extend(np.full(row_halfs, f2h_bits(float(shf[t])), dtype=np.uint16).tobytes())
        fbuf = self.const_buf(bytes(fb))
        sbuf = self.const_buf(bytes(sb))
        nh = T * row_halfs
        self.emit_ew(1, nh, ir["off"], fbuf, out["off"])
        self.emit_ew(0, nh, out["off"], sbuf, out["off"])

    # -------------------------------------------------------------------- LSTM
    def emit_lstm(self, i, n):
        a = n["attributes"]
        ins = n["inputs"]
        outs = n["outputs"]
        H = int(a["hidden_size"])
        bidir = a.get("direction", "forward") == "bidirectional"
        W = self.const_array(ins[1]).astype(np.float64)
        R = self.const_array(ins[2]).astype(np.float64)
        Bb = self.const_array(ins[3]).astype(np.float64)
        if bidir:
            self.emit_lstm_intra(i, n, H, W, R, Bb)
        else:
            self.emit_lstm_inter(i, n, H, W, R, Bb)

    def gather_dense(self, rec):
        """Read expanded activations into compact FP16 rows with a resident identity."""
        T, C, K = rec["T"], rec["C"], rec["row_halfs"]
        assert C % 32 == 0
        key = (C, K)
        if key not in self.dense_gather_weights:
            B = np.zeros((C, K), dtype=np.uint16)
            for c in range(C):
                B[c, pos_of(c)] = 0x3c00
            self.dense_gather_weights[key] = self.add_weight(B, K, C)
        dst = self.raw_halfs(T * C)
        self.emit_dense_half(T, K, C, rec["off"], self.dense_gather_weights[key], dst)
        return dst

    def expand_dense(self, T, C, src, dst):
        """Write compact FP16 rows into the standard expanded layout."""
        if C not in self.dense_expand_weights:
            B = np.eye(C, dtype=np.float16).view(np.uint16)
            self.dense_expand_weights[C] = self.add_expanded_weight(C, C, B)
        self.emit_packed_half(T, C, C, src, self.dense_expand_weights[C], dst)

    def emit_lstm_intra(self, i, n, H, W, R, Bb):
        ins = n["inputs"]
        outs = n["outputs"]
        X = self.rec_of(ins[0])
        T = X["T"]
        I = X["C"]
        assert T == 40 and I == 160 and H == 80
        assert X["row_halfs"] == 2 * X["P"]
        Y = self.new_tensor(outs[0], T, 2 * H)
        Pg = 4 * H
        row_g = Pg
        K_hidden = ((H + 31) // 32) * 32
        hidden_stride = 2 * K_hidden
        dense_y = self.raw_halfs(T * hidden_stride)
        gI = 0
        gO = H
        gF = 2 * H
        gC = 3 * H
        zero_row = self.zero_off

        # Both directions share one dense input projection source.
        dense_x = self.gather_dense(X)
        xgates = []
        for d in range(2):
            Wd = W[d].reshape(4 * H, I)
            Bd = Bb[d, :4 * H] + Bb[d, 4 * H:8 * H]
            Bmat = np.asarray(Wd, dtype=np.float16).view(np.uint16)
            rec_xg = self.raw_halfs(T * row_g)
            wW = self.add_weight(Bmat, I, Pg)
            self.emit_dense_half(T, I, Pg, dense_x, wW, rec_xg)
            bias_buf = self.const_buf(np.asarray(Bd, dtype=np.float16).tobytes() * T)
            self.emit_ew(0, T * row_g, rec_xg, bias_buf, rec_xg)
            # recurrent packed B
            Rd = R[d].reshape(4 * H, H)
            BmatR = np.zeros((Pg, K_hidden), dtype=np.uint16)
            BmatR[:, :H] = np.asarray(Rd, dtype=np.float16).view(np.uint16)
            wR = self.add_weight(BmatR, K_hidden, Pg)
            xgates.append(dict(rec_xg=rec_xg, wR=wR))

        for d in range(2):
            xg = xgates[d]
            c_prev = zero_row
            for step in range(T):
                t = step if d == 0 else (T - 1 - step)
                # Keep each direction in a separately padded dense hidden row.
                out_off_h = dense_y + (t * hidden_stride + d * K_hidden) * 2
                h_prev = zero_row if step == 0 else (
                    dense_y + ((t + (-1 if d == 0 else 1)) * hidden_stride
                               + d * K_hidden) * 2)
                rec_buf = self.raw_halfs(row_g)
                self.emit_dense_half(1, K_hidden, Pg, h_prev, xg["wR"], rec_buf)
                gates = self.raw_halfs(row_g)
                xrow = xg["rec_xg"] + t * row_g * 2
                self.emit_ew(0, row_g, rec_buf, xrow, gates)
                # activations
                act = self.raw_halfs(row_g)
                # sigmoid on i,o,f (3*H dense halfs)
                sig_len = 3 * H
                sc_sig = self.raw_halfs(sig_len)
                self.emit_scale(sig_len, gates, f2h_bits(2000.0), sc_sig)
                self.emit_lut(0, sig_len, sc_sig, act)
                # tanh2 on c gate
                sc_c = self.raw_halfs(H)
                self.emit_scale(H, gates + 2 * gC, f2h_bits(4000.0), sc_c)
                self.emit_lut(1, H, sc_c, act + 2 * gC)
                # c_new = f*c_prev + i*cbar
                f_s = act + 2 * gF
                i_s = act + 2 * gI
                cbar_s = act + 2 * gC
                tmp1 = self.raw_halfs(H)
                tmp2 = self.raw_halfs(H)
                c_new = self.raw_halfs(H)
                self.emit_ew(1, H, f_s, c_prev, tmp1)
                self.emit_ew(1, H, i_s, cbar_s, tmp2)
                self.emit_ew(0, H, tmp1, tmp2, c_new)
                # tanh(c_new)
                sc_cn = self.raw_halfs(H)
                tanhc = self.raw_halfs(H)
                self.emit_scale(H, c_new, f2h_bits(4000.0), sc_cn)
                self.emit_lut(1, H, sc_cn, tanhc)
                # h_new = o * tanh(c_new) -> Y slice
                o_s = act + 2 * gO
                self.emit_ew(1, H, o_s, tanhc, out_off_h)
                c_prev = c_new

        # Expand the paired dense outputs once, after both recurrent directions.
        B = np.zeros((2 * H, hidden_stride), dtype=np.uint16)
        for d in range(2):
            for c in range(H):
                B[d * H + c, d * K_hidden + c] = 0x3c00
        self.emit_expanded_half(T, hidden_stride, 2 * H, dense_y, B, Y["off"])

    def emit_lstm_inter(self, i, n, H, W, R, Bb):
        ins = n["inputs"]
        outs = n["outputs"]
        X = self.rec_of(ins[0])
        h0 = self.rec_of(ins[5])
        c0 = self.rec_of(ins[6])
        T = X["T"]
        I = X["C"]
        assert T == 40 and I == 160 and H == 160
        # outputs: Y aliases hn, hn/cn are graph outputs
        hn_name = outs[1]
        cn_name = outs[2]
        hn = self.new_tensor(hn_name, T, H)
        cn = self.new_tensor(cn_name, T, H)
        # alias LSTM Y output to hn buffer
        self.alias[outs[0]] = hn_name
        nh = T * H
        dense_x = self.gather_dense(X)
        dense_h0 = self.gather_dense(h0)
        dense_c0 = self.gather_dense(c0)
        dense_hn = self.raw_halfs(nh)
        dense_cn = self.raw_halfs(nh)
        gates_bufs = []
        for g in range(4):
            Wg = W[0, g * H:(g + 1) * H, :]
            Rg = R[0, g * H:(g + 1) * H, :]
            bg = Bb[0, g * H:(g + 1) * H] + Bb[0, 4 * H + g * H:4 * H + (g + 1) * H]
            BW = np.asarray(Wg, dtype=np.float16).view(np.uint16)
            BR = np.asarray(Rg, dtype=np.float16).view(np.uint16)
            xg = self.raw_halfs(nh)
            rg = self.raw_halfs(nh)
            gate = self.raw_halfs(nh)
            wW = self.add_weight(BW, I, H)
            wR = self.add_weight(BR, H, H)
            self.emit_dense_half(T, I, H, dense_x, wW, xg)
            self.emit_dense_half(T, H, H, dense_h0, wR, rg)
            bbuf = self.const_buf(np.asarray(bg, dtype=np.float16).tobytes() * T)
            self.emit_ew(0, nh, xg, bbuf, xg)
            self.emit_ew(0, nh, xg, rg, gate)
            gates_bufs.append(gate)
        act = [self.raw_halfs(nh) for _ in range(4)]
        for g in range(3):
            sc = self.raw_halfs(nh)
            self.emit_scale(nh, gates_bufs[g], f2h_bits(2000.0), sc)
            self.emit_lut(0, nh, sc, act[g])
        sc = self.raw_halfs(nh)
        self.emit_scale(nh, gates_bufs[3], f2h_bits(4000.0), sc)
        self.emit_lut(1, nh, sc, act[3])
        tmp1 = self.raw_halfs(nh)
        tmp2 = self.raw_halfs(nh)
        self.emit_ew(1, nh, act[2], dense_c0, tmp1)  # f * c0
        self.emit_ew(1, nh, act[0], act[3], tmp2)     # i * cbar
        self.emit_ew(0, nh, tmp1, tmp2, dense_cn)    # c_new
        sc = self.raw_halfs(nh)
        tanhc = self.raw_halfs(nh)
        self.emit_scale(nh, dense_cn, f2h_bits(4000.0), sc)
        self.emit_lut(1, nh, sc, tanhc)
        self.emit_ew(1, nh, act[1], tanhc, dense_hn)
        self.expand_dense(T, H, dense_hn, hn["off"])
        self.expand_dense(T, H, dense_cn, cn["off"])

    # ------------------------------------------------------------------ output
    def emit_cpp(self):
        lines = []
        lines.append("/* Generated by tools/emit_rk3576_graph_c.py - all-NPU runner. */")
        lines.append('#include "rk3576_multi_target_runtime.h"')
        lines.append("")
        lines.append(f"extern \"C\" size_t mt_graph_arena_bytes(void) {{ return {align64(self.arena_cursor)}u; }}")
        lines.append(f"extern \"C\" size_t mt_graph_constants_bytes(void) {{ return {len(self.blob)}u; }}")
        lines.append("")
        lines.append("extern \"C\" int mt_graph_init(MtGraphRuntime* rt, const void* constants)")
        lines.append("{")
        lines.append("    int rc = 0;")
        lines.append("    if (!rt || !constants) return -1;")
        lines.append(f"    rc |= mt_builder_begin(rt, constants, {self.zero_off}u, {self.scalar_off}u, "
                     f"{self.sig_table_blob}u, {self.phi_table_blob}u);")
        for aoff, boff, nbytes in self.const_copies:
            lines.append(f"    mt_const_copy(rt, {aoff}u, {boff}u, {nbytes}u);")
        lines.extend(self.code)
        for idx, (name, rec, tr) in enumerate(self.inputs_desc):
            lines.append(f"    rc |= mt_add_input(rt, {rec['off']}u, {rec['T']}, {rec['C']}, {rec['P']}, {1 if tr else 0});")
        for idx, (name, rname, rec, tr) in enumerate(self.outputs_desc):
            lines.append(f"    rc |= mt_add_output(rt, {rec['off']}u, {rec['T']}, {rec['C']}, {rec['P']}, {1 if tr else 0});")
        lines.append("    rc |= mt_builder_finish(rt);")
        lines.append("    return rc ? -1 : 0;")
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    def build(self):
        self.lower_graph()
        return self.emit_cpp(), bytes(self.blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("constants", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blob", type=Path, default=None)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    constants = args.constants.read_bytes()
    if len(constants) != plan["constants_bytes"]:
        raise SystemExit("constants length does not match plan")
    code, blob = Emitter(plan, constants).build()
    args.output.write_text(code, encoding="utf-8")
    blob_path = args.blob or args.output.with_suffix(".bin")
    blob_path.write_bytes(blob)
    print(f"wrote {args.output} ({len(code)} bytes), blob {blob_path} ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
