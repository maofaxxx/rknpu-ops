#!/usr/bin/env python3
"""Lower a fixed RK2118 graph plan to C calls and static tensor addressing."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


ELEMENTWISE = {"Add", "Mul", "Div", "PRelu", "Sigmoid", "Tanh", "Erf"}


class Emitter:
    def __init__(self, plan, constants, state_outputs=()):
        self.plan = plan
        self.tensors = plan["tensors"]
        self.constants = constants
        pending = set(state_outputs)
        if not pending.issubset(plan["outputs"]):
            raise ValueError("state outputs must be named graph outputs")
        self.fp32_nodes = set()
        for i, node in reversed(list(enumerate(plan["nodes"]))):
            if pending.intersection(node["outputs"]):
                self.fp32_nodes.add(i)
                pending.update(name for name in node["inputs"] if name)

    def shape(self, name):
        return self.tensors[name]["shape"]

    def ptr(self, name):
        if not name:
            return "NULL"
        entry = self.tensors[name]
        if "arena" in entry:
            return f"((float *)((unsigned char *)arena + {entry['arena']}))"
        return f"((const float *)((const unsigned char *)constants + {entry['constant']}))"

    def cshape(self, name):
        dims = self.shape(name)
        return "&(const struct rk2118_shape){" + str(len(dims)) + ", {" + (
            ", ".join(map(str, dims)) or "0") + "}}"

    def const(self, name):
        entry = self.tensors[name]
        return np.frombuffer(self.constants, np.dtype(entry["dtype"]).newbyteorder("<"),
                             count=math.prod(entry["shape"]), offset=entry["constant"])

    def node(self, node, submit):
        op, ins, outs, attrs = (node[k] for k in ("op", "inputs", "outputs", "attributes"))
        src, dst = ins[0], outs[0]
        a, y = self.ptr(src), self.ptr(dst)
        si, sy = self.shape(src), self.shape(dst)

        if op in ELEMENTWISE:
            second = ins[1] if len(ins) == 2 else ""
            return [f"rc = rk2118_tensor_elementwise_f32(RK2118_EW_{op.upper()}, "
                    f"{a}, {self.cshape(src)}, {self.ptr(second)}, "
                    f"{self.cshape(second) if second else 'NULL'}, {y}, {self.cshape(dst)});"]
        if op in ("Identity", "Cast", "Reshape", "Squeeze"):
            if (self.tensors[src]["dtype"] != self.tensors[dst]["dtype"] or
                    self.tensors[src]["bytes"] != self.tensors[dst]["bytes"]):
                raise ValueError(f"Unsupported data-changing {op}")
            return [f"memcpy({y}, {a}, {self.tensors[dst]['bytes']});"]
        if op == "BatchNormalization":
            if attrs.get("training_mode", 0) or len(outs) != 1:
                raise ValueError("Training BatchNormalization is unsupported")
            params = ", ".join(map(self.ptr, ins[1:]))
            eps = float(attrs.get("epsilon", 1e-5)).hex()
            return [f"rc = rk2118_tensor_bn_f32({a}, {y}, {self.cshape(src)}, {params}, {eps}f);"]
        if op in ("Concat", "Split"):
            rank = len(sy if op == "Concat" else si)
            axis = attrs["axis"] % rank
            whole = sy if op == "Concat" else si
            outer, inner = math.prod(whole[:axis]), math.prod(whole[axis + 1:])
            base = 0
            lines = [f"for (size_t i = 0; i < {outer}; ++i) {{"]
            for item in (ins if op == "Concat" else outs):
                count = self.shape(item)[axis] * inner
                stride = whole[axis] * inner
                part = self.ptr(item)
                to, frm = ((f"{y} + i * {stride} + {base}", f"{part} + i * {count}")
                           if op == "Concat" else
                           (f"{part} + i * {count}", f"{a} + i * {stride} + {base}"))
                lines.append(f"    memcpy({to}, {frm}, {count} * sizeof(float));")
                base += count
            if base != whole[axis] * inner:
                raise ValueError(f"{op}: partition mismatch")
            return lines + ["}"]
        if op in ("Transpose", "Slice", "Pad", "Tile", "Expand"):
            mapping = [(i, 0, 1, 0) for i in range(len(si))]
            pad = 0.0
            if op == "Transpose":
                mapping = [(axis, 0, 1, 0) for axis in attrs.get("perm", reversed(range(len(si))))]
            elif op == "Slice":
                starts, ends = map(self.const, ins[1:3])
                axes = self.const(ins[3]) if len(ins) > 3 and ins[3] else range(len(starts))
                steps = self.const(ins[4]) if len(ins) > 4 and ins[4] else [1] * len(starts)
                for start, end, axis, step in zip(starts, ends, axes, steps):
                    axis = int(axis) % len(si)
                    norm = slice(int(start), int(end), int(step)).indices(si[axis])
                    if len(range(*norm)) != sy[axis]:
                        raise ValueError("Slice shape mismatch")
                    mapping[axis] = (axis, norm[0], norm[2], 0)
            elif op == "Pad":
                if attrs.get("mode", "constant") != "constant":
                    raise ValueError("Only constant padding is supported")
                pads = self.const(ins[1])
                mapping = [(i, -int(pads[i]), 1, 0) for i in range(len(si))]
                if len(ins) > 2 and ins[2]:
                    pad = float(self.const(ins[2]).item())
            elif op == "Tile":
                mapping = [(i, 0, 1, dim) for i, dim in enumerate(si)]
            else:
                lead = len(sy) - len(si)
                mapping = [(-1, 0, 0, 0)] * lead + [
                    (i, 0, int(dim != 1), 0) for i, dim in enumerate(si)]
            elements = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in mapping)
            return [f"rc = rk2118_tensor_gather_f32({a}, {self.cshape(src)}, {y}, "
                    f"{self.cshape(dst)}, (const struct rk2118_axis_map[]){{{elements}}}, {pad.hex()}f);"]
        if op in ("Conv", "ConvTranspose"):
            diff = op == "ConvTranspose"
            fmt = [si[1], sy[1], *attrs["kernel_shape"], *attrs.get("strides", [1, 1]),
                   *attrs.get("dilations", [1, 1]), *attrs.get("pads", [0, 0, 0, 0]),
                   *attrs.get("output_padding", [0, 0]), attrs.get("group", 1)]
            desc = ", ".join(map(str, fmt)) + ", " + self.ptr(ins[1]) + ", " + (
                self.ptr(ins[2]) if len(ins) > 2 else "NULL")
            return [f"rc = rk2118_graph_conv_f32(&(const rk2118_conv_transpose_desc){{{desc}}}, "
                    f"{self.cshape(src)}, {self.cshape(dst)}, {a}, {y}, {int(diff)}, {submit}, device);"]
        if op == "MatMul":
            right = self.shape(ins[1])
            if len(right) != 2 or right[0] != si[-1] or sy[:-1] != si[:-1] or right[1] != sy[-1]:
                raise ValueError("Unsupported MatMul geometry")
            return [f"rc = rk2118_graph_matmul_f32({math.prod(si[:-1])}, {si[-1]}, {sy[-1]}, "
                    f"{a}, {self.ptr(ins[1])}, {y}, {submit}, device);"]
        if op == "LSTM":
            direction = {"forward": 1, "bidirectional": 2}[attrs.get("direction", "forward")]
            params = [src, ins[1], ins[2], ins[3], ins[5], ins[6], *outs]
            args = ", ".join(map(self.ptr, params))
            return [f"rc = rk2118_lstm_f32({si[0]}, {si[1]}, {si[2]}, {attrs['hidden_size']}, "
                    f"{direction}, {args});"]
        raise ValueError(f"Unsupported runtime node {node['name']}: {op}")

    def emit(self):
        plan = self.plan
        lines = ['#include "rk2118_graph_compute.h"', '#include <string.h>', '',
                 f'size_t rk2118_graph_arena_bytes(void) {{ return {plan["arena_bytes"]}; }}',
                 f'size_t rk2118_graph_constant_bytes(void) {{ return {plan["constants_bytes"]}; }}',
                 'int rk2118_graph_run(void *arena, size_t arena_size, const void *constants,',
                 '                     size_t constants_size, const float *const *inputs,',
                 '                     float *const *outputs, rk2118_linear_submit submit, void *device)',
                 '{',
                 '    if (!arena || !constants || !inputs || !outputs || '
                 '((uintptr_t)arena | (uintptr_t)constants) % sizeof(float) ||',
                 '        arena_size < rk2118_graph_arena_bytes() || '
                 'constants_size < rk2118_graph_constant_bytes()) return -1;',
                 '    int rc;', '']
        for i, name in enumerate(plan["inputs"]):
            lines += [f'    if (!inputs[{i}]) return -1;',
                      f'    memcpy({self.ptr(name)}, inputs[{i}], {self.tensors[name]["bytes"]});']
        for i in range(len(plan["outputs"])):
            lines.append(f'    if (!outputs[{i}]) return -1;')
        for i, node in enumerate(plan["nodes"], 1):
            statements = self.node(node, "NULL" if i - 1 in self.fp32_nodes else "submit")
            lines += ["    {", *("        " + statement for statement in statements)]
            if statements[0].startswith("rc ="):
                lines += [f"        if (rc) return {i};"]
            lines.append("    }")
        for i, name in enumerate(plan["outputs"]):
            lines.append(f'    memcpy(outputs[{i}], {self.ptr(name)}, {self.tensors[name]["bytes"]});')
        return "\n".join(lines + ["    return 0;", "}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("constants", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--state-output", action="append", default=[],
                        help="keep all ancestors of this recurrent output on FP32")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    args.source.write_text(Emitter(plan, args.constants.read_bytes(), args.state_output).emit(), encoding="utf-8")


if __name__ == "__main__":
    main()
