"""Derive a name table from the official Paddle deploy graph to the gguf names.

The deploy export is not a plain rename of the checkpoint: Paddle Inference
folds every BatchNormalization into its Conv, emits each CSPRep bottleneck as
one 3x3 Conv that already sums the parallel 3x3 and 1x1 branches of the RepVGG
block, and fuses multi-head attention into a single projection that is sliced
per head.  Everything else is byte-identical to the checkpoint, which is what
makes the mapping derivable instead of hand-written.

    python scripts/onnx_map.py <model.onnx> <model.gguf> <out.json>
"""

import hashlib
import json
import sys

import numpy as np
import onnx
from gguf import GGUFReader
from onnx import numpy_helper


def digest(a):
    return hashlib.blake2b(np.ascontiguousarray(a, np.float32).tobytes(), digest_size=8).hexdigest()


class Graph:
    def __init__(self, path):
        self.m = onnx.load(path, load_external_data=False)
        g = self.m.graph
        self.consts = {}
        for n in g.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        self.consts[n.output[0]] = numpy_helper.to_array(a.t)
        # Older exports carry the weights as initializers instead of Constant
        # nodes; both spellings are constants for the purposes of this script.
        for init in g.initializer:
            self.consts.setdefault(init.name, numpy_helper.to_array(init))
        self.prod = {}
        self.cons = {}
        self.prov = {}
        for n in g.node:
            for o in n.output:
                self.prod[o] = n
            for i in n.input:
                self.cons.setdefault(i, []).append(n)
        self.nodes = g.node
        self._cache = {}

    def const(self, t, depth=0):
        if t in self._cache:
            return self._cache[t]
        self._cache[t] = None  # guards against cycles
        value = self._const(t, depth)
        self._cache[t] = value
        return value

    def _const(self, t, depth=0):
        if depth > 16:
            return None
        if t in self.consts:
            return self.consts[t]
        n = self.prod.get(t)
        if n is None:
            return None
        op = n.op_type
        if op == "Identity" and n.input:
            return self.const(n.input[0], depth + 1)
        if op == "Transpose" and n.input:
            base = self.const(n.input[0], depth + 1)
            if base is None:
                return None
            perm = attr(n, "perm")
            if perm is None:
                perm = list(range(base.ndim))[::-1]
            return np.transpose(base, perm)
        if op == "Reshape" and len(n.input) > 1:
            base = self.const(n.input[0], depth + 1)
            shape = self.const(n.input[1], depth + 1)
            if base is None or shape is None:
                return None
            return base.reshape([int(x) for x in np.asarray(shape).ravel()])
        if op in ("Squeeze", "Unsqueeze") and n.input:
            base = self.const(n.input[0], depth + 1)
            if base is None:
                return None
            axes = attr(n, "axes")
            if axes is None and len(n.input) > 1:
                axes = self.const(n.input[1], depth + 1)
            axes = [int(x) for x in np.asarray(axes).ravel()] if axes is not None else []
            if op == "Squeeze":
                return np.squeeze(base, tuple(axes)) if axes else np.squeeze(base)
            return np.expand_dims(base, tuple(axes)) if axes else base
        if op == "Slice" and len(n.input) >= 3:
            base = self.const(n.input[0], depth + 1)
            starts = self.const(n.input[1], depth + 1)
            ends = self.const(n.input[2], depth + 1)
            if base is None or starts is None or ends is None:
                return None
            axes = self.const(n.input[3], depth + 1) if len(n.input) > 3 and n.input[3] else None
            steps = self.const(n.input[4], depth + 1) if len(n.input) > 4 and n.input[4] else None
            axes = [int(x) for x in np.ravel(axes)] if axes is not None else list(range(len(np.ravel(starts))))
            steps = [int(x) for x in np.ravel(steps)] if steps is not None else [1] * len(axes)
            idx = [slice(None)] * base.ndim
            for a, s, e, st in zip(axes, np.ravel(starts), np.ravel(ends), steps):
                idx[int(a)] = slice(int(s), int(e) if int(e) < np.iinfo(np.int32).max else None, st)
            span = [
                (int(a), int(s), int(e))
                for a, s, e, st in zip(axes, np.ravel(starts), np.ravel(ends), steps)
                if st == 1
            ]
            if len(span) == 1:
                self.prov[t] = (n.input[0],) + span[0]
            return base[tuple(idx)]
        if op == "Concat" and n.input:
            parts = [self.const(t, depth + 1) for t in n.input]
            if any(x is None for x in parts):
                return None
            return np.concatenate(parts, axis=attr(n, "axis", 0))
        if op == "Split" and n.input:
            base = self.const(n.input[0], depth + 1)
            if base is None:
                return None
            axis = attr(n, "axis", 0)
            sizes = attr(n, "split")
            if sizes is None and len(n.input) > 1:
                sizes = self.const(n.input[1], depth + 1)
            sizes = [int(x) for x in np.ravel(sizes)] if sizes is not None else None
            if sizes is None:
                sizes = [base.shape[axis] // len(n.output)] * len(n.output)
            return np.split(base, np.cumsum(sizes)[:-1], axis=axis)[list(n.output).index(t)]
        if op == "Cast" and n.input:
            base = self.const(n.input[0], depth + 1)
            return None if base is None else base.astype(np.float32)
        if op in ("Mul", "Add", "Sub", "Div") and len(n.input) == 2:
            a = self.const(n.input[0], depth + 1)
            b = self.const(n.input[1], depth + 1)
            if a is None or b is None:
                return None
            a, b = a.astype(np.float64), b.astype(np.float64)
            return {"Mul": a * b, "Add": a + b, "Sub": a - b, "Div": a / b}[op].astype(np.float32)
        return None

    def const_name(self, t):
        return t if self.const(t) is not None else None

    def origin(self, t):
        """The constant a tensor is carved out of, plus the slices taken from it."""
        spans = []
        cur = t
        for _ in range(8):
            p = self.prov.get(cur)
            if p is None:
                n = self.prod.get(cur)
                if n is not None and n.op_type in ("Reshape", "Squeeze", "Unsqueeze", "Identity", "Cast"):
                    cur = n.input[0]
                    continue
                return cur, spans
            cur, axis, start, end = p
            spans.append((axis, start, end))
        return t, []

    def consumer(self, t, op):
        for n in self.cons.get(t, []):
            if n.op_type == op:
                return n
        return None

    def all_values(self):
        """Every tensor in the graph that evaluates to a constant."""
        for n in self.nodes:
            for name in n.output:
                value = self.const(name)
                if value is not None:
                    yield name, value


def attr(node, key, default=None):
    for a in node.attribute:
        if a.name == key:
            return onnx.helper.get_attribute_value(a)
    return default


def bnorm(g, node, w, b):
    """Fold one BatchNormalization into `w`/`b` the way convert_v4.py does.

    The exported node carries epsilon as the f32 rounding of 1e-5; converting
    with that value shifts every weight by ~1e-7 relative and stops the result
    from being bit-identical to the gguf, so use the same 1e-5 the converter
    used.
    """
    p = [g.const(t) for t in node.input[1:5]]
    if any(x is None for x in p):
        return None
    gamma, beta, mean, var = [x.astype(np.float64) for x in p]
    s = gamma / np.sqrt(var + 1e-5)
    w = (w.astype(np.float64) * s[:, None, None, None]).astype(np.float32)
    b = ((b.astype(np.float64) - mean) * s + beta).astype(np.float32)
    return w, b


def conv_entries(g):
    """(node, weight, bias, constant name) for every Conv in graph order."""
    out = []
    for n in g.nodes:
        if n.op_type != "Conv":
            continue
        w = g.const(n.input[1])
        if w is None:
            continue
        name = g.const_name(n.input[1])
        b = np.zeros(w.shape[0], np.float32)
        if len(n.input) > 2 and n.input[2]:
            cb = g.const(n.input[2])
            if cb is not None:
                b = cb.astype(np.float32)
        bn = g.consumer(n.output[0], "BatchNormalization")
        if bn is not None:
            folded = bnorm(g, bn, w, b)
            if folded is not None:
                w, b = folded
        out.append((n, w.astype(np.float32), b, name))
    return out


def matmul_entries(g):
    out = []
    for n in g.nodes:
        if n.op_type != "MatMul":
            continue
        w = g.const(n.input[1])
        if w is None or w.ndim != 2:
            continue
        add = g.consumer(n.output[0], "Add")
        if add is None:
            continue
        bias = None
        for t in add.input:
            if t != n.output[0]:
                c = g.const(t)
                if c is not None and c.ndim == 1:
                    bias = c
        if bias is None:
            continue
        out.append((n, g.const_name(n.input[1]), bias))
    return out


def repvgg_pairs(ours):
    pairs = []
    for k, v in ours.items():
        if not k.endswith(".c1.weight") or v.ndim != 4:
            continue
        twin = k[: -len(".c1.weight")] + ".c2.weight"
        if twin in ours and ours[twin].shape[:2] == (1, 1):
            pairs.append((k, twin))
    return pairs


def head_source(g, einsum):
    """The 256x128 MatMul feeding an order head: (weight, bias) constant names."""
    seen = set()
    stack = list(einsum.input)
    while stack:
        t = stack.pop()
        n = g.prod.get(t)
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        if n.op_type == "MatMul":
            value = g.const(n.input[1])
            if value is not None and value.ndim == 2 and value.shape[1] == 128:
                add = g.consumer(n.output[0], "Add")
                bias = None
                if add is not None:
                    for a in add.input:
                        if a != n.output[0] and g.const(a) is not None:
                            bias = g.const_name(a)
                return g.const_name(n.input[1]), bias
        stack.extend(n.input)
    return None, None


def add_bias_source(g, conv):
    """The constant a bias-only `Add` after the convolution contributes.

    Only for convolutions with no batch norm in the graph: everywhere else the
    bias is already part of the folded pair.
    """
    if g.consumer(conv.output[0], "BatchNormalization") is not None:
        return None
    oc = conv_weight(g, conv).shape[0]
    for n in g.cons.get(conv.output[0], []):
        if n.op_type != "Add":
            continue
        for t in n.input:
            if t == conv.output[0]:
                continue
            value = g.const(t)
            if value is None or value.size != oc:
                continue
            base, spans = g.origin(t)
            if not spans and base in g.consts:
                return base
    return None


def conv_weight(g, conv):
    return g.const(conv.input[1])


def main():
    onnx_path, gguf_path, out_path = sys.argv[1:4]
    g = Graph(onnx_path)
    gr = GGUFReader(gguf_path)
    ours = {}
    for t in gr.tensors:
        ours[t.name] = np.asarray(t.data, np.float32).reshape([int(x) for x in t.shape])

    names = {}
    for name, value in g.all_values():
        names.setdefault(digest(value), name)
    # initializers never appear as node outputs, so they are added directly
    for name, value in g.consts.items():
        names.setdefault(digest(value), name)
    by_hash = {}
    for k, v in ours.items():
        by_hash.setdefault(digest(v), []).append(k)

    convs, linear, absorbed, bias_rows = {}, {}, [], {}
    unmatched = []

    def take(key, entry):
        base = key[: -len(".weight")]
        convs[base] = entry
        return base

    for n, w, b, where in conv_entries(g):
        hits = by_hash.get(digest(w))
        if hits:
            base = take(hits[0], {"node": n.output[0], "transpose": False})
            src = add_bias_source(g, n)
            if src:
                bias_rows[base] = src
            continue
        # A CSPRep bottleneck is one 3x3 conv summing both parallel branches.
        best = None
        for c1, c2 in repvgg_pairs(ours):
            if ours[c1].size != w.size:
                continue
            cand = ours[c1].reshape(w.shape).copy()
            cand[:, :, 1, 1] += ours[c2].reshape(w.shape[0], w.shape[1], 1, 1)[:, :, 0, 0]
            rel = np.linalg.norm(cand - w) / np.linalg.norm(w)
            if best is None or rel < best[0]:
                best = (rel, c1, c2)
        if best is not None and best[0] < 1e-6:
            base = take(best[1], {"node": n.output[0], "transpose": False})
            src = add_bias_source(g, n)
            if src:
                bias_rows[base] = src
            # gguf dims are innermost-first: (1, 1, ic, oc)
            oc, ic = ours[best[2]].shape[3], ours[best[2]].shape[2]
            absorbed.append((best[2][: -len(".weight")], int(oc), int(ic)))
        else:
            unmatched.append((n.output[0], w.shape, where, None if best is None else best[0]))

    print("convs mapped", len(convs), "absorbed", len(absorbed), "unmatched", len(unmatched))
    for u in unmatched:
        print("  ", u)

    for n, where, bias in matmul_entries(g):
        w = g.const(n.input[1])
        for cand, flip in ((w.T, True), (w, False)):
            hits = by_hash.get(digest(cand))
            if hits:
                linear.setdefault(hits[0], {"src": where, "transpose": flip, "slice": None})
                break

    # Whatever the export fused instead of naming: find the same numbers as a
    # slice or a transposed slice of some graph tensor.
    left = [k for k in ours if k not in linear and k[: -len(".weight")] not in convs]
    for k in sorted(left):
        v = ours[k]
        cands = [(v, False), (v.T, True)] if v.ndim == 2 else [(v, False)]
        hit = None
        for cand, flip in cands:
            src = names.get(digest(cand))
            if src:
                hit = {"src": src, "transpose": flip, "axis": 1, "slice": None}
                break
        if hit is None:
            for name, value in g.all_values():
                if value.ndim != 2 or v.ndim != 2:
                    continue
                for cand, flip in ((value, False), (value.T, True)):
                    if cand.shape[0] != v.shape[0] or cand.shape[1] <= v.shape[1]:
                        continue
                    for start in range(cand.shape[1] - v.shape[1] + 1):
                        if digest(cand[:, start:start + v.shape[1]]) == digest(v):
                            hit = {
                                "src": name,
                                "transpose": flip,
                                "axis": 0 if flip else 1,
                                "slice": [start, start + v.shape[1]],
                            }
                            break
                    if hit:
                        break
                if hit:
                    break
        if hit:
            linear[k] = hit
        elif not k.startswith("dcls") or k.startswith("dcls5"):
            print("   no source:", k, v.shape)

    # The two order heads are emitted as one 256x128 projection per head, with
    # q in the first half of the output channels and k in the second.  Both
    # halves share the same channel order, so the dot product our engine takes
    # is unchanged even though the halves are not the checkpoint's own columns.
    for einsum, prefix in (("p2o.pd_op.einsum.0.0", "rgp."), ("p2o.pd_op.einsum.1.0", "gp.")):
        if einsum not in g.prod:
            # V3 exports a single 128-wide order projection instead of the
            # split-head V4 graph; it is matched by digest like any other
            # linear, so there is nothing to carve out here.
            continue
        src, bias_src = head_source(g, g.prod[einsum])
        if src is None:
            print("   no head source for", einsum)
            continue
        if any(e["src"] == src for e in linear.values()):
            # A single 128-wide projection is already mapped onto one name (the
            # V3 checkpoint keeps q and k in one matrix), so there is no fused
            # pair to split here.
            print("   head already whole:", src)
            continue
        print("   head", prefix, "<-", src, "+", bias_src)
        for i, qk in enumerate(("q", "k")):
            for suffix in ("weight", "bias"):
                name = f"{prefix}{qk}.{suffix}"
                if name in linear or name[: -len(".weight")] in convs or name[: -len(".bias")] in convs:
                    continue
                weight = suffix == "weight"
                linear[name] = {
                    "src": src if weight else bias_src,
                    "transpose": weight,
                    "axis": 1 if weight else 0,
                    "slice": [64 * i, 64 * (i + 1)],
                }

    covered = set(linear)
    for base in list(convs) + [a[0] for a in absorbed]:
        covered.add(base + ".weight")
        covered.add(base + ".bias")
    missing = [k for k in sorted(ours) if k not in covered]
    print("convs", len(convs), "linear", len(linear), "absorbed", len(absorbed), "of", len(ours))
    print("uncovered", len(missing), [k for k in missing if not k.startswith("dcls")])

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# generated by scripts/onnx_map.py -- see that file for the derivation\n")
        for base, node in sorted(convs.items()):
            f.write(f"C\t{base}\t{node['node']}\n")
        for base, src in sorted(bias_rows.items()):
            f.write(f"B\t{base}\t{src}\n")
        for base, oc, ic in sorted(absorbed):
            f.write(f"Z\t{base}\t{oc}\t{ic}\n")
        for name, e in sorted(linear.items()):
            src, spans = g.origin(e["src"])
            if spans and e["slice"]:
                print("   !! both a carve-out and a slice:", name)
            if spans and src not in g.consts:
                print("   !! carve-out does not land on a constant:", name, src)
            if spans:
                axis, start, end = spans[-1]
                end = min(end, int(g.const(src).shape[axis]))
            elif e["slice"]:
                axis, (start, end) = e.get("axis", 1), e["slice"]
            else:
                axis, start, end = 0, -1, -1
            f.write(
                f"L\t{name}\t{src}\t{int(e['transpose'])}\t{axis}\t{start}\t{end}\n"
            )


if __name__ == "__main__":
    main()
