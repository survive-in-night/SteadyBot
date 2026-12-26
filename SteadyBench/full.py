"""Static QDQ lowering of the single-robot Universal C controller."""

import numpy as np
import onnx as o
import onnxruntime as rt
from onnx import helper as h, numpy_helper as nh
from pathlib import Path
import sys

p = Path(__file__).parent / "app/src/main/assets"
opt = rt.SessionOptions()
opt.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
opt.optimized_model_filepath = str(p.parents[3] / "build/base.onnx")
Path(opt.optimized_model_filepath).parent.mkdir(exist_ok=True)
rt.InferenceSession(str(p / "fold.onnx"), opt, providers=["CPUExecutionProvider"])
g = o.load(opt.optimized_model_filepath).graph
# The projection indices below assume the exact graph produced by the basic optimizer.
# Stop on structural changes before indexing a different export.
assert len(g.node) == 372 and g.node[355].op_type == "Tanh"
A = {i.name: nh.to_array(i) for i in g.initializer}


def par(i, j=1):
    return A[g.node[i].input[j]]


mode = sys.argv[1] if len(sys.argv) > 1 else "htp8"
assert mode in ("htp8", "htp16", "htpu16", "htpfp16", "htprelax")
floating = mode in ("htpfp16", "htprelax")
unsigned = mode == "htpu16"
wide = mode in ("htp16", "htpu16")
ftype = "float16" if mode == "htpfp16" else "float32"
dtype = "uint16" if unsigned else "int16" if wide else "uint8"
nodes = []
init = []
scales = {}


def const(a, dtype):
    name = "c" + str(len(init))
    init.append(nh.from_array(np.asarray(a, dtype=dtype), name))
    return name


def node(kind, args, out=None, **kw):
    name = kind + str(len(nodes))
    y = out or name + "o"
    if wide and kind in ("QuantizeLinear", "DequantizeLinear"):
        kw["domain"] = "com.microsoft"
    nodes.append(h.make_node(kind, args, [y], name=name, **kw))
    return y


# A negative range denotes a nonnegative tensor. Its zero point uses the lowest
# available code. Signed and unsigned activation paths share the same real range.
def params(r, narrow=False):
    if wide and not narrow:
        if (r, 16) not in scales:
            zero = (0 if r < 0 else 32768) - (0 if unsigned else 32768)
            scales[r, 16] = (
                const(abs(r) / (65536 if r < 0 else 32768), "f"),
                const(zero, dtype),
            )
        return scales[r, 16]
    if wide and not unsigned and narrow:
        if (r, 8) not in scales:
            scales[r, 8] = (const(abs(r) / 128, "f"), const(0, "int8"))
        return scales[r, 8]
    if r not in scales:
        scales[r] = (
            const(abs(r) / (256 if r < 0 else 128), "f"),
            const(0 if r < 0 else 128, "uint8"),
        )
    return scales[r]


def quant(a, r):
    return np.clip(
        np.rint(a * (256 if r < 0 else 128) / abs(r)) + (0 if r < 0 else 128), 0, 255
    )


def weight(a, r=None, matrix=False):
    a = np.asarray(a)
    if floating:
        return const(a, ftype), 1
    r = r or float(max(abs(a).max() * 128 / 127, 1e-6))
    if wide and not matrix:
        sc, zero = params(r)
        factor = 65536 if r < 0 else 32768
        code = np.clip(np.rint(a * factor / abs(r)) + (0 if r < 0 else 32768), 0, 65535)
        return const(code - (0 if unsigned else 32768), dtype), r
    if wide and not unsigned:
        return const(quant(a, r) - 128, "int8"), r, True
    return const(quant(a, r), "uint8"), r, True


def dq(x):
    if floating:
        return x[0]
    return node("DequantizeLinear", [x[0], *params(x[1], len(x) == 3)])


def op(k, x, r=None, b=None, extra=(), out=None, **kw):
    r = r or x[1]
    a = [dq(x)]
    if b is not None:
        a.append(dq(b))
    if floating:
        return node(k, a + list(extra), out, **kw), r
    y = node(k, a + list(extra), **kw)
    return node("QuantizeLinear", [y, *params(r)], out), r


def reshape(x, *dims, out=None):
    return op("Reshape", x, extra=[const(dims, "int64")], out=out)


def tr(x, *perm):
    return op("Transpose", x, perm=perm)


def sl(x, l, u, axis=1):
    return op("Slice", x, extra=[const([k], "int64") for k in (l, u, axis)])


def cat(xs, axis=1, r=None, out=None):
    r = r or xs[0][1]
    if floating:
        return node("Concat", [dq(x) for x in xs], out, axis=axis), r
    y = node("Concat", [dq(x) for x in xs], axis=axis)
    return node("QuantizeLinear", [y, *params(r)], out), r


def add(x, y, r=8):
    return op("Add", x, r, y)


def mul(x, y, r=8, out=None):
    return op("Mul", x, r, y, out=out)


def mm(x, w, r=8):
    return op("MatMul", x, r, w)


def soft(x):
    return op("Softmax", x, -1, axis=-1)


def dense(x, i, r=8):
    w = par(i)
    w = w.T if i in (342, 345, 348) else w
    return add(proj8(x, w, r), weight(par(i, 2)), r)


def proj8(x, w, r=8):
    if not wide:
        return mm(x, weight(w, matrix=True), r)
    # Equalize columns before quantization to keep QAT channel resolution.
    scale = np.maximum(abs(w).max(axis=0), 1e-8)
    factor = scale / scale.max()
    return mul(mm(x, weight(w / factor, matrix=True), r * 4), weight(factor), r)


def norm(x, i):
    # Channelwise RMS, with quantized arithmetic.
    sq = mul(x, x, -16)
    avg = op("ReduceMean", sq, -8, axes=[1], keepdims=1)
    root = op("Sqrt", add(avg, weight([0.001 if wide or floating else 0.03125]), -8), -4)
    return mul(op("Div", x, 4, root), weight(par(i)), 4)


def mask(indices):
    return reshape(
        op("Gather", valid, extra=[const(indices, "int64")], axis=0), 1, 1, len(indices)
    )


def att(q, k, v, invalid=None):
    score = mm(q, tr(k, 0, 2, 1), 16)
    score = mul(score, weight([0.5]), 8)
    if invalid is not None:
        score = add(score, mul(invalid, weight([3.0]), 20), 24)
    return mm(soft(score), v, 6)


def rotary(k, tag):
    c, s = [
        weight(
            A["base.actor." + tag + "." + f].reshape(1, -1, 2)[
                :, :: -1 if tag == "local" else 1, :
            ]
        )
        for f in ("cos", "sin")
    ]
    x, y = sl(k, 0, 2, 2), sl(k, 2, 4, 2)
    return cat([add(mul(x, c), mul(y, s)), op("Sub", mul(y, c), 8, mul(x, s))], 2)


def tokens(t, size=17):
    return tr(reshape(t, size, 8, 8), 1, 0, 2)


def take(t, i):
    return op("Gather", t, extra=[const(par(i), "int64")], axis=0)


# Keep two chronological windows in one recurrent tensor. The new key/value row
# participates in attention immediately and replaces the oldest row on the next step.
def temporal(q, kv, b):
    start, end = (0, 16) if b == 1 else (16, 528)
    old = sl(memory, start, end, 0)
    seq = cat([old, reshape(kv, 1, 64)], 0)
    updated.append(sl(seq, 1, end - start + 1, 0))
    if b == 1:
        t = mul(tokens(seq), weight([1.0]), 6)
        return reshape(
            att(
                q,
                rotary(sl(t, 0, 4, 2), "local"),
                sl(t, 4, 8, 2),
                mask(np.arange(496, 513)),
            ),
            8,
            16,
        )
    # Four disjoint attention reductions in place of CumSum + Pad.
    hist = tokens(old, 512)
    logits = mul(sl(hist, 0, 4, 2), weight(par(194).reshape(8, 1, 4)), 8)
    logits = mm(reshape(logits, 4096, 4), weight(np.ones((4, 1)) / 6, matrix=True), 4)
    logits = mul(op("Tanh", reshape(logits, 8, 1, 512), 1), weight([3]), 4)
    pools = []
    for a, z in [(480, 512), (384, 480), (256, 384), (0, 256)]:
        pools.append(mm(soft(sl(logits, a, z, 2)), sl(hist, a, z, 1), 6))
    pooled = cat(pools)
    heads = []
    for j, i in enumerate((298, 272, 247, 190)):
        t = cat([tokens(take(seq, i), len(par(i))), pooled])
        heads.append(
            att(
                sl(q, j, j + 1),
                rotary(sl(t, 0, 4, 2), "scales." + str(j)),
                sl(t, 4, 8, 2),
                mask(np.r_[par(i), [480, 384, 256, 0]]),
            )
        )
    return reshape(cat(heads), 8, 16)


updated = []
memory = sl(("state", 6), 0, 528, 0)
flags = reshape(sl(("state", 6), 528, 536, 0), 512, 1)
valid = cat([flags, weight([[0]], 6)], 0)

# Merge eight independent embeddings into a single sparse matrix.
w = np.zeros((60, 128))
bias = par(51).copy()
offset = 0
for j, i in enumerate(range(27, 49, 3)):
    a = par(i)
    w[offset : offset + len(a), j * 16 : j * 16 + 16] = a
    offset += len(a)
    bias[j] += par(i, 2)
raw = ("x", 8)
xy = sl(raw, 57, 59)
length = op("Sqrt", mm(mul(xy, xy, -32), weight(np.ones((2, 1)), matrix=True), -32), -8)
den = add(op("Relu", add(length, weight([-1]), 8), 8), weight([1]), 8)
xy = op("Div", xy, 2, den)
z = sl(raw, 59, 60)
z = op("Relu", z, 8)
z = op("Sub", z, 8, op("Relu", add(z, weight([-1])), 8))
raw = cat([sl(raw, 0, 57), xy, z])
x = add(reshape(proj8(raw, w * par(24).reshape(60, 1), 4), 8, 16), weight(bias), 4)
for b, (qi, oi, fi, di) in enumerate(
    [(58, 73, 81, 89), (98, 123, 131, 139), (148, 163, 171, 179), (187, 322, 330, 338)]
):
    if b in (1, 2):
        x = add(x, weight(par(91 if b == 1 else 141)))
    proj = proj8(norm(x, qi - 1), par(qi), 6)
    q = reshape(sl(proj, 0, 16), 8, 4, 4)
    kv = sl(proj, 16, 24)
    if b % 2:
        a = temporal(q, kv, b)
    else:
        k = reshape(sl(kv, 0, 4), 1, 8, 4)
        v = reshape(sl(kv, 4, 8), 1, 8, 4)
        a = reshape(tr(att(tr(q, 1, 0, 2), k, v), 1, 0, 2), 8, 16)
    x = add(x, proj8(a, par(oi)))
    ff = proj8(norm(x, fi - 1), par(fi))
    l = sl(ff, 0, 32)
    r = sl(ff, 32, 64)
    act = mul(mul(l, op("Sigmoid", l, -1)), r)
    x = add(x, proj8(act, par(di)))
cat(updated + [reshape(sl(valid, 1, 513, 0), 8, 64)], 0, out="next")
x = reshape(x, 1, 128)
v = x
for i in (342, 345):
    v = dense(v, i)
    v = mul(v, op("Sigmoid", v, -1))
x = cat([x, dense(v, 348)])
for i in (350, 352, 354):
    x = op("Tanh", dense(x, i, 6), 1)


# Asymmetric command scaling with dead zone.
def pos(x):
    return op("Relu", add(x, weight([-0.02]), 1), 1)


neg = mul(pos(mul(x, weight([-1]), 1)), weight(-par(363) / 0.98), 5)
op("Add", neg, 5, mul(pos(x), weight(par(363, 2) / 0.98), 5), out="y")


def vi(name, dims):
    return h.make_tensor_value_info(
        name,
        {"htp8": 2, "htp16": 5, "htpu16": 1, "htpfp16": 10, "htprelax": 1}[mode],
        dims,
    )


if unsigned:
    for n in nodes:
        for i, k in enumerate(n.input):
            if k in ("x", "state"):
                n.input[i] = k + "_q"
        if n.output[0] in ("y", "next"):
            n.output[0] += "_q"
    for k, r in [("x", 8), ("state", 6)]:
        nodes.insert(
            0,
            h.make_node(
                "QuantizeLinear",
                [k, *params(r)],
                [k + "_q"],
                domain="com.microsoft",
                name=k + "Q",
            ),
        )
    for k, r in [("y", 5), ("next", 6)]:
        node("DequantizeLinear", [k + "_q", *params(r)], k)
graph = h.make_graph(
    nodes,
    "UniversalC",
    [vi("x", [1, 60]), vi("state", [536, 64])],
    [vi("y", [1, 8]), vi("next", [536, 64])],
    init,
)
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)])
if wide:
    model.opset_import.append(h.make_opsetid("com.microsoft", 1))
o.checker.check_model(model, full_check=True)
o.save(model, p / (mode + ".onnx"))
print(len(nodes))
