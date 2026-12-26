import onnx as o, onnxruntime as rt, numpy as np
from onnx import helper as h, numpy_helper as nh
from pathlib import Path

p = Path(__file__).parent / "app/src/main/assets"
m = o.load(p / "policy.onnx")
opt = rt.SessionOptions()
opt.intra_op_num_threads = 1


def run(m):
    return rt.InferenceSession(
        m.SerializeToString(), opt, providers=["CPUExecutionProvider"]
    )


s = run(m)
# Keep this seed and record layout in sync with the Android accuracy check.
# The 540 steps fill the 512-step window and exercise history eviction.
x = np.random.default_rng(42).standard_normal((540, 60), dtype=np.float32)
mem = np.zeros((528, 1, 64), "f")
l = np.zeros(1, "int64")
with open(p / "test.bin", "wb") as f:
    for a in x:
        y, mem, l = s.run(None, dict(observation=a[None], memory=mem, length=l))
        a.tofile(f)
        y.tofile(f)
n = next(n for n in m.graph.node if n.name == "/base/mlp/mlp.0/MatMul")


def val(k, shape):
    return h.make_tensor_value_info(k, 1, shape)


m.graph.output.append(val(n.input[1], None))
w = run(m).run([n.input[1]], dict(observation=x[:1], memory=mem, length=l))[0]
print(w.shape)
w.T.copy().tofile(p / "weight.bin")
# Remove double precision casts unsupported by QNN.
m = o.load(p / "policy.onnx")
for t in list(m.graph.initializer) + [
    a.t for n in m.graph.node for a in n.attribute if a.type == 4
]:
    if t.data_type == 11:
        t.CopyFrom(nh.from_array(nh.to_array(t).astype("f"), t.name))
for node in m.graph.node:
    for a in node.attribute:
        if a.name == "to" and a.i == 11:
            a.i = 1
del m.graph.value_info[:]
run(m)
o.save(m, p / "fast.onnx")


def const(n, v, t):
    return nh.from_array(np.array(v, dtype=t), n)


for cut in (32, 64, 96, 128):
    nodes = [
        h.make_node("DequantizeLinear", [q, "s", "z"], [q + "f"]) for q in ["x", "w"]
    ]
    nodes += [
        h.make_node("MatMul", ["xf", "wf"], ["prod"]),
        h.make_node("QuantizeLinear", ["prod", "scale", "z"], ["y"]),
    ]
    graph = h.make_graph(
        nodes,
        "int8",
        [h.make_tensor_value_info("x", 2, [1, 131])],
        [h.make_tensor_value_info("y", 2, [1, cut])],
        [
            const("w", w[:, :cut] + 128, "uint8"),
            const("s", 1, "f"),
            const("z", 128, "uint8"),
            const("scale", 512, "f"),
        ],
    )
    o.save(
        h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)]),
        p / f"h{cut}.onnx",
    )
# Explicit graph cut at the first linear projection of the motor head.
first = "/base/mlp/mlp.0/"
keys = [first + "Clip_output_0", first + "MatMul_output_0"]
m = o.shape_inference.infer_shapes(m)
for v in m.graph.value_info:
    if v.name in keys:
        v.CopyFrom(val(v.name, [1, 131 if v.name == keys[0] else 128]))
e = o.utils.Extractor(m)
for name, inputs, outputs in [
    (
        "front",
        ["observation", "memory", "length"],
        [keys[0], "next_memory", "next_length"],
    ),
    ("back", [keys[1], "observation"], [m.graph.output[0].name]),
]:
    sub = e.extract_model(inputs, outputs)
    print(name, [(i.name, i.shape) for i in run(sub).get_inputs()])
    o.save(sub, p / (name + ".onnx"))
# Collapse simulated quantization into static float matrices for an experimental
# FP16-capable graph. Activation rounding is deliberately omitted.
nodes = list(m.graph.node)
src = {y: n for n in nodes for y in n.output}
targets = []
for n in nodes:
    if n.op_type != "MatMul" or "Clip" not in n.input[0]:
        continue
    div = src[src[src[n.input[0]].input[0]].input[0]]
    mul = next(
        z
        for z in nodes
        if z.op_type == "Mul"
        and z.input[0] in src
        and src[z.input[0]].op_type == "Cast"
        and src[z.input[0]].input[0] == n.output[0]
    )
    targets.append((n, div, mul))
names = list(
    dict.fromkeys(
        k for n, d, b in targets for k in (n.input[1], d.input[1], b.input[1])
    )
)
tmp = o.ModelProto()
tmp.CopyFrom(m)
tmp.graph.output.extend([val(k, None) for k in names])
values = dict(
    zip(names, run(tmp).run(names, dict(observation=x[:1], memory=mem, length=l)))
)
for n, d, b in targets:
    weight = values[n.input[1]] * values[b.input[1]] / values[d.input[1]]
    name = n.name + "_folded"
    m.graph.initializer.append(nh.from_array(weight.astype("f"), name))
    b.CopyFrom(
        h.make_node(
            "MatMul", [d.input[0], name], list(b.output), name=n.name + "_fused"
        )
    )
for i, z in enumerate(nodes):
    if z.op_type == "Sub" and nodes[i - 10].op_type == "Clip" and "/mlp/" in z.name:
        z.CopyFrom(h.make_node("Tanh", [nodes[i - 10].input[0]], list(z.output)))
m = o.utils.Extractor(m).extract_model(
    ["observation", "memory", "length"], [v.name for v in m.graph.output]
)
print(len(targets), len(m.graph.node))
run(m)
o.save(m, p / "fold.onnx")
# Keep the boundary activation quantizer for the split projection.
# Build the split directly from the original front, folding its other linears.
front = o.load(p / "front.onnx")
for n, d, b in targets:
    if n.name.startswith(first):
        continue
    for z in front.graph.node:
        if z.output[0] == b.output[0]:
            z.CopyFrom(b)
            front.graph.initializer.extend(
                [a for a in m.graph.initializer if a.name == b.input[1]]
            )
front = o.utils.Extractor(front).extract_model(
    ["observation", "memory", "length"], [v.name for v in front.graph.output]
)
run(front)
o.save(front, p / "lean.onnx")

# Compile three projections and their activations as a single HTP island.
# Original linear coefficients already include both input and weight scales.
src_model = o.load(p / "fast.onnx")
params = {t.name: nh.to_array(t) for t in src_model.graph.initializer}
head = []
init = [
    const("mid", 128, "uint8"),
    const("input_step", 6 / 127, "f"),
    const("out_step", 1 / 128, "f"),
    const("pre_step", 6 / 128, "f"),
]


def op(kind, ins, name, **attrs):
    head.append(h.make_node(kind, ins, [name], **attrs))
    return name


inp = "x"
step = 6 / 127
for j, (n, d, b) in enumerate(targets[-3:]):
    prefix = f"l{j}_"
    # Reuse the exported matrix rather than quantizing trained weights twice.
    raw = next(t for t in m.graph.initializer if t.name == n.name + "_folded")
    matrix = nh.to_array(raw)
    sw = np.max(abs(matrix)) / 127
    ib = params[f"base.actor.mlp.{j * 2}.bias"]
    init.extend(
        [
            const(
                prefix + "w", np.clip(np.rint(matrix / sw), -127, 127) + 128, "uint8"
            ),
            const(prefix + "ws", sw, "f"),
            const(prefix + "bias", np.rint(ib / (step * sw)), "int32"),
            const(prefix + "bs", step * sw, "f"),
            const(prefix + "zero", 0, "int32"),
        ]
    )
    act = op(
        "DequantizeLinear",
        [inp, "input_step" if j == 0 else "out_step", "mid"],
        prefix + "a",
    )
    wt = op("DequantizeLinear", [prefix + "w", prefix + "ws", "mid"], prefix + "weight")
    bias = op(
        "DequantizeLinear",
        [prefix + "bias", prefix + "bs", prefix + "zero"],
        prefix + "b",
    )
    linear = op("Gemm", [act, wt, bias], prefix + "lin")
    quant = op("QuantizeLinear", [linear, "pre_step", "mid"], prefix + "q")
    pre = op("DequantizeLinear", [quant, "pre_step", "mid"], prefix + "pre")
    act = op("Tanh", [pre], prefix + "t")
    inp = op(
        "QuantizeLinear", [act, "out_step", "mid"], "y" if j == 2 else prefix + "next"
    )
    step = 1 / 128
graph = h.make_graph(
    head,
    "motor",
    [h.make_tensor_value_info("x", 2, [1, 131])],
    [h.make_tensor_value_info("y", 2, [1, 8])],
    init,
)
motor = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)])
run(motor)
o.save(motor, p / "head.onnx")
tailkey = next(n.output[0] for n in src_model.graph.node if n.name == "/base/Tanh_1")
print(tailkey)
src_model = o.shape_inference.infer_shapes(src_model)
for vi in src_model.graph.value_info:
    if vi.name == tailkey:
        vi.CopyFrom(val(tailkey, [1, 8]))
tail = o.utils.Extractor(src_model).extract_model(
    [tailkey, "observation"], [src_model.graph.output[0].name]
)
run(tail)
o.save(tail, p / "tail.onnx")
