"""Exercise the recurrent split and the channel ordering without a phone."""

from pathlib import Path
import numpy as np
import onnxruntime as rt

assets = Path(__file__).parent / "app/src/main/assets"
opts = rt.SessionOptions()
opts.intra_op_num_threads = 1


def model(name):
    return rt.InferenceSession(
        str(assets / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"]
    )


full, fast, front, back, lean, head, tail = map(
    model, ["policy", "fast", "front", "back", "lean", "head", "tail"]
)
partials = {k: model(f"h{k}") for k in (32, 64, 96, 128)}
w = np.fromfile(assets / "weight.bin", "<f4").reshape(128, 131)
data = np.fromfile(assets / "test.bin", "<f4").reshape(540, 68)


# Each graph starts from its own empty state so recurrent drift remains visible.
def empty():
    return np.zeros((528, 1, 64), "f"), np.zeros(1, np.int64)


def step(s, x, state):
    return s.run(None, dict(observation=x, memory=state[0], length=state[1]))


def finish(s, x, v):
    return s.run(None, {"observation": x, s.get_inputs()[0].name: v})[0]


a, b, c, d = [empty() for _ in range(4)]
errors = []
for i, row in enumerate(data):
    x = row[None, :60]
    ref, *a = step(full, x, a)
    np.testing.assert_allclose(ref, row[None, 60:], atol=1e-5, rtol=0)
    y, *b = step(fast, x, b)
    u, *c = step(front, x, c)
    np.testing.assert_allclose(b[0], c[0], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(b[1], c[1])
    raw = u @ w.T
    split = finish(back, x, raw)
    np.testing.assert_allclose(split, y, atol=1e-5, rtol=0)
    for k, s in partials.items():
        quant = s.run(None, {"x": (u + 128).astype("uint8")})[0]
        np.testing.assert_array_equal(
            quant, np.clip(np.rint(raw[:, :k] / 512) + 128, 0, 255)
        )
    v, *d = step(lean, x, d)
    command = head.run(None, {"x": (v + 128).astype("uint8")})[0]
    output = finish(tail, x, (command.astype("f") - 128) / 128)
    assert np.isfinite(output).all()
    errors.append(np.max(abs(output - ref)))
print("540 recurrent samples passed. Head max deviation", max(errors))

# Strict HTP graph: the trailing eight rows carry 512 validity bytes. The
# CPU execution below is a separate structural test, not a latency result.
htp = model("htp8")
state = np.zeros((536, 64), dtype=np.uint8)
state[:528] = 128
diff = []
for i, row in enumerate(data):
    sample = np.clip(np.floor(row[None, :60] * 16 + 128.5), 0, 255).astype(np.uint8)
    y, nxt = htp.run(None, {"x": sample, "state": state})
    np.testing.assert_array_equal(nxt[:15], state[1:16])
    np.testing.assert_array_equal(nxt[16:527], state[17:528])
    flags = nxt[528:].ravel()
    assert np.all(flags[max(511 - i, 0) :] == 128)
    assert np.all(flags[: max(511 - i, 0)] == 0)
    state = nxt
    diff.append((y.astype("f")[0] - 128) * 5 / 128 - row[60:])
print("Full graph RMS", np.sqrt(np.mean(np.square(diff))), "max", np.max(np.abs(diff)))
assert np.max(np.abs(diff)) < 1.0

# Check the graph interfaces and recurrent state before trying on the device.
import onnx

for name, kind, memtype in [
    ("htp16", 5, 5),
    ("htpu16", 1, 4),
    ("htpfp16", 10, 10),
    ("htprelax", 1, 1),
]:
    path = assets / (name + ".onnx")
    graph = onnx.load(path).graph
    assert all(
        v.type.tensor_type.elem_type == kind for v in [*graph.input, *graph.output]
    )
    if name == "htpu16":
        init = {i.name: i for i in graph.initializer}
        assert any(
            n.op_type == "QuantizeLinear"
            and n.input[0] == "state"
            and init[n.input[2]].data_type == memtype
            for n in graph.node
        )
    session = model(name)
    dt = {1: np.float32, 5: np.int16, 10: np.float16}[kind]
    state = np.zeros((536, 64), dt)
    state[528:] = -32768 if kind == 5 else -6
    deviations = []
    for i, row in enumerate(data):
        sample = row[None, :60]
        if kind == 5:
            sample = np.clip(np.floor(sample * 4096 + 0.5), -32768, 32767)
        y, nxt = session.run(None, {"x": sample.astype(dt), "state": state})
        assert np.isfinite(y).all() and np.isfinite(nxt).all()
        np.testing.assert_array_equal(nxt[:15], state[1:16])
        np.testing.assert_array_equal(nxt[16:527], state[17:528])
        assert (nxt[528:].ravel() == 0).sum() == min(512, i + 1)
        state = nxt
        deviations.append(y.astype("f")[0] * (5 / 32768 if kind == 5 else 1) - row[60:])
    print(name, "reference runtime RMS", np.sqrt(np.mean(np.square(deviations))))
