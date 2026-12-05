"""Export the portable MLP without making PyTorch a runtime dependency."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from steadybot.training.checkpoint import load_checkpoint


def export_checkpoint(checkpoint_path, output_path, *, schema_hash: str) -> Path:
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise RuntimeError("ONNX export requires the 'training' optional dependencies") from exc
    policy, metadata = load_checkpoint(checkpoint_path)
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    initializers = [
        numpy_helper.from_array(policy.observation_mean.astype(np.float32), "obs_mean"),
        numpy_helper.from_array(np.maximum(policy.observation_std, 1e-6).astype(np.float32), "obs_std"),
    ]
    nodes = [
        helper.make_node("Sub", ["observation", "obs_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "obs_std"], ["normalized"]),
    ]
    current = "normalized"
    for index, (weight, bias) in enumerate(zip(policy.weights, policy.biases)):
        w_name, b_name = f"weight_{index}", f"bias_{index}"
        affine, activated = f"affine_{index}", f"activation_{index}"
        initializers.extend((
            numpy_helper.from_array(weight.astype(np.float32), w_name),
            numpy_helper.from_array(bias.astype(np.float32), b_name),
        ))
        nodes.append(helper.make_node("MatMul", [current, w_name], [affine]))
        nodes.append(helper.make_node("Add", [affine, b_name], [activated+"_pre"]))
        nodes.append(helper.make_node("Tanh", [activated+"_pre"], [activated]))
        current = activated
    nodes.append(helper.make_node("Identity", [current], ["action"]))
    graph = helper.make_graph(
        nodes, "steadybot_compact_actor",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT,
                                       [None, policy.input_size])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT,
                                       [None, policy.output_size])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX Runtime is required for numerical export parity") from exc
    rng = np.random.default_rng(20260828)
    corpus = rng.normal(size=(64, policy.input_size)).astype(np.float32)
    expected = policy.infer(corpus)
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    actual = session.run(["action"], {"observation": corpus})[0]
    parity_error = float(np.max(np.abs(expected-actual)))
    if parity_error > 1e-5:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX numerical parity failed: max abs error {parity_error:.3g}")
    manifest = {
        "schema_version": 1,
        "schema_hash": schema_hash,
        "input_name": "observation",
        "output_name": "action",
        "input_size": policy.input_size,
        "output_size": policy.output_size,
        "checkpoint": str(Path(checkpoint_path).name),
        "metadata": metadata,
        "parity_max_abs_error": parity_error,
    }
    output_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8"
    )
    return output_path
