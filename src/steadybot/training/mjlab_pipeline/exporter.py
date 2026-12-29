"""Export an rsl_rl checkpoint as a self-describing bounded ONNX policy."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from steadybot.domain.motion import DEFAULT_MORPHOLOGY


ACTOR_OBSERVATION_TERMS = (
    ("gyro", 3),
    ("accelerometer", 3),
    ("projected_gravity", 3),
    ("joint_position", 8),
    ("joint_velocity", 8),
    ("active_joint_mask", 8),
    ("command", 3),
    ("previous_applied_action", 8),
    ("encoder_forward_speed", 1),
)


def _with_mit_output(base, infos):
    profile = infos.get("mit_mode")
    if not profile:
        return base, "normalized_torque"
    import torch
    from .mit import motor_rows

    cfg = infos["actuator_config"]
    rows = motor_rows(profile, cfg.get("knee_max_deg", 26))
    wheel=cfg.get("wheel_velocity")
    if wheel or cfg.get("wheel_torque"):
        rows.append(rows[3])

    class MixedPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            for index, key in enumerate(("negative", "positive")):
                # Velocity outputs use the checkpoint command range on both wheels.
                values = [abs(row[index]) if row[2] else (
                    wheel["limit_rad_s"] if wheel else cfg["torque_limits_nm"][i]
                ) for i, row in enumerate(rows)]
                if not wheel and not cfg.get("wheel_torque"):
                    values.append(0.)
                self.register_buffer(key, torch.tensor(values, dtype=torch.float32))

        def forward(self, observation, *memory):
            if infos.get("jump"):
                from .jump import bound_xyz
                observation = torch.cat((observation[..., :-3],bound_xyz(observation[..., -3:])), -1)
            result = self.base(observation, *memory)
            action = result[0] if memory else result
            dead = cfg["dead_zone"]
            action = action.sign() * (action.abs() - dead).clamp_min(0.) / (1. - dead)
            command = action * torch.where(action < 0, self.negative, self.positive)
            return (command, *result[1:]) if memory else command

    return MixedPolicy().eval(), "joint_rad_wheel_rad_s" if wheel else "joint_position_rad_wheel_torque_nm"


def _describe_mit(manifest, infos):
    profile = infos.get("mit_mode")
    if profile:
        from .robot import ACTUATED_JOINT_NAMES
        cfg = infos["actuator_config"]
        manifest.update(format_version=4, control_mode="mit_mode", mit_mode=profile,
                        action_order=[*ACTUATED_JOINT_NAMES, "reserved"],
                        output_units=["rad", "rad", "Nm", "rad", "rad", "rad", "Nm", "inactive"],
                        dead_zone=cfg["dead_zone"], desired_velocity_rad_s=0., leg_feedforward_nm=0.,
                        previous_requested_action="normalized_after_dead_zone",
                        previous_applied_action="normalized_delivered_torque")


def export_rsl_checkpoint(
    task_id: str, checkpoint: Path, output: Path, *, seed: int = 1234, quantization=None, include_velocity=False
) -> dict[str, object]:
    import onnxruntime as ort
    import torch
    import mjlab.tasks  # noqa: F401 - registers built-in and plugin tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    class BoundedOnnxPolicy(torch.nn.Module):
        def __init__(self, actor) -> None:
            super().__init__()
            self.actor = actor.as_onnx(verbose=False)

        def forward(self, observation):
            # The bound is part of the deployable graph and matches the 8D
            # normalized torque contract used by MotionHandler.
            return torch.tanh(self.actor(observation))

    checkpoint = checkpoint.resolve()
    output = output.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if include_velocity and not (saved.get("infos") or {}).get("velocity_estimation",{}).get("enabled"):
        raise ValueError("Velocity output requires a trained velocity head")
    if "ids" in saved["actor_state_dict"] or any(k in saved["actor_state_dict"] for k in ("blocks.0.relative_bias","blocks.0.gates.weight")):
        return export_transformer_checkpoint(task_id, checkpoint, output, saved, seed, quantization, include_velocity)
    infos = saved.get("infos") or {}
    if quantization == "int8":
        raise ValueError("INT8 requires a spatial transformer")
    if saved["actor_state_dict"]["mlp.0.weight"].shape[1] != 45:
        raise ValueError("experimental observation layout is not supported by the 45-input deployment contract")
    del saved
    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)
    if infos.get("mit_mode"):
        from .config_overlay import apply_overlay, load_overlay
        from .env_cfg import apply_scenario_program
        from .scenario_dsl import load_scenario_program
        apply_scenario_program(env_cfg, load_scenario_program(checkpoint.parent / "scenario.json"))
        apply_overlay(env_cfg, agent_cfg, load_overlay(checkpoint.parent / "training.json"))
    env_cfg.scene.num_envs = 1
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
    actor = runner.alg.get_policy()
    policy, output_name = _with_mit_output(BoundedOnnxPolicy(actor).cpu().eval(), infos)
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 45), dtype=torch.float32)
    torch.onnx.export(
        policy,
        dummy,
        str(output),
        input_names=["observation"],
        output_names=[output_name],
        dynamic_axes={"observation": {0: "batch"}, output_name: {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )

    rng = np.random.default_rng(seed)
    corpus = rng.normal(0.0, 0.5, size=(257, 45)).astype(np.float32)
    with torch.no_grad():
        expected = policy(torch.from_numpy(corpus)).numpy()
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    actual = session.run([output_name], {"observation": corpus})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if max_error > 1e-5:
        env.close()
        raise RuntimeError(f"ONNX parity failed: max error {max_error:.3g} > 1e-5")

    manifest = {
        "format_version": 1,
        "backend": "mjlab-rsl-rl",
        "task_id": task_id,
        "checkpoint": str(checkpoint),
        "status": "experimental",
        "deployable": False,
        "deployable_blocker": "actuator parameters are uncalibrated",
        "morphology_schema_version": DEFAULT_MORPHOLOGY.schema_version,
        "morphology_hash": DEFAULT_MORPHOLOGY.schema_hash,
        "schema_hash": DEFAULT_MORPHOLOGY.schema_hash,
        "observation_size": 45,
        "input_size": 45,
        "observation_terms": ACTOR_OBSERVATION_TERMS,
        "action_size": 8,
        "output_size": 8,
        "action_order": [spec.actuator_id.value for spec in DEFAULT_MORPHOLOGY.actuators],
        "inactive_action_indices": [7],
        "hip_roll_common": {
            "action_index": 3,
            "working_range_deg": [-8.0, 8.0],
            "hard_range_deg": [-10.0, 10.0],
            "calibrated": False,
        },
        "input_name": "observation",
        "output_name": output_name,
        "output_activation": "tanh",
        "parity_seed": seed,
        "parity_max_abs_error": max_error,
    }
    _describe_mit(manifest, infos)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env.close()
    return {"onnx": str(output), "manifest": str(manifest_path), **manifest}

def export_transformer_checkpoint(task_id, checkpoint, output, saved, seed, quantization=None, include_velocity=False):
    import torch
    import onnxruntime as ort
    from tensordict import TensorDict
    from .transformer import RecurrentTransformer, StatefulTorquePolicy, PursuitTransformer, SpatialPursuitTransformer

    if saved.get("infos", {}).get("morphology_hash") != DEFAULT_MORPHOLOGY.schema_hash:
        raise ValueError("checkpoint morphology mismatch")
    base_terms = ACTOR_OBSERVATION_TERMS
    extra_terms = []
    from .delta_actor import DeltaActor, DeltaTorquePolicy
    delta = "blocks.0.gates.weight" in saved["actor_state_dict"]
    actor_type = DeltaActor if delta else RecurrentTransformer
    target_projection = saved["actor_state_dict"].get("embedding.target.weight")
    if target_projection is not None:
        extra_terms.append(("target_features", 6))
        actor_type = PursuitTransformer
    elif "embedding.0.weight" in saved["actor_state_dict"] and saved["actor_state_dict"]["embedding.0.weight"].ndim == 2 and not delta:
        width = saved["actor_state_dict"]["embedding.0.weight"].shape[1]
        if width == 65 and saved["infos"].get("jump", {}).get("residual"):
            extra_terms.append(("jump_phase_state", 12))
        if width in (53,65):
            base_terms = tuple(term for term in base_terms if term[0] != "command")
        else:
            extra_terms.append(("target_features", 6))
        extra_terms.append(("travel_direction_xyz", 3))
        actor_type = SpatialPursuitTransformer
    terms = (*base_terms, ("previous_requested_action", 8), *extra_terms)
    info = saved["infos"]
    options = {}
    universal=bool((info.get("jump") or {}).get("universal"))
    if universal:
        from .universal_model import Universal,WIDTHS
        actor_type=Universal
        terms=list(zip(("body","left_hip","right_hip","left_knee","right_knee","wheels","rolls","radar_xyz"),WIDTHS))
        options["velocity_estimation"]=info["velocity_estimation"]
    elif info.get("sensor_profile") or info.get("velocity_estimation"):
        from .velocity import TERMS, settings
        if (info.get("sensor_profile") != "physical_v1" or info.get("velocity_schema") != 1
                or actor_type is not SpatialPursuitTransformer or width != 64):
            raise ValueError("Invalid physical profile")
        terms = TERMS
        options["velocity_estimation"] = settings({"observations":info,"velocity_estimation":info["velocity_estimation"]})
    obs = torch.zeros(1, sum(size for _, size in terms))
    actor = actor_type(TensorDict({"actor": obs}, batch_size=[1]),
        {"actor": ["actor"]}, "actor", 8, hidden_dims=(128,128), activation="tanh",
        distribution_cfg={"class_name":"GaussianDistribution","init_std":0.2}, **options)
    actor.load_state_dict(saved["actor_state_dict"])
    quantization = quantization or saved.get("infos", {}).get("compute", {}).get("quantization", "none")
    fine_commands = universal and quantization == "int8" and info.get("compute", {}).get("fine_commands", False)
    if quantization == "int8":
        if not universal and actor_type is not SpatialPursuitTransformer:
            raise ValueError("INT8 requires a spatial transformer")
        from .precision import configure_precision
        configure_precision(actor, quantization="int8", export=True, fine_commands=fine_commands,
                            precise_export=bool((saved["infos"].get("jump") or {}).get("residual")))
    if options and quantization == "int8":
        from .precision import ExportTanh
        for block in actor.blocks:
            block.export_precision = True
        if universal:
            for block in actor.blocks:
                block.norm.export_precision = block.ff[0].export_precision = True
        for layer in actor.mlp:
            if isinstance(layer, torch.nn.Tanh):
                layer.__class__ = ExportTanh
    if options and info["velocity_estimation"]["mode"] == "auxiliary" and not include_velocity:
        actor.velocity_head = None
    graph = (DeltaTorquePolicy(actor) if delta else StatefulTorquePolicy(actor, include_velocity)).eval()
    memory = torch.zeros(2,4,16,16) if delta else torch.zeros(2,16,1,actor.width)
    if universal:
        memory = actor.empty_state(obs, 1)[:-1]
    length = torch.zeros(1, dtype=torch.long)
    inputs = ["observation", "memory", "length"]
    outputs = ["normalized_torque", "next_memory", "next_length"]
    if include_velocity:
        outputs.append("body_velocity_m_s")
    graph, outputs[0] = _with_mit_output(graph, saved["infos"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if delta:
        inputs, outputs = inputs[:2], outputs[:2]
    torch.onnx.export(graph, (obs, memory) if delta else (obs, memory, length), str(output), input_names=inputs,
                      output_names=outputs, opset_version=18, dynamo=False,
                      do_constant_folding=not (saved["infos"].get("jump") or {}).get("residual",False))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(seed)
    error = 0.0
    with torch.no_grad():
        for episode_steps in ((520, 5) if universal else (103, 5, 148) if options else (37, 5, 23)):
            h, n = memory, length
            oh, on = memory.numpy(), length.numpy()
            for _ in range(episode_steps):
                x = torch.randn(obs.shape, generator=generator)
                if delta:
                    y, h = graph(x,h)
                    oy, oh = session.run(outputs, dict(zip(inputs,(x.numpy(),oh))))
                else:
                    y, h, n, *v = graph(x, h, n)
                    oy, oh, on, *ov = session.run(outputs, dict(zip(inputs, (x.numpy(), oh, on))))
                    if include_velocity:
                        np.testing.assert_allclose(v[0].numpy(), ov[0], atol=1e-5, rtol=0)
                        error = max(error, float(np.max(np.abs(v[0].numpy()-ov[0]))))
                error = max(error, float(np.max(np.abs(y.numpy()-oy))), float(np.max(np.abs(h.numpy()-oh))))
                np.testing.assert_array_equal(n.numpy(), on)
    if not np.isfinite(error) or error > 1e-5:
        raise RuntimeError(f"recurrent ONNX parity error {error}")
    manifest = dict(memory_length_input=not delta, format_version=3 if delta else 2, backend="mjlab-rsl-rl", task_id=task_id,
                    checkpoint=str(checkpoint), deployable=False, status="experimental",
                    schema_hash=DEFAULT_MORPHOLOGY.schema_hash, input_size=obs.shape[-1], output_size=8,
                    observation_terms=terms,
                    memory_shape=list(memory.shape), input_name=inputs[0], output_name=outputs[0],
                    quantization=quantization, model_bytes=output.stat().st_size,
                    parity_seed=seed, parity_max_abs_error=error)
    _describe_mit(manifest, saved["infos"])
    if saved["infos"].get("jump"):
        if saved["infos"]["jump"].get("residual"):
            manifest.update(jump_phase_state=["idle","crouch","thrust","flight","landing","recovery",
                "phase_seconds_capped_1","left_support","right_support","com_vz_m_s","left_length_m","right_length_m"],
                jump_assistance=0)
        if "common_preload_z" in saved["infos"]["jump"]:
            manifest.update(jump_z_input="For Z > 0.5 use common_preload_z except in thrust. Keep raw Z for motor gains.",
                            jump_kp="During grounded thrust only, multiply hip and knee Kp by min_push_gain + (1-min_push_gain)*(2*Z-1).")
        manifest.update(geometry=saved["infos"]["geometry"], jump=saved["infos"]["jump"],
                        travel_direction_xyz=dict(xy_max_norm=1., z_range=[0.,1.], neutral=.2,
                                                  jump_above=.5, independent_z=True))
    if universal:
        from .robot import OBSERVED_JOINT_NAMES
        if fine_commands:
            from .precision import XY_STEP
            manifest.update(fine_commands=True, radar_z_quantization_step=6. / 127, xy_residual_step=XY_STEP)
        for key in ("jump_phase_state","jump_z_input","jump_kp","previous_applied_action","desired_velocity_rad_s"):
            manifest.pop(key,None)
        direct = info["actuator_config"].get("wheel_torque")
        manifest.update(sensor_profile="universal_60",action_order=list(OBSERVED_JOINT_NAMES),
            output_units=["rad","rad","Nm" if direct else "rad/s","rad"]*2,control_period_s=.02,
            velocity_estimation=info["velocity_estimation"],wheel=direct or info["actuator_config"]["wheel_velocity"],
            wheel_command_indices=[2, 6], wheel_command_scaling="already_scaled_nm" if direct else "already_scaled_rad_s",
            knee_limits_deg=[-62, info["actuator_config"].get("knee_max_deg", 26)],
            velocity_output="body_velocity_m_s" if include_velocity else None)
    elif options:
        manifest.pop("previous_applied_action", None)
        manifest["jump_phase_state"].remove("com_vz_m_s")
        manifest.update(sensor_profile="physical_v1", velocity_estimation=info["velocity_estimation"],
                        velocity_output="body_velocity_m_s" if include_velocity else None,
                        motor_current="signed A / current_limit_a, last slot zero",
                        phase_source="velocity.Sensors, binary wheel switches", control_period_s=0.02)
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"onnx":str(output), **manifest}
