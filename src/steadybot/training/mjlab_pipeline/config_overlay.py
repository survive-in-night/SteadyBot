"""Strict JSON overlays for Python-defined MJLab task structure."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AdaptiveConfig:
    enabled: bool = True
    num_envs: int = 256
    minimum_envs: int = 16
    maximum_envs: int = 4096
    alignment: int = 8
    headroom_fraction: float = 0.15
    headroom_mib: int = 512


_TOP_LEVEL = {
    "extends", "seed", "adaptive", "environment", "simulation", "ppo", "compute",
    "rewards", "commands", "actuator", "randomization", "logger", "live_view", "observations", "velocity_estimation",
}
_ADAPTIVE = set(AdaptiveConfig.__dataclass_fields__)
_ENVIRONMENT = {"num_envs", "episode_length_s"}
_SIMULATION = {"timestep", "decimation", "iterations", "ls_iterations", "nconmax", "njmax"}
_PPO = {
    "learning_rate", "rollout_steps", "update_epochs", "num_mini_batches",
    "gamma", "gae_lambda", "clip_epsilon", "entropy_coefficient",
    "value_coefficient", "max_iterations", "checkpoint_every", "initial_action_std",
    "minimum_action_std", "maximum_action_std", "schedule",
    "lr_half_life_iterations", "minimum_learning_rate", "desired_kl",
}
_COMMANDS = {"vx_range", "vy_range", "yaw_rate_range", "standing_fraction", "resampling_time_range"}
_ACTUATOR = {
    "mit_mode", "delay_steps", "dead_zone", "response_time_s", "max_slew_nm_s",
    "battery_sag_fraction", "viscous_friction_nm_s_rad", "coulomb_friction_nm",
    "stribeck_friction_nm", "stribeck_speed_rad_s", "backlash_rad",
    "hip_roll_torque_limit_nm", "hip_roll_soft_limit_rad",
    "hip_roll_hard_limit_rad", "hip_roll_damping", "hip_roll_armature",
}
_RANDOMIZATION = {
    "strength_range", "battery_range", "response_time_scale_range",
    "dead_zone_range", "thermal_scale_range", "delay_jitter_steps",
}
_LIVE_VIEW = {"enabled", "backend", "sample_envs", "fps", "auto_open"}


def _reject_unknown(data: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown {context} keys: {sorted(unknown)}")


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_overlay(path: Path, *, mit_mode: bool = False) -> dict[str, Any]:
    path = path.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("training overlay must be a JSON object")
    parent = data.pop("extends", None)
    merged = load_overlay(path.parent / parent) if parent else {}
    enable_mit = data.pop("mit_mode", False)
    if type(enable_mit) is not bool:
        raise ValueError("mit_mode must be boolean")
    from copy import deepcopy
    from .hardware import ROBOT, ROOT
    if path == ROOT / "config/training/actuators/mit.json":
        data["actuator"] = {"mit_mode": deepcopy(ROBOT["mit_mode"])}
    merged = _merge(merged, data)
    if (mit_mode or enable_mit) and "mit_mode" not in merged.get("actuator", {}):
        profile = Path(__file__).resolve().parents[4] / "config/training/actuators/mit.json"
        merged = _merge(merged, load_overlay(profile))
    if path.is_relative_to(ROOT / "modes") or path.is_relative_to(ROOT / "config/training"):
        shared = dict(ROBOT["actuator"])
        if "mit_mode" in merged.get("actuator", {}):
            shared["mit_mode"] = deepcopy(ROBOT["mit_mode"])
        merged = _merge(merged, {"actuator": shared})
    _reject_unknown(merged, _TOP_LEVEL - {"extends"}, "top-level")
    for key, allowed in (
        ("adaptive", _ADAPTIVE), ("environment", _ENVIRONMENT),
        ("simulation", _SIMULATION), ("ppo", _PPO),
        ("commands", _COMMANDS), ("actuator", _ACTUATOR),
        ("randomization", _RANDOMIZATION),
        ("live_view", _LIVE_VIEW), ("observations", {"requested_action_history", "actor_architecture", "direction_only", "sensor_profile"}),
    ):
        if key in merged:
            if not isinstance(merged[key], dict):
                raise ValueError(f"{key} must be an object")
            _reject_unknown(merged[key], allowed, key)
    if "mit_mode" in merged.get("actuator", {}):
        from .mit import validate_profile
        validate_profile(merged["actuator"]["mit_mode"])
    compute = merged.get("compute", {})
    options = {"precision": ("fp32", "bf16"), "quantization": ("none", "int8"),
               "inference_backend": ("torch", "int8"), "fine_commands": (False, True)}
    if not isinstance(compute, dict) or any(value not in options.get(key, ()) for key, value in compute.items()):
        raise ValueError("Invalid compute settings")
    if compute.get("inference_backend") == "int8" and compute.get("quantization") != "int8":
        raise ValueError("INT8 inference requires INT8 QAT")
    if type(compute.get("fine_commands", False)) is not bool:
        raise ValueError("fine_commands must be boolean")
    if compute.get("fine_commands") and (compute.get("quantization") != "int8"
                                        or merged.get("observations", {}).get("sensor_profile") != "universal_60"):
        raise ValueError("Fine command quantization requires the Universal C INT8 profile")
    if "velocity_estimation" in merged or "sensor_profile" in merged.get("observations",{}):
        from .velocity import settings
        settings(merged)
    return merged


def apply_overlay(env_cfg, agent_cfg, overlay: dict[str, Any]) -> AdaptiveConfig:
    architecture = overlay.get("observations", {}).get("actor_architecture", "mlp")
    if architecture == "recurrent_transformer":
        agent_cfg.actor.class_name = "steadybot.training.mjlab_pipeline.transformer:RecurrentTransformer"
    elif architecture == "spatial_stand_transformer":
        agent_cfg.actor.class_name = "steadybot.training.mjlab_pipeline.transformer:SpatialPursuitTransformer"
    elif architecture == "gated_delta_rule":
        agent_cfg.actor.class_name = "steadybot.training.mjlab_pipeline.delta_actor:DeltaActor"
    elif architecture != "mlp":
        raise ValueError(f"Unknown actor architecture {architecture!r}")
    history = overlay.get("observations", {}).get("requested_action_history", False)
    if not isinstance(history, bool):
        raise ValueError("requested_action_history must be boolean")
    if history:
        from mjlab.managers.observation_manager import ObservationTermCfg
        from . import mdp
        for group in ("actor", "critic"):
            env_cfg.observations[group].terms["previous_requested_action"] = ObservationTermCfg(
                func=mdp.requested_previous_action
            )
    if architecture == "spatial_stand_transformer":
        from mjlab.managers.observation_manager import ObservationTermCfg
        from .pursuit_stages import target_features, travel_direction_xyz
        for group in env_cfg.observations.values():
            group.terms["encoder_forward_speed"].params["forward_sign"] = 1.
            group.terms["target_features"] = ObservationTermCfg(func=target_features)
            group.terms["travel_direction_xyz"] = ObservationTermCfg(func=travel_direction_xyz,
                params={"full_speed_distance_m": 2.0})
    env_cfg.seed = int(overlay.get("seed", env_cfg.seed or 42))
    agent_cfg.seed = env_cfg.seed
    environment = overlay.get("environment", {})
    if "num_envs" in environment:
        env_cfg.scene.num_envs = int(environment["num_envs"])
    if "episode_length_s" in environment:
        env_cfg.episode_length_s = float(environment["episode_length_s"])

    simulation = overlay.get("simulation", {})
    for key in ("nconmax", "njmax"):
        if key in simulation:
            setattr(env_cfg.sim, key, int(simulation[key]))
    if "decimation" in simulation:
        env_cfg.decimation = int(simulation["decimation"])
    for key in ("timestep", "iterations", "ls_iterations"):
        if key in simulation:
            setattr(env_cfg.sim.mujoco, key, type(getattr(env_cfg.sim.mujoco, key))(simulation[key]))

    ppo = overlay.get("ppo", {})
    if "schedule" in ppo:
        if ppo["schedule"] not in {"fixed", "adaptive"}:
            raise ValueError("ppo.schedule must be fixed or adaptive")
        agent_cfg.algorithm.schedule = ppo["schedule"]
    if "lr_half_life_iterations" in ppo or "minimum_learning_rate" in ppo:
        if not (ppo.get("schedule") == "fixed" and ppo.get("lr_half_life_iterations", 0) > 0
                and 0 < ppo.get("minimum_learning_rate", 0) <= ppo.get("learning_rate", 0)):
            raise ValueError("LR decay requires fixed PPO scheduling, positive half-life and 0 < floor <= initial rate")
    runner_map = {
        "rollout_steps": "num_steps_per_env",
        "max_iterations": "max_iterations",
        "checkpoint_every": "save_interval",
    }
    algorithm_map = {
        "learning_rate": "learning_rate", "update_epochs": "num_learning_epochs",
        "num_mini_batches": "num_mini_batches", "gamma": "gamma",
        "desired_kl": "desired_kl", "gae_lambda": "lam", "clip_epsilon": "clip_param",
        "entropy_coefficient": "entropy_coef", "value_coefficient": "value_loss_coef",
    }
    for source, target in runner_map.items():
        if source in ppo:
            setattr(agent_cfg, target, int(ppo[source]))
    for source, target in algorithm_map.items():
        if source in ppo:
            current = getattr(agent_cfg.algorithm, target)
            setattr(agent_cfg.algorithm, target, type(current)(ppo[source]))
    if "initial_action_std" in ppo:
        distribution = dict(agent_cfg.actor.distribution_cfg)
        distribution["init_std"] = float(ppo["initial_action_std"])
        agent_cfg.actor.distribution_cfg = distribution
    initial_std = float(agent_cfg.actor.distribution_cfg.get("init_std", 1.0))
    minimum_std = float(ppo.get("minimum_action_std", max(1.0e-6, initial_std * 0.1)))
    maximum_std = float(ppo.get("maximum_action_std", initial_std * 4.0))
    if minimum_std <= 0 or maximum_std < minimum_std or not minimum_std <= initial_std <= maximum_std:
        raise ValueError("ppo action std requires 0 < minimum <= initial <= maximum")

    rewards = overlay.get("rewards", {})
    unknown_rewards = set(rewards) - set(env_cfg.rewards)
    if unknown_rewards:
        raise ValueError(f"unknown reward terms: {sorted(unknown_rewards)}")
    scenario_program = getattr(env_cfg.commands["motion"], "scenario_program", None)
    if scenario_program is not None:
        # A training preset overrides the DSL's named weights, rather than
        # multiplying them a second time in RewardManager.
        for scenario in scenario_program["scenarios"]:
            scenario_rewards = scenario.setdefault("rewards", {})
            for name, weight in rewards.items():
                scenario_rewards[name] = float(weight)
        for term in env_cfg.rewards.values():
            document = term.params.get("program_document")
            if document is not None:
                for scenario in document["scenarios"]:
                    for name, weight in rewards.items():
                        scenario.setdefault("rewards", {})[name] = float(weight)
            if document is not None and "operator" in term.params:
                from .mdp import reward_coefficients
                name = term.params["operator"]
                coefficients = reward_coefficients(name, document)
                term.params["coefficients"] = coefficients
                term.weight = float(name == "custom_counters" or any(coefficients))
            else:
                term.weight = 1.0
    else:
        for name, weight in rewards.items():
            env_cfg.rewards[name].weight = float(weight)

    command = overlay.get("commands", {})
    motion = env_cfg.commands["motion"]
    for key, value in command.items():
        setattr(motion, key, tuple(value) if key.endswith("_range") else float(value))

    actuator = overlay.get("actuator", {})
    torque = env_cfg.actions["torque"]
    for key, value in actuator.items():
        if key == "mit_mode":
            torque.mit_mode = value
        elif key == "hip_roll_torque_limit_nm":
            limits = list(torque.torque_limits_nm)
            limits[3] = float(value)
            torque.torque_limits_nm = tuple(limits)
        elif key in {"hip_roll_damping", "hip_roll_armature"}:
            target = "damping" if key.endswith("damping") else "armature"
            env_cfg.events["common_hip_roll"].params[target] = float(value)
        else:
            setattr(torque, key, int(value) if key == "delay_steps" else float(value))

    randomization = overlay.get("randomization", {})
    actuator_event = env_cfg.events["actuator_parameters"]
    for key, value in randomization.items():
        actuator_event.params[key] = tuple(value)

    if "logger" in overlay:
        logger = str(overlay["logger"])
        if logger not in {"tensorboard", "wandb"}:
            raise ValueError("logger must be tensorboard or wandb")
        agent_cfg.logger = logger

    adaptive_data = overlay.get("adaptive", {})
    if scenario_program and "group_weights" in scenario_program:
        from .pursuit_stages import target_features, reward_group
        from mjlab.managers.observation_manager import ObservationTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg
        for group in env_cfg.observations.values():
            group.terms["encoder_forward_speed"].params["forward_sign"] = 1.
            group.terms["target_features"] = ObservationTermCfg(func=target_features)
        agent_cfg.actor.class_name = "steadybot.training.mjlab_pipeline.transformer:PursuitTransformer"
        if "full_speed_distance_m" in scenario_program:
            from .pursuit_stages import travel_direction_xyz
            for group in env_cfg.observations.values():
                group.terms["travel_direction_xyz"] = ObservationTermCfg(func=travel_direction_xyz,
                    params={"full_speed_distance_m": scenario_program["full_speed_distance_m"]})
            agent_cfg.actor.class_name = "steadybot.training.mjlab_pipeline.transformer:SpatialPursuitTransformer"
        for term in env_cfg.rewards.values():
            term.weight = 0.
        env_cfg.rewards["failure_termination"].weight = 1.
        env_cfg.rewards["failure_termination"].params["coefficients"] = (-1.,)
        for name in scenario_program["group_weights"]:
            env_cfg.rewards[name] = RewardTermCfg(func=reward_group, weight=1., params={"name":name})
    if scenario_program and "jump" in scenario_program:
        from .jump import configure
        configure(env_cfg, agent_cfg)
    if scenario_program and "ppo_passes" in scenario_program:
        objectives = scenario_program["ppo_objectives"]
        active_terms = {name for name, cfg in env_cfg.rewards.items() if cfg.weight}
        selected_terms = {term for terms in objectives.values() for term in terms}
        if active_terms != selected_terms:
            raise ValueError(f"PPO objectives must cover the active rewards. Check {active_terms ^ selected_terms}")
        if len(scenario_program["ppo_passes"]) != agent_cfg.algorithm.num_learning_epochs:
            raise ValueError("the number of ppo_passes must match ppo.update_epochs")
        agent_cfg.algorithm.class_name = "steadybot.training.mjlab_pipeline.ppo_returns:ObjectivePPO"
        agent_cfg.critic.class_name = "steadybot.training.mjlab_pipeline.ppo_returns:ObjectiveCritic"
    adaptive = AdaptiveConfig(**adaptive_data)
    if adaptive.minimum_envs <= 0 or adaptive.maximum_envs < adaptive.minimum_envs:
        raise ValueError("invalid adaptive environment bounds")
    if adaptive.alignment <= 0:
        raise ValueError("adaptive alignment must be positive")
    if overlay.get("observations", {}).get("direction_only"):
        for group in env_cfg.observations.values():
            if "travel_direction_xyz" not in group.terms:
                raise ValueError("direction_only requires a spatial policy with travel_direction_xyz")
            group.terms.pop("command")
            group.terms.pop("target_features", None)
    if "velocity_estimation" in overlay or "sensor_profile" in overlay.get("observations",{}):
        from .velocity import configure
        configure(env_cfg, overlay)
        if "universal" in (scenario_program or {}).get("jump",{}):
            agent_cfg.actor.class_name="steadybot.training.mjlab_pipeline.universal_model:Universal"
    if "universal" in (scenario_program or {}).get("jump",{}) and not agent_cfg.actor.class_name.endswith(":Universal"):
        raise ValueError("Use the Universal C training profile with this scene")
    env_cfg.commands["motion"].policy_compute = overlay.get("compute", {})
    return adaptive
