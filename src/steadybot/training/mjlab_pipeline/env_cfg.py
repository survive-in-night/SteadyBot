"""Manager-based MJLab environments for the four SteadyBot policy families."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from .actions import SteadyBotTorqueActionCfg, configure_common_hip_roll, randomize_actuator_parameters
from .commands import SteadyBotMotionCommandCfg
from .curriculum import SuccessCurriculum
from . import mdp
from .registry import SteadyBotTaskDefinition, PolicyFamily, TerrainVariant
from .robot import ACTUATED_JOINT_NAMES, OBSERVED_JOINT_NAMES, get_steadybot_cfg
from .resets import reset_joints_per_world, reset_root_state_per_world
from .scene_objects import get_task_objects_cfg, randomize_task_objects
from .scenario_dsl import REWARD_OPERATORS, ScenarioProgram, load_scenario_program
from .scenario_runtime import (
    get_scenario_objects_cfg,
    randomize_scenario_worlds,
    reset_scenario_spawn,
    scenario_counter_value,
    scenario_success,
    phase_timeout,
    scenario_termination,
    update_scenario_motion,
)


_SCENARIO_ROOT = Path(__file__).resolve().parents[4] / "config" / "scenarios"


def default_scenario_program(task: SteadyBotTaskDefinition) -> ScenarioProgram:
    if task.task_id == "Mjlab-FollowPoint-Flat-SteadyBot":
        return load_scenario_program(_SCENARIO_ROOT.parents[1] / "modes/follow_point/scenario.json")
    filename = {
        PolicyFamily.STAND: "stand.json",
        PolicyFamily.DRIVE: "drive.json",
        PolicyFamily.JUMP_LAND: "jump_land.json",
        PolicyFamily.GET_UP: "get_up.json",
    }[task.family]
    program = load_scenario_program(_SCENARIO_ROOT / filename)
    available = set(program.scenario_names)
    selected = tuple(name for name in task.scenarios if name in available)
    return program.select(selected or program.scenario_names)


def apply_scenario_program(cfg: ManagerBasedRlEnvCfg, program: ScenarioProgram) -> None:
    """Replace structural manager terms with one compiled JSON program."""
    document = program.to_runtime_dict()
    curriculum = document.get("curriculum", {})
    if "success" in cfg.curriculum and curriculum:
        cfg.curriculum["success"].params.update(
            promote_threshold=curriculum.get("promote", 0.80),
            demote_threshold=curriculum.get("demote", 0.45),
        )
    from functools import partial
    from mjlab.entity import EntityCfg
    from .moving_objects import motion_entities, compile_static_objects, compile_moving_object_spec
    for name in tuple(cfg.scene.entities):
        if name.startswith("motion_dsl_"):
            del cfg.scene.entities[name]
    moving = list(motion_entities(document))
    cfg.scene.entities["task_objects"] = (
        EntityCfg(spec_fn=partial(compile_static_objects, program)) if moving
        else get_scenario_objects_cfg(program)
    )
    for name, scenario, obj, cell in moving:
        cfg.scene.entities["motion_" + name] = EntityCfg(
            spec_fn=partial(compile_moving_object_spec, program, scenario, obj, cell=cell)
        )
    old_events = cfg.events
    cfg.events = {
        "scenario_objects": EventTermCfg(
            func=randomize_scenario_worlds,
            mode="reset",
            params={
                "program_document": document,
                "asset_cfg": SceneEntityCfg("task_objects"),
            },
        ),
        "scenario_spawn": EventTermCfg(
            func=reset_scenario_spawn,
            mode="reset",
            params={"program_document": document},
        ),
        "scenario_motion": EventTermCfg(
            func=update_scenario_motion,
            mode="step",
            params={"program_document": document},
        ),
        **{key: value for key, value in old_events.items()
           if key not in {
               "reset_base", "task_objects", "scenario_objects",
               "scenario_spawn", "scenario_motion", "push",
           }},
    }
    if any("ground_on" in sc.get("spawn", {}) for sc in document["scenarios"]):
        # The wheel height calculation consumes the freshly sampled joint positions.
        events = cfg.events
        cfg.events = {}
        for name, term in events.items():
            if name == "scenario_spawn":
                cfg.events["reset_joints"] = events["reset_joints"]
            if name != "reset_joints":
                cfg.events[name] = term
    cfg.commands["motion"].scenario_program = document
    for group in ("actor", "critic"):
        cfg.observations[group].terms["command"].func = (
            mdp.pursuit_observation if document.get("observe_target_bearing") else mdp.motion_command
        )
    # Keep the manager term surface stable so strict JSON training overlays can
    # tune any supported operator. Per-scenario absent terms still evaluate to 0.
    reward_names = sorted(REWARD_OPERATORS)
    cfg.rewards = {
        name: RewardTermCfg(
            func=mdp.scenario_reward,
            weight=float(name == "custom_counters" or any(coefficients)),
            params={"operator": name, "program_document": document, "coefficients": coefficients},
        )
        for name in reward_names
        for coefficients in [mdp.reward_coefficients(name, document)]
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
        "invalid_physics": TerminationTermCfg(func=mdp.invalid_physics_state),
        "collapse": TerminationTermCfg(
            func=mdp.collapsed_support,
            params={"program_document": document, "dwell_s": document.get("collapse_dwell_s", 0.25)},
        ),
        "scenario": TerminationTermCfg(
            func=scenario_termination,
            params={"program_document": document},
        ),
    }
    if "pursuit_limits" in document:
        from .follow_point import far_positive_reward_fraction, target_lost, target_lost_fraction
        # scenario_termination refreshes pursuit distance before this term runs.
        cfg.terminations["target_lost"] = TerminationTermCfg(func=target_lost)
        for metric in (target_lost_fraction, far_positive_reward_fraction):
            cfg.metrics[metric.__name__] = MetricsTermCfg(func=metric, reduce="last")
    else:
        cfg.metrics.pop("target_lost_fraction", None)
        cfg.metrics.pop("far_positive_reward_fraction", None)
    if any("timeout_s" in phase for sc in document["scenarios"] for phase in sc["phases"]):
        cfg.terminations["phase_timeout"] = TerminationTermCfg(
            func=phase_timeout, time_out=True, params={"program_document": document},
        )
    cfg.metrics["scenario_success"] = MetricsTermCfg(
        func=scenario_success,
        params={"program_document": document},
    )
    cfg.metrics["support_height"] = MetricsTermCfg(func=mdp.support_height)
    cfg.metrics["completed_episode_count"] = MetricsTermCfg(func=mdp.completed_episode_count, reduce="last")
    if document.get("id") == "follow-point-v1":
        for code in (1, 3, 4):
            cfg.metrics[f"completed_{mdp.OUTCOMES[code]}_fraction"] = MetricsTermCfg(
                func=mdp.completed_outcome_fraction, params={"code": code}, reduce="last")
    cfg.metrics["joint_limit_occupancy"] = MetricsTermCfg(
        func=mdp.joint_limit_proximity_penalty
    )
    cfg.metrics["vertical_speed"] = MetricsTermCfg(
        func=mdp.absolute_vertical_speed
    )
    cfg.metrics["vertical_acceleration"] = MetricsTermCfg(
        func=mdp.absolute_vertical_acceleration
    )
    cfg.metrics["planar_speed"] = MetricsTermCfg(
        func=mdp.planar_speed
    )
    cfg.metrics["roll_abs"] = MetricsTermCfg(func=mdp.absolute_roll)
    cfg.metrics["pitch_abs"] = MetricsTermCfg(func=mdp.absolute_pitch)
    cfg.metrics["base_z"] = MetricsTermCfg(func=mdp.base_z)
    cfg.metrics["linear_acceleration"] = MetricsTermCfg(
        func=mdp.linear_acceleration_magnitude
    )
    cfg.metrics["linear_jerk"] = MetricsTermCfg(func=mdp.linear_jerk_magnitude)
    cfg.metrics["robot_contacts"] = MetricsTermCfg(func=mdp.robot_contact_count)
    cfg.metrics["airborne"] = MetricsTermCfg(func=mdp.airborne_state)
    ditch = document.get("jump", {}).get("universal", {}).get("ditch", {})
    if ditch.get("substep_takeoff") and ditch.get("stairs", {}).get("fraction") != 1.:
        from .ditch_takeoff import DitchWheelClearance
        cfg.metrics["ditch_wheels_clear"] = MetricsTermCfg(func=DitchWheelClearance, per_substep=True)
    else:
        cfg.metrics.pop("ditch_wheels_clear", None)
    counter_names = sorted({
        counter["id"]
        for scenario in document["scenarios"]
        for counter in scenario.get("counters", [])
    })
    for name in counter_names:
        cfg.metrics[f"counter_{name}"] = MetricsTermCfg(
            func=scenario_counter_value,
            params={"name": name, "program_document": document},
        )


def _actor_terms() -> dict[str, ObservationTermCfg]:
    return {
        "gyro": ObservationTermCfg(
            func=mdp.filtered_imu_gyro,
            noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03),
            delay_min_lag=0,
            delay_max_lag=1,
        ),
        "accelerometer": ObservationTermCfg(
            func=mdp.filtered_imu_accel,
            noise=UniformNoiseCfg(n_min=-0.15, n_max=0.15),
            delay_min_lag=0,
            delay_max_lag=1,
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=UniformNoiseCfg(n_min=-0.015, n_max=0.015),
        ),
        "joint_position": ObservationTermCfg(
            func=mdp.joint_positions_8d,
            noise=UniformNoiseCfg(n_min=-0.006, n_max=0.006),
        ),
        "joint_velocity": ObservationTermCfg(
            func=mdp.joint_velocities_8d,
            noise=UniformNoiseCfg(n_min=-0.08, n_max=0.08),
        ),
        "active_joint_mask": ObservationTermCfg(func=mdp.active_joint_mask),
        "command": ObservationTermCfg(func=mdp.motion_command),
        "previous_applied_action": ObservationTermCfg(func=mdp.applied_previous_action),
        "encoder_forward_speed": ObservationTermCfg(
            func=mdp.encoder_forward_speed,
            noise=UniformNoiseCfg(n_min=-0.025, n_max=0.025),
        ),
    }


def _motion_command(family: PolicyFamily) -> SteadyBotMotionCommandCfg:
    if family is PolicyFamily.DRIVE:
        return SteadyBotMotionCommandCfg(
            resampling_time_range=(2.0, 6.0),
            vx_range=(-0.8, 0.8),
            yaw_rate_range=(-1.0, 1.0),
            standing_fraction=0.15,
        )
    return SteadyBotMotionCommandCfg(resampling_time_range=(4.0, 8.0))


def make_steadybot_env_cfg(
    task: SteadyBotTaskDefinition, *, play: bool = False, num_envs: int | None = None
) -> ManagerBasedRlEnvCfg:
    """Build a fresh MJLab config. Python defines structure; JSON only overlays it."""
    actor_terms = _actor_terms()
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms, concatenate_terms=True, enable_corruption=not play
        ),
        "critic": ObservationGroupCfg(
            terms={
                **deepcopy(actor_terms),
                "privileged_state": ObservationTermCfg(func=mdp.privileged_state),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    actions = {
        "torque": SteadyBotTorqueActionCfg(
            entity_name="robot",
            actuator_names=ACTUATED_JOINT_NAMES,
            delay_steps=0 if play else 1,
        )
    }
    commands = {"motion": _motion_command(task.family)}

    events = {
        "reset_base": EventTermCfg(
            func=reset_root_state_per_world,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.05, 0.05),
                    "y": (-0.02, 0.02),
                    "z": (-0.005, 0.01),
                    "roll": (-0.03, 0.03),
                    "pitch": (-0.04, 0.04),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {
                    "x": (-0.03, 0.03),
                    "y": (-0.03, 0.03),
                    "z": (-0.02, 0.02),
                    "roll": (-0.05, 0.05),
                    "pitch": (-0.05, 0.05),
                    "yaw": (-0.05, 0.05),
                },
            },
        ),
        "reset_joints": EventTermCfg(
            func=reset_joints_per_world,
            mode="reset",
            params={
                "position_range": (-0.015, 0.015),
                "velocity_range": (-0.03, 0.03),
                "asset_cfg": SceneEntityCfg("robot", joint_names=OBSERVED_JOINT_NAMES),
            },
        ),
        "task_objects": EventTermCfg(
            func=randomize_task_objects,
            mode="reset",
            params={
                "scenario_names": task.scenarios,
                "asset_cfg": SceneEntityCfg(
                    "task_objects",
                    geom_names=("floor", "obstacle", "ramp", "platform", "rough_.*"),
                ),
            },
        ),
        "actuator_parameters": EventTermCfg(
            func=randomize_actuator_parameters,
            mode="reset",
            params={
                "strength_range": (0.75, 1.15),
                "battery_range": (0.80, 1.05),
                "response_time_scale_range": (0.5, 2.0),
                "dead_zone_range": (0.0, 0.08),
                "thermal_scale_range": (0.82, 1.0),
                "delay_jitter_steps": (0, 1),
            },
        ),
        "common_hip_roll": EventTermCfg(
            func=configure_common_hip_roll,
            mode="reset",
            params={"damping": 0.03, "armature": 0.001},
        ),
        "inertial_parameters": EventTermCfg(
            func=env_mdp.dr.pseudo_inertia,
            mode="reset",
            params={
                "alpha_range": (-0.053, 0.091),
                "t1_range": (-0.008, 0.010),
                "t2_range": (-0.006, 0.006),
                "t3_range": (-0.006, 0.010),
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            },
        ),
        "joint_damping": EventTermCfg(
            func=env_mdp.dr.joint_damping,
            mode="reset",
            params={
                "ranges": (0.6, 1.8),
                "operation": "scale",
                "asset_cfg": SceneEntityCfg("robot", joint_names=OBSERVED_JOINT_NAMES),
            },
        ),
        "encoder_bias": EventTermCfg(
            func=env_mdp.dr.encoder_bias,
            mode="reset",
            params={
                "bias_range": (-0.02, 0.02),
                "asset_cfg": SceneEntityCfg("robot", joint_names=OBSERVED_JOINT_NAMES),
            },
        ),
        "wheel_friction": EventTermCfg(
            func=env_mdp.dr.geom_friction,
            mode="reset",
            params={
                "ranges": (0.55, 1.55),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg(
                    "robot", geom_names=("left_wheel_geom", "right_wheel_geom")
                ),
                "shared_random": True,
            },
        ),
    }
    if not play and task.family in (PolicyFamily.STAND, PolicyFamily.DRIVE):
        events["push"] = EventTermCfg(
            func=env_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(2.0, 5.0),
            params={
                "velocity_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.12, 0.12),
                    "roll": (-0.25, 0.25),
                    "pitch": (-0.25, 0.25),
                    "yaw": (-0.2, 0.2),
                }
            },
        )

    rewards = {
        "camera_horizon": RewardTermCfg(func=mdp.attitude_reward, weight=5.0),
        "angular_stability": RewardTermCfg(
            func=mdp.angular_stability_reward, weight=1.5
        ),
        "body_height": RewardTermCfg(func=mdp.body_height_reward, weight=1.0),
        "velocity_tracking": RewardTermCfg(
            func=mdp.velocity_tracking_reward,
            weight=2.5 if task.family is PolicyFamily.DRIVE else 0.2,
        ),
        "yaw_tracking": RewardTermCfg(
            func=mdp.yaw_tracking_reward,
            weight=1.5 if task.family is PolicyFamily.DRIVE else 0.1,
        ),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.03),
        "torque": RewardTermCfg(func=mdp.torque_l2, weight=-0.002),
    }
    if task.family is PolicyFamily.JUMP_LAND:
        rewards["jump_progress"] = RewardTermCfg(
            func=mdp.jump_progress_reward, weight=1.5
        )
        rewards["landing_settling"] = RewardTermCfg(
            func=mdp.landing_settling_reward, weight=2.0
        )
    if task.family is PolicyFamily.GET_UP:
        rewards["upright_completion"] = RewardTermCfg(
            func=mdp.upright_completion_reward, weight=6.0
        )
    terminations = {
        "time_out": TerminationTermCfg(func=env_mdp.time_out, time_out=True),
        "invalid_physics": TerminationTermCfg(func=mdp.invalid_physics_state),
        "collapse": TerminationTermCfg(func=mdp.collapsed_support),
        "fallen": TerminationTermCfg(func=mdp.fallen),
    }
    if task.family is PolicyFamily.GET_UP:
        terminations.pop("fallen")
        reset_base = events["reset_base"]
        reset_base.params["pose_range"].update({
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "z": (-0.05, 0.02),
        })
        reset_base.params["fallen_orientations"] = True
    elif task.family is PolicyFamily.JUMP_LAND:
        terminations["fallen"].params["limit_angle_rad"] = math.radians(85.0)
    metrics = {
        "camera_horizon_error": MetricsTermCfg(func=mdp.mean_abs_attitude),
        "scenario_id": MetricsTermCfg(func=mdp.task_scenario_id),
        "curriculum_difficulty": MetricsTermCfg(func=mdp.task_difficulty),
        "task_primary_parameter": MetricsTermCfg(func=mdp.task_primary_parameter),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            # There is intentionally no shared TerrainEntity.  The floor and
            # all task geometry are fields of each native Warp world.
            terrain=None,
            entities={
                "robot": get_steadybot_cfg(),
                "task_objects": get_task_objects_cfg(),
            },
            num_envs=num_envs if num_envs is not None else (16 if play else 4096),
            env_spacing=2.0,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum={} if play else {
            "success": CurriculumTermCfg(func=SuccessCurriculum),
        },
        metrics=metrics,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base",
            distance=1.2,
            elevation=-12.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=48,
            njmax=512,
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=20,
                ls_iterations=10,
                integrator="implicitfast",
                solver="newton",
                cone="elliptic",
            ),
        ),
        decimation=10,
        episode_length_s=20.0,
        seed=42,
    )
    if play:
        cfg.episode_length_s = 1e9
        cfg.curriculum = {}
        cfg.events.pop("push", None)
    apply_scenario_program(cfg, default_scenario_program(task))
    return cfg
