"""Headless evaluation of an MJLab/rsl_rl checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import hashlib
import math
import os
from pathlib import Path
import time

from .play_mjlab import _latest_checkpoint
from steadybot.training.evaluation_metrics import consecutive_stable_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario", action="append",
        help="evaluate only this built-in scenario (repeatable)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenario-config", type=Path, help="existing scenario DSL JSON to evaluate")
    parser.add_argument("--trajectory", type=Path, help="save sampled physical states/actions as NPZ")
    parser.add_argument("--gyro-filter-time-constant-s", type=float, help="diagnostic gyro filter override; not a production configuration")
    parser.add_argument("--memory-reset-period", type=int, default=0, help="diagnostic: clear policy memory every N control steps")
    parser.add_argument("--lateral-push", action="store_true", help="Apply a matched lateral pulse during the initial stand")
    parser.add_argument("--device")
    parser.add_argument("--config", type=Path, help="training overlay used for reward parity")
    parser.add_argument(
        "--thresholds", type=Path,
        default=Path("config/evaluation/stability_thresholds.json"),
        help="configurable initial quality-gate thresholds",
    )
    args = parser.parse_args()
    if args.memory_reset_period < 0:
        parser.error("memory reset period must be nonnegative")
    if args.gyro_filter_time_constant_s is not None and (
        not math.isfinite(args.gyro_filter_time_constant_s) or args.gyro_filter_time_constant_s < 0
    ):
        parser.error("gyro filter time constant must be finite and nonnegative")

    import torch
    import mjlab.tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
    from steadybot.entrypoints.train import _default_overlay

    env_cfg = load_env_cfg(args.task_id, play=True)
    agent_cfg = load_rl_cfg(args.task_id)
    config_path = (args.config or _default_overlay(args.task_id)).resolve()
    checkpoint = (
        _latest_checkpoint(agent_cfg.experiment_name)
        if args.checkpoint == "latest"
        else Path(args.checkpoint)
    )
    stored_program = checkpoint.parent / "scenario.json"
    if args.config is None and stored_program.with_name("training.json").exists():
        config_path = stored_program.with_name("training.json")
    if args.scenario_config is None and stored_program.exists():
        args.scenario_config = stored_program
    if args.scenario or args.scenario_config:
        from steadybot.training.mjlab_pipeline.env_cfg import (
            apply_scenario_program, default_scenario_program,
        )
        from steadybot.training.mjlab_pipeline.registry import task_definition
        from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
        program = (load_scenario_program(args.scenario_config) if args.scenario_config
                   else default_scenario_program(task_definition(args.task_id)))
        expected_family = {"FollowPoint": "drive", "Stand": "stand", "Drive": "drive", "JumpLand": "jump_land",
                           "GetUp": "get_up"}[args.task_id.split("-")[1]]
        if program.document["family"] != expected_family:
            parser.error(f"scenario family must be {expected_family}")
        if args.scenario:
            program = program.select(tuple(args.scenario))
        apply_scenario_program(env_cfg, program)
    apply_overlay(env_cfg, agent_cfg, load_overlay(config_path))
    if args.gyro_filter_time_constant_s is not None:
        for group in ("actor", "critic"):
            env_cfg.observations[group].terms["gyro"].params["time_constant_s"] = args.gyro_filter_time_constant_s
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    # Observe terminal physics and success/counters before resetting worlds.
    env_cfg.auto_reset = False
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task_id) or MjlabOnPolicyRunner
    # Architecture-dependent random weight initialization must not change the
    # subsequent sensor-delay/noise sequence in a matched evaluation.
    rng_devices = [torch.device(device)] if device.startswith("cuda") else []
    with torch.random.fork_rng(devices=rng_devices):
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        # A transfer from Stand has no trained ReachPoint value function.
        source_doc = json.loads(stored_program.read_text(encoding="utf-8")) if stored_program.exists() else {}
        diagnose = bool(source_doc.get("stationary_target") and
                        not args.scenario and args.scenario_config.resolve() == stored_program.resolve())
        infos = runner.load(str(checkpoint), load_cfg={"actor": True, "critic": diagnose}, strict=True, map_location=device)
        if diagnose and "reach_mastery" in infos:
            env.pursuit.stages.mix = infos["reach_mastery"][0]
        policy = runner.get_inference_policy(device=device)
    observations = wrapped.get_observations()
    reward_sum = torch.zeros(args.num_envs, device=device)
    done_count = torch.zeros(args.num_envs, device=device)
    fall_count = torch.zeros(args.num_envs, device=device)
    invalid_physics_count = torch.zeros(args.num_envs, device=device)
    success_seen = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    episode_success = torch.zeros_like(success_seen)
    pursuit_samples = []
    value_samples, return_rewards, phase_samples = [], [], []
    first_episode = torch.ones_like(success_seen)
    attitude_sq = torch.zeros(args.num_envs, device=device)
    attitude_peak = torch.zeros(args.num_envs, device=device)
    saturation = torch.zeros(args.num_envs, device=device)
    speed_error_sq = torch.zeros(args.num_envs, device=device)
    yaw_error_sq = torch.zeros(args.num_envs, device=device)
    torque_sum = torch.zeros(args.num_envs, device=device)
    power_sum = torch.zeros(args.num_envs, device=device)
    settling_step = torch.full((args.num_envs,), -1, device=device, dtype=torch.long)
    support_sum = torch.zeros(args.num_envs, device=device)
    support_min = torch.full((args.num_envs,), float("inf"), device=device)
    joint_limit_sum = torch.zeros(args.num_envs, device=device)
    collapse_count = torch.zeros(args.num_envs, device=device)
    stable_steps = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    max_stable_steps = torch.zeros_like(stable_steps)
    vertical_speed_sq = torch.zeros(args.num_envs, device=device)
    vertical_speed_peak = torch.zeros(args.num_envs, device=device)
    vertical_accel_sq = torch.zeros(args.num_envs, device=device)
    vertical_accel_peak = torch.zeros(args.num_envs, device=device)
    planar_speed_sq = torch.zeros(args.num_envs, device=device)
    planar_speed_peak = torch.zeros(args.num_envs, device=device)
    angular_xy_sq = torch.zeros(args.num_envs, device=device)
    angular_xy_peak = torch.zeros(args.num_envs, device=device)
    leg_asymmetry_sq = torch.zeros(args.num_envs, device=device)
    leg_asymmetry_peak = torch.zeros(args.num_envs, device=device)
    action_delta_sq = torch.zeros(args.num_envs, device=device)
    attitude_over_2deg = torch.zeros(args.num_envs, device=device)
    attitude_over_6deg = torch.zeros(args.num_envs, device=device)
    previous_actions = torch.zeros((args.num_envs, 8), device=device)
    raw_action_delta_sq_by_slot = torch.zeros(8, device=device)
    attitude_sample_count = torch.zeros(args.num_envs, device=device)
    vertical_sample_count = torch.zeros(args.num_envs, device=device)
    roll_abs = torch.zeros(args.num_envs, device=device)
    roll_sq = torch.zeros(args.num_envs, device=device)
    roll_peak = torch.zeros(args.num_envs, device=device)
    pitch_abs = torch.zeros(args.num_envs, device=device)
    pitch_sq = torch.zeros(args.num_envs, device=device)
    pitch_peak = torch.zeros(args.num_envs, device=device)
    base_z_sum = torch.zeros(args.num_envs, device=device)
    base_z_sq = torch.zeros(args.num_envs, device=device)
    base_z_min = torch.full((args.num_envs,), float("inf"), device=device)
    base_z_max = torch.full((args.num_envs,), -float("inf"), device=device)
    linear_accel_sq = torch.zeros(args.num_envs, device=device)
    linear_accel_peak = torch.zeros(args.num_envs, device=device)
    jerk_sq = torch.zeros(args.num_envs, device=device)
    jerk_peak = torch.zeros(args.num_envs, device=device)
    previous_linear_accel = torch.zeros((args.num_envs, 3), device=device)
    previous_accel_valid = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    xy_displacement_sum = torch.zeros(args.num_envs, device=device)
    xy_displacement_peak = torch.zeros(args.num_envs, device=device)
    contact_sum = torch.zeros(args.num_envs, device=device)
    contact_peak = torch.zeros(args.num_envs, device=device)
    airborne_events = torch.zeros(args.num_envs, device=device)
    unintended_airborne_events = torch.zeros(args.num_envs, device=device)
    previous_airborne = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    episode_reward = torch.zeros(args.num_envs, device=device)
    completed_episode_rewards: list[float] = []
    completed_episode_records: list[dict] = []
    reward_component_sum = torch.zeros(
        (args.num_envs, len(env.reward_manager.active_terms)), device=device
    )
    family = args.task_id.split("-")[1]
    threshold_document = json.loads(args.thresholds.read_text(encoding="utf-8"))
    family_thresholds = threshold_document.get(family.lower(), {})
    stand_yaw_limit = float(family_thresholds.get("yaw_rate_rmse_rad_s", {}).get("max", 0.05))
    program_document = env_cfg.commands["motion"].scenario_program

    routes = {}
    if family == "Drive":
        def checkpoints(condition):
            if condition["operator"] == "zone" and "center" in condition:
                yield condition
            for child in condition.get("conditions", ()):
                yield from checkpoints(child)
        for sid, scenario in enumerate(program_document["scenarios"]):
            anchors = []
            for phase in scenario["phases"]:
                for zone in checkpoints(phase["until"]):
                    if not anchors or zone != anchors[-1]:
                        anchors.append(zone)
            if anchors:
                from steadybot.training.mjlab_pipeline.scenario_dsl import distribution_bounds
                def centers(easy):
                    return torch.tensor([[distribution_bounds(v)[1] for v in
                        (z.get("easy_center", z["center"]) if easy else z["center"])[:2]]
                        for z in anchors], device=device)
                routes[sid] = (centers(True), centers(False))
    route_error_sum = torch.zeros(args.num_envs, device=device)
    route_samples = torch.zeros_like(route_error_sum)
    finish_offset = torch.zeros_like(route_error_sum)

    def phase_mask(allowed: set[str]) -> torch.Tensor:
        mask = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
        for scenario_id, scenario in enumerate(program_document["scenarios"]):
            for phase_id, phase in enumerate(scenario["phases"]):
                if phase["id"] in allowed:
                    mask |= ((env.steadybot_scenario_ids == scenario_id)
                             & (env.steadybot_phase_index == phase_id))
        return mask

    initial_robot = env.scene["robot"]
    initial_torque = env.action_manager.get_term("torque")
    initial_state = {
        "root_pose": initial_robot.data.root_link_pose_w.cpu().tolist(),
        "root_velocity": initial_robot.data.root_link_vel_w.cpu().tolist(),
        "joint_position": initial_robot.data.joint_pos.cpu().tolist(),
        "joint_velocity": initial_robot.data.joint_vel.cpu().tolist(),
        "actuator_parameters": {
            name: getattr(initial_torque, name).cpu().tolist()
            for name in ("strength_scale", "battery_scale", "response_time_scale",
                         "dead_zone", "thermal_scale", "delay_jitter_steps")
        },
    }
    if hasattr(getattr(env, "pursuit", None), "maneuvers"):
        initial_state["target_maneuvers"] = env.pursuit.maneuvers.cpu().tolist()
        initial_state["target_origins"] = env.pursuit.origin.cpu().tolist()
    delay_bins = 1 + max(env_cfg.events["actuator_parameters"].params.get("delay_jitter_steps", (0, 1)))
    # Group every physics sample by the delay of its current episode (redrawn at reset).
    delay_stats = torch.zeros((delay_bins, 5), device=device)
    inference_ms: list[float] = []
    trajectory = {name: [] for name in ("position", "velocity", "gravity", "actions", "done", "requested_normalized_action", "applied_normalized_action", "extra_delay_steps")}
    if args.lateral_push:
        base_id = env.scene["robot"].find_bodies(("base",))[0][0]
        body_ids = env.scene["robot"].indexing.body_ids
        push_body = body_ids[base_id]
        force = .25 * 9.81 * env.sim.model.body_mass[..., body_ids].sum(-1)
        sign = torch.where(torch.arange(args.num_envs,device=device) % 2 == 0, 1., -1.)
        recovery_steps = torch.full_like(stable_steps, -1)
        hold = torch.zeros_like(stable_steps)
        alive = torch.ones_like(first_episode)
        peak_roll = torch.zeros_like(roll_abs)
    with torch.inference_mode():
        for step in range(args.steps):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if diagnose:
                value_samples.append(runner.alg.critic(observations).detach())
                distance = env.pursuit.distance
                phase_samples.append(torch.where(env.pursuit.stages.good > 0, 2,
                                                 torch.where(distance <= .35, 1, 0)))
            started = time.perf_counter_ns()
            if args.memory_reset_period:
                episode_steps = env.episode_length_buf
                policy.reset((episode_steps > 0) & (episode_steps.remainder(args.memory_reset_period) == 0))
            actions = policy(observations)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            inference_ms.append((time.perf_counter_ns() - started) / 1e6)
            if args.lateral_push:
                pulse = 1. <= step * env.step_dt < 1.12
                yaw = env.scene["robot"].data.heading_w
                env.sim.data.xfrc_applied[:,push_body,0] = -yaw.sin() * sign * force * pulse
                env.sim.data.xfrc_applied[:,push_body,1] = yaw.cos() * sign * force * pulse
            observations, reward, dones, _ = wrapped.step(actions)
            if diagnose:
                if hasattr(runner.alg, "membership"):
                    return_rewards.append((env.reward_manager._step_reward @ runner.alg.membership) * runner.alg.reward_scale)
                else:
                    return_rewards.append(reward.reshape(-1, 1).clone())
            if hasattr(env, "pursuit"):
                path = env.pursuit
                tilt = torch.rad2deg(torch.acos((-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(-1, 1)))
                fell = dones.bool() & (env.last_episode_outcome == 4)
                reverse = env.scene["robot"].data.root_link_lin_vel_b[:,0] < -.05
                roll_ids = getattr(getattr(path, "stages", None), "roll_ids", None)
                roll = env.scene["robot"].data.joint_pos[:,roll_ids].abs().amax(1).rad2deg() if roll_ids is not None else torch.zeros_like(tilt)
                if args.lateral_push and 1 <= step * env.step_dt < 3:
                    alive &= ~dones.bool()
                    peak_roll = torch.maximum(peak_roll, torch.where(alive, roll, 0.))
                    if step * env.step_dt >= 1.12:
                        hold = torch.where(alive & (tilt <= 3), hold + 1, 0)
                        recovery_steps = torch.where((recovery_steps < 0) & (hold >= round(.2/env.step_dt)), step, recovery_steps)
                columns = [path.phase, path.distance, tilt, fell, first_episode, reverse, roll]
                if path.stationary:
                    columns.append(path.approach_speed)
                pursuit_samples.append(torch.stack(columns, dim=1))
                first_episode = first_episode & ~dones.bool()
            valid_sample = torch.ones_like(dones, dtype=torch.bool)
            robot = env.scene["robot"]
            for sid, (easy, hard) in routes.items():
                xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
                origin = env.steadybot_episode_start_root_pos[:, :2] - env.scene.env_origins[:, :2]
                targets = easy + (hard-easy)*env.steadybot_episode_difficulty[:, None, None]
                starts = torch.cat((origin[:, None], targets[:, :-1]), dim=1)
                segment = targets-starts
                delta = xy[:, None]-starts
                fraction = ((delta*segment).sum(-1)/segment.square().sum(-1).clamp_min(1e-9)).clamp(0, 1)
                distance = (delta-fraction[:, :, None]*segment).norm(dim=-1).amin(dim=1)
                mask = env.steadybot_scenario_ids == sid
                route_samples += mask
                route_error_sum += distance*mask
                finish_offset[mask] = (xy-targets[:, -1]).norm(dim=-1)[mask]
            gravity = robot.data.projected_gravity_b
            if args.trajectory:
                torque = env.action_manager.get_term("torque")
                for name, tensor in (
                    ("position", robot.data.root_link_pos_w),
                    ("velocity", robot.data.root_link_vel_w),
                    ("gravity", gravity), ("actions", actions), ("done", dones),
                    ("requested_normalized_action", torque.raw_action),
                    ("applied_normalized_action", torque.applied_normalized_action),
                    ("extra_delay_steps", torque.delay_jitter_steps),
                ):
                    trajectory[name].append(tensor.detach().clone())
            angle = torch.acos(torch.clamp(-gravity[:, 2], -1.0, 1.0))
            roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
            pitch = torch.atan2(
                gravity[:, 0], torch.sqrt(gravity[:, 1].square() + gravity[:, 2].square())
            )
            command = env.command_manager.get_command("motion")
            velocity = robot.data.root_link_vel_w
            speed_error_sq += (robot.data.root_link_lin_vel_b[:, 0] - command[:, 0]).square()
            yaw_error = robot.data.root_link_ang_vel_b[:, 2] - command[:, 2]
            yaw_error_sq += yaw_error.square()
            torque = env.action_manager.get_term("torque")._delivered_torque
            from steadybot.training.mjlab_pipeline import mdp as steadybot_mdp
            support = steadybot_mdp.support_height(env)
            joint_limit = steadybot_mdp.joint_limit_proximity_penalty(env)
            vertical_speed = torch.abs(robot.data.root_link_lin_vel_w[:, 2])
            vertical_accel = torch.abs(steadybot_mdp.vertical_acceleration(env))
            linear_accel = steadybot_mdp.gravity_compensated_accel(env)
            linear_accel_norm = torch.linalg.vector_norm(linear_accel, dim=1)
            jerk = torch.linalg.vector_norm(
                (linear_accel - previous_linear_accel) / float(env.step_dt), dim=1
            )
            jerk = torch.where(previous_accel_valid, jerk, torch.zeros_like(jerk))
            previous_linear_accel.copy_(linear_accel)
            previous_accel_valid.copy_(valid_sample)
            planar_speed = torch.linalg.vector_norm(
                robot.data.root_link_lin_vel_w[:, :2], dim=1
            )
            angular_xy = torch.linalg.vector_norm(
                robot.data.root_link_ang_vel_b[:, :2], dim=1
            )
            joints = steadybot_mdp.joint_positions_8d(env)
            leg_asymmetry = torch.sqrt(
                0.5 * ((joints[:, 0] - joints[:, 4]).square()
                       + (joints[:, 1] - joints[:, 5]).square())
            )
            action_delta = torch.sqrt(
                torch.mean((actions - previous_actions).square(), dim=1)
            )
            raw_action_delta_sq_by_slot += (actions - previous_actions).square().mean(dim=0)
            previous_actions.copy_(actions)
            attitude_mask = (
                phase_mask({"hold", "stand", "drive"})
                if family == "GetUp" else torch.ones_like(angle, dtype=torch.bool)
            )
            vertical_mask = (
                phase_mask({"settle", "hold", "stand", "drive"})
                if family in {"JumpLand", "GetUp"}
                else torch.ones_like(angle, dtype=torch.bool)
            )
            attitude_mask &= valid_sample
            vertical_mask &= valid_sample
            attitude_weight = attitude_mask.float()
            vertical_weight = vertical_mask.float()
            attitude_sample_count += attitude_weight
            vertical_sample_count += vertical_weight
            roll_abs += attitude_weight * torch.abs(roll)
            roll_sq += attitude_weight * roll.square()
            roll_peak = torch.maximum(roll_peak, torch.where(attitude_mask, torch.abs(roll), 0.0))
            pitch_abs += attitude_weight * torch.abs(pitch)
            pitch_sq += attitude_weight * pitch.square()
            pitch_peak = torch.maximum(pitch_peak, torch.where(attitude_mask, torch.abs(pitch), 0.0))
            base_z = robot.data.root_link_pos_w[:, 2]
            base_z_sum += vertical_weight * base_z
            base_z_sq += vertical_weight * base_z.square()
            base_z_min = torch.minimum(base_z_min, torch.where(vertical_mask, base_z, float("inf")))
            base_z_max = torch.maximum(base_z_max, torch.where(vertical_mask, base_z, -float("inf")))
            linear_accel_sq += vertical_weight * linear_accel_norm.square()
            linear_accel_peak = torch.maximum(
                linear_accel_peak, torch.where(vertical_mask, linear_accel_norm, 0.0)
            )
            jerk_sq += vertical_weight * jerk.square()
            jerk_peak = torch.maximum(jerk_peak, torch.where(vertical_mask, jerk, 0.0))
            starts = getattr(env, "steadybot_episode_start_root_pos", robot.data.root_link_pos_w)
            displacement = torch.linalg.vector_norm(
                robot.data.root_link_pos_w[:, :2] - starts[:, :2], dim=1
            )
            xy_displacement_sum += vertical_weight * displacement
            xy_displacement_peak = torch.maximum(
                xy_displacement_peak, torch.where(vertical_mask, displacement, 0.0)
            )
            from steadybot.training.mjlab_pipeline.scenario_runtime import contact_count
            contacts = contact_count(env, (".*",), ())
            contact_sum += contacts
            contact_peak = torch.maximum(contact_peak, contacts)
            support_contacts = contact_count(env, (".*(?:wheel|foot).*",), ())
            airborne = support_contacts < 1.0
            started_airborne = airborne & ~previous_airborne
            airborne_events += started_airborne.float()
            unintended_airborne_events += (started_airborne & vertical_mask).float()
            previous_airborne.copy_(airborne)
            vertical_speed_sq += vertical_weight * vertical_speed.square()
            vertical_speed_peak = torch.maximum(
                vertical_speed_peak, torch.where(vertical_mask, vertical_speed, 0.0)
            )
            vertical_accel_sq += vertical_weight * vertical_accel.square()
            vertical_accel_peak = torch.maximum(
                vertical_accel_peak, torch.where(vertical_mask, vertical_accel, 0.0)
            )
            planar_speed_sq += vertical_weight * planar_speed.square()
            planar_speed_peak = torch.maximum(
                planar_speed_peak, torch.where(vertical_mask, planar_speed, 0.0)
            )
            angular_xy_sq += attitude_weight * angular_xy.square()
            angular_xy_peak = torch.maximum(
                angular_xy_peak, torch.where(attitude_mask, angular_xy, 0.0)
            )
            leg_asymmetry_sq += attitude_weight * leg_asymmetry.square()
            leg_asymmetry_peak = torch.maximum(
                leg_asymmetry_peak, torch.where(attitude_mask, leg_asymmetry, 0.0)
            )
            action_delta_sq += attitude_weight * action_delta.square()
            attitude_over_2deg += attitude_weight * (angle > math.radians(2.0)).float()
            attitude_over_6deg += attitude_weight * (angle > math.radians(6.0)).float()
            collapsed = env.termination_manager.get_term("collapse").float()
            support_sum += support
            support_min = torch.minimum(support_min, support)
            joint_limit_sum += (joint_limit > 0).float()
            collapse_count += collapsed
            stable = (
                (support >= steadybot_mdp.SUPPORT_MIN_M)
                & (angle <= math.radians(float(family_thresholds.get(
                    "attitude_rms_deg", {}).get("max", 2.0))))
                & (planar_speed <= float(family_thresholds.get(
                    "planar_drift_speed_rms_m_s", {}).get("max", 0.05)))
                & (vertical_speed <= float(family_thresholds.get(
                    "vertical_speed_rms_m_s", {}).get("max", 0.05)))
                & (vertical_accel <= float(family_thresholds.get(
                    "vertical_acceleration_rms_m_s2", {}).get("max", 1.5)))
                & ~airborne
            )
            if family == "Stand":
                stable &= yaw_error.abs() <= stand_yaw_limit
            stable_steps = consecutive_stable_steps(stable_steps, stable, dones.bool())
            max_stable_steps = torch.maximum(max_stable_steps, stable_steps)
            torque_sum += torque.abs().mean(dim=1)
            target_ids = env.action_manager.get_term("torque")._target_ids
            power_sum += (torque * robot.data.joint_vel[:, target_ids]).abs().mean(dim=1)
            settled = (angle < math.radians(8.0)) & (velocity[:, 2:5].norm(dim=1) < 0.25)
            newly_settled = (settling_step < 0) & settled
            settling_step[newly_settled] = step
            reward_sum += reward
            episode_reward += reward
            reward_component_sum += env.reward_manager._step_reward
            done_count += dones
            if hasattr(env, "pursuit"):
                fall_count += fell.float()
            else:
                fall_count += env.termination_manager.get_term("scenario").float() + collapsed
            invalid_physics_count += env.termination_manager.get_term("invalid_physics").float()
            from steadybot.training.mjlab_pipeline.scenario_runtime import scenario_success
            measured_success = scenario_success(
                env, env_cfg.commands["motion"].scenario_program
            ).bool()
            episode_success |= measured_success
            success_seen |= measured_success
            attitude_sq += attitude_weight * angle.square()
            attitude_peak = torch.maximum(
                attitude_peak, torch.where(attitude_mask, angle, 0.0)
            )
            saturation += (actions.abs() >= 0.999).float().mean(dim=1)
            delay_ids = env.action_manager.get_term("torque").delay_jitter_steps
            stats = torch.stack((torch.ones_like(angle), angle.square(),
                                 velocity[:, :2].square().sum(1), dones.float(),
                                 collapsed.float()), dim=1)
            delay_stats.index_add_(0, delay_ids, stats)
            reset_ids = dones.nonzero(as_tuple=False).flatten()
            if reset_ids.numel():
                from steadybot.training.mjlab_pipeline.scenario_runtime import scenario_counter_value
                counter_names = sorted({
                    counter["id"] for scenario in program_document["scenarios"]
                    for counter in scenario.get("counters", [])
                })
                counter_snapshots = {
                    name: scenario_counter_value(env, name, program_document)[reset_ids].cpu().tolist()
                    for name in counter_names
                }
                ids_list = reset_ids.cpu().tolist()
                scenario_ids = env.steadybot_scenario_ids[reset_ids].cpu().tolist()
                for offset, world_id in enumerate(ids_list):
                    completed_episode_records.append({
                        "outcome": int(env.last_episode_outcome[world_id]),
                        "world_id": world_id,
                        "scenario": program_document["scenarios"][scenario_ids[offset]]["id"],
                        "end_step": step + 1,
                        "episode_steps": int(env.episode_length_buf[world_id]),
                        "standing_record_s": (float(env.steadybot_standing_record[world_id]) * env.step_dt
                                              if hasattr(env, "steadybot_standing_record") else None),
                        "phase": program_document["scenarios"][scenario_ids[offset]]["phases"][int(env.steadybot_phase_index[world_id])]["id"],
                        "course_complete": bool(env.steadybot_course_complete[world_id]),
                        "success": bool(episode_success[world_id]),
                        "reward": float(episode_reward[world_id]),
                        "counters": {name: values[offset] for name, values in counter_snapshots.items()},
                        "terminations": {
                            name: bool(env.termination_manager.get_term(name)[world_id])
                            for name in env_cfg.terminations
                        },
                    })
                    if scenario_ids[offset] in routes:
                        completed_episode_records[-1].update(
                            mean_route_error_m=float(route_error_sum[world_id]/route_samples[world_id].clamp_min(1)),
                            final_zone_center_error_m=float(finish_offset[world_id]),
                            final_speed_m_s=float(velocity[world_id, :2].norm()),
                        )
                route_error_sum[reset_ids] = 0
                route_samples[reset_ids] = 0
                completed_episode_rewards.extend(episode_reward[reset_ids].cpu().tolist())
                episode_reward[reset_ids] = 0
                episode_success[reset_ids] = False
                previous_accel_valid[reset_ids] = False
                previous_airborne[reset_ids] = False
                previous_actions[reset_ids] = 0
                policy.reset(dones)
                reset_observations, _ = env.reset(env_ids=reset_ids)
                from tensordict import TensorDict
                observations = TensorDict(reset_observations, batch_size=[args.num_envs])
    attitude_denominator = attitude_sample_count.clamp_min(1.0)
    vertical_denominator = vertical_sample_count.clamp_min(1.0)
    base_z_mean = base_z_sum / vertical_denominator
    base_z_variance = torch.clamp(base_z_sq / vertical_denominator - base_z_mean.square(), min=0.0)
    rms_deg = torch.sqrt(attitude_sq / attitude_denominator) * 180.0 / math.pi
    no_fall_rate = float(((fall_count == 0) & (invalid_physics_count == 0)).float().mean())
    success_rate = float(success_seen.float().mean())
    vertical_speed_rms = float(torch.sqrt(vertical_speed_sq / vertical_denominator).mean())
    vertical_accel_rms = float(torch.sqrt(vertical_accel_sq / vertical_denominator).mean())
    planar_speed_rms = float(torch.sqrt(planar_speed_sq / vertical_denominator).mean())
    angular_xy_rms = float(torch.sqrt(angular_xy_sq / attitude_denominator).mean())
    leg_asymmetry_rms_deg = float(
        torch.sqrt(leg_asymmetry_sq / attitude_denominator).mean() * 180.0 / math.pi
    )
    action_delta_rms = float(torch.sqrt(action_delta_sq / attitude_denominator).mean())
    attitude_over_6_fraction = float(
        (attitude_over_6deg / attitude_denominator).mean()
    )
    def gate(name: str, measured: float, direction: str, fallback: float) -> dict:
        required = float(family_thresholds.get(name, {}).get(direction, fallback))
        return {
            f"required_{direction}": required,
            "measured": measured,
            "passed": measured <= required if direction == "max" else measured >= required,
        }

    gates = {
        "stability_samples_present": {
            "required_min": 1,
            "measured": float(torch.minimum(attitude_sample_count, vertical_sample_count).min()),
            "passed": bool(((attitude_sample_count > 0) & (vertical_sample_count > 0)).all()),
        },
        "invalid_physics_events": {
            "required_max": 0,
            "measured": float(invalid_physics_count.sum()),
            "passed": bool((invalid_physics_count == 0).all()),
        },
    }
    if family == "Stand":
        gates.update({
            "yaw_rate_rmse_rad_s": gate("yaw_rate_rmse_rad_s", float(torch.sqrt(yaw_error_sq / args.steps).mean()), "max", stand_yaw_limit),
            "attitude_rms_deg": gate("attitude_rms_deg", float(rms_deg.mean()), "max", 2.0),
            "attitude_peak_deg": gate("attitude_peak_deg", float(attitude_peak.max() * 180.0 / math.pi), "max", 6.0),
            "no_fall_rate": gate("no_fall_rate", no_fall_rate, "min", 0.99),
            "vertical_speed_rms_m_s": gate("vertical_speed_rms_m_s", vertical_speed_rms, "max", 0.05),
            "vertical_acceleration_rms_m_s2": gate("vertical_acceleration_rms_m_s2", vertical_accel_rms, "max", 1.5),
            "planar_drift_speed_rms_m_s": gate("planar_drift_speed_rms_m_s", planar_speed_rms, "max", 0.05),
            "xy_displacement_peak_m": gate("xy_displacement_peak_m", float(xy_displacement_peak.max()), "max", 0.20),
            "jerk_rms_m_s3": gate("jerk_rms_m_s3", float(torch.sqrt(jerk_sq / vertical_denominator).mean()), "max", 80.0),
            "unintended_airborne_event_count_mean": gate("unintended_airborne_event_count_mean", float(unintended_airborne_events.mean()), "max", 0.0),
            "attitude_over_6deg_fraction": gate("attitude_over_6deg_fraction", attitude_over_6_fraction, "max", 0.001),
            "stable_stand_time_s": gate("stable_stand_time_s", float(max_stable_steps.float().mean() * env.step_dt), "min", 25.0),
        })
    elif family in {"Drive", "FollowPoint"}:
        speed_rmse = float(torch.sqrt(speed_error_sq / args.steps).mean())
        gates.update({
            "speed_rmse_m_s": gate("speed_rmse_m_s", speed_rmse, "max", 0.15),
            "attitude_rms_deg": gate("attitude_rms_deg", float(rms_deg.mean()), "max", 3.0),
            "attitude_peak_deg": gate("attitude_peak_deg", float(attitude_peak.max() * 180.0 / math.pi), "max", 10.0),
            "no_fall_rate": gate("no_fall_rate", no_fall_rate, "min", 0.9),
            "vertical_speed_rms_m_s": gate("vertical_speed_rms_m_s", vertical_speed_rms, "max", 0.08),
            "vertical_acceleration_rms_m_s2": gate("vertical_acceleration_rms_m_s2", vertical_accel_rms, "max", 2.5),
            "body_angular_velocity_xy_rms_rad_s": gate("body_angular_velocity_xy_rms_rad_s", angular_xy_rms, "max", 0.5),
            "unintended_airborne_event_count_mean": gate("unintended_airborne_event_count_mean", float(unintended_airborne_events.mean()), "max", 0.0),
        })
    elif family == "JumpLand":
        gates.update({
            "success_rate": gate("success_rate", success_rate, "min", 0.8),
            "attitude_rms_deg": gate("attitude_rms_deg", float(rms_deg.mean()), "max", 4.0),
            "post_landing_vertical_speed_rms_m_s": gate("post_landing_vertical_speed_rms_m_s", vertical_speed_rms, "max", 0.1),
            "post_landing_vertical_acceleration_rms_m_s2": gate("post_landing_vertical_acceleration_rms_m_s2", vertical_accel_rms, "max", 3.0),
        })
    else:
        gates["success_rate"] = gate("success_rate", success_rate, "min", 0.8)
        gates["stabilized_attitude_rms_deg"] = gate("stabilized_attitude_rms_deg", float(rms_deg.mean()), "max", 4.0)
        gates["stabilized_vertical_speed_rms_m_s"] = gate("stabilized_vertical_speed_rms_m_s", vertical_speed_rms, "max", 0.1)
    report = {
        "evaluation_schema_version": 3,
        "memory_reset_period": args.memory_reset_period,
        "initial_state": initial_state,
        "rollout_rng_semantics": "isolated_runner_initialization_v1",
        "diagnostic_overrides": {"gyro_filter_time_constant_s": args.gyro_filter_time_constant_s},
        "actuator_delay_semantics": "configured_steps_plus_nonnegative_jitter_v2",
        "terminal_state_sampling": "before_manual_reset",
        "completed_episode_count": len(completed_episode_rewards),
        "completed_episodes": completed_episode_records,
        "success_by_scenario": {
            name: {"episodes": len(records), "success_rate": sum(r["success"] for r in records)/len(records)}
            for name in {r["scenario"] for r in completed_episode_records}
            if (records := [r for r in completed_episode_records if r["scenario"] == name])
        },
        "by_extra_delay_steps": {
            str(delay): {"samples": int(count), "tilt_rms_deg": math.degrees(math.sqrt(tilt_sq / count)),
                         "planar_speed_rms_m_s": math.sqrt(speed_sq / count),
                         "completed_episodes": int(completed), "collapse_events": int(collapses)}
            for delay, (count, tilt_sq, speed_sq, completed, collapses) in enumerate(delay_stats.tolist())
            if count > 0
        },
        "per_world": {
            "fall_count": fall_count.cpu().tolist(),
            "attitude_rms_deg": rms_deg.cpu().tolist(),
            "planar_speed_rms_m_s": torch.sqrt(planar_speed_sq / vertical_denominator).cpu().tolist(),
            "xy_displacement_peak_m": xy_displacement_peak.cpu().tolist(),
            "reward_total": reward_sum.cpu().tolist(),
        },
        "completed_episode_reward_mean": (
            sum(completed_episode_rewards) / len(completed_episode_rewards)
            if completed_episode_rewards else None
        ),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "effective_overlay": load_overlay(config_path),
        "scenario_program": program_document,
        "thresholds": threshold_document,
        "step_dt_s": float(env.step_dt),
        "task_id": args.task_id,
        "checkpoint": str(checkpoint.resolve()),
        "training_overlay": str(config_path),
        "seed": args.seed,
        "scenarios": args.scenario or [item["id"] for item in program_document["scenarios"]],
        "num_independent_worlds": args.num_envs,
        "steps": args.steps,
        "mean_reward_per_step": float((reward_sum / args.steps).mean()),
        "reward_total_mean_per_world": float(reward_sum.mean()),
        "reward_component_totals_mean_per_world": {
            name: float(reward_component_sum[:, index].mean())
            * (float(env.step_dt) if env_cfg.scale_rewards_by_dt else 1.0)
            for index, name in enumerate(env.reward_manager.active_terms)
        },
        "fall_or_timeout_rate": float((done_count > 0).float().mean()),
        "no_fall_rate": no_fall_rate,
        "scenario_success_rate": success_rate,
        "camera_horizon_rms_deg": float(rms_deg.mean()),
        "camera_horizon_peak_deg": float(attitude_peak.max() * 180.0 / math.pi),
        "roll_mean_abs_deg": float((roll_abs / attitude_denominator).mean() * 180.0 / math.pi),
        "roll_rms_deg": float(torch.sqrt(roll_sq / attitude_denominator).mean() * 180.0 / math.pi),
        "roll_peak_deg": float(roll_peak.max() * 180.0 / math.pi),
        "pitch_mean_abs_deg": float((pitch_abs / attitude_denominator).mean() * 180.0 / math.pi),
        "pitch_rms_deg": float(torch.sqrt(pitch_sq / attitude_denominator).mean() * 180.0 / math.pi),
        "pitch_peak_deg": float(pitch_peak.max() * 180.0 / math.pi),
        "speed_rmse_m_s": float(torch.sqrt(speed_error_sq / args.steps).mean()),
        "yaw_rate_rmse_rad_s": float(torch.sqrt(yaw_error_sq / args.steps).mean()),
        "mean_abs_torque_nm": float((torque_sum / args.steps).mean()),
        "mean_abs_mechanical_power_w": float((power_sum / args.steps).mean()),
        "action_saturation_fraction": float((saturation / args.steps).mean()),
        "support_height_mean_m": float((support_sum / args.steps).mean()),
        "support_height_min_m": float(support_min.min()),
        "base_z_mean_m": float(base_z_mean.mean()),
        "base_z_std_m": float(torch.sqrt(base_z_variance).mean()),
        "base_z_range_m": float((base_z_max - base_z_min).max()),
        "collapse_rate": float((collapse_count > 0).float().mean()),
        "joint_limit_occupancy_fraction": float((joint_limit_sum / args.steps).mean()),
        "stable_stand_time_s": float(max_stable_steps.float().mean() * env.step_dt),
        "vertical_speed_rms_m_s": vertical_speed_rms,
        "vertical_speed_peak_m_s": float(vertical_speed_peak.max()),
        "vertical_acceleration_rms_m_s2": vertical_accel_rms,
        "vertical_acceleration_peak_m_s2": float(vertical_accel_peak.max()),
        "linear_acceleration_rms_m_s2": float(torch.sqrt(linear_accel_sq / vertical_denominator).mean()),
        "linear_acceleration_peak_m_s2": float(linear_accel_peak.max()),
        "jerk_rms_m_s3": float(torch.sqrt(jerk_sq / vertical_denominator).mean()),
        "jerk_peak_m_s3": float(jerk_peak.max()),
        "planar_drift_speed_rms_m_s": planar_speed_rms,
        "planar_drift_speed_peak_m_s": float(planar_speed_peak.max()),
        "xy_displacement_mean_m": float((xy_displacement_sum / vertical_denominator).mean()),
        "xy_displacement_peak_m": float(xy_displacement_peak.max()),
        "body_angular_velocity_xy_rms_rad_s": angular_xy_rms,
        "body_angular_velocity_xy_peak_rad_s": float(angular_xy_peak.max()),
        "leg_asymmetry_rms_deg": leg_asymmetry_rms_deg,
        "leg_asymmetry_peak_deg": float(leg_asymmetry_peak.max() * 180.0 / math.pi),
        "action_delta_rms": action_delta_rms,
        "raw_action_delta_rms_by_slot": torch.sqrt(raw_action_delta_sq_by_slot / args.steps).cpu().tolist(),
        "airborne_event_count_mean": float(airborne_events.mean()),
        "unintended_airborne_event_count_mean": float(unintended_airborne_events.mean()),
        "contact_count_mean_per_step": float((contact_sum / args.steps).mean()),
        "contact_count_peak": float(contact_peak.max()),
        "reward_components_mean_rate": {
            name: float((reward_component_sum[:, index] / args.steps).mean())
            for index, name in enumerate(env.reward_manager.active_terms)
        },
        "custom_counters_final_mean": {
            name: float(__import__(
                "steadybot.training.mjlab_pipeline.scenario_runtime",
                fromlist=["scenario_counter_value"],
            ).scenario_counter_value(env, name, program_document).mean())
            for name in sorted({
                counter["id"] for scenario in program_document["scenarios"]
                for counter in scenario.get("counters", [])
            })
        },
        "attitude_over_2deg_fraction": float((attitude_over_2deg / attitude_denominator).mean()),
        "attitude_over_6deg_fraction": attitude_over_6_fraction,
        "stability_sample_fraction": float((attitude_sample_count / args.steps).mean()),
        "settling_success_rate": float((settling_step >= 0).float().mean()),
        "mean_settling_time_s": float(
            (settling_step[settling_step >= 0].float() * env.step_dt).mean()
        ) if bool((settling_step >= 0).any()) else None,
        "inference_mean_ms": sum(inference_ms) / len(inference_ms),
        "inference_p99_ms": sorted(inference_ms)[int(0.99 * (len(inference_ms) - 1))],
        "status": "experimental",
        "deployable": False,
        "deployable_blocker": "actuator parameters are uncalibrated",
        "quality_gates": gates,
        "quality_gates_passed": all(
            item["passed"] is True for item in gates.values()
        ),
    }
    if args.lateral_push:
        report["lateral_push"] = {}
        for direction, mask in (("left", sign > 0), ("right", sign < 0)):
            recovered = mask & (recovery_steps >= 0)
            report["lateral_push"][direction] = dict(worlds=int(mask.sum()), recovered=int(recovered.sum()),
                mean_recovery_s=float((recovery_steps[recovered]*env.step_dt - 1.12).mean()) if recovered.any() else None,
                peak_leg_angle_mean_deg=float(peak_roll[mask].mean()))
    if pursuit_samples:
        samples = torch.cat(pursuit_samples)
        valid = samples[:, 4].bool()
        report["first_episode_median_distance_m"] = float(samples[valid, 1].median())
        report["first_episode_reverse_fraction"] = float(samples[valid, 5].mean())
        from steadybot.training.mjlab_pipeline.mdp import OUTCOMES
        first_outcomes = {}
        for record in completed_episode_records:
            first_outcomes.setdefault(record["world_id"], OUTCOMES[record["outcome"]])
        report["first_episode_outcome_counts"] = {
            name: sum(outcome == name for outcome in first_outcomes.values())
            for name in OUTCOMES[1:]
        }
        stages = {}
        for stage, name in enumerate(("start", "straight", "turn", "stop", "burst")):
            data = samples[valid & (samples[:, 0] == stage)]
            stages[name] = {"samples": len(data)}
            if len(data):
                distances = data[:, 1]
                stages[name].update(hip_roll_mean_deg=float(data[:,6].mean()), hip_roll_within_2deg=float((data[:,6] <= 2).float().mean()), median_m=float(distances.median()),
                                    p95_m=float(torch.quantile(distances, .95)),
                                    within_20cm=float((distances <= .20).float().mean()),
                                    tilt_rms_deg=float(data[:, 2].square().mean().sqrt()),
                                    falls=int(data[:, 3].sum()))
        report["follow_point_first_episode"] = stages
        if env.pursuit.stationary:
            series = torch.stack(pursuit_samples)
            active = series[:, :, 4].bool()
            inside = active & (series[:, :, 1] <= env.pursuit.stationary["radius_m"])
            entered = inside.any(dim=0)
            exited = (inside[:-1] & active[1:] & ~inside[1:]).any(dim=0)
            success_ids = [i for i, outcome in first_outcomes.items() if outcome == "success"]
            first_entry_s = (inside.int().argmax(dim=0) + 1) * env.step_dt
            far = active & (series[:, :, 1] >= 1.)
            far_approach = series[:, :, 7][far]
            successful = torch.zeros_like(entered)
            successful[success_ids] = True
            recovered = exited & successful
            if diagnose:
                predictions = torch.stack(value_samples)
                rewards = torch.stack(return_rewards)
                phases = torch.stack(phase_samples)
                targets = torch.zeros_like(rewards)
                tail = torch.zeros_like(rewards[0])
                for i in reversed(range(len(rewards))):
                    tail = torch.where(active[i, :, None], rewards[i] + runner.alg.gamma * tail, 0.)
                    targets[i] = tail
                # Censored first episodes have no observed complete return.
                ended = torch.zeros_like(entered)
                ended[list(first_outcomes)] = True
                critic = {}
                for col, head in enumerate(getattr(runner.alg, "objective_names", ["total"])):
                    critic[head] = {}
                    for phase, name in enumerate(("approach", "braking_zone", "holding")):
                        mask = active & ended & (phases == phase)
                        y = targets[:, :, col][mask]
                        error = predictions[:, :, col][mask] - y
                        variance = y.var(unbiased=False) if y.numel() else 0.
                        critic[head][name] = {
                            "steps": y.numel(), "rmse": float(error.square().mean().sqrt()) if y.numel() else None,
                            "explained_variance": float(1 - error.var(unbiased=False) / variance) if variance > 1e-10 else None,
                        }
                report["first_episode_critic_vs_discounted_return"] = critic
            report["reach_point_first_episode"] = {
                "held_after_exit": int(recovered.sum()),
                "success_fraction_among_entered": float(successful.sum() / entered.sum()) if entered.any() else None,
                "mean_far_approach_m_s": float(far_approach.mean()) if far_approach.numel() else None,
                "p95_far_approach_m_s": float(far_approach.quantile(.95)) if far_approach.numel() else None,
                "max_far_approach_m_s": float(far_approach.max()) if far_approach.numel() else None,
                "entered": int(entered.sum()), "exited_after_entry": int(exited.sum()),
                "exit_fraction_among_entered": float(exited.sum() / entered.sum()) if entered.any() else None,
                "mean_first_entry_s_among_successes": float(first_entry_s[success_ids].mean()) if success_ids else None,
            }
            goal = env.pursuit.stationary
            window = max(1, round(.5 / env.step_dt))
            if "braking_radius_m" in goal and len(series) > window:
                # Same distance-only measure for old and new policies, including
                # corrections. Exclude windows spanning a reset or zone entry.
                distances = series[:, :, 1]
                band = active & ~inside & (distances <= goal["braking_radius_m"])
                stalled = band.unfold(0, window + 1, 1).all(-1) & (
                    distances[:-window] - distances[window:] < .01 - 1e-6)
                report["reach_point_first_episode"]["mean_low_progress_s_per_start"] = float(
                    stalled.sum(0).float().mean() * env.step_dt)
        if env.pursuit.recovery:
            series = torch.stack(pursuit_samples).cpu()
            recovery = {}
            for stage, name in ((4, "burst"), (2, "turn")):
                delays = []
                exposed = 0
                for episode in series.unbind(1):
                    episode = episode[episode[:,4].bool()]
                    during = (episode[:,0] == stage).nonzero().flatten()
                    if len(during):
                        exposed += 1
                        after = episode[int(during[-1])+1:]
                        close = (after[:,1] <= .20).nonzero().flatten()
                        if len(close):
                            delays.append(int(close[0])*env.step_dt)
                recovery[name] = {"exposed_episodes": exposed, "returned_episodes": len(delays),
                                  "returned_fraction": len(delays)/exposed if exposed else None,
                                  "mean_return_time_s": sum(delays)/len(delays) if delays else None}
            report["follow_point_recovery"] = recovery
    if args.trajectory:
        import numpy as np
        args.trajectory.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.trajectory, step_dt_s=float(env.step_dt),
                            **{name: torch.stack(values).cpu().numpy()
                               for name, values in trajectory.items()})
    env.close()
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(rendered + "\n", encoding="utf-8")
        temp.replace(args.output)
    print(rendered)


if __name__ == "__main__":
    main()


