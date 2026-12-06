import unittest
import numpy as np
from pathlib import Path
import tempfile
import json
import mmap
import os
import uuid
from types import SimpleNamespace
import torch

from steadybot.training.mjlab_pipeline.actuator import (
    SteadyBotTorqueActuatorConfig, SteadyBotTorqueActuatorModel)
from steadybot.training.mjlab_pipeline.registry import STEADYBOT_TASKS, task_definition
from steadybot.training.mjlab_pipeline.config_overlay import load_overlay
from steadybot.training.mjlab_pipeline.live_bridge import (
    DoubleBufferWriter, _accumulate_live_scores_kernel,
)
from steadybot.training.mjlab_pipeline.live_viewer import (
    LiveSnapshotReader, interpolate_training_frame,
)
from steadybot.training.mjlab_pipeline.world_rng import uniform_batch
from steadybot.training.mjlab_pipeline import mdp
from steadybot.training.mjlab_pipeline.scenario_runtime import (
    contact_count, reset_phase_counters, scenario_condition,
    update_scenario_counters, update_scenario_motion,
)


class MjlabPipelineTests(unittest.TestCase):
    def test_registry_contains_four_families_and_three_variants(self):
        self.assertEqual(len(STEADYBOT_TASKS), 13)
        self.assertEqual(task_definition("Mjlab-FollowPoint-Flat-SteadyBot").experiment_name, "steadybot_follow_point_flat")
        self.assertEqual(task_definition("Mjlab-Drive-All-SteadyBot").action_size, 8)
        self.assertEqual(task_definition("Mjlab-Drive-All-SteadyBot").actor_observation_size, 45)

    def test_all_drive_task_contains_every_drive_scenario(self):
        scenarios = task_definition("Mjlab-Drive-All-SteadyBot").scenarios
        for expected in ("start", "brake_to_stand", "single_wheel_obstacle",
                         "rough_terrain", "slope", "ramp"):
            self.assertIn(expected, scenarios)

    def test_torque_model_has_delay_speed_limit_and_reset(self):
        cfg = SteadyBotTorqueActuatorConfig(
            torque_limit_nm=2, no_load_speed_rad_s=10,
            time_constant_s=.01, current_loop_delay_s=.02, dead_zone=0)
        actuator = SteadyBotTorqueActuatorModel(cfg, 1, .01)
        self.assertEqual(float(actuator.step([1], [0])[0]), 0)
        self.assertEqual(float(actuator.step([1], [0])[0]), 0)
        driven = float(actuator.step([1], [0])[0])
        self.assertGreater(driven, 0)
        fast = float(actuator.step([1], [10])[0])
        self.assertLess(fast, driven)
        actuator.reset()
        np.testing.assert_array_equal(actuator.state.applied_torque_nm, 0)

    def test_uncalibrated_is_explicit_default(self):
        self.assertFalse(SteadyBotTorqueActuatorConfig(1, 2).calibrated)

    def test_active_train_entrypoint_has_no_jax_backend(self):
        source = Path("src/steadybot/entrypoints/train.py").read_text(encoding="utf-8")
        self.assertNotIn("import jax", source)
        self.assertNotIn("training.ppo", source)
        self.assertIn("mjlab", source.lower())

    def test_json_overlay_rejects_unknown_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"ppo": {"mystery": 1}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown ppo"):
                load_overlay(path)

    def test_rough_variants_request_independent_rough_geometry(self):
        for family in ("Stand", "Drive", "JumpLand", "GetUp"):
            for variant in ("Rough", "All"):
                scenarios = task_definition(f"Mjlab-{family}-{variant}-SteadyBot").scenarios
                self.assertIn("rough_terrain", scenarios)

    def test_floor_and_task_objects_share_the_per_world_template(self):
        objects_source = Path("src/steadybot/training/mjlab_pipeline/scene_objects.py").read_text(encoding="utf-8")
        self.assertIn('TASK_GEOM_NAMES = ("floor", "obstacle", "ramp", "platform")', objects_source)
        source = Path("src/steadybot/training/mjlab_pipeline/env_cfg.py").read_text(encoding="utf-8")
        self.assertIn("terrain=None", source)

    def test_world_rng_streams_do_not_depend_on_sampling_neighbours(self):
        env = SimpleNamespace(device="cpu", cfg=SimpleNamespace(seed=42))
        isolated = uniform_batch(env, torch.tensor([5]), torch.tensor([7]), 11, -1, 1)
        neighbours = uniform_batch(
            env, torch.tensor([1, 5, 9]), torch.tensor([3, 7, 2]), 11, -1, 1
        )
        torch.testing.assert_close(isolated[0], neighbours[1])
        self.assertFalse(torch.equal(neighbours[0], neighbours[2]))

    def test_live_interpolation_is_smooth_but_snaps_across_reset(self):
        identity = np.eye(3, dtype=np.float32)[None, None]
        def frame(position, episode):
            return {
                "episode": np.asarray([episode]), "done": np.asarray([0], np.uint8),
                "terminal": np.asarray([0], np.uint8),
                "body_xpos": np.asarray([[[position, 0, 0]]], np.float32),
                "body_xmat": identity.copy(),
                "mocap_pos": np.zeros((1, 0, 3), np.float32),
                "mocap_quat": np.zeros((1, 0, 4), np.float32),
            }
        middle = interpolate_training_frame(frame(0, 1), frame(2, 1), 0.5)
        self.assertAlmostEqual(float(middle["body_xpos"][0, 0, 0]), 1.0)
        reset = interpolate_training_frame(frame(0, 1), frame(2, 2), 0.5)
        self.assertAlmostEqual(float(reset["body_xpos"][0, 0, 0]), 2.0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA Warp interop")
    def test_fused_live_score_kernel_preserves_terminal_score(self):
        import warp as wp

        wp.init()
        device = "cuda:0"
        sample_ids = torch.tensor([1], dtype=torch.int64, device=device)
        rewards = torch.tensor([0.0, 2.0], device=device)
        dones = torch.tensor([0, 0], dtype=torch.int64, device=device)
        rates = torch.tensor([[0.0, 0.0], [0.5, 1.0]], device=device)
        score = torch.zeros(1, device=device)
        terms = torch.zeros((1, 2), device=device)
        terminal_score = torch.zeros_like(score)
        terminal_terms = torch.zeros_like(terms)
        hold = torch.zeros(1, dtype=torch.int64, device=device)
        completed_sum = torch.zeros(1, device=device)
        completed_count = torch.zeros(1, dtype=torch.int64, device=device)

        def launch():
            wp.launch(
                _accumulate_live_scores_kernel, dim=1,
                inputs=[
                    wp.from_torch(sample_ids, dtype=wp.int64),
                    wp.from_torch(rewards, dtype=wp.float32),
                    wp.from_torch(dones, dtype=wp.int64),
                    wp.from_torch(rates, dtype=wp.float32),
                    wp.from_torch(score, dtype=wp.float32),
                    wp.from_torch(terms, dtype=wp.float32),
                    wp.from_torch(terminal_score, dtype=wp.float32),
                    wp.from_torch(terminal_terms, dtype=wp.float32),
                    wp.from_torch(hold, dtype=wp.int64),
                    wp.from_torch(completed_sum, dtype=wp.float32),
                    wp.from_torch(completed_count, dtype=wp.int64),
                    0.02, 2, 3,
                ], stream=wp.stream_from_torch(torch.cuda.current_stream()),
            )

        launch()
        torch.cuda.synchronize()
        self.assertAlmostEqual(float(score[0]), 2.0)
        torch.testing.assert_close(terms, torch.tensor([[0.01, 0.02]], device=device))
        dones[1] = 1
        launch()
        torch.cuda.synchronize()
        self.assertEqual(float(score[0]), 0.0)
        self.assertAlmostEqual(float(terminal_score[0]), 4.0)
        self.assertEqual(int(completed_count[0]), 1)
        self.assertEqual(int(hold[0]), 3)

    def test_support_height_plateaus_and_joint_limits_are_penalized(self):
        class Robot:
            def __init__(self):
                self.data = SimpleNamespace(
                    body_link_pos_w=torch.tensor([[[0., 0., .2086], [0., .1, .075], [0., -.1, .075]]]),
                    joint_pos=torch.zeros((1, 4)),
                    joint_pos_limits=torch.tensor([[[-.4, .5], [-1.1, .45], [-.4, .5], [-1.1, .45]]]),
                )
            def find_bodies(self, *_args, **_kwargs): return [0, 1, 2], ["base", "left_wheel", "right_wheel"]
            def find_joints(self, *_args, **_kwargs): return [0, 1, 2, 3], list(mdp._LEG_POSTURE_JOINTS)
        env = SimpleNamespace(scene={"robot": Robot()}, device="cpu", num_envs=1, step_dt=.02)
        self.assertAlmostEqual(float(mdp.support_height_reward(env)[0]), 1.0, places=5)
        self.assertEqual(float(mdp.joint_limit_proximity_penalty(env)[0]), 0.0)
        env.scene["robot"].data.joint_pos[0, 0] = -.4
        self.assertGreater(float(mdp.joint_limit_proximity_penalty(env)[0]), 0.9)

    def test_imu_vertical_reward_distinguishes_rest_from_bounce(self):
        robot = SimpleNamespace(data=SimpleNamespace(
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            root_link_lin_vel_w=torch.zeros((1, 3)),
        ))
        accel = SimpleNamespace(data=torch.tensor([[0.0, 0.0, 9.81]]))
        env = SimpleNamespace(scene={"robot": robot, "robot/imu_accel": accel})
        self.assertAlmostEqual(float(mdp.vertical_stability_reward(env)[0]), 1.0, places=5)
        robot.data.root_link_lin_vel_w[0, 2] = 0.4
        self.assertLess(float(mdp.vertical_stability_reward(env)[0]), 0.01)

    def test_non_saturating_stability_penalties_and_finite_metrics(self):
        robot = SimpleNamespace(data=SimpleNamespace(
            projected_gravity_b=torch.tensor([[0.1, -0.2, -0.97]]),
            root_link_lin_vel_w=torch.tensor([[0.3, 0.4, float("nan")]]),
        ))
        env = SimpleNamespace(
            scene={
                "robot": robot,
                "robot/imu_gyro": SimpleNamespace(data=torch.tensor([[0.3, 0.4, 0.0]])),
                "robot/imu_accel": SimpleNamespace(data=torch.tensor([[0.0, 0.0, 9.81]])),
            },
        )
        self.assertAlmostEqual(float(mdp.attitude_l2(env)[0]), 0.0509, places=5)
        self.assertAlmostEqual(float(mdp.angular_motion_l2(env)[0]), 0.25, places=5)
        self.assertTrue(torch.isfinite(mdp.vertical_motion_l2(env)).all())
        self.assertTrue(torch.isfinite(mdp.absolute_vertical_speed(env)).all())
        self.assertTrue(torch.isfinite(mdp.absolute_vertical_acceleration(env)).all())
        self.assertTrue(torch.isfinite(mdp.planar_speed(env)).all())

    def test_yaw_penalty_tracks_signed_command(self):
        rates = torch.tensor([[0., 0., z] for z in (0., -2., 2., 2.)])
        commands = torch.zeros_like(rates)
        commands[-1, 2] = 2.
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=rates))},
            command_manager=SimpleNamespace(get_command=lambda name: commands),
        )
        torch.testing.assert_close(mdp.yaw_rate_error_l2(env), torch.tensor([0., 4., 4., 0.]))

    def test_upside_down_is_not_rewarded_as_level(self):
        robot = SimpleNamespace(data=SimpleNamespace(
            projected_gravity_b=torch.tensor([[0.0, 0.0, 1.0]]),
        ))
        env = SimpleNamespace(scene={"robot": robot})
        self.assertAlmostEqual(float(mdp.attitude_l2(env)[0]), 4.0, places=5)
        self.assertLess(float(mdp.attitude_reward(env)[0]), 1e-6)

    def test_actor_imu_filter_is_causal_cached_and_resets_per_world(self):
        sensor = SimpleNamespace(data=torch.zeros((1, 3)))
        env = SimpleNamespace(
            scene={"robot/imu_gyro": sensor},
            episode_length_buf=torch.zeros(1, dtype=torch.long),
            step_dt=0.02,
        )
        torch.testing.assert_close(mdp.filtered_imu_gyro(env), torch.zeros((1, 3)))
        sensor.data[:] = 1.0
        env.episode_length_buf[:] = 1
        filtered = mdp.filtered_imu_gyro(env).clone()
        self.assertTrue(torch.all((filtered > 0.0) & (filtered < 1.0)))
        sensor.data[:] = 2.0
        torch.testing.assert_close(mdp.filtered_imu_gyro(env), filtered)
        env.episode_length_buf[:] = 0
        torch.testing.assert_close(mdp.filtered_imu_gyro(env), sensor.data)

    def test_contact_filters_and_named_counter_rising_edge(self):
        import re

        class Entity:
            def __init__(self, names, ids):
                self.names = names
                self.indexing = SimpleNamespace(
                    geom_ids=torch.tensor(ids), body_ids=torch.tensor([], dtype=torch.long)
                )
            def find_geoms(self, patterns):
                selected = [
                    index for index, name in enumerate(self.names)
                    if any(re.fullmatch(pattern, name) for pattern in patterns)
                ]
                return selected, [self.names[index] for index in selected]
            def find_bodies(self, _patterns):
                return [], []

        scene = {
            "robot": Entity(["base", "wheel"], [10, 11]),
            "task_objects": Entity(["dsl_demo_floor", "dsl_demo_obstacle"], [20, 21]),
        }
        contact = SimpleNamespace(
            worldid=torch.tensor([0, 1, 1, -1]),
            geom=torch.tensor([[10, 20], [11, 20], [10, 21], [-1, -1]]),
        )
        env = SimpleNamespace(
            scene=scene, device="cpu", num_envs=2,
            sim=SimpleNamespace(
                data=SimpleNamespace(contact=contact),
                model=SimpleNamespace(geom_bodyid=torch.zeros(30, dtype=torch.long)),
            ),
            steadybot_scenario_ids=torch.tensor([0, 0]),
            steadybot_ppo_counter_values=torch.zeros((2, 1)),
            steadybot_ppo_counter_active=torch.zeros((2, 1), dtype=torch.bool),
            steadybot_ppo_counter_fired=torch.zeros((2, 1), dtype=torch.bool),
        )
        torch.testing.assert_close(
            contact_count(env, ("base",), ("floor",)), torch.tensor([1.0, 0.0])
        )
        program = {"scenarios": [{"counters": [{
            "id": "bad_touch", "when": {
                "operator": "contact", "robot_parts": ["base"], "objects": ["floor"]
            }, "mode": "rising_edge", "reward": -2,
        }]}]}
        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([-2.0, 0.0]))
        torch.testing.assert_close(update_scenario_counters(env, program), torch.zeros(2))
        torch.testing.assert_close(env.steadybot_ppo_counter_values[:, 0], torch.tensor([1.0, 0.0]))

    def test_oscillating_scenario_object_uses_episode_time_without_accumulation(self):
        model = SimpleNamespace(geom_pos=torch.zeros((1, 1, 3)))
        env = SimpleNamespace(
            device="cpu", num_envs=1, step_dt=0.02,
            episode_length_buf=torch.tensor([25]), steadybot_scenario_ids=torch.tensor([0]),
            steadybot_dsl_geom_ids=torch.tensor([0]),
            steadybot_dsl_geom_origins=torch.tensor([[[1.0, 2.0, 3.0]]]),
            sim=SimpleNamespace(model=model),
        )
        program = {"scenarios": [{"topology": [{
            "id": "gate", "type": "box", "motion": {
                "operator": "oscillate", "axis": [1, 0, 0],
                "amplitude": 0.5, "period_s": 2.0,
            }
        }]}]}
        update_scenario_motion(env, None, program)
        torch.testing.assert_close(model.geom_pos[0, 0], torch.tensor([1.5, 2.0, 3.0]))
        update_scenario_motion(env, None, program)
        torch.testing.assert_close(model.geom_pos[0, 0], torch.tensor([1.5, 2.0, 3.0]))

    def test_waypoint_and_rotation_motion_are_deterministic(self):
        model = SimpleNamespace(
            geom_pos=torch.zeros((1, 2, 3)),
            geom_quat=torch.zeros((1, 2, 4)),
        )
        env = SimpleNamespace(
            device="cpu", num_envs=1, step_dt=0.1,
            episode_length_buf=torch.tensor([15]), steadybot_scenario_ids=torch.tensor([0]),
            steadybot_episode_counters=torch.tensor([1]),
            steadybot_dsl_geom_ids=torch.tensor([0, 1]),
            steadybot_dsl_geom_origins=torch.tensor([[[1., 2., 3.], [0., 0., 0.]]]),
            steadybot_dsl_geom_quat_origins=torch.tensor([[[1., 0., 0., 0.], [1., 0., 0., 0.]]]),
            sim=SimpleNamespace(model=model),
        )
        program = {"scenarios": [{"topology": [
            {"id": "carrier", "type": "box", "motion": {
                "operator": "waypoints", "points": [[1, 0, 0], [1, 1, 0]],
                "speed": 1.0, "loop": "ping_pong",
            }},
            {"id": "rotor", "type": "box", "motion": {
                "operator": "rotate", "axis": [0, 0, 1],
                "angular_speed_deg_s": 60,
            }},
        ]}]}
        update_scenario_motion(env, None, program)
        torch.testing.assert_close(model.geom_pos[0, 0], torch.tensor([2.0, 2.5, 3.0]))
        expected = torch.tensor([2 ** -0.5, 0.0, 0.0, 2 ** -0.5])
        torch.testing.assert_close(model.geom_quat[0, 1], expected, atol=1e-5, rtol=1e-5)
        before = model.geom_pos.clone(), model.geom_quat.clone()
        update_scenario_motion(env, None, program)
        torch.testing.assert_close(model.geom_pos, before[0])
        torch.testing.assert_close(model.geom_quat, before[1])

    def test_zone_condition_and_counter_falling_edge_cooldown_limit(self):
        robot = SimpleNamespace(data=SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.2]]),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        ))
        env = SimpleNamespace(
            scene={"robot": robot}, device="cpu", num_envs=1, step_dt=0.1,
            episode_length_buf=torch.tensor([0]), steadybot_scenario_ids=torch.tensor([0]),
            steadybot_ppo_counter_values=torch.zeros((1, 1)),
            steadybot_ppo_counter_active=torch.zeros((1, 1), dtype=torch.bool),
            steadybot_ppo_counter_fired=torch.zeros((1, 1), dtype=torch.bool),
        )
        condition = {"operator": "zone", "center": [0, 0, 0.2], "size": [1, 1, 1]}
        self.assertTrue(bool(scenario_condition(env, condition)[0]))
        program = {"scenarios": [{"counters": [{
            "id": "exits", "when": condition, "mode": "falling_edge",
            "reward": -2, "cooldown_s": 0.3, "max_triggers": 1,
        }]}]}
        torch.testing.assert_close(update_scenario_counters(env, program), torch.zeros(1))
        robot.data.root_link_pos_w[0, 0] = 2.0
        env.episode_length_buf[:] = 1
        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([-2.0]))
        self.assertEqual(float(env.steadybot_ppo_counter_values[0, 0]), 1.0)
        robot.data.root_link_pos_w[0, 0] = 0.0
        env.episode_length_buf[:] = 5
        update_scenario_counters(env, program)
        robot.data.root_link_pos_w[0, 0] = 2.0
        env.episode_length_buf[:] = 6
        torch.testing.assert_close(update_scenario_counters(env, program), torch.zeros(1))

    def test_contact_start_persist_end_and_phase_reset(self):
        class Entity:
            def __init__(self, geom_ids):
                self.indexing = SimpleNamespace(
                    geom_ids=torch.tensor(geom_ids), body_ids=torch.tensor(geom_ids)
                )

            def find_geoms(self, patterns):
                return ([0], ["base"])

            def find_bodies(self, patterns):
                return ([], [])

        contact = SimpleNamespace(
            worldid=torch.tensor([0]), geom=torch.tensor([[10, 20]]),
            dim=torch.tensor([3]),
        )
        env = SimpleNamespace(
            scene={"robot": Entity([10]), "task_objects": Entity([20])},
            device="cpu", num_envs=1, step_dt=0.1,
            sim=SimpleNamespace(
                data=SimpleNamespace(contact=contact),
                model=SimpleNamespace(geom_bodyid=torch.zeros(32, dtype=torch.long)),
            ),
            episode_length_buf=torch.tensor([0]),
            steadybot_scenario_ids=torch.tensor([0]),
            steadybot_ppo_counter_values=torch.zeros((1, 3)),
            steadybot_ppo_counter_active=torch.zeros((1, 3), dtype=torch.bool),
            steadybot_ppo_counter_fired=torch.zeros((1, 3), dtype=torch.bool),
        )
        condition = {
            "operator": "contact", "robot_parts": ["base"], "objects": ["gate"]
        }
        program = {"scenarios": [{"counters": [
            {"id": "start", "when": condition, "mode": "rising_edge", "reward": -5},
            {"id": "persist", "when": condition, "mode": "per_step", "reward": -0.2},
            {"id": "end", "when": condition, "mode": "falling_edge", "reward": 1,
             "reset": "phase"},
        ]}]}

        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([-5.2]))
        env.episode_length_buf += 1
        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([-0.2]))
        contact.dim[:] = 0
        env.episode_length_buf += 1
        torch.testing.assert_close(update_scenario_counters(env, program), torch.tensor([1.0]))
        torch.testing.assert_close(env.steadybot_ppo_counter_values[0], torch.tensor([1., 2., 1.]))

        reset_phase_counters(env, torch.tensor([0]), program)
        torch.testing.assert_close(env.steadybot_ppo_counter_values[0], torch.tensor([1., 2., 0.]))

    def test_failure_termination_reward_is_one_shot_weight_scale(self):
        env = SimpleNamespace(
            step_dt=0.02,
            termination_manager=SimpleNamespace(
                terminated=torch.tensor([False, True, False])
            ),
        )
        torch.testing.assert_close(
            mdp.failure_termination_cost(env), torch.tensor([0.0, 50.0, 0.0])
        )
    def test_invalid_support_state_is_collapsed_not_successful(self):
        class Robot:
            def __init__(self):
                self.data = SimpleNamespace(
                    body_link_pos_w=torch.full((1, 3, 3), float("nan")),
                )
            def find_bodies(self, *_args, **_kwargs):
                return [0, 1, 2], ["base", "left_wheel", "right_wheel"]

        env = SimpleNamespace(scene={"robot": Robot()})
        height = mdp.support_height(env)
        self.assertTrue(torch.isfinite(height).all())
        self.assertLess(float(height[0]), mdp.COLLAPSE_HEIGHT_M)

    def test_stand_preset_can_exercise_the_30_second_gate(self):
        overlay = load_overlay(Path("config/training/mjlab/stand.json"))
        self.assertEqual(overlay["environment"]["episode_length_s"], 30.0)
        program = json.loads(Path("config/scenarios/stand.json").read_text())
        for scenario in program["scenarios"]:
            success = scenario["success"]
            timers = [
                item.get("value") for item in success.get("conditions", [])
                if item.get("operator") == "timer"
            ]
            self.assertIn(30, timers)

    def test_collapse_uses_dwell_and_respects_recovery_phases(self):
        class Robot:
            def __init__(self):
                self.data = SimpleNamespace(
                    body_link_pos_w=torch.tensor(
                        [[[0., 0., .155], [0., .1, .075], [0., -.1, .075]]]
                    ),
                )
            def find_bodies(self, *_args, **_kwargs):
                return [0, 1, 2], ["base", "left_wheel", "right_wheel"]

        env = SimpleNamespace(
            scene={"robot": Robot()}, device="cpu", num_envs=1, step_dt=.02,
            steadybot_scenario_ids=torch.tensor([0]), steadybot_phase_index=torch.tensor([0]),
        )
        stand = {"family": "stand", "scenarios": [{"phases": [{"id": "hold"}]}]}
        for _ in range(12):
            self.assertFalse(bool(mdp.collapsed_support(env, stand)[0]))
        self.assertTrue(bool(mdp.collapsed_support(env, stand)[0]))

        env.steadybot_collapse_steps.zero_()
        jump = {
            "family": "jump_land",
            "scenarios": [{"phases": [{"id": "launch"}, {"id": "stand"}]}],
        }
        for _ in range(20):
            self.assertFalse(bool(mdp.collapsed_support(env, jump)[0]))
        env.steadybot_phase_index[0] = 1
        for _ in range(12):
            self.assertFalse(bool(mdp.collapsed_support(env, jump)[0]))
        self.assertTrue(bool(mdp.collapsed_support(env, jump)[0]))

    def test_training_and_export_both_apply_tanh(self):
        action_source = Path("src/steadybot/training/mjlab_pipeline/actions.py").read_text(encoding="utf-8")
        export_source = Path("src/steadybot/training/mjlab_pipeline/exporter.py").read_text(encoding="utf-8")
        self.assertIn("torch.tanh(actions", action_source)
        self.assertIn("torch.tanh(self.actor", export_source)

    def test_live_view_config_is_strict_and_defaults_to_real_training_view(self):
        overlay = load_overlay(Path("config/training/mjlab/base.json"))
        self.assertEqual(overlay["live_view"]["backend"], "viser")
        self.assertEqual(overlay["live_view"]["sample_envs"], 16)
        self.assertEqual(overlay["live_view"]["fps"], 10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"live_view": {"policy": true}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown live_view"):
                load_overlay(path)

    @unittest.skipUnless(os.name == "nt", "named mappings are a Windows transport")
    def test_live_double_buffer_roundtrip_and_cpu_only_viewer(self):
        viewer_source = Path(
            "src/steadybot/training/mjlab_pipeline/live_viewer.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("import torch", viewer_source)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mapping_name = f"Local\\SteadyBotLiveTest-{uuid.uuid4().hex}"
            first = {
                "qpos": np.arange(12, dtype=np.float32).reshape(3, 4),
                "reward": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            }
            writer = DoubleBufferWriter(mapping_name, first)
            writer.write(first, dropped=2)
            session = {
                "schema_version": 2,
                "platform": "windows",
                "mapping_name": mapping_name,
                "mapping_size": writer.mapping_size,
                "buffer_path": None,
                "slot_bytes": writer.slot_bytes,
                "fields": writer.fields,
                "status": "running",
            }
            session_path = root / "session.json"
            session_path.write_text(json.dumps(session), encoding="utf-8")
            reader = LiveSnapshotReader(session_path)
            frame, _ = reader.read()
            self.assertIsNotNone(frame)
            np.testing.assert_array_equal(frame["qpos"], first["qpos"])
            self.assertEqual(int(frame["dropped_frames"][0]), 2)
            self.assertIsNone(reader.read()[0])
            second = {name: value + 10 for name, value in first.items()}
            writer.write(second, dropped=3)
            frame, _ = reader.read()
            np.testing.assert_array_equal(frame["reward"], second["reward"])
            reader.close()
            writer.close()

    def test_active_windows_pipeline_contains_no_linux_launch_paths(self):
        forbidden = ("wsl.exe", "/mnt/", "/dev/shm", "MUJOCO_GL=egl")
        roots = (Path("src"), Path("scripts"), Path("docs"), Path("README.md"))
        files = [roots[-1]]
        text_suffixes = {".py", ".md", ".cmd", ".ps1", ".sh", ".toml", ".json"}
        for root in roots[:-1]:
            files.extend(
                path for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in text_suffixes
            )
        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for marker in forbidden:
                self.assertNotIn(marker, text, f"{marker!r} remains in {path}")


if __name__ == "__main__":
    unittest.main()
