import inspect
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import mujoco
import numpy as np

from steadybot.control.neural.handler import NeuralMotionHandler
from steadybot.control.neural.policy import NumpyMlpPolicy
from steadybot.entrypoints.paths import PROJECT_ROOT
from steadybot.training.checkpoint import load_checkpoint, save_checkpoint
from steadybot.training.config import load_training_config
from steadybot.training.randomization import RandomizationRange
from steadybot.training.rewards import validate_reward_mapping, weighted_reward
from steadybot.training.pools import allocate_scenario_pools
from steadybot.training.tasks import SCENE_PARAMETER_NAMES, training_task
from steadybot.training.adaptive_envs import AdaptiveEnvironmentConfig, InsufficientGpuMemory
from steadybot.training.memory_probe import select_with_full_probe


class TrainingInfrastructureTests(unittest.TestCase):
    def test_all_skill_configs_are_strict_and_inherited(self):
        for skill in ("stand", "drive", "jump_land", "get_up"):
            config = load_training_config(PROJECT_ROOT/"config"/"training"/f"{skill}.json")
            self.assertEqual(config.skill, skill)
            self.assertTrue(config.scenarios)
            self.assertIn("sensor_latency_s", config.randomization)

    def test_checkpoint_roundtrip_preserves_actor(self):
        rng = np.random.default_rng(7)
        policy = NumpyMlpPolicy(
            weights=(rng.normal(size=(4, 3)).astype(np.float32),
                     rng.normal(size=(3, 2)).astype(np.float32)),
            biases=(np.zeros(3, np.float32), np.zeros(2, np.float32)),
            observation_mean=np.zeros(4, np.float32),
            observation_std=np.ones(4, np.float32),
        )
        observation = rng.normal(size=4).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"actor.npz"
            save_checkpoint(path, policy, {"seed": 7})
            restored, metadata = load_checkpoint(path)
        np.testing.assert_allclose(policy.infer(observation), restored.infer(observation))
        self.assertEqual(metadata["seed"], 7)

    def test_unknown_reward_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_reward_mapping({"camera_magic": 1.0})

    def test_weighted_reward_uses_named_weights(self):
        weights = validate_reward_mapping({"upright": 2.0, "survival": .5})
        self.assertEqual(weighted_reward({"upright": 3.0, "survival": 2.0}, weights), 7.0)

    def test_disabled_randomization_returns_nominal(self):
        import random
        value = RandomizationRange(2.0, 1.0, 3.0, enabled=False)
        self.assertEqual(value.sample(random.Random(9)), 2.0)

    def test_neural_handler_does_not_import_pid(self):
        source = inspect.getsource(inspect.getmodule(NeuralMotionHandler))
        self.assertNotIn("control.pid", source)
        self.assertNotIn("CompositeRobotController", source)

    def test_pool_allocation_preserves_exact_native_world_count(self):
        result = allocate_scenario_pools(
            ("start", "single_wheel_obstacle", "ramp"), 17,
            {"start": 1.0, "single_wheel_obstacle": 2.0, "ramp": 1.0},
        )
        self.assertEqual(sum(item.environments for item in result), 17)
        self.assertTrue(all(item.environments >= 1 for item in result))

    def test_pool_allocation_rejects_fewer_worlds_than_tasks(self):
        with self.assertRaises(ValueError):
            allocate_scenario_pools(("start", "ramp"), 1)

    def test_task_templates_have_one_robot_and_task_local_geometry(self):
        obstacle = training_task("single_wheel_obstacle").build_host_model(
            PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml")
        ramp = training_task("ramp").build_host_model(
            PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml")
        self.assertEqual(sum(obstacle.body(i).name == "base" for i in range(obstacle.nbody)), 1)
        self.assertGreaterEqual(obstacle.geom("task_obstacle").id, 0)
        with self.assertRaises(KeyError):
            obstacle.geom("task_ramp")
        self.assertGreaterEqual(ramp.geom("task_ramp").id, 0)
        with self.assertRaises(KeyError):
            ramp.geom("task_obstacle")

    def test_randomized_task_bank_changes_scene_without_world_offsets(self):
        config = load_training_config(PROJECT_ROOT/"config"/"training"/"drive.json")
        checks = {
            "single_wheel_obstacle": ("task_obstacle",),
            "rough_terrain": ("rough_cell_0", "rough_cell_7"),
            "slope": ("task_ramp",),
            "ramp": ("task_ramp",),
            "edge_landing": ("task_platform", "task_landing"),
        }
        for index, (scenario_name, geom_names) in enumerate(checks.items()):
            with self.subTest(scenario=scenario_name):
                task = training_task(scenario_name)
                model = task.build_host_model(
                    PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml")
                bank = task.build_variant_bank(
                    model, config.randomization, seed=91+index, size=4)
                changed = []
                for geom_name in geom_names:
                    geom = model.geom(geom_name).id
                    changed.append(
                        not np.allclose(bank.fields["geom_pos"][0, geom],
                                        bank.fields["geom_pos"][1, geom]) or
                        not np.allclose(bank.fields["geom_size"][0, geom],
                                        bank.fields["geom_size"][1, geom]) or
                        not np.allclose(bank.fields["geom_quat"][0, geom],
                                        bank.fields["geom_quat"][1, geom]))
                self.assertTrue(any(changed))
                np.testing.assert_allclose(bank.fields["qpos0"][:, :2], 0.0)
                self.assertFalse(np.allclose(bank.fields["body_subtreemass"][0],
                                             bank.fields["body_subtreemass"][1]))

    def test_randomized_bank_matches_reconstructed_c_mujoco_world(self):
        config = load_training_config(PROJECT_ROOT/"config"/"training"/"drive.json")
        task = training_task("ramp")
        source = task.build_host_model(PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml")
        bank = task.build_variant_bank(source, config.randomization, seed=12, size=2)
        rebuilt = task.build_host_model(PROJECT_ROOT/"models"/"steadybot_two_link_wheel_legs.xml")
        values = dict(zip(SCENE_PARAMETER_NAMES, bank.scene_parameters[1]))
        task.apply_parameters(rebuilt, values, rough_seed=13)
        mujoco.mj_setConst(rebuilt, mujoco.MjData(rebuilt))
        np.testing.assert_allclose(rebuilt.body_mass, bank.fields["body_mass"][1], rtol=1e-6)
        np.testing.assert_allclose(rebuilt.body_subtreemass,
                                   bank.fields["body_subtreemass"][1], rtol=1e-6)
        np.testing.assert_allclose(rebuilt.geom_pos, bank.fields["geom_pos"][1], rtol=1e-6)

    def test_adaptive_probe_bisects_to_highest_aligned_success(self):
        config = AdaptiveEnvironmentConfig(
            enabled=True, minimum_envs=16, maximum_envs=64, alignment=8,
            headroom_fraction=0.15, headroom_mib=1)
        peaks = {16: 100_000_000, 32: 120_000_000,
                 48: 150_000_000, 56: 160_000_000}
        def probe(**kwargs):
            environments = kwargs["environments"]
            if environments == 64:
                raise InsufficientGpuMemory("unsafe")
            return peaks[environments]
        with (mock.patch("steadybot.training.memory_probe.query_nvidia_memory_bytes",
                         return_value=(10_000_000_000, 9_000_000_000)),
              mock.patch("steadybot.training.memory_probe._probe_fingerprint", return_value="x"),
              mock.patch("steadybot.training.memory_probe._read_cache", return_value={}),
              mock.patch("steadybot.training.memory_probe._write_cache"),
              mock.patch("steadybot.training.memory_probe.run_probe_process",
                         side_effect=probe)):
            selected, report = select_with_full_probe(
                config_path=Path("stand.json"), skill="stand", config=config)
        self.assertEqual(selected, 56)
        self.assertEqual(report["failed_candidates"], [64])


if __name__ == "__main__":
    unittest.main()
