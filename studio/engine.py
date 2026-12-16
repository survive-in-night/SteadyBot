"""One isolated MJLab world. Never connects to the training process."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .robot import DEFAULT as DEFAULT_ROBOT
from .robot import Profile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
DEFAULT = CHECKPOINTS / "torque/reach_point_terrain/2725/model_2725.pt"
_legacy = ROOT / "logs/torque_baseline_model_2725/model_2725.pt"
if not DEFAULT.exists() and _legacy.exists():
    DEFAULT = _legacy


def catalog():
    """Only show complete bundles. Keep raw training runs in the file picker."""
    return {
        path.relative_to(CHECKPOINTS).as_posix(): path
        for path in sorted(CHECKPOINTS.rglob("*.pt"))
        if all(
            path.with_name(name).is_file()
            for name in ("scenario.json", "training.json")
        )
    }


TASK = "Mjlab-FollowPoint-Flat-SteadyBot"


class World:
    def __init__(
        self, checkpoint=DEFAULT, task=TASK, seed=42, terrain=False, robot=DEFAULT_ROBOT
    ):
        profile = Profile(robot)
        physical = profile.validate()
        os.environ.setdefault("STEADYBOT_PHYSICS_PROFILE", "optimized")
        os.environ.setdefault("STEADYBOT_TRANSFORMER_CACHE", "graph")
        import mjlab.tasks  # noqa: F401
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

        from steadybot.training.mjlab_pipeline.config_overlay import (
            apply_overlay,
            load_overlay,
        )
        from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
        from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

        cfg = load_env_cfg(task, play=True)
        agent = load_rl_cfg(task)
        folder = checkpoint.parent
        program = load_scenario_program(folder / "scenario.json")
        # Moving-target policies with full_speed_distance_m require the
        # terrain program. Keep their original physics and observation layout.
        requires_map = (
            "full_speed_distance_m" in program.document
            and "stationary_target" not in program.document
        )
        if not terrain and "terrain_seed" in program.document and requires_map:
            print("This policy requires its original terrain. Keeping the map.")
        elif not terrain and "terrain_seed" in program.document:
            doc = program.document.copy()
            doc.pop("terrain_seed")
            with TemporaryDirectory() as temp:
                path = Path(temp) / "flat.json"
                path.write_text(json.dumps(doc), encoding="utf8")
                program = load_scenario_program(path)
        apply_scenario_program(cfg, program)
        apply_overlay(cfg, agent, load_overlay(folder / "training.json"))
        self.jump = "jump" in program.document
        self.universal = "universal" in program.document.get("jump",{})
        self.z = .2
        if not self.jump:
            cfg.scene.entities["robot"].spec_fn = profile.spec
            cfg.scene.entities["robot"].init_state.pos = tuple(physical.body("base").pos)
        cfg.scene.num_envs = 1
        cfg.seed = seed
        self.steer = list(cfg.observations["actor"].terms)[-1] == "travel_direction_xyz"
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.wrapper = RslRlVecEnvWrapper(self.env, clip_actions=agent.clip_actions)
        cls = load_runner_cls(task) or MjlabOnPolicyRunner
        runner = cls(self.wrapper, asdict(agent), device=device)
        runner.load(
            str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
        )
        if self.jump and self.env.jump.guide is not None:
            # Demo reports the autonomous policy, like the exported graph.
            self.env.jump.guide.off = True
        if self.universal:
            self.env.jump.manual=True
            if terrain:
                self.env.jump.skills.updates=2000
                self.wrapper.reset()
        self.policy = runner.get_inference_policy(device=device)
        self.obs = self.wrapper.get_observations()
        self.model = self.env.sim.mj_model
        self.robot = profile.resolve(self.model)
        if self.jump and profile.doc.get("geometry", "mjcf") != "mjcf":
            import numpy as np
            scale = program.document["jump"].get("link_m", .1) / .1
            for name, mesh in self.robot.meshes.items():
                if name.endswith(("_upper_leg", "_lower_leg")) and scale != 1:
                    mesh[:, 2] *= scale
                    mesh[:, 5] /= scale
                    mesh[:, 3:6] /= np.maximum(np.linalg.norm(mesh[:, 3:6], axis=1, keepdims=True), 1e-8)
        self.dt = float(self.env.step_dt)
        self.torch = torch

    def step(self, command):
        """Return pose, velocity, local input and reset flag for the same control tick."""
        torch = self.torch
        with torch.inference_mode():
            d = self.env.sim.data
            if self.steer:
                yaw = self.env.scene["robot"].data.heading_w[0]
                x, y = map(float, command)
                c, s = yaw.cos(), yaw.sin()
                local = torch.stack((x * c + y * s, y * c - x * s, yaw * 0))
                if self.jump:
                    from steadybot.training.mjlab_pipeline.jump import bound_xyz, actor_command
                    local[2] = self.z
                    local = bound_xyz(local)
                    self.env.jump.manual = True
                    self.env.jump.xyz[0] = local
                self.obs["actor"][0, -3:] = actor_command(self.env)[0] if self.jump else local
            else:
                local = d.qvel[0, :3] * 0
            state = torch.cat((d.qpos[0], d.qvel[0], local))
            self.obs, _, done, _ = self.wrapper.step(self.policy(self.obs))
            self.policy.reset(done.bool())
            return torch.cat((state, done.float().flatten())).cpu().numpy()

    def close(self):
        self.env.close()
