"""Paired flat-floor Jump Mix launch trials without a policy network."""

from pathlib import Path
from unittest.mock import patch
import itertools
import sys

import torch


@torch.inference_mode()
def run():
    import mjlab.tasks
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from .config_overlay import apply_overlay, load_overlay
    from .env_cfg import apply_scenario_program
    from .scenario_dsl import load_scenario_program
    from .mit_eval import pair_randomization, check_pairs
    from . import map_spawn

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    cfg, agent = load_env_cfg(task, play=True), load_rl_cfg(task)
    root = Path("modes/universal_c")
    apply_scenario_program(cfg, load_scenario_program(root / "jump_mix.json"))
    apply_overlay(cfg, agent, load_overlay(root / "jump_mix_training.json"))
    for key in (
        "inertial_parameters",
        "joint_damping",
        "wheel_friction",
        "encoder_bias",
    ):
        cfg.events[key].func = pair_randomization(cfg.events[key].func)
    grid = list(
        itertools.product(
            [(12, 0.4, 40), (16, 0.4, 100), (16, 0.4, 40), (14, 0.35, 40)],
            [
                (0.16, 0.14, 0.55, 0.999),
                (0.30, 0.12, 0.36, 0.22),
                (0.30, 0.12, 0.36, 0.30),
                (0.36, 0.14, 0.36, 0.22),
            ],
            [0.26, 0.32, 0.38],
        )
    )
    sweep = "--sweep" in sys.argv
    if not sweep:
        grid = [("configured", "configured", g) for g in (0.0, 0.26, 0.32, 0.38)]
    cfg.seed = 742
    cfg.scene.num_envs = 128 * len(grid)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        j = env.jump
        env.paired_trials = 128
        env.ppo_updates = 3600
        j.skills.weights = [0, 0, 0, 0, 100, 0, 0, 0, 0]
        j.skills.updates = 0
        j.guide.table[:] = j.xyz.new_tensor([1.0, 0.0])
        j.guide.fade = 1.0
        j.cfg["imitation"]["solo"] = 0.0
        j.moving_cfg["push_probability"] = 0.0
        wrapper.seed(742)
        env.steadybot_episode_counters.zero_()
        with patch.object(map_spawn, "flat_reach", return_value=True):
            wrapper.reset()
        motor = env.action_manager.get_term("torque")
        if sweep:
            params = j.xyz.new_tensor(
                [[0, k, d, 12, s] for (k, d, s), _, _ in grid]
            ).repeat_interleave(128, 0)
            motor.mit_trials = wp.from_torch(params)
            times = j.xyz.new_tensor([[*t, g] for _, t, g in grid]).repeat_interleave(
                128, 0
            )
            (
                j.cfg["preload_ramp_s"],
                j.cfg["preload_min_s"],
                j.cfg["thrust_timeout_s"],
                j.cfg["push_knee_fraction"],
                gain,
            ) = times.unbind(1)
            j.cfg["preload_lookahead_s"] = (times[:, 0] > 0.16) * 0.075
        else:
            gain = j.xyz.new_tensor([g for _, _, g in grid]).repeat_interleave(128)
        robot = env.scene["robot"].data
        check_pairs(robot.root_link_pos_w - env.scene.env_origins, "root")
        check_pairs(motor.mit_gains, "gains")
        check_pairs(env.sim.data.qpos, "qpos")
        check_pairs(env.sim.data.qvel, "qvel")
        assert (j.task == 4).all()
        active = torch.ones_like(j.task, dtype=torch.bool)
        stats = torch.zeros((env.num_envs, 7), device=env.device)
        action = torch.zeros((env.num_envs, 8), device=env.device)
        for _ in range(166):
            j.xyz[:, 2] = 0.8
            j.commanded[:, 2] = 0.8
            # Fixed proportional wheel stabilizer, no learned actions.
            pitch = robot.projected_gravity_b[:, 0]
            rate = robot.root_link_ang_vel_b[:, 1]
            action[:, 2::4] = (gain * (2 * pitch + 0.18 * rate)).clamp(-0.8, 0.8)[
                :, None
            ]
            old = j.phase.clone()
            _, _, done, _ = wrapper.step(action)
            active &= ~done.flatten().bool()
            land = (old == 5) & (j.phase == 0) & (j.guide.reason == 0)
            obs = torch.stack(
                (
                    j.phase == 1,
                    j.phase == 2,
                    j.phase == 3,
                    land,
                    j.peak,
                    j.flight,
                    j.guide.reason == 1,
                ),
                1,
            )
            stats = torch.maximum(stats, obs * active[:, None])
            active &= ~land & (j.guide.reason == 0)
        print(
            "trial parameters | preload push lift stable sum_peak_m sum_air_s shallow"
        )
        for trial, row in zip(grid, stats.view(-1, 128, 7).sum(1).tolist()):
            print("trial", trial, *(round(x, 3) for x in row), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run()
