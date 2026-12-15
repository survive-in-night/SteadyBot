"""Evaluate the first episode on the same 128 seeded starts at each checkpoint."""

import json
from pathlib import Path
import sys

import torch


@torch.no_grad()
def evaluate(checkpoint):
    import mjlab.tasks  # noqa: F401 - register the task before loading it
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from .config_overlay import apply_overlay, load_overlay
    from .env_cfg import apply_scenario_program
    from .scenario_dsl import load_scenario_program
    from dataclasses import asdict

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    cfg, agent = load_env_cfg(task, play=True), load_rl_cfg(task)
    apply_scenario_program(
        cfg, load_scenario_program(checkpoint.parent / "scenario.json")
    )
    apply_overlay(cfg, agent, load_overlay(checkpoint.parent / "training.json"))
    cfg.scene.num_envs = 128
    cfg.seed = 742
    cfg.auto_reset = True
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = load_runner_cls(task)(
            wrapper, asdict(agent), log_dir=None, device=env.device
        )
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=env.device)
        policy = runner.get_inference_policy(device=env.device)
        obs = wrapper.get_observations()
        j = env.jump
        j.manual = True
        report = {}
        # 16 trials per command. Use identical initial states across checkpoints.
        cases = [
            (0.0, 0.2),
            (0.5, 0.2),
            (0.0, 0.0),
            (0.0, 0.5),
            (0.0, 0.6),
            (0.0, 0.8),
            (0.0, 1.0),
            (0.5, 1.0),
        ]
        commands = torch.tensor(
            [[x, 0.0, z] for x, z in cases], device=env.device
        ).repeat_interleave(16, 0)
        alive = torch.ones(128, dtype=torch.bool, device=env.device)
        peak, wins, time, error, forward, lifts, contacts = torch.zeros(
            7, 128, device=env.device
        )
        for t in range(250):
            if t >= 25:
                j.xyz.copy_(commands)
            obs["actor"][:, -3:] = j.xyz
            obs, _, done, _ = wrapper.step(policy(obs))
            policy.reset(done.bool())
            alive &= ~done.flatten().bool()
            peak = torch.maximum(peak, j.peak * alive)
            wins = torch.maximum(wins, j.wins * alive)
            lifts = torch.maximum(lifts, (j.flight > 0).float() * alive)
            contacts += (j.support.all(1) & alive).float()
            time += alive.float()
            if t >= 25:
                error += (j.actual - j.height).abs() * alive
                forward += env.scene["robot"].data.root_link_lin_vel_b[:, 0] * alive
        for i, (x, z) in enumerate(cases):
            s = slice(16 * i, 16 * i + 16)
            steps = (time[s] - 25).clamp_min(0).sum().clamp_min(1)
            report[f"x{x}_z{z}"] = dict(
                survival=alive[s].float().mean().item(),
                standing_s=time[s].mean().item() * env.step_dt,
                contact_s=contacts[s].mean().item() * env.step_dt,
                forward_m_s=(forward[s].sum() / steps).item(),
                height_mae_m=(error[s].sum() / steps).item(),
                takeoff=lifts[s].mean().item(),
                mean_peak_m=peak[s].mean().item(),
                landed=(wins[s] > 0).float().mean().item(),
                repeated=(wins[s] >= 2).float().mean().item(),
            )
        out = checkpoint.parent / "evaluations"
        out.mkdir(exist_ok=True)
        (out / (checkpoint.stem + ".json")).write_text(json.dumps(report, indent=2))
        compare(out)
        print(report, "attempts", j.total.tolist(), "vz", j.vz.abs().mean().item())
    finally:
        env.close()


def compare(folder):
    """Update an English side-by-side summary as checkpoints become available."""
    lines = [
        "# Jump MIT • 128 fixed starts, 5 s per trial",
        "",
        "16 trials per command. Peak is the best COM rise per trial, including zero for misses. "
        "A landing counts only within height tolerance after stable contact.",
        "",
        "| Update | Stand survival | Drive m/s | Crouch MAE cm | Extend MAE cm | Peaks cm at Z=.6 / .8 / 1 | Strictly increasing | Landed | Repeated | Moving landed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for it in sorted(int(f.stem.split("_")[-1]) for f in folder.glob("model_[0-9]*.json")):
        path = folder / f"model_{it}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        jumps = [data[f"x0.0_z{z}"] for z in (0.6, 0.8, 1.0)]
        heights = [100 * j["mean_peak_m"] for j in jumps]
        peaks = " / ".join(f"{h:.2f}" for h in heights)
        increasing = heights[0] < heights[1] < heights[2]
        landed = sum(j["landed"] for j in jumps) / 3
        repeated = sum(j["repeated"] for j in jumps) / 3
        lines.append(
            f"| {it} | {data['x0.0_z0.2']['survival']:.1%} | {data['x0.5_z0.2']['forward_m_s']:.3f} | "
            f"{100 * data['x0.0_z0.0']['height_mae_m']:.2f} | {100 * data['x0.0_z0.5']['height_mae_m']:.2f} | "
            f"{peaks} | {increasing} | {landed:.1%} | {repeated:.1%} | {data['x0.5_z1.0']['landed']:.1%} |"
        )
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve())
