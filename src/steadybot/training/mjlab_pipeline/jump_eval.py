"""Evaluate the first episode on the same 128 seeded starts at each checkpoint."""

import json
from pathlib import Path
import sys
import shutil
import os

import torch


@torch.no_grad()
def evaluate(checkpoint, updates=None, assisted=False, *, velocity_trials=False, stand_probe=False, jump_probe=False, teacher_probe=False, wheel_limits=None, mit_trials=None, terrain_trials=False, scenario=None, callback=None, seed=742):
    import mjlab.tasks  # noqa: F401 - register the task before loading it
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from .config_overlay import apply_overlay, load_overlay
    from .env_cfg import apply_scenario_program
    from .jump import actor_command
    from .scenario_dsl import load_scenario_program
    from dataclasses import asdict

    task = "Mjlab-FollowPoint-Flat-SteadyBot"
    cfg, agent = load_env_cfg(task, play=True), load_rl_cfg(task)
    apply_scenario_program(
        cfg, load_scenario_program(scenario or (Path('modes/universal_c/jump_mix.json') if teacher_probe else checkpoint.parent / 'scenario.json'))
    )
    apply_overlay(cfg, agent, load_overlay(checkpoint.parent / "training.json"))
    universal="universal" in cfg.commands["motion"].scenario_program["jump"]
    cfg.scene.num_envs = 9*128 if universal and not stand_probe and not wheel_limits and not terrain_trials else 128
    if mit_trials or terrain_trials in ("ki", "drive"):
        from .mit_eval import pair_randomization
        for key in ("inertial_parameters", "joint_damping", "wheel_friction", "encoder_bias"):
            cfg.events[key].func = pair_randomization(cfg.events[key].func)
        cfg.scene.num_envs = 128 * (len(mit_trials) if mit_trials else (27 if terrain_trials == "drive" else 4))
    if jump_probe:
        cfg.scene.num_envs = 6 * 128
    if teacher_probe:
        cfg.scene.num_envs = 256
    cfg.seed = seed
    cfg.auto_reset = True
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        if teacher_probe:
            from .jump_probe import teacher_trial
            return teacher_trial(wrapper, env)
        runner = load_runner_cls(task)(
            wrapper, asdict(agent), log_dir=None, device=env.device
        )
        meta = runner.load(
            str(checkpoint), load_cfg={"actor": True}, map_location=env.device
        )
        if universal:
            from .precision import set_command_precision
            set_command_precision(runner.alg.actor, meta.get("compute", {}).get("fine_commands", False))
        if env.jump.guide is not None and env.jump.guide.pose is not None:
            env.jump.skills.pose_levels = meta.get("jump_skills", {}).get(
                "pose_levels", [1, 1]
            )
        policy = runner.get_inference_policy(device=env.device)
        if callback is not None:
            return callback(wrapper, policy, env, runner.alg.actor)
        if terrain_trials:
            from .hill_eval import trial
            return trial(wrapper, policy, env)
        if mit_trials:
            from .mit_eval import compare
            return compare(wrapper, policy, env, mit_trials)
        if wheel_limits:
            from .wheel_eval import compare
            return compare(wrapper, policy, env, wheel_limits)
        if jump_probe:
            from .jump_probe import trial
            return trial(wrapper, policy, env)
        if stand_probe:
            from .universal import evaluate_stand
            return evaluate_stand(wrapper, policy, env)
        if universal:
            from .universal import evaluate as evaluate_universal
            return evaluate_universal(wrapper,policy,env,checkpoint,updates)
        # Auto-resets during either trial reuse inference-mode CUDA buffers.
        with torch.inference_mode():
            obs = wrapper.get_observations()
            j = env.jump
            if j.guide is not None:
                j.guide.off = not assisted
            j.manual = True
            j.xyz.zero_()
            j.xyz[:, 2] = 0.2
            if velocity_trials:
                from .velocity_eval import trials
                return trials(env, wrapper, policy, runner.alg.actor, obs)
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
            stable, held = torch.zeros(2, 128, device=env.device)
            turn, speed, quiet = torch.zeros(3, 128, device=env.device)
            height, roll, pitch = torch.zeros(3, 128, device=env.device)
            for t in range(250):
                if t == 25:
                    j.slot_age.zero_()
                    j.xyz.copy_(commands)
                obs["actor"][:, -3:] = actor_command(env)
                obs, _, done, _ = wrapper.step(policy(obs))
                policy.reset(done.bool())
                alive &= ~done.flatten().bool()
                peak = torch.maximum(peak, j.peak * alive)
                stable = torch.maximum(stable, j.landings * alive)
                held = torch.maximum(held, (j.held >= 0.999).float() * alive)
                wins = torch.maximum(wins, j.wins * alive)
                lifts = torch.maximum(lifts, (j.flight > 0).float() * alive)
                contacts += (j.support.all(1) & alive).float()
                time += alive.float()
                if t >= 25:
                    turn += j.yaw_avg.abs() * alive
                    speed += j.xy_speed * alive
                    quiet += j.quiet * alive
                    height += j.actual * alive
                    g = env.scene["robot"].data.projected_gravity_b
                    roll += torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2])).abs() * alive
                    pitch += torch.rad2deg(g[:, 0].clamp(-1, 1).asin()).abs() * alive
                    error += (j.actual - j.height).abs() * alive
                    forward += env.scene["robot"].data.root_link_lin_vel_b[:, 0] * alive
            for i, (x, z) in enumerate(cases):
                s = slice(16 * i, 16 * i + 16)
                steps = (time[s] - 25).clamp_min(0).sum().clamp_min(1)
                report[f"x{x}_z{z}"] = dict(
                    survival=alive[s].float().mean().item(),
                    standing_s=time[s].mean().item() * env.step_dt,
                    contact_s=contacts[s].mean().item() * env.step_dt,
                    abs_yaw_rad_s=(turn[s].sum() / steps).item(),
                    xy_speed_m_s=(speed[s].sum() / steps).item(),
                    quiet_fraction=(quiet[s].sum() / steps).item(),
                    forward_m_s=(forward[s].sum() / steps).item(),
                    base_height_m=(height[s].sum() / steps).item(),
                    abs_roll_deg=(roll[s].sum() / steps).item(),
                    abs_pitch_deg=(pitch[s].sum() / steps).item(),
                    height_mae_m=(error[s].sum() / steps).item(),
                    takeoff=lifts[s].mean().item(),
                    mean_peak_m=peak[s].mean().item(),
                    height_held=(held[s] * alive[s]).mean().item(),
                    stable_landing=(stable[s] > 0).float().mean().item(),
                    landed=(wins[s] > 0).float().mean().item(),
                    repeated=(wins[s] >= 2).float().mean().item(),
                )
            # Continue the very same crouch starts through the return command.
            j.old_height.copy_(j.height)
            j.slot_age.zero_()
            j.held.zero_()
            j.xyz.zero_()
            j.xyz[:, 2] = 0.2
            returned = torch.zeros_like(alive)
            for _ in range(125):
                obs["actor"][:, -3:] = actor_command(env)
                obs, _, done, _ = wrapper.step(policy(obs))
                policy.reset(done.bool())
                alive &= ~done.flatten().bool()
                returned |= j.held >= 0.999
            report["x0.0_z0.5"]["return"] = (
                (returned & alive & held.bool())[48:64].float().mean().item()
            )
            crouch = slice(32, 48)
            report["x0.0_z0.0"]["return"] = (
                (returned & alive & held.bool())[crouch].float().mean().item()
            )
        out = checkpoint.parent / "evaluations"
        out.mkdir(exist_ok=True)
        label = checkpoint.stem if updates is None else f"model_{updates}"
        if assisted:
            (out / ("assisted_" + label + ".json")).write_text(
                json.dumps(report, indent=2)
            )
            return
        (out / (label + ".json")).write_text(json.dumps(report, indent=2))
        extra = None
        if j.mix is not None:
            extra = evaluate_targets(wrapper, policy, env)
            (out / ("tasks_" + label + ".json")).write_text(json.dumps(extra, indent=2))
        if updates is not None:
            save_best(checkpoint, report, updates, extra)
        if j.guide is None:
            compare(out)
        print(report, "attempts", j.total.tolist(), "vz", j.vz.abs().mean().item())
    finally:
        env.close()
    if not assisted and j.guide is not None:
        del runner, wrapper, policy, env, j
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        evaluate(checkpoint, updates, assisted=True)
        compare(out)


# Resets reuse buffers created by the inference policy and captured CUDA graphs.
@torch.inference_mode()
def evaluate_targets(wrapper, policy, env):
    # A separate seed and reset counters keep this set independent of earlier falls.
    j = env.jump
    j.manual = False
    m = j.mix
    m.forced = True
    wrapper.seed(743)
    env.steadybot_episode_counters.zero_()
    obs, _ = wrapper.reset()
    alive = torch.ones(128, dtype=torch.bool, device=env.device)
    policy.reset(alive.clone())
    wins = torch.zeros_like(alive)
    close = torch.zeros(128, device=env.device)
    steps = torch.zeros_like(close)
    for t in range(round(45 / env.step_dt) + 2):
        obs, _, done, _ = wrapper.step(policy(obs))
        ended = done.flatten().bool()
        policy.reset(ended)
        wins |= alive & m.last_success
        alive &= ~ended
        close += alive * (m.distance <= m.radius)
        steps += alive.float()
        if 4 <= t * env.step_dt < 8:
            wins[64:96] |= alive[64:96] & (j.held[64:96] >= 0.999)
            wins[96:] |= alive[96:] & (m.speed_hold[96:] >= 0.999)
        if t * env.step_dt >= 8:
            alive[64:] = False
        if t % 100 == 0 and not alive.any().item():
            break
    result = dict(
        zip(
            ("reach", "follow", "brake", "turn"),
            wins.view(4, 32).float().mean(1).tolist(),
        )
    )
    result["follow_close_fraction"] = (
        (close[32:64] / steps[32:64].clamp_min(1)).mean().item()
    )
    return result


def save_best(checkpoint, report, updates, extra=None):
    # Equal weight per skill, no reward-scale dependency or survivor-only MAE.
    jumps = [v for k, v in report.items() if float(k.split("_z")[1]) > 0.5]
    drive = report["x0.5_z0.2"]
    scores = [
        report["x0.0_z0.2"]["height_held"],
        report["x0.0_z0.0"]["height_held"],
        report["x0.0_z0.5"]["height_held"],
        report["x0.0_z0.0"]["return"],
        drive["survival"] * max(0.0, 1 - abs(drive["forward_m_s"] - 0.5) / 0.5),
    ]
    scores.extend(
        sum(j[k] for j in jumps) / len(jumps)
        for k in ("stable_landing", "landed", "repeated")
    )
    if extra:
        scores.extend(extra[k] for k in ("reach", "follow", "brake", "turn"))
    score = sum(scores) / len(scores)
    record = checkpoint.parent / "best_skills.json"
    if record.exists() and json.loads(record.read_text())["score"] >= score:
        return
    temp = checkpoint.parent / ".best_skills.tmp"
    shutil.copyfile(checkpoint, temp)
    os.replace(temp, checkpoint.parent / "best_skills.pt")
    record.write_text(
        json.dumps(
            dict(score=score, updates=updates, checkpoint=checkpoint.name), indent=2
        )
    )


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
    for it in sorted(
        int(f.stem.split("_")[-1]) for f in folder.glob("model_[0-9]*.json")
    ):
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
    lines.extend(
        [
            "",
            "| Updates | Crouch held | Extend held | Return from crouch | Stable landing | Stand speed m/s | Abs yaw rad/s | Still time |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for f in sorted(
        folder.glob("model_[0-9]*.json"), key=lambda x: int(x.stem.split("_")[-1])
    ):
        data = json.loads(f.read_text())
        low = data["x0.0_z0.0"]
        stand = data["x0.0_z0.2"]
        if "return" in low:
            stable = (
                sum(data[f"x0.0_z{z}"]["stable_landing"] for z in (0.6, 0.8, 1.0)) / 3
            )
            lines.append(
                f"| {f.stem.split('_')[-1]} | {low['height_held']:.1%} | {data['x0.0_z0.5']['height_held']:.1%} | {low['return']:.1%} | {stable:.1%} |"
                f" {stand.get('xy_speed_m_s', float('nan')):.3f} | {stand.get('abs_yaw_rad_s', float('nan')):.3f} | {stand.get('quiet_fraction', float('nan')):.1%} |"
            )
    lines.extend(
        [
            "",
            "| Updates | Stand height mm | Height MAE mm | Abs roll deg | Abs pitch deg | Stand held |",
            "|---|---|---|---|---|---|",
        ]
    )
    for f in sorted(
        folder.glob("model_[0-9]*.json"), key=lambda x: int(x.stem.split("_")[-1])
    ):
        stand = json.loads(f.read_text())["x0.0_z0.2"]
        if "base_height_m" in stand:
            lines.append(
                f"| {f.stem.split('_')[-1]} | {1000 * stand['base_height_m']:.1f} | {1000 * stand['height_mae_m']:.1f} | "
                f"{stand['abs_roll_deg']:.2f} | {stand['abs_pitch_deg']:.2f} | {stand['height_held']:.1%} |"
            )
    tasks = sorted(
        folder.glob("tasks_model_*.json"), key=lambda x: int(x.stem.split("_")[-1])
    )
    if tasks:
        lines.extend(
            [
                "",
                "Additional 128 starts, 32 per exercise.",
                "",
                "| Updates | Reach | Follow | Brake | Turn | Follow near |",
                "|---|---|---|---|---|---|",
            ]
        )
        for f in tasks:
            a = json.loads(f.read_text())
            lines.append(
                f"| {f.stem.split('_')[-1]} | "
                + " | ".join(
                    f"{a[k]:.1%}"
                    for k in (
                        "reach",
                        "follow",
                        "brake",
                        "turn",
                        "follow_close_fraction",
                    )
                )
                + " |"
            )
    if any(folder.glob("assisted_model_*.json")):
        lines.extend(
            [
                "",
                "Jump trials, 64 starts per mode. Best checkpoint uses autonomous scores only.",
                "",
                "| Updates | Assistance | Lift | Stable landing | Accurate |",
                "|---|---|---|---|---|",
            ]
        )
        for f in sorted(
            folder.glob("assisted_model_*.json"),
            key=lambda x: int(x.stem.split("_")[-1]),
        ):
            for path, mode in (
                (f, "scheduled"),
                (folder / f.name.removeprefix("assisted_"), "off"),
            ):
                data = json.loads(path.read_text())
                jumps = [v for k, v in data.items() if float(k.split("_z")[1]) > 0.5]
                scores = [
                    sum(v[key] for v in jumps) / len(jumps)
                    for key in ("takeoff", "stable_landing", "landed")
                ]
                lines.append(
                    f"| {f.stem.split('_')[-1]} | {mode} | "
                    + " | ".join(f"{v:.1%}" for v in scores)
                    + " |"
                )
        lines.extend(
            [
                "",
                "Paired posture trials, 16 starts per command per mode.",
                "",
                "| Updates | Assistance | Stand held | Drive m/s | Pose | MAE mm | Held | Returned |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for f in sorted(
            folder.glob("assisted_model_*.json"),
            key=lambda x: int(x.stem.split("_")[-1]),
        ):
            for path, mode in (
                (f, "scheduled"),
                (folder / f.name.removeprefix("assisted_"), "off"),
            ):
                data = json.loads(path.read_text())
                for key, name in (("x0.0_z0.0", "Crouch"), ("x0.0_z0.5", "Extend")):
                    pose = data[key]
                    back = f"{pose['return']:.1%}" if "return" in pose else "n/a"
                    lines.append(
                        f"| {f.stem.split('_')[-1]} | {mode} | {data['x0.0_z0.2']['height_held']:.1%} | "
                        f"{data['x0.5_z0.2']['forward_m_s']:.3f} | {name} | {1000 * pose['height_mae_m']:.1f} | "
                        f"{pose['height_held']:.1%} | {back} |"
                    )
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[2:3] == ["--get-up-teacher"]:
        result = evaluate(Path(sys.argv[1]).resolve(), teacher_probe=True)
        Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")
    elif sys.argv[2:3] == ["--jump-probe"]:
        result = evaluate(Path(sys.argv[1]).resolve(), jump_probe=True)
        Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")
    elif sys.argv[2:3] == ["--stand-probe"]:
        result = evaluate(Path(sys.argv[1]).resolve(), stand_probe=True)
        Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")
    else:
        evaluate(
            Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else None
        )
