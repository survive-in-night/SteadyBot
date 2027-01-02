"""Train the flat-ground spring-paw policy from scratch or a paw checkpoint."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import mujoco
import numpy as np
import torch

from steadybot.training.mjlab_pipeline.hardware import ROBOT, ROOT
from steadybot.training.mjlab_pipeline.paw_env import END_REASONS, REWARD_NAMES, PawEnv, next_assist, profile
from steadybot.training.mjlab_pipeline.paw_lr import cosine_lr, initial_scale, next_scale
from steadybot.training.mjlab_pipeline.paw_model import PAW_CONFIG
from steadybot.training.mjlab_pipeline.paw_ppo import make_ppo


class Live:
    """Best-effort snapshots. A failed viewer never owns the training process."""

    def __init__(self, path, port, env):
        self.path, self.port = path, port
        self.proc = None
        self.next_launch = self.next_frame = 0.
        self.next_probe = 0.
        self.attention = {}
        self.ids = torch.linspace(0, env.num_envs - 1, min(env.num_envs, 16), device=env.device).long()
        self.start = time.monotonic()

    def probe(self, actor, obs):
        now = time.monotonic()
        if not self.port or now < self.next_probe:
            return
        self.next_probe = now + .4
        try:
            request = self.path / "attention.txt"
            if not request.exists():
                return
            env_id = int(request.read_text().strip())
            if 0 <= env_id < len(obs["actor"]):
                from steadybot.training.mjlab_pipeline.paw_attention import capture
                self.attention = capture(actor, obs, env_id)
        except Exception as error:
            self.next_probe = now + 5.
            print(f"[Viser] Attention sample skipped ({error})", flush=True)

    def publish(self, env, obs, iteration, total, session_steps, phase="rollout"):
        now = time.monotonic()
        if not self.port or (phase == "rollout" and now < self.next_frame):
            return
        self.next_frame = now + .12
        try:
            if (self.proc is None or self.proc.poll() is not None) and now >= self.next_launch:
                self.next_launch = now + 10.
                with (self.path / "viewer.log").open("ab") as log:
                    self.proc = subprocess.Popen(
                        [sys.executable, "-u", "-m", "steadybot.training.mjlab_pipeline.paw_viewer",
                         str(self.path), "--port", str(self.port), "--parent", str(os.getpid())],
                        stdout=log, stderr=log, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            ids = self.ids
            R = env.R[ids, 2]
            rp = torch.stack((torch.atan2(R[:, 1], R[:, 2]), -R[:, 0].clamp(-1, 1).asin()), 1)
            fields = dict(qpos=env.qpos, actor=obs["actor"], action=env.applied_action, contacts=env.contacts,
                          command=env.command_used, score=env.score, reward=env.reward, age=env.age,
                          episode=env.episode, last_end=env.last_end, step_count=env.step_count,
                          clearance=env.clearance, pad_speeds=env.pad_speeds, velocity=env.horizontal,
                          angular=env.qvel[:, 3:6], velocity_pair=env.velocity_pair,
                          target=env.target, requested=env.requested, delivered=env.ctrl, capacity=env.capacity,
                          oscillation=env.oscillation, terms=env.reward_parts, totals=env.totals,
                          reference=env.reference, policy=env.policy, assist=env.assist, correction=env.correction,
                          minimal=env.minimal, teacher=env.teacher,
                          gait_hz=env.gait_hz, stride_scale=env.stride_scale, roll_scale=env.roll_scale,
                          knee_trim=env.knee_trim, steer=env.steer, route=env.route, guide=env.guide,
                          cross_track=env.cross_track, mean_cross_track=env.mean_cross_track,
                          tracked_speed=env.mean_velocity[:, 0])
            payload = {k: v[ids].cpu().numpy() for k, v in fields.items()}
            payload["age"] = payload["age"] * env.step_dt
            tmp = self.path / "frame.tmp.npz"
            np.savez(tmp, **payload, **self.attention, roll_pitch=rp.cpu().numpy(), env_ids=ids.cpu().numpy(),
                     reward_names=REWARD_NAMES, end_reasons=END_REASONS,
                     iteration=iteration, total_steps=total, num_envs=env.num_envs,
                     fps=session_steps / max(.001, now - self.start), phase=phase, stage=env.stage)
            tmp.replace(self.path / "frame.npz")
            self.attention = {}
        except Exception as error:
            self.next_frame = now + 2.
            print(f"[Viser] Snapshot skipped ({error})", flush=True)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def checkpoint(path, algo, iteration, cfg, *, assistance=None, next_assistance=None, next_lr_scale=1.):
    tmp = path / "checkpoint.tmp"
    torch.save({**algo.save(), "iter": iteration, "profile": "spring-paws", "config": cfg,
                "assistance": assistance, "next_assistance": next_assistance, "next_lr_scale": next_lr_scale}, tmp)
    tmp.replace(path / f"model_{iteration}.pt")


def train(cfg, path, device, port, resume=None):
    if device != "cpu":
        os.environ.setdefault("STEADYBOT_UC_FUSED", "1")
        os.environ.setdefault("STEADYBOT_UC_ST", "1")
        os.environ.setdefault("STEADYBOT_PHYSICS_PROFILE", "optimized")
        torch.cuda.set_device(device)
    saved = None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved.get("profile") != "spring-paws":
            raise ValueError("Expected a six-motor spring-paw checkpoint")
    first = saved["iter"] + 1 if saved else 1
    scale = initial_scale(cfg, saved)
    if first > cfg["iterations"]:
        raise ValueError("The chosen checkpoint has already reached the training budget")
    seed = cfg["seed"] + first - 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    path.mkdir(parents=True, exist_ok=False)
    print(f"[Paws] {path} (pid {os.getpid()})", flush=True)
    params = dict(cfg, hardware=ROBOT, paws=json.loads(PAW_CONFIG.read_text(encoding="utf-8")),
                  resume=str(resume) if resume else None, device=device, port=port)
    (path / "training.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    env = PawEnv(cfg, device, first)
    assistance = saved.get("next_assistance") if saved else None
    mujoco.mj_saveModel(env.model, str(path / "model.mjb"), None)
    obs = env.observations()
    algo = make_ppo(env, obs, cfg)
    if saved:
        algo.load(saved)
        del saved
    else:
        checkpoint(path, algo, 0, cfg)
    batch = cfg["steps"] * cfg["num_envs"]
    initial = (first - 1) * batch
    live = Live(path, port, env)
    try:
        for iteration in range(first, cfg["iterations"] + 1):
            start = time.monotonic()
            env.set_iteration(iteration, assistance=assistance)
            lr = max(cfg["lr_end"], scale * cosine_lr(cfg, iteration))
            algo.learning_rate = lr
            for group in algo.optimizer.param_groups:
                group["lr"] = lr
            stats = torch.zeros(7, device=device)
            walk = torch.zeros(22, device=device)
            with torch.inference_mode():
                for step in range(cfg["steps"]):
                    if step:
                        live.probe(algo.actor, obs)
                    raw = algo.act(obs)
                    obs, reward, done, extras = env.step(raw)
                    algo.process_env_step(obs, reward, done, extras)
                    stats += extras["paw_stats"]
                    walk += extras["walk_stats"]
                    total = (iteration - 1) * batch + (step + 1) * env.num_envs
                    live.publish(env, obs, iteration, total, total - initial)
                algo.compute_returns(obs)
                live.publish(env, obs, iteration, total, total - initial, "optimizer")
            reward_sum, episodes, timeouts, supported, forward, command, height = stats.tolist()
            (walks, vx, single, steps, slip, assist_sum, rock, drift, heading,
             overspeed, over_count, correction, minimal, min_vx, min_steps, min_cmd, min_assist,
             slow, slow_vx, slow_steps, slow_cmd, slow_assist) = walk.tolist()
            divisor = max(1, walks)
            small, regular = max(1, minimal), max(1, walks - minimal)
            slow_divisor = max(1, slow)
            rollout_seconds = time.monotonic() - start
            metrics = algo.update()
            following = next_scale(cfg, scale, metrics["policy_kl"], metrics["optimizer_steps"])
            next_lr = max(cfg["lr_end"], following * cosine_lr(cfg, min(iteration + 1, cfg["iterations"])))
            elapsed = time.monotonic() - start
            row = dict(iteration=iteration, stage=env.stage, speed_cap=env.speed_cap, lr=lr, total_steps=total,
                       lr_scale=scale, next_lr_scale=following, next_lr=next_lr, kl_stopped=algo.stopped_on_kl,
                       assistance=env.assistance, walk_slow_fraction=slow / divisor,
                       walk_slow_command_m_s=slow_cmd / slow_divisor, walk_slow_forward_m_s=slow_vx / slow_divisor,
                       walk_slow_steps_s=slow_steps / (slow_divisor * env.step_dt),
                       walk_slow_assist=slow_assist / slow_divisor,
                       steps_per_second=batch / elapsed, rollout_seconds=rollout_seconds, seconds=elapsed,
                       mean_reward=reward_sum / batch, episodes=int(episodes), timeouts=int(timeouts),
                       both_supported=supported / batch, forward_m_s=forward / batch,
                       command_m_s=command / batch, height_m=height / batch,
                       walk_fraction=walks / batch, walk_command_m_s=command / divisor,
                       walk_forward_m_s=vx / divisor, walk_single_support=single / divisor,
                       walk_steps_s=steps / (divisor * env.step_dt), walk_slip_m_s=slip / divisor,
                       walk_assist=assist_sum / divisor, walk_rock_rad_s=math.sqrt(rock / divisor),
                       walk_minimal_fraction=minimal / divisor,
                       walk_minimal_assist=min_assist / small, walk_regular_assist=(assist_sum - min_assist) / regular,
                       walk_minimal_forward_m_s=min_vx / small, walk_regular_forward_m_s=(vx - min_vx) / regular,
                       walk_minimal_command_m_s=min_cmd / small, walk_regular_command_m_s=(command - min_cmd) / regular,
                       walk_minimal_steps_s=min_steps / (small * env.step_dt),
                       walk_regular_steps_s=(steps - min_steps) / (regular * env.step_dt),
                       walk_overspeed_m_s=overspeed / divisor, walk_overspeed_fraction=over_count / divisor,
                       walk_correction=correction / divisor,
                       walk_abs_y_m=drift / divisor, walk_abs_yaw_deg=math.degrees(heading / divisor),
                       gpu_peak_mb=torch.cuda.max_memory_reserved(device) / 2**20 if device != "cpu" else 0,
                       **metrics)
            # The low-assistance cohort is deliberately challenged. Its slower
            # starts must not cause the main group's fade to reverse.
            assistance = next_assist(cfg["residual"], iteration, env.assistance, row["walk_regular_forward_m_s"],
                                     row["walk_regular_command_m_s"], row["walk_regular_steps_s"])
            row["next_assistance"] = assistance
            scale = following
            line = json.dumps(row, allow_nan=False)
            with (path / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
            print(line, flush=True)
            if iteration in (first, cfg["iterations"]) or iteration % cfg["save_interval"] == 0:
                checkpoint(path, algo, iteration, cfg, assistance=env.assistance,
                           next_assistance=assistance, next_lr_scale=scale)
    finally:
        live.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8082, help="Viser port (0 disables the viewer)")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    cfg = profile()
    for key in ("num_envs", "iterations", "minibatches", "steps"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=cfg[key])
    args = parser.parse_args()
    for key in ("num_envs", "iterations", "minibatches", "steps"):
        cfg[key] = getattr(args, key)
        if cfg[key] < 1:
            parser.error(f"{key} must be positive")
    if cfg["num_envs"] % cfg["minibatches"]:
        parser.error("num_envs must be divisible by minibatches")
    path = args.output or ROOT / "logs/rsl_rl/steadybot_paws" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.device == "cpu":
        train(cfg, path.resolve(), args.device, args.port, args.resume)
    else:
        # Warp captures simulation graphs on the stream shared with PyTorch.
        # CUDA forbids capture on the legacy default stream.
        stream = torch.cuda.Stream(device=args.device)
        with torch.cuda.stream(stream):
            train(cfg, path.resolve(), args.device, args.port, args.resume)


if __name__ == "__main__":
    main()
