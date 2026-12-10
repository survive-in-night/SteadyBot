"""Interactive EVALUATION environment, separate from the training batch."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time


def _checkpoint_iteration(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _latest_checkpoint(experiment_name: str) -> Path:
    root = Path("logs") / "rsl_rl" / experiment_name
    candidates = list(root.glob("*/latest.pt")) or list(root.glob("*/model_*.pt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints found below {root.resolve()}")
    return max(candidates, key=lambda path: (path.parent.name, _checkpoint_iteration(path)))


def _checkpoint_or_wait(experiment_name: str, follow: bool) -> Path:
    while True:
        try:
            return _latest_checkpoint(experiment_name)
        except FileNotFoundError:
            if not follow:
                raise
            root = (Path("logs") / "rsl_rl" / experiment_name).resolve()
            print(
                f"[WAIT] Training is still in preflight or has not saved its first "
                f"checkpoint. Waiting below {root} ...",
                flush=True,
            )
            time.sleep(5.0)


class _FollowingPolicy:
    """Policy proxy that reloads only a checkpoint whose size is stable."""

    def __init__(self, runner, policy, checkpoint: Path, device: str) -> None:
        self.runner = runner
        self.policy = policy
        self.directory = checkpoint.parent
        self.current = checkpoint.resolve()
        stat = self.current.stat()
        self._current_signature = (stat.st_size, stat.st_mtime_ns)
        self.device = device
        self._last_check = 0.0
        self._pending: tuple[Path, int] | None = None

    def __call__(self, observations):
        now = time.monotonic()
        if now - self._last_check >= 1.0:
            self._last_check = now
            files = list(self.directory.glob("latest.pt")) or list(self.directory.glob("model_*.pt"))
            if files:
                candidate = max(files, key=_checkpoint_iteration).resolve()
                stat = candidate.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if candidate != self.current or signature != self._current_signature:
                    pending = (candidate, hash(signature))
                    if self._pending == pending:
                        self.runner.load(
                            str(candidate),
                            load_cfg={"actor": True},
                            strict=True,
                            map_location=self.device,
                        )
                        self.policy = self.runner.get_inference_policy(device=self.device)
                        self.current = candidate
                        self._current_signature = signature
                        self._pending = None
                        print(f"[INFO] Follow loaded {candidate.name}", flush=True)
                    else:
                        self._pending = pending
        return self.policy(observations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--viewer", choices=("native", "viser"), default="native")
    parser.add_argument("--device")
    args = parser.parse_args()

    import torch
    import mjlab.tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    env_cfg = load_env_cfg(args.task_id, play=True)
    agent_cfg = load_rl_cfg(args.task_id)
    checkpoint = (
        _checkpoint_or_wait(agent_cfg.experiment_name, args.follow)
        if args.checkpoint == "latest"
        else Path(args.checkpoint)
    )
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if (checkpoint.parent / "training.json").exists():
        from steadybot.training.mjlab_pipeline.config_overlay import apply_overlay, load_overlay
        from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program
        from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
        apply_scenario_program(env_cfg, load_scenario_program(checkpoint.parent / "scenario.json"))
        apply_overlay(env_cfg, agent_cfg, load_overlay(checkpoint.parent / "training.json"))
    env_cfg.scene.num_envs = args.num_envs
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task_id) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    if args.follow:
        policy = _FollowingPolicy(runner, policy, checkpoint, device)
    print(
        f"[EVALUATION] Viewing {args.task_id}, {args.num_envs} separate evaluation worlds, "
        f"checkpoint={checkpoint.name}"
    )
    print("[EVALUATION] These are not the live training worlds; use steadybot-live for those.")
    print("[INFO] Native controls: A=all worlds, ,/.=environment, P=plots, R=debug")
    if args.viewer == "native":
        NativeMujocoViewer(wrapped, policy).run()
    else:
        ViserPlayViewer(wrapped, policy).run()
    env.close()


if __name__ == "__main__":
    main()
