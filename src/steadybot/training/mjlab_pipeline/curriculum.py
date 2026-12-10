"""Performance-gated curriculum shared by SteadyBot policy families."""

from __future__ import annotations

import torch


class SuccessCurriculum:
    """Advance difficulty from measured episode success, never update number."""

    def __init__(self, cfg, env) -> None:
        del cfg
        self.level = torch.tensor(0.15, device=env.device)
        self.success_ema = torch.tensor(0.0, device=env.device)
        command_cfg = env.command_manager.get_term("motion").cfg
        program = command_cfg.scenario_program or {}
        self._course = any(s["success"]["operator"] == "course_complete" for s in program.get("scenarios", ()))
        self._vx = tuple(command_cfg.vx_range)
        self._yaw = tuple(command_cfg.yaw_rate_range)

    def __call__(self, env, env_ids, promote_threshold: float = 0.80,
                 demote_threshold: float = 0.45):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)
        stages = getattr(getattr(env,"pursuit",None),"stages",None)
        if stages is not None:
            if hasattr(env,"last_episode_outcome"):
                stages.record(env,env_ids)
            return {"stage": stages.level}
        if len(env_ids) > 0:
            gravity = env.scene["robot"].data.projected_gravity_b[env_ids]
            upright = torch.linalg.vector_norm(gravity[:, :2], dim=1) < 0.22
            lived = env.episode_length_buf[env_ids] > 0.45 * env.max_episode_length
            success = (upright & lived).float().mean()
            if self._course and hasattr(env, "steadybot_course_complete"):
                success = env.steadybot_course_complete[env_ids].float().mean()
            self.success_ema.mul_(0.95).add_(0.05 * success)
            if self.success_ema > promote_threshold:
                self.level.add_(0.05).clamp_(max=1.0)
                self.success_ema.mul_(0.75)
            elif self.success_ema < demote_threshold and self.level > 0.15:
                self.level.sub_(0.01).clamp_(min=0.15)
        scale = float(self.level)
        command_cfg = env.command_manager.get_term("motion").cfg
        command_cfg.vx_range = tuple(value * scale for value in self._vx)
        command_cfg.yaw_rate_range = tuple(value * scale for value in self._yaw)
        env.steadybot_curriculum_level = self.level.clone()
        return {"level": self.level, "success_ema": self.success_ema}

