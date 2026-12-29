"""Non-blocking snapshots of the real MJLab training batch.

The publisher deliberately lives on the training side and only copies selected
rows.  The consumer is a separate, CPU-only process; it never owns a policy or
steps physics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import warp as wp


_HEADER_SIZE = 64
_HEADER = struct.Struct("<8sQQdQ")
_MAGIC = b"STBTLIVE"


def stage_fields(env, jump):
    from .map_spawn import warming_up, flat_reach
    # Keep the shared-memory field names and sizes fixed across stages.
    fields = {jump.skills.focus: jump.age.new_ones(1)}
    if jump.skills.focus == "reach_terrain":
        fields["flat_reach"] = jump.age.new_full((1,), float(flat_reach(env, jump.cfg["universal"])))
        fields["stand_warmup"] = jump.age.new_full(
            (1,), float(warming_up(env, jump.cfg["universal"]))
        )
    return fields


def attention_snapshot(att, ids, reference):
    """Select displayed worlds before reducing. Keep all four query heads."""
    if att is None:
        return {
            "spatial": reference.new_zeros(len(ids), 2, 4, 8, 8),
            "local_heads": reference.new_zeros(len(ids), 4, 17),
            "temporal": reference.new_zeros(len(ids), 5, 21),
        }
    # Local weights are [world, token, head, lag]. Each final head has
    # its own lag grid, so only average over tokens within that head.
    local = att[1][ids].mean(1)
    rows = [local.mean(1)] + [a[ids].mean((1, 2)) for a in att[3:]]
    return {
        "spatial": torch.stack([att[k][ids] for k in (0, 2)], 1),
        "local_heads": local,
        "temporal": torch.stack(
            [torch.nn.functional.pad(row, (0, 21 - row.shape[-1])) for row in rows], 1
        ),
    }


@wp.kernel
def _accumulate_live_scores_kernel(
    sample_ids: wp.array(dtype=wp.int64),
    rewards: wp.array(dtype=wp.float32),
    dones: wp.array(dtype=wp.int64),
    term_rates: wp.array2d(dtype=wp.float32),
    episode_reward: wp.array(dtype=wp.float32),
    episode_terms: wp.array2d(dtype=wp.float32),
    terminal_reward: wp.array(dtype=wp.float32),
    terminal_terms: wp.array2d(dtype=wp.float32),
    terminal_hold: wp.array(dtype=wp.int64),
    completed_sum: wp.array(dtype=wp.float32),
    completed_count: wp.array(dtype=wp.int64),
    dt: float,
    term_count: int,
    terminal_frames: int,
):
    local = wp.tid()
    world = sample_ids[local]
    score = episode_reward[local] + rewards[world]
    episode_reward[local] = score
    for term in range(term_count):
        value = episode_terms[local, term] + term_rates[world, term] * dt
        episode_terms[local, term] = value
    if dones[world] != wp.int64(0):
        terminal_reward[local] = score
        for term in range(term_count):
            terminal_terms[local, term] = episode_terms[local, term]
            episode_terms[local, term] = 0.0
        terminal_hold[local] = wp.int64(terminal_frames)
        wp.atomic_add(completed_sum, 0, score)
        wp.atomic_add(completed_count, 0, wp.int64(1))
        episode_reward[local] = 0.0
    elif terminal_hold[local] > wp.int64(0):
        terminal_hold[local] = terminal_hold[local] - wp.int64(1)


@dataclass(frozen=True)
class LiveViewConfig:
    enabled: bool = True
    backend: str = "viser"
    sample_envs: int = 16
    fps: int = 10
    auto_open: bool = True

    @classmethod
    def from_environment(cls) -> "LiveViewConfig":
        return cls(
            enabled=os.getenv("STEADYBOT_LIVE_VIEW", "1") != "0",
            backend=os.getenv("STEADYBOT_LIVE_BACKEND", "viser"),
            sample_envs=int(os.getenv("STEADYBOT_LIVE_SAMPLE_ENVS", "16")),
            fps=int(os.getenv("STEADYBOT_LIVE_FPS", "10")),
            auto_open=os.getenv("STEADYBOT_LIVE_AUTO_OPEN", "1") != "0",
        )


class DoubleBufferWriter:
    """Fixed-layout double buffer backed by a Windows named memory mapping."""

    def __init__(self, mapping_name: str, arrays: dict[str, np.ndarray]) -> None:
        if os.name != "nt":
            raise RuntimeError("live training shared memory requires native Windows")
        self.mapping_name = mapping_name
        offset = 0
        fields: dict[str, dict[str, Any]] = {}
        for name, value in arrays.items():
            value = np.ascontiguousarray(value)
            fields[name] = {
                "offset": offset,
                "shape": list(value.shape),
                "dtype": value.dtype.str,
                "nbytes": value.nbytes,
            }
            offset += value.nbytes
        self.slot_bytes = offset
        self.fields = fields
        self.mapping_size = _HEADER_SIZE + 2 * self.slot_bytes
        self._mmap = mmap.mmap(
            -1, self.mapping_size, tagname=self.mapping_name, access=mmap.ACCESS_WRITE
        )
        _HEADER.pack_into(self._mmap, 0, _MAGIC, 0, 0, 0.0, 0)
        self.sequence = 0

    def write(self, arrays: dict[str, np.ndarray], dropped: int) -> int:
        slot = (self.sequence + 1) & 1
        base = _HEADER_SIZE + slot * self.slot_bytes
        for name, spec in self.fields.items():
            value = np.ascontiguousarray(arrays[name])
            if value.nbytes != spec["nbytes"]:
                raise ValueError(f"live field {name!r} changed size")
            start = base + int(spec["offset"])
            self._mmap[start : start + value.nbytes] = value.view(np.uint8)
        self.sequence += 1
        _HEADER.pack_into(
            self._mmap, 0, _MAGIC, slot, self.sequence, time.time(), dropped
        )
        return self.sequence

    def close(self) -> None:
        self._mmap.flush()
        self._mmap.close()

    def save(self, path: Path) -> None:
        """Persist both slots so a completed run remains inspectable."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._mmap.seek(0)
        path.write_bytes(self._mmap.read(self.mapping_size))


class LiveTrainingBridge:
    """Asynchronously publish exact sampled rows of a running GPU environment."""

    def __init__(self, vec_env, log_dir: str, config: LiveViewConfig) -> None:
        self.vec_env = vec_env
        self.env = vec_env.unwrapped
        self.log_dir = Path(log_dir).resolve()
        self.config = config
        self.task_id = os.getenv("STEADYBOT_LIVE_TASK_ID", "unknown")
        self.live_dir = self.log_dir / "live"
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.session_path = self.live_dir / "session.json"
        self.model_path = self.live_dir / "model.mjb"
        token = hashlib.sha256(str(self.log_dir).encode()).hexdigest()[:16]
        self.mapping_name = f"Local\\SteadyBotLive-{token}"
        self.final_buffer_path = self.live_dir / "final-buffer.bin"
        count = min(max(1, config.sample_envs), self.env.num_envs)
        self.sample_ids = torch.linspace(
            0, self.env.num_envs - 1, count, device=self.env.device
        ).round().to(torch.long)
        course = getattr(getattr(self.env, "jump", None), "ditch", None)
        if course is not None and course.step_id is not None and count > 1:
            # Keep env 0 at the current width and expose at least one stair world.
            stair_ids = course.stairs.nonzero().flatten()
            if len(stair_ids) and not course.stairs[self.sample_ids].any():
                middle = stair_ids[len(stair_ids) // 2]
                slot = 1 + (self.sample_ids[1:] - middle).abs().argmin()
                self.sample_ids[slot] = middle
        self.env.live_sample_ids = self.sample_ids
        self.reward_names = tuple(self.env.reward_manager.active_terms)
        device = torch.device(self.env.device)
        self.episode_reward = torch.zeros(count, device=device)
        self.episode_terms = torch.zeros((count, len(self.reward_names)), device=device)
        self.terminal_reward = torch.zeros_like(self.episode_reward)
        self.terminal_terms = torch.zeros_like(self.episode_terms)
        self.terminal_hold = torch.zeros(count, dtype=torch.long, device=device)
        self.completed_sum = torch.zeros((), device=device)
        self.completed_count = torch.zeros((), dtype=torch.long, device=device)
        self.iteration = 0
        self.total_steps = 0
        self.training_fps = 0.0
        self.env_step_ms = 0.0
        self.ppo_update_ms = 0.0
        self.snapshot_copy_ms = 0.0
        self.phase = "starting"
        self.dropped = 0
        self._last_request = 0.0
        self._pending: dict[str, torch.Tensor] | None = None
        self._staging: dict[str, torch.Tensor] = {}
        self._control_ticks = 0
        # A 4096-world control tick is slower than the requested wall-clock
        # snapshot period on a 4 GiB laptop GPU.  Sampling every second tick
        # halves gather/copy interference while the viewer still renders the
        # two exact poses at 30 FPS by interpolation.
        self._snapshot_tick_stride = 2 if self.env.num_envs >= 1024 else 1
        self._adaptive = self.env.num_envs >= 1024 and bool(self.env.sim.mj_model.nhfield)
        self._fps_limit = min(15, config.fps) if self._adaptive else config.fps
        self._snapshot_fps = self._fps_limit
        self._sample_window = (0, 0)
        if self._adaptive:
            self._snapshot_tick_stride = 1
        self._copy_requested_at = 0.0
        self._event: torch.cuda.Event | None = None
        self._writer: DoubleBufferWriter | None = None
        self._viewer: subprocess.Popen | None = None
        self._viewer_check = 0.
        self._viewer_backoff = 1.
        self._started_viewer = False
        self._closed = False
        self._stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._copy_start = self._copy_end = None
        if self._adaptive and self._stream is not None:
            self._copy_start = torch.cuda.Event(enable_timing=True)
            self._copy_end = torch.cuda.Event(enable_timing=True)
        self._save_model()
        self._write_session("starting")

    def _save_model(self) -> None:
        import mujoco

        mujoco.mj_saveModel(self.env.sim.mj_model, str(self.model_path))

    def _write_session(self, status: str, *, fault: str | None = None) -> None:
        try:
            self._publish_session(status, fault=fault)
        except PermissionError as exc:
            # Windows readers can temporarily block atomic replacement.
            # Keep the last complete manifest and retry on the next snapshot.
            if status == "starting":
                raise
            if not getattr(self, "_session_blocked", False):
                print(f"[STEADYBOT LIVE] Cannot publish {status}: {exc}", file=sys.stderr)
            self._session_blocked = True
        else:
            self._session_blocked = False

    def _publish_session(self, status: str, *, fault: str | None = None) -> None:
        program = getattr(self.env.cfg.commands["motion"], "scenario_program", None)
        scenario_names = (
            [item["id"] for item in program["scenarios"]]
            if program is not None else list(_scenario_names(self.task_id))
        )
        counter_names = (
            [
                f"{scenario['id']}.{counter['id']}"
                for scenario in program["scenarios"]
                for counter in scenario.get("counters", [])
            ] if program is not None else []
        )
        data = {
            "schema_version": 2,
            "platform": "windows",
            "task_id": self.task_id,
            "run_id": self.log_dir.name,
            "status": status,
            "fault": fault,
            "training_pid": os.getpid(),
            "num_envs": self.env.num_envs,
            "step_dt": float(self.env.step_dt),
            "phase_names": [[p["id"] for p in s["phases"]] for s in program["scenarios"]] if program else [],
            "phase_conditions": [[p["until"] for p in s["phases"]] for s in program["scenarios"]] if program else [],
            "mapping_name": self.mapping_name,
            "mapping_size": self._writer.mapping_size if self._writer else 0,
            "buffer_path": (
                str(self.final_buffer_path)
                if self.final_buffer_path.exists() else None
            ),
            "model_path": str(self.model_path),
            "sample_env_ids": self.sample_ids.detach().cpu().tolist(),
            "reward_terms": list(self.reward_names),
            "ppo_objectives": (program or {}).get("ppo_objectives", {}),
            "ppo_passes": (program or {}).get("ppo_passes", []),
            "scenario_names": scenario_names,
            "counter_names": counter_names,
            "iteration": self.iteration,
            "snapshot_sequence": self._writer.sequence if self._writer else 0,
            "fields": self._writer.fields if self._writer else {},
            "slot_bytes": self._writer.slot_bytes if self._writer else 0,
            "viewer_backend": self.config.backend,
            "created_at": time.time(),
        }
        temporary = self.session_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(temporary, self.session_path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.01)

    def set_evaluating(self, active: bool) -> None:
        self._write_session("evaluating" if active else "running")

    def update_training(self, iteration: int, phase: str, fps: float = 0.0) -> None:
        self.iteration = int(iteration)
        self.phase = phase
        if fps > 0:
            self.training_fps = float(fps)

    def after_step(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        """Called after the real vector environment has stepped and autoreset."""
        terminal_frames = max(2, round(50 / self.config.fps))
        term_rate = self.env.reward_manager._step_reward  # noqa: SLF001
        if rewards.is_cuda:
            stream = wp.stream_from_torch(torch.cuda.current_stream(rewards.device))
            wp.launch(
                _accumulate_live_scores_kernel,
                dim=len(self.sample_ids),
                inputs=[
                    wp.from_torch(self.sample_ids, dtype=wp.int64),
                    wp.from_torch(rewards, dtype=wp.float32),
                    wp.from_torch(dones, dtype=wp.int64),
                    wp.from_torch(term_rate, dtype=wp.float32),
                    wp.from_torch(self.episode_reward, dtype=wp.float32),
                    wp.from_torch(self.episode_terms, dtype=wp.float32),
                    wp.from_torch(self.terminal_reward, dtype=wp.float32),
                    wp.from_torch(self.terminal_terms, dtype=wp.float32),
                    wp.from_torch(self.terminal_hold, dtype=wp.int64),
                    wp.from_torch(self.completed_sum.reshape(1), dtype=wp.float32),
                    wp.from_torch(self.completed_count.reshape(1), dtype=wp.int64),
                    float(self.env.step_dt),
                    len(self.reward_names),
                    terminal_frames,
                ],
                stream=stream,
            )
        else:
            ids = self.sample_ids
            self.episode_reward.add_(rewards[ids])
            self.episode_terms.add_(term_rate[ids] * float(self.env.step_dt))
            sampled_done_cpu = dones[ids].bool()
            if torch.any(sampled_done_cpu):
                self.terminal_reward[sampled_done_cpu] = self.episode_reward[sampled_done_cpu]
                self.terminal_terms[sampled_done_cpu] = self.episode_terms[sampled_done_cpu]
                self.terminal_hold[sampled_done_cpu] = terminal_frames
                self.completed_sum.add_(self.episode_reward[sampled_done_cpu].sum())
                self.completed_count.add_(sampled_done_cpu.sum())
                self.episode_reward[sampled_done_cpu] = 0.0
                self.episode_terms[sampled_done_cpu] = 0.0
            self.terminal_hold.sub_(1).clamp_(min=0)
        self.total_steps += self.env.num_envs
        self._control_ticks += 1
        self._finish_pending()
        now = time.monotonic()
        period = 1.0 / self._snapshot_fps
        if self._adaptive:
            # One pending transfer at most. Count backlog, not the wall time
            # between simulation steps (which includes PPO and logging).
            ticks, busy = self._sample_window
            ticks += 1
            copy_budget_ms = 0.10 * period * 1000
            busy += int((self._pending is not None and now - self._last_request >= period)
                        or self.snapshot_copy_ms > copy_budget_ms)
            if ticks >= 32:
                delta = -2 if busy >= 3 else int(busy == 0)
                self._snapshot_fps = min(self._fps_limit, max(3, self._snapshot_fps + delta))
                ticks = busy = 0
            self._sample_window = ticks, busy
        tick_due = self._control_ticks % self._snapshot_tick_stride == 0
        if (
            tick_due
            and self._pending is None
            and now - self._last_request >= period
        ):
            self._request_snapshot(rewards[self.sample_ids], dones[self.sample_ids].bool())
            self._last_request = now
        elif self._pending is not None and now - self._last_request >= period:
            self.dropped += 1

    def _snapshot_tensors(
        self, instant_reward: torch.Tensor, sampled_done: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        ids = self.sample_ids
        data = self.env.sim.data
        model = self.env.sim.model
        command = self.env.command_manager.get_command("motion")
        params = getattr(
            self.env,
            "steadybot_task_parameters",
            torch.zeros((self.env.num_envs, 8), device=self.env.device),
        )
        counters = getattr(
            self.env,
            "steadybot_episode_counters",
            torch.zeros(self.env.num_envs, device=self.env.device, dtype=torch.long),
        )
        ppo_counters = getattr(
            self.env,
            "steadybot_ppo_counter_values",
            torch.zeros((self.env.num_envs, 1), device=self.env.device),
        )
        show_terminal = self.terminal_hold > 0
        display_reward = torch.where(show_terminal, self.terminal_reward, self.episode_reward)
        display_terms = torch.where(
            show_terminal[:, None], self.terminal_terms, self.episode_terms
        )
        xmat = data.xmat[ids]
        fields = {
            "env_ids": ids,
            "qpos": data.qpos[ids],
            "qvel": data.qvel[ids],
            "ctrl": data.ctrl[ids],
            "body_xpos": data.xpos[ids],
            "body_xmat": xmat.reshape(xmat.shape[0], xmat.shape[1], 3, 3),
            "env_origins": self.env.scene.env_origins[ids],
            "geom_size": model.geom_size[ids],
            "geom_pos": model.geom_pos[ids],
            "geom_quat": model.geom_quat[ids],
            "geom_friction": model.geom_friction[ids],
            "mocap_pos": data.mocap_pos[ids],
            "mocap_quat": data.mocap_quat[ids],
            "command": command[ids],
            "task_parameters": params[ids],
            "episode": counters[ids],
            "ppo_counters": ppo_counters[ids],
            "episode_step": self.env.episode_length_buf[ids],
            "instant_reward": instant_reward,
            "episode_reward": display_reward,
            "reward_terms": display_terms,
            "done": sampled_done.to(torch.uint8),
            "terminal": show_terminal.to(torch.uint8),
            "completed_mean": (
                self.completed_sum / torch.clamp(self.completed_count, min=1)
            ).reshape(1),
            "iteration": torch.tensor([self.iteration], device=self.env.device),
            "total_steps": torch.tensor([self.total_steps], device=self.env.device),
            "training_fps": torch.tensor([self.training_fps], device=self.env.device),
            "env_step_ms": torch.tensor([self.env_step_ms], device=self.env.device),
            "ppo_update_ms": torch.tensor([self.ppo_update_ms], device=self.env.device),
            "snapshot_copy_ms": torch.tensor([self.snapshot_copy_ms], device=self.env.device),
        }
        if hasattr(self.env, "steadybot_phase_index"):
            fields["phase_index"] = self.env.steadybot_phase_index[ids]
            fields["finished_phase"] = self.env.steadybot_finished_phase[ids]
            fields["finished_scenario"] = self.env.steadybot_finished_scenario[ids]
        fields["last_outcome"] = getattr(self.env, "last_episode_outcome", torch.zeros_like(counters))[ids]
        if hasattr(self.env, "velocity_pair"):
            fields["velocity_pair"] = torch.where(sampled_done[:,None], 0., self.env.velocity_pair[ids])
        if hasattr(self.env, "jump"):
            jump = self.env.jump
            if "universal" in jump.cfg:
                if jump.forward_cfg:
                    fields["pitch_guard"] = torch.stack((
                        jump.pitch_sine[ids], -jump.forward_cost[ids] * self.env.step_dt,
                        jump.mix.motion_credit[ids]
                    ), 1)
                if jump.tilt_curve:
                    # MuJoCo already shows the next episode on a reset frame.
                    fields["episode_reward"] = self.episode_reward.clone()
                    fields["reward_terms"] = self.episode_terms.clone()
                    fields["instant_reward"] = instant_reward.masked_fill(sampled_done, 0.)
                    fields["tilt_guard"] = torch.stack((
                        jump.tilt_cosine[ids], jump.mix.tilt_credit[ids],
                        jump.tilt_blocked[ids], jump.terms["recovery"][ids] * self.env.step_dt,
                    ), 1)
                if jump.moving_cfg:
                    u = jump.cfg["universal"]
                    fields["motion_recovery"] = torch.stack((
                        jump.pitch_rate[ids], jump.terms["recovery"][ids] * self.env.step_dt,
                        jump.correcting[ids], *jump.support[ids].unbind(1),
                        torch.full_like(jump.age[ids], u["wheel"].get("limit_rad_s", self.env.action_manager.get_term("torque").cfg.torque_limits_nm[2])),
                        torch.full_like(jump.age[ids], jump.forward_cfg["lookahead_s"]),
                    ), 1)
                if jump.smooth_weights is not None:
                    fields["oscillation"] = torch.cat((jump.oscillation[ids],
                        jump.smooth_scale[ids, None], jump.smooth_cost[ids, None] * self.env.step_dt), 1)
                if jump.uphill_cfg:
                    from .hardware import RADIUS
                    load = .5 * jump.body_mass * 9.81 * RADIUS * jump.uphill_grade[ids].deg2rad().sin().relu()
                    fields["climb_load"] = torch.stack((load, jump.mix.terrain.climb_delay[ids]), 1)
                    fields["uphill_balance"] = torch.stack((
                        jump.uphill_grade[ids], jump.pitch_extra[ids] + jump.forward_cfg["start_deg"],
                        jump.com_offset[ids] * 1000, jump.com_target[ids] * 1000,
                        jump.com_reward[ids] * self.env.step_dt, jump.uphill_active[ids]), 1)
                if jump.slope_cfg:
                    fields["slope_alignment"] = torch.stack((
                        jump.slope_cos[ids], jump.tilt_cosine[ids], -jump.slope_cost[ids] * self.env.step_dt
                    ), 1)
                if jump.skills.focus:
                    fields.update(stage_fields(self.env, jump))
                    if jump.skills.focus in ("reach_flat", "reach_terrain", "jump_mix"):
                        fields["reach_credit"] = torch.stack((
                            jump.mix.hold_bonus[ids] * self.env.step_dt, jump.mix.reset_cost[ids]
                        ), 1)
                        if jump.cfg["universal"].get("drive_shaping", {}).get("braking"):
                            fields["orbit_feedback"] = torch.stack((
                                jump.mix.orbit_arc[ids], jump.mix.orbit_closing[ids],
                                jump.mix.orbit_cost[ids] * self.env.step_dt), 1)
                            fields["reach_braking"] = torch.stack((
                                jump.mix.brake_limit[ids], jump.mix.lateral_speed[ids],
                                jump.mix.brake_cost[ids] * self.env.step_dt), 1)
                        fields["reach_limits"] = jump.age.new_tensor([
                            jump.mix.hold_speed, jump.mix.hold_yaw])
                        fields["reach_grace"] = torch.stack((
                            jump.mix.hold_pause[ids], jump.mix.hold_gap[ids],
                            torch.full_like(jump.stable[ids], jump.mix.grace_s),
                            jump.mix.last_break[ids],
                        ), 1)
                        fields["reach_support"] = torch.stack((
                            jump.yaw_rate[ids], jump.stable[ids],
                            torch.full_like(jump.stable[ids], jump.cfg["settle_s"]),
                        ), 1)
                    if jump.mix.course:
                        level = jump.skills.reach_level
                        levels = jump.mix.course["levels"]
                        fields["reach_course"] = jump.age.new_tensor([
                            level + 1, len(levels), *levels[level],
                            jump.skills.reach_mastery, jump.skills.reach_rate])
                else:
                    fields["stand_eval"] = jump.age.new_tensor([jump.skills.stand_eval, jump.skills.rates[0]])
                fields["hardware"]=self.env.hardware[ids]
                fields["land_region"]=self.env.land_region[ids]
                fields["universal_stats"]=jump.age.new_tensor([jump.skills.updates,jump.skills.windows,
                    *getattr(jump,"metrics",[0.,0.,0.,0.,1e-5]),torch.cuda.memory_reserved()/2**30])
                actor = getattr(self.env, "universal_actor", None)
                att = getattr(actor, "attention", None)
                if hasattr(actor, "pool_age"):
                    fields["pool_weights"], fields["pool_age"] = actor.pool_snapshot(ids)
                else:
                    fields["pool_weights"] = jump.age.new_zeros(len(ids), 8, 512)
                    fields["pool_age"] = jump.age.new_zeros(len(ids))
                fields.update(attention_snapshot(att, ids, jump.age))
            # One compact row per sampled world; global counts stay on device.
            if getattr(jump, "get_up", None):
                fields["rise_data"] = torch.stack((
                    jump.rise_phase[ids], jump.rise_attempts[ids], jump.age[ids],
                    jump.rise_hold[ids], jump.rise_grace[ids], jump.rise_paid[ids],
                    jump.rise_clear[ids], jump.xy_speed[ids], jump.yaw_rate[ids],
                    jump.rise_up[ids], jump.rise_best_hold[ids],
                    *(jump.terms[k][ids] * self.env.step_dt for k in ("level", "effort", "reach", "failure")),
                ), 1)
            stats = jump.total
            fields["jump_data"] = torch.stack((
                *jump.xyz.unbind(1), jump.xyz[:,:2].norm(dim=1), jump.actual, jump.height,
                jump.phase, jump.vz, jump.flight, jump.peak, jump.goal, jump.left, jump.right,
                *(jump.terms[k]*self.env.step_dt for k in ("takeoff","apex","landing")),
                (stats[0]/stats[1].clamp_min(1)).expand_as(jump.age),
                (stats[2]/jump.episodes.clamp_min(1)).expand_as(jump.age),
                torch.where(jump.rising, 9, jump.task), jump.returning, jump.impact,
                jump.terms["preload"]*self.env.step_dt,
                *(v.expand_as(jump.age) for v in jump.dashboard.unbind()),
                jump.yaw_avg, jump.speed_avg, jump.terms["spin"]*self.env.step_dt,
                jump.terms["drift"]*self.env.step_dt, jump.quiet,
                -jump.roll_cost*self.env.step_dt, -jump.pitch_cost*self.env.step_dt,
                jump.posture_credit, jump.tilt_cosine, *jump.support.unbind(1),
                self.env.reward_manager._step_reward.sum(1)*self.env.step_dt,
            ),1)[ids]
            if jump.guide is not None:
                g=jump.guide
                if g.wheels is not None:
                    if g.wheels.direct:
                        from .hardware import TORQUE
                        fields["climb_torque"] = torch.stack((
                            g.wheels.strength[ids],
                            (g.wheels.final[ids, 0] - g.wheels.policy[ids, 0]) * TORQUE[2]), 1)
                    if not g.wheels.direct:
                        fields["wheel_guide"] = g.wheels.snapshot(ids)
                    if g.wheels.climb is not None:
                        fields["climb_assist"] = g.wheels.climb.state[ids, 3:]
                    if g.wheels.boost:
                        fields["wheel_boost"] = g.wheels.extra[ids] * g.wheels.limit
                    if g.wheels.legs is not None:
                        fields["leg_guide"] = g.wheels.legs.snapshot(ids)
                term=self.env.action_manager.get_term("torque")
                q=term._entity.data.joint_pos[:,term._target_ids][:,g.slots]
                dq=term._entity.data.joint_vel[:,term._target_ids][:,g.slots]
                fields["jump_guide"]=torch.cat((
                    g.elapsed[:,None],g.strength[:,None],
                    g.reason[:,None],jump.depth[:,None],dq[:,[1,3]].mean(1,keepdim=True),
                    torch.rad2deg(g.angles),torch.rad2deg(g.command),torch.rad2deg(q),
                    jump.xyz.new_tensor(jump.skills.jump_rates).expand(len(q),-1)),1)[ids]
                if g.pose is not None:
                    pose=g.pose
                    fields["pose_stats"]=jump.age.new_tensor([*jump.skills.pose_levels,*jump.skills.pose_rates])
                    fields["pose_hold"]=torch.cat((pose.kind[:,None],pose.probe[:,None],
                        jump.held[:,None],pose.checks,pose.level[:,None]+1),1)[ids]
            if hasattr(jump, "ditch"):
                course = jump.ditch
                if course.step_id is not None:
                    fields["step_height"] = course.step_height[ids]
                    fields["stair_edge"] = course.second_step[ids].float() + 1
                    if course.stair_plan:
                        fields["stair_limit"] = course.rise_limit.reshape(1)
                    fields["stairs_count"] = course.stairs.sum().reshape(1)
                joint = jump.cfg["universal"].get("mopd", {}).get("joint_ppo")
                if joint or course.step_id is not None:
                    from .jump import policy_command
                    fields["command_radius"] = policy_command(jump)[ids, :2].norm(dim=1)
                    fields["ditch_command"] = torch.stack((
                        course.edge_distance[ids], jump.xyz[ids, 2],
                        course.pending_timing[ids],
                    ), 1)
                    fields["ditch_gate"] = course.width.new_tensor([course.probes, course.cfg["threshold"]])
                    fields["ditch_target_speed"] = course.speed[ids]
                if joint:
                    if course.solo_interval:
                        from .ditch import SOLO_TRIALS
                        last = course.last_solo or {}
                        fields["ditch_solo"] = course.width.new_tensor([
                            SOLO_TRIALS, last.get("updates", 0), last.get("width", 0.),
                            last.get("successes", -1), course.training_rate, course.solo_interval,
                        ])
                    fields["joint_course"] = course.width.new_tensor([
                        course.count, self.env.num_envs, course.cfg["widths_m"][course.level],
                        course.cfg["yaw_by_level_deg"][course.level], course.streak, course.cfg["windows"],
                    ])
                if "stop" in course.cfg:
                    fields["ditch_stop"] = torch.stack((
                        course.crossed[ids].float(), (course.edge_until[ids] - jump.age[ids]).clamp_min(0),
                        course.hold[ids], torch.full_like(course.width[ids], course.cfg["stop"]["hold_s"]),
                        jump.xy_speed[ids], jump.yaw_rate[ids],
                    ), 1)
                if hasattr(course, "wheel_delta"):
                    fields["ditch_wheel_delta"] = course.wheel_delta[ids]
                fields["ditch"] = torch.stack((
                    course.active[ids].float(), course.width[ids], course.triggered[ids].float(),
                    torch.full_like(course.width[ids], course.rate),
                    torch.full_like(course.width[ids], float(course.count < self.env.num_envs)),
                    course.cue[ids], course.help_used[ids], course.launch_speed[ids],
                    course.launch_vz[ids], course.clearance[ids], course.rise[ids],
                ), 1)
            if jump.mix is not None:
                m=jump.mix
                if m.turn_cfg:
                    fields["reach_turn"] = torch.stack((
                        m.turn_bonus[ids] * self.env.step_dt,
                        m.away_cost[ids] * self.env.step_dt,
                        m.approach_weight[ids], jump.yaw_rate[ids],
                    ), 1)
                counts=torch.zeros(10,device=ids.device).scatter_add_(0,torch.where(jump.rising, 9, jump.task),torch.ones_like(jump.age))
                fields.update(goal_xy=m.target[ids],wheel_xy=m.xy[ids],goal_error=m.distance[ids],
                    goal_active=m.goal_task[ids],hold_radius=m.radius[ids],
                    exercise_mix=counts/len(jump.age),exercise_rates=jump.age.new_tensor(jump.skills.extra),
                    exercise_data=torch.stack((m.next_change,jump.xyz[:,:2].norm(dim=1),jump.xy_speed,
                        m.heading_error,m.match,m.hold,m.goal_velocity.norm(dim=1)),1)[ids],
                    exercise_rewards=self.env.reward_manager._step_reward[ids]*self.env.step_dt)
        if hasattr(self.env, "pursuit"):
            path = self.env.pursuit
            if hasattr(path, "stages"):
                fields["leg_roll_deg"] = self.env.scene["robot"].data.joint_pos[ids][:, path.stages.roll_ids].mean(1).rad2deg() if path.stages.posture else torch.zeros_like(path.stages.stage[ids])
                if path.stages.adaptive_reach:
                    stages = path.stages
                    delta = stages.mix * stages.weights["movement"][stages.stage[ids] - 1]
                    fields["reach_speed_weight"] = stages.weights["movement"][stages.stage[ids] - 1] + delta
                    fields["reach_progress_weight"] = stages.weights["pursuit"][stages.stage[ids] - 1] - delta
                    fields["reach_start_rate"] = torch.tensor([stages.start_rate], device=self.env.device)
                    fields["optimizer_lr"] = torch.tensor([getattr(stages, "learning_rate", float("nan"))], device=self.env.device)
                fields["training_stage"] = path.stages.stage[ids]
                fields["forward_speed"] = self.env.scene["robot"].data.root_link_lin_vel_b[ids,0]
            if path.stationary:
                if hasattr(path, "travel_xyz"):
                    fields["travel_xyz"] = path.travel_xyz[ids]
                    fields["actual_yaw_rate"] = self.env.scene["robot"].data.root_link_ang_vel_b[ids, 2]
                # The physics frame is already from the reset world on done.
                fields["episode_reward"] = self.episode_reward.clone()
                fields["reward_terms"] = self.episode_terms.clone()
                fields["instant_reward"] = torch.where(sampled_done, 0., instant_reward)
                if path.stages.adaptive_reach == "return_v4":
                    manager = self.env.reward_manager
                    step_terms = manager._step_reward[ids] * (self.env.step_dt if manager._scale_by_dt else 1.)
                    fields["step_terms"] = torch.where(sampled_done[:, None], 0., step_terms)
                    fields["best_distance"] = path.stages.best_distance[ids]
                    fields["braking"] = path.stages.braking[ids]
                    if path.stationary.get("roll_reward_gate"):
                        # Use the pose at reward computation, before reset/forward.
                        for key in ("body_roll_deg", "body_pitch_deg", "roll_scale", "roll_cost_rate"):
                            value = getattr(path.stages, key, None)
                            sample = value[ids] if value is not None else torch.zeros_like(path.distance[ids])
                            fields[key] = torch.where(sampled_done, 0., sample)
                        fields["roll_cost_step"] = fields.pop("roll_cost_rate") * self.env.step_dt
                    if "stall_penalty_per_s" in path.stationary:
                        stages = path.stages
                        zero = torch.zeros_like(path.distance)
                        fields["stall_seconds"] = getattr(stages, "stall_steps", zero)[ids] * self.env.step_dt
                        fields["progress_window"] = getattr(stages, "progress_window", zero)[ids]
                        fields["stall_cost"] = getattr(stages, "stall_cost", zero)[ids] * self.env.step_dt
                fields["hold_seconds"] = path.stages.good[ids] * self.env.step_dt
                # The initial snapshot precedes the first termination check.
                zero = torch.zeros_like(path.distance)
                fields["hold_speed"] = getattr(path.stages, "hold_speed", zero)[ids]
                fields["hold_yaw"] = getattr(path.stages, "hold_yaw", zero)[ids]
                fields["hold_speed_limit"] = torch.full_like(fields["hold_speed"], path.stationary["max_speed_m_s"])
                fields["hold_yaw_limit"] = torch.full_like(fields["hold_yaw"], path.stationary["max_yaw_rate_rad_s"])
                fields["hold_required"] = torch.full_like(path.distance[ids], path.stationary["hold_s"])
                fields["hold_radius"] = torch.full_like(path.distance[ids], path.stationary["radius_m"])
                fields["wheel_xy"] = self.env.scene["robot"].data.body_link_pos_w[ids][:, path.wheels, :2].mean(1)
            if hasattr(self.env, "land_region"):
                fields["land_region"] = self.env.land_region[ids]
            fields["goal_xy"] = path.target[ids]
            fields["goal_error"] = path.distance[ids]
            if path.recovery:
                fields["goal_phase"] = path.phase[ids].float()
                fields["goal_speed"] = path.velocity[ids].norm(dim=1)
                fields["approach_speed"] = path.approach_speed[ids]
                fields["lost_seconds"] = path.lost_steps[ids] * self.env.step_dt
        torque = self.env.action_manager.get_term("torque")
        if hasattr(torque, "mit_diag"):
            fields["mit_diag"] = torque.mit_diag[ids]
            fields["mit_delivered"] = torque._delivered_torque[ids]
            if torque.cfg.wheel_velocity:
                # Use the same delayed command and gain as the last physics tick.
                # wheel_pi now contains the integral for the *next* tick.
                diag = fields["mit_diag"][:, 2::4]
                p = (diag[:, :, 0] - diag[:, :, 1]) * torque.cfg.wheel_velocity["kd"] * torque.mit_gains[ids, 1:2]
                fields["wheel_components"] = torch.stack((p, diag[:, :, 2] - p), 2)
            if torque.cfg.wheel_torque:
                fields["wheel_torque"] = fields["mit_diag"][:, 2::4, 2]
            if torque.cfg.wheel_velocity or torque.cfg.wheel_torque:
                mix = getattr(getattr(self.env, "jump", None), "mix", None)
                terrain = getattr(mix, "terrain", None)
                if terrain is not None:
                    fields["terrain_motion"] = torch.stack((
                        terrain.along[ids], terrain.stuck_time[ids], terrain.rollback_time[ids],
                        terrain.slip_time[ids].amax(1), terrain.rollback_cost[ids] * self.env.step_dt,
                    ), 1)
        robot = self.env.scene["robot"].data
        fields.update(requested_action=torque.raw_action[ids], applied_action=torque.applied_normalized_action[ids],
                      tilt_deg=torch.rad2deg(torch.acos((-robot.projected_gravity_b[ids,2]).clamp(-1,1))),
                      base_height=robot.root_link_pos_w[ids,2]-self.env.scene.env_origins[ids,2])
        fields["geom_world_pos"] = data.geom_xpos[ids]
        fields["geom_world_mat"] = data.geom_xmat[ids]
        bindings = getattr(self.env, "steadybot_motion_bindings", {})
        if bindings:
            slots = list(bindings)
            geom_ids = self.env.steadybot_dsl_geom_ids[slots]
            bodies = model.geom_bodyid.flatten()[geom_ids].long()
            fields["target_speed"] = self.env.steadybot_motion_target_speed[ids][:,slots]
            fields["body_speed"] = data.cvel[ids][:,bodies,3:].norm(dim=-1)
        contact = data.contact
        from .scenario_runtime import active_contacts
        valid = active_contacts(self.env)
        matches = (ids[:,None] == contact.worldid[None,:]) & valid
        count = min(8, matches.size(1))
        if count:
            mask, indices = matches.float().topk(count, dim=1)
            fields["contact_points"] = contact.pos[indices]
            fields["contact_mask"] = mask
        fields["fall"] = self.env.termination_manager.get_term("collapse")[ids].to(torch.uint8)
        jump = getattr(self.env, "jump", None)
        if getattr(jump, "fall_on_body_contact", False):
            fields["fall_info"] = getattr(jump, "live_fall", fields["body_xpos"].new_zeros((len(ids), 7)))
            fields["fall"] = fields["fall"] | fields["fall_info"][:, 0].to(torch.uint8)
        return {name: value.detach().contiguous() for name, value in fields.items()}

    def _request_snapshot(
        self, instant_reward: torch.Tensor, sampled_done: torch.Tensor
    ) -> None:
        self._capture_wall_time = time.time()
        source = self._snapshot_tensors(instant_reward, sampled_done)
        self._copy_requested_at = time.perf_counter()
        pending: dict[str, torch.Tensor] = {}
        if self._stream is None:
            for name, value in source.items():
                pending[name] = value.cpu()
            self._pending = pending
            self._finish_pending()
            return
        self._stream.wait_stream(torch.cuda.current_stream(self.env.device))
        with torch.cuda.stream(self._stream):
            if self._copy_start is not None:
                self._copy_start.record(self._stream)
            for name, value in source.items():
                target = self._staging.get(name)
                if (
                    target is None
                    or target.shape != value.shape
                    or target.dtype != value.dtype
                    or (
                        torch.is_inference(target)
                        and not torch.is_inference_mode_enabled()
                    )
                ):
                    target = torch.empty_like(value, device="cpu", pin_memory=True)
                    self._staging[name] = target
                value.record_stream(self._stream)
                target.copy_(value, non_blocking=True)
                pending[name] = target
            self._event = self._copy_end if self._copy_end is not None else torch.cuda.Event()
            self._event.record(self._stream)
        self._pending = pending

    def _finish_pending(self) -> None:
        if self._pending is None:
            return
        if self._event is not None and not self._event.query():
            return
        arrays = {name: value.numpy() for name, value in self._pending.items()}
        arrays["captured_at"] = np.asarray([self._capture_wall_time], dtype=np.float64)
        self.snapshot_copy_ms = (self._copy_start.elapsed_time(self._copy_end)
                                 if self._copy_start is not None else
                                 (time.perf_counter() - self._copy_requested_at) * 1000.0)
        if self._writer is None:
            self._writer = DoubleBufferWriter(self.mapping_name, arrays)
        # A schema change requires a fresh mapping. Never reinterpret old bytes
        # in a connected viewer or reuse its name while it still has a handle.
        if any(name not in arrays or list(arrays[name].shape) != spec["shape"]
               or arrays[name].dtype.str != spec["dtype"]
               for name, spec in self._writer.fields.items()):
            if self._viewer is not None and self._viewer.poll() is None:
                self._viewer.terminate()
            self.mapping_name += f"-{time.monotonic_ns()}"
            self._writer.close()
            self._writer = None
            self._writer = DoubleBufferWriter(self.mapping_name, arrays)
        sequence = self._writer.write(arrays, self.dropped)
        self._pending = None
        self._event = None
        if sequence == 1:
            self._write_session("running")
        elif sequence % max(1, self.config.fps) == 0:
            self._write_session("running")

    def ensure_viewer(self):
        now = time.monotonic()
        if self._closed or self._writer is None or now < self._viewer_check:
            return
        self._viewer_check = now + 1.
        if self._viewer is not None and self._viewer.poll() is None:
            if now - self._viewer_started > 60:
                self._viewer_backoff = 1.
            return
        if self._viewer is not None:
            print(f"[STEADYBOT LIVE] Viewer exited ({self._viewer.returncode}), reconnecting", flush=True)
            self._viewer = None
        self._viewer_check = now + self._viewer_backoff
        self._viewer_backoff = min(30., self._viewer_backoff * 2)
        self._write_session("running")
        if not self._session_blocked:
            self._viewer_started = now
            self._launch_viewer()
            self._started_viewer = True

    def _launch_viewer(self) -> None:
        if os.getenv("RANK", "0") != "0":
            return
        command = [
            sys.executable,
            "-m",
            "steadybot.entrypoints.live_training",
            "--session",
            str(self.session_path),
            "--backend",
            self.config.backend,
        ]
        if self.config.auto_open and not self._started_viewer:
            command.append("--open-browser")
        viewer_env = os.environ.copy()
        viewer_env["CUDA_VISIBLE_DEVICES"] = ""
        viewer_env["STEADYBOT_LIVE_VIEWER_PROCESS"] = "1"
        viewer_env["STEADYBOT_LIVE_AUTO_VIEWER"] = "1"
        viewer_log = (self.live_dir / "viewer.log").open("a", encoding="utf-8")
        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            if os.name == "nt" else 0
        )
        self._viewer = subprocess.Popen(
            command,
            env=viewer_env,
            stdin=subprocess.DEVNULL,
            stdout=viewer_log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        if os.name == "nt":
            # Isolate the 30 FPS websocket renderer from the latency-sensitive
            # Warp launch thread.  The venv child inherits both settings.
            try:
                import psutil

                viewer_process = psutil.Process(self._viewer.pid)
                viewer_process.nice(psutil.IDLE_PRIORITY_CLASS)
                available = viewer_process.cpu_affinity()
                if len(available) > 2:
                    # Mesh encoding and websocket traffic can overlap on large maps.
                    workers = 2 if self._adaptive and len(available) >= 8 else 1
                    viewer_process.cpu_affinity(available[-workers:])
            except (ImportError, psutil.Error, ValueError):
                pass
        viewer_log.close()
        print(
            f"[STEADYBOT LIVE] exact training worlds: {self.session_path}\n"
            f"[STEADYBOT LIVE] viewer process started ({self.config.backend})",
            flush=True,
        )

    def close(self, *, fault: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        # A final frame is allowed to synchronize: PPO has already stopped,
        # so this cannot reduce training throughput and ensures final FPS/
        # iteration metadata is visible even for a one-iteration smoke run.
        if self._event is not None:
            self._event.synchronize()
        self._finish_pending()
        zeros = torch.zeros(len(self.sample_ids), device=self.env.device)
        done = torch.zeros(
            len(self.sample_ids), dtype=torch.bool, device=self.env.device
        )
        self._request_snapshot(zeros, done)
        if self._event is not None:
            self._event.synchronize()
        self._finish_pending()
        self._write_session("fault" if fault else "finished", fault=fault)
        if self._writer is not None:
            self._writer.save(self.final_buffer_path)
            self._writer.close()
            self._write_session("fault" if fault else "finished", fault=fault)


class ResilientLiveBridge:
    """Contain optional telemetry failures without catching environment or PPO errors."""

    def __init__(self, env, log_dir, config):
        self.args = (env, log_dir, config)
        self.bridge = None
        self.retry_at = 0.
        self.failures = 0
        self.closed = False
        self.training = (0, "rollout", 0.)
        self.env_step_ms = self.ppo_update_ms = 0.
        self._call("update_training", *self.training)

    def _call(self, method, *args):
        if self.closed or time.monotonic() < self.retry_at:
            return
        try:
            if self.bridge is None:
                self.bridge = LiveTrainingBridge(*self.args)
                self.bridge.update_training(*self.training)
            b = self.bridge
            b.env_step_ms = self.env_step_ms
            b.ppo_update_ms = self.ppo_update_ms
            getattr(b, method)(*args)
            if method == "after_step":
                b.ensure_viewer()
                self.failures = 0
        except Exception as exc:
            self.failures = min(6, self.failures + 1)
            delay = min(30, 2 ** (self.failures - 1))
            self.retry_at = time.monotonic() + delay
            if self.bridge is not None:
                # Do not retry a bad frame in a loop or reuse in-flight host buffers.
                self.bridge._pending = self.bridge._event = None
                self.bridge._staging = {}
            print(f"[STEADYBOT LIVE] {method} failed: {exc!r}. Retrying in {delay}s", flush=True)

    def after_step(self, rewards, dones):
        self._call("after_step", rewards, dones)

    def update_training(self, iteration, phase, fps=0.):
        self.training = (iteration, phase, fps)
        self._call("update_training", *self.training)

    def set_evaluating(self, active):
        self._call("set_evaluating", active)

    def close(self, *, fault=None):
        if self.closed:
            return
        self.closed = True
        b = self.bridge
        if b is None:
            return
        try:
            b.close(fault=fault)
        except Exception as exc:
            print(f"[STEADYBOT LIVE] Final snapshot failed: {exc!r}", flush=True)
            from contextlib import suppress
            with suppress(Exception):
                b._write_session("fault" if fault else "finished", fault=fault)
            with suppress(Exception):
                if b._writer is not None:
                    b._writer.close()


class LiveVecEnvProxy:
    """Transparent rsl_rl VecEnv proxy that observes real training steps."""

    def __init__(self, env, bridge: LiveTrainingBridge) -> None:
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "bridge", bridge)

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def __setattr__(self, name: str, value) -> None:
        if name in {"_env", "bridge"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    @property
    def unwrapped(self):
        return self._env.unwrapped

    def step(self, actions):
        started = time.perf_counter()
        result = self._env.step(actions)
        self.bridge.env_step_ms = (time.perf_counter() - started) * 1000.0
        _, rewards, dones, _ = result
        self.bridge.after_step(rewards, dones)
        return result


def _scenario_names(task_id: str) -> tuple[str, ...]:
    try:
        from .registry import task_definition

        return task_definition(task_id).scenarios
    except (ValueError, KeyError):
        return ()
