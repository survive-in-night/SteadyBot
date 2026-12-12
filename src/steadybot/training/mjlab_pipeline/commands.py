"""Local body-motion commands for SteadyBot manager-based tasks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .world_rng import uniform_batch
from .scenario_dsl import distribution_bounds
from .scenario_runtime import reset_phase_counters, scenario_condition


@dataclass(kw_only=True)
class SteadyBotMotionCommandCfg(CommandTermCfg):
    vx_range: tuple[float, float] = (0.0, 0.0)
    vy_range: tuple[float, float] = (0.0, 0.0)
    yaw_rate_range: tuple[float, float] = (0.0, 0.0)
    standing_fraction: float = 0.0
    scenario_program: dict | None = None

    def build(self, env):
        return SteadyBotMotionCommand(self, env)


class SteadyBotMotionCommand(CommandTerm):
    def __init__(self, cfg: SteadyBotMotionCommandCfg, env) -> None:
        super().__init__(cfg, env)
        self.cfg = cfg
        self._command = torch.zeros((self.num_envs, 3), device=self.device)
        program = cfg.scenario_program or {}
        self._zero_commands = program.get("family") == "stand" and all(
            not any(phase.get("command", ())) and
            all(event["operator"] != "command" for event in phase.get("events", ()))
            for scenario in program.get("scenarios", ()) for phase in scenario["phases"]
        )
        self._event_fired: dict[tuple[int, int, int], bool] = {}

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _resample(self, env_ids: torch.Tensor) -> None:
        """Replace MJLab's shared RNG draw with one stream per world."""
        counters = self.command_counter[env_ids]
        self.time_left[env_ids] = uniform_batch(
            self._env, env_ids, counters, 200, *self.cfg.resampling_time_range
        )
        self._resample_command(env_ids)
        self.command_counter[env_ids] += 1

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if self._zero_commands:
            self._command[env_ids] = 0.
            return
        if self.cfg.scenario_program is not None and hasattr(self._env, "steadybot_scenario_ids"):
            for phase in range(max(len(sc["phases"]) for sc in self.cfg.scenario_program["scenarios"])):
                selected = env_ids[self._env.steadybot_phase_index[env_ids] == phase]
                self._set_phase_commands(selected, phase)
            return
        counters = self.command_counter[env_ids]
        ranges = (self.cfg.vx_range, self.cfg.vy_range, self.cfg.yaw_rate_range)
        for axis, bounds in enumerate(ranges):
            self._command[env_ids, axis] = uniform_batch(
                self._env, env_ids, counters, 201 + axis, *bounds
            )
        standing = uniform_batch(self._env, env_ids, counters, 204, 0.0, 1.0)
        self._command[env_ids[standing < self.cfg.standing_fraction]] = 0.0

    def _update_command(self) -> None:
        if self.cfg.scenario_program is None or not hasattr(self._env, "steadybot_scenario_ids"):
            return
        if hasattr(self._env, "pursuit"):
            self._env.pursuit.refresh(self._env)
            self._command.copy_(self._env.pursuit.command)
            return
        scenarios = self.cfg.scenario_program["scenarios"]
        phase_index = self._env.steadybot_phase_index
        tick = self._env.episode_length_buf
        fresh = (tick > 0) & (tick != self._env.steadybot_phase_last_step)
        self._env.steadybot_phase_last_step.copy_(tick)
        initial_phase = phase_index.clone()
        scenario_ids = self._env.steadybot_scenario_ids
        conditions = {}
        zero_commands = getattr(self, "_zero_commands", False)
        batched = zero_commands and not any(sc.get("counters") for sc in scenarios)
        phase_elapsed = (
            self._env.episode_length_buf - self._env.steadybot_phase_start_step
        ).float() * self._env.step_dt
        for scenario_id, scenario in enumerate(scenarios):
            for index, phase in enumerate(scenario["phases"]):
                mask = (scenario_ids == scenario_id) & (initial_phase == index) & fresh
                if not batched and not bool(mask.any()):
                    continue
                key = repr(phase["until"])
                if not batched or key not in conditions:
                    conditions[key] = scenario_condition(
                        self._env, phase["until"], elapsed_override=phase_elapsed
                    )
                condition = conditions[key]
                if phase.get("events"):
                    self._apply_phase_events(mask, index, phase)
                if "hold_s" in phase:
                    hold = self._env.steadybot_phase_hold
                    hold.copy_(torch.where(mask, torch.where(condition, hold + 1, 0), hold))
                    duration = phase["hold_s"]
                    if "easy_hold_s" in phase:
                        easy = phase["easy_hold_s"]
                        duration = easy + (duration-easy)*self._env.steadybot_episode_difficulty
                    condition = hold * self._env.step_dt >= duration - 1e-7
                if "next" in phase:
                    target = next(i for i, p in enumerate(scenario["phases"]) if p["id"] == phase["next"])
                else:
                    target = index + 1
                if target == len(scenario["phases"]):
                    self._env.steadybot_course_complete |= mask & condition
                    continue
                if batched:
                    advance = mask & condition
                    phase_index.masked_fill_(advance, target)
                    self._env.steadybot_phase_hold.masked_fill_(advance, 0)
                    starts = self._env.steadybot_phase_start_step
                    starts.copy_(torch.where(advance, tick, starts))
                    continue
                advanced = torch.nonzero(mask & condition).flatten()
                if advanced.numel():
                    phase_index[advanced] = target
                    self._env.steadybot_phase_hold[advanced] = 0
                    self._env.steadybot_phase_start_step[advanced] = self._env.episode_length_buf[advanced]
                    reset_phase_counters(self._env, advanced, self.cfg.scenario_program)
                    if not zero_commands:
                        self._set_phase_commands(advanced, target)

    def _set_phase_commands(self, world_ids: torch.Tensor, phase_index: int) -> None:
        scenarios = self.cfg.scenario_program["scenarios"]
        counters = getattr(self._env, "steadybot_episode_counters")
        for scenario_id, scenario in enumerate(scenarios):
            selected = world_ids[self._env.steadybot_scenario_ids[world_ids] == scenario_id]
            if selected.numel() == 0 or phase_index >= len(scenario["phases"]):
                continue
            command = scenario["phases"][phase_index].get("command", [0, 0, 0])
            for axis, value in enumerate(command):
                low, nominal, high, enabled = distribution_bounds(value)
                self._command[selected, axis] = (
                    uniform_batch(
                        self._env, selected, counters[selected],
                        800 + phase_index * 10 + axis, low, high,
                    ) if enabled and low != high else nominal
                )

    def _apply_phase_events(self, phase_mask: torch.Tensor, phase_index: int, phase: dict) -> None:
        elapsed = (
            self._env.episode_length_buf - self._env.steadybot_phase_start_step
        ).float() * self._env.step_dt
        for event_index, event in enumerate(phase.get("events", [])):
            slot = phase_index * 16 + event_index
            fire = (
                phase_mask
                & ~self._env.steadybot_event_fired[:, slot]
                & (elapsed >= self._env.steadybot_event_trigger_s[:, slot])
            )
            world_ids = torch.nonzero(fire).flatten()
            if not len(world_ids):
                continue
            self._env.steadybot_event_fired[world_ids, slot] = True
            operator = event["operator"]
            if operator in {"push", "impulse"}:
                params = event.get("parameters", {})
                linear = params.get("linear", 0.0)
                angular = params.get("angular", 0.0)
                lin_low, _, lin_high, _ = distribution_bounds(linear)
                ang_low, _, ang_high, _ = distribution_bounds(angular)
                asset = self._env.scene["robot"]
                velocity = asset.data.root_link_vel_w[world_ids].clone()
                episodes = self._env.steadybot_episode_counters[world_ids]
                for axis in range(2):
                    velocity[:, axis] += uniform_batch(
                        self._env, world_ids, episodes, 920 + axis, lin_low, lin_high
                    )
                for axis in range(3, 6):
                    velocity[:, axis] += uniform_batch(
                        self._env, world_ids, episodes, 930 + axis, ang_low, ang_high
                    )
                asset.write_root_link_velocity_to_sim(velocity, env_ids=world_ids)
            elif operator == "command":
                values = event.get("parameters", {}).get("command", [0, 0, 0])
                self._command[world_ids] = torch.tensor(values, device=self.device)

    def _update_metrics(self) -> None:
        pass
