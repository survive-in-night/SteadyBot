"""Eight-slot SteadyBot torque action used by the MJLab manager pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .hardware import SPEED, LEGS
from .robot import ACTUATED_JOINT_NAMES, TORQUE_LIMITS_NM
from .world_rng import uniform_batch


def delayed_action_indices(next_write, buffer_size, delay_steps, jitter_steps):
    """Index the last written command minus the requested causal delay."""
    return (next_write - 1 - delay_steps - jitter_steps) % buffer_size


def validate_delay_range(delay_steps, jitter_steps, buffer_size):
    """Reject delays that would silently alias newer commands in the ring."""
    values = (delay_steps, *jitter_steps)
    if len(jitter_steps) != 2 or any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise ValueError("action delays must be integer steps and jitter must have two bounds")
    low, high = jitter_steps
    if delay_steps < 0 or low < 0 or high < low:
        raise ValueError("action delays require base >= 0 and 0 <= jitter low <= high")
    if delay_steps + high >= buffer_size:
        raise ValueError("action delay exceeds history capacity; refusing wrapped command alias")
    return low, high


@requires_model_fields("dof_damping", "dof_armature")
def configure_common_hip_roll(
    env, env_ids, damping: float = 0.03, armature: float = 0.001,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=("left_hip_roll_joint", "right_hip_roll_joint")
    ),
) -> None:
    ids = (torch.arange(env.num_envs, device=env.device, dtype=torch.long)
           if env_ids is None else env_ids.to(env.device, dtype=torch.long))
    joint_ids = env.scene[asset_cfg.name].indexing.joint_ids[asset_cfg.joint_ids]
    world_grid, dof_grid = torch.meshgrid(ids, joint_ids.to(torch.long), indexing="ij")
    env.sim.model.dof_damping[world_grid, dof_grid] = float(damping)
    env.sim.model.dof_armature[world_grid, dof_grid] = float(armature)


@dataclass(kw_only=True)
class SteadyBotTorqueActionCfg(ActionTermCfg):
    """Normalized torque action with one common hip-roll and one reserved slot."""

    actuator_names: tuple[str, ...] = ACTUATED_JOINT_NAMES
    torque_limits_nm: tuple[float, ...] = TORQUE_LIMITS_NM
    delay_steps: int = 0
    dead_zone: float = 0.02
    response_time_s: float = 0.015
    max_slew_nm_s: float = 20.0
    no_load_speed_rad_s: tuple[float, ...] = SPEED + SPEED[:3]
    battery_sag_fraction: float = 0.08
    viscous_friction_nm_s_rad: float = 0.01
    coulomb_friction_nm: float = 0.015
    stribeck_friction_nm: float = 0.01
    stribeck_speed_rad_s: float = 0.5
    backlash_rad: float = 0.002
    calibrated: bool = False
    wheel_velocity: dict | None = None
    wheel_torque: dict | None = None
    knee_max_deg: float = LEGS["knee_max_deg"]
    mit_mode: dict | None = None
    push_kd: float | None = None
    hip_roll_soft_limit_rad: float = 0.1396263402  # 8 deg
    hip_roll_hard_limit_rad: float = 0.1745329252  # 10 deg

    def build(self, env):
        return SteadyBotTorqueAction(self, env)


class SteadyBotTorqueAction(ActionTerm):
    """GPU-vectorized actuator approximation shared by all SteadyBot tasks.

    The policy dimension remains 8. Slot 3 drives the mechanically linked
    hip-roll pair and slot 7 is hard-masked for future morphology expansion.
    """

    def __init__(self, cfg: SteadyBotTorqueActionCfg, env) -> None:
        super().__init__(cfg, env)
        self.cfg = cfg
        validate_delay_range(cfg.delay_steps, (0, 1), max(2, cfg.delay_steps + (3 if cfg.mit_mode else 2)))
        target_ids, target_names = self._entity.find_joints_by_actuator_names(
            cfg.actuator_names
        )
        by_name = dict(zip(target_names, target_ids, strict=True))
        if set(by_name) != set(cfg.actuator_names):
            raise ValueError(
                f"SteadyBot actuator set mismatch: {target_names} != {cfg.actuator_names}"
            )
        self._target_ids = torch.tensor(
            [by_name[name] for name in cfg.actuator_names],
            device=self.device,
            dtype=torch.long,
        )
        self._active_indices = torch.tensor(
            tuple(range(len(cfg.actuator_names))), device=self.device, dtype=torch.long
        )
        self._limits8 = torch.tensor(
            cfg.torque_limits_nm, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self._active_limits = self._limits8[:, self._active_indices]
        self._speed_limits = torch.tensor(
            cfg.no_load_speed_rad_s, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self._raw_actions = torch.zeros((self.num_envs, 8), device=self.device)
        self._applied_normalized = torch.zeros_like(self._raw_actions)
        self._applied_torque = torch.zeros(
            (self.num_envs, len(cfg.actuator_names)), device=self.device
        )
        self._delivered_torque = torch.zeros_like(self._applied_torque)
        self._delay = torch.zeros(
            (max(2, cfg.delay_steps + (3 if cfg.mit_mode else 2)), self.num_envs, 8), device=self.device
        )
        self._delay_index = 0
        if cfg.mit_mode:
            from .mit import initialize
            initialize(self)
        self.strength_scale = torch.ones((self.num_envs, 1), device=self.device)
        self.battery_scale = torch.ones((self.num_envs, 1), device=self.device)
        self.response_time_scale = torch.ones((self.num_envs, 1), device=self.device)
        self.dead_zone = torch.full(
            (self.num_envs, 1), cfg.dead_zone, device=self.device
        )
        self.thermal_scale = torch.ones((self.num_envs, 1), device=self.device)
        self.delay_jitter_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._backlash_remaining = torch.zeros(
            (self.num_envs, len(cfg.actuator_names)), device=self.device
        )
        self._previous_target_sign = torch.zeros_like(self._backlash_remaining)

    @property
    def action_dim(self) -> int:
        return 8

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def applied_normalized_action(self) -> torch.Tensor:
        """Actually applied normalized action for the next actor observation."""
        return self._applied_normalized

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(f"expected action shape {self._raw_actions.shape}, got {actions.shape}")
        # Keep this transformation identical to the final ONNX graph.  It is
        # deliberately inside the training action term (not just inference).
        action = torch.tanh(actions.to(self.device))
        action = action.clone()
        if len(self.cfg.actuator_names) < 8:
            action[:, 7] = 0.0
        magnitude = torch.abs(action)
        action = torch.sign(action) * torch.clamp(
            (magnitude - self.dead_zone) / (1.0 - self.dead_zone), min=0.0
        )
        jump = getattr(self._env, "jump", None)
        if jump is not None and getattr(jump, "guide", None) is not None:
            action = jump.guide.blend(jump, action)
        if getattr(jump, "get_up", None) and "slew_deg_s" in jump.get_up:
            from .get_up import limit_sweep
            limit_sweep(jump, action, self._raw_actions, self._env.step_dt)
        self._raw_actions.copy_(action)
        if self.cfg.push_kd is not None:
            # One independent phase per world. Restore nominal damping as soon
            # as the wheels clear the floor, before the flight confirmation.
            jump = self._env.jump
            pushing = (jump.phase == 2) & (jump.air == 0)
            self.mit_leg_kd.copy_(torch.where(pushing, self.cfg.push_kd, 0.0))
            minimum = getattr(jump, "cfg", {}).get("min_push_gain")
            if minimum is not None:
                # Scale the position term only. Keep damping and torque limits intact.
                ratio = (2 * jump.xyz[:, 2] - 1).clamp(0, 1)
                self.mit_push_gain.copy_(torch.where(pushing, minimum + (1-minimum)*ratio, 1.0))
        if not self.cfg.mit_mode:
            self._push_command()

    def _push_command(self):
        queued = self._delay[self._delay_index]
        queued.copy_(self._raw_actions)
        jump = getattr(self._env, "jump", None)
        if self.cfg.mit_mode and getattr(jump, "get_up", None) and "hip_limit_deg" in jump.get_up:
            from .get_up import encode_hips
            encode_hips(queued, jump.rising, self.mit_params, jump.get_up["hip_limit_deg"])
        self._delay_index = (self._delay_index + 1) % self._delay.shape[0]

    def apply_actions(self) -> None:
        if self.cfg.mit_mode:
            # MIT delays the setpoint by physics ticks, not entire policy frames.
            self._push_command()
        if self._raw_actions.is_cuda:
            from .drive_kernel import apply_drive
            apply_drive(self)
            return
        self._apply_reference()

    def _apply_reference(self) -> None:
        world_ids = torch.arange(self.num_envs, device=self.device)
        read_indices = delayed_action_indices(
            self._delay_index, self._delay.shape[0], self.cfg.delay_steps,
            self.delay_jitter_steps,
        )
        delayed8 = self._delay[read_indices, world_ids]
        requested = delayed8[:, self._active_indices] * self._active_limits
        velocity = self._entity.data.joint_vel[:, self._target_ids]
        voltage = 1.
        if self.cfg.mit_mode:
            from .mit import request
            requested = request(self, delayed8[:, self._active_indices], velocity)
            ki = (self.cfg.wheel_velocity or {}).get("ki", 0.)
            if ki:
                goal = self.mit_diag[:, 2::4, 0]
                error = goal - velocity[:, 2::4]
                integral, previous, contact, _ = self.wheel_pi.unbind(2)
                integral.masked_fill_((contact == 0) | (goal == 0) | (goal * previous < 0), 0.)
                previous.copy_(goal)
                requested[:, 2::4] += integral
            voltage = self.cfg.mit_mode["voltage_v"] / 24.
        speed_envelope = torch.clamp(
            1.0 - torch.abs(velocity) / self._speed_limits, min=0.0, max=1.0
        )
        sag = torch.clamp(
            self.battery_scale * voltage
            - self.cfg.battery_sag_fraction * (torch.abs(requested) / self._active_limits).clamp_max(1.0),
            min=0.0,
            max=1.2,
        )
        limit = (
            self._active_limits * speed_envelope * sag
            * self.strength_scale * self.thermal_scale
        )
        if self.cfg.mit_mode:
            limit = torch.minimum(limit, torch.minimum(self.mit_params[:, 4], self._active_limits))
            # Motor shaft power, before passive bearing and gearbox losses.
            limit = torch.minimum(limit, self.motor_power / velocity.abs().clamp_min(1e-6))
            self.mit_diag[:, :, 2] = requested
            self.mit_diag[:, :, 3] = requested.abs() > limit
        target = torch.clamp(requested, min=-limit, max=limit)
        roll = self._entity.data.joint_pos[:, self._target_ids[3::4]]
        soft = self.cfg.hip_roll_soft_limit_rad
        hard = self.cfg.hip_roll_hard_limit_rad
        margin = max(hard - soft, 1e-6)
        outward_scale = torch.clamp((hard - torch.abs(roll)) / margin, 0.0, 1.0)
        outward = torch.sign(target[:, 3::4]) == torch.sign(roll)
        target[:, 3::4] = torch.where(outward & (torch.abs(roll) > soft), target[:, 3::4] * outward_scale, target[:, 3::4])

        target_sign = torch.sign(target)
        reversed_direction = (
            (target_sign != 0) & (self._previous_target_sign != 0)
            & (target_sign != self._previous_target_sign)
        )
        self._backlash_remaining[reversed_direction] = self.cfg.backlash_rad
        takeup = velocity.abs()
        if self.cfg.wheel_velocity or self.cfg.wheel_torque:
            takeup[:, 2::4] = torch.maximum(takeup[:, 2::4], .5 * (target[:, 2::4] != 0))
        self._backlash_remaining.sub_(takeup * self._env.physics_dt).clamp_(min=0.0)
        if self.cfg.mit_mode and ki:
            cap = limit[:, 2::4]
            req = requested[:, 2::4]
            enabled = (contact > 0) & (goal != 0) & (self._backlash_remaining[:, 2::4] <= 0)
            enabled &= (req.abs() < cap) | (req * error < 0)
            integral.add_(enabled * ki * error * self._env.physics_dt).clamp_(min=-cap, max=cap)
        target = torch.where(self._backlash_remaining > 0, 0.0, target)
        self._previous_target_sign.copy_(torch.where(target_sign != 0, target_sign, self._previous_target_sign))

        dt = self._env.physics_dt
        alpha = 1.0 - torch.exp(
            torch.full_like(self.response_time_scale, -dt / self.cfg.response_time_s)
            / self.response_time_scale
        )
        desired_delta = alpha * (target - self._applied_torque)
        max_delta = self.cfg.max_slew_nm_s * dt
        delta = desired_delta.clamp(-max_delta, max_delta)
        if wheel := self.cfg.wheel_velocity or self.cfg.wheel_torque:
            tau = wheel.get("response_time_s", self.cfg.response_time_s)
            limit_step = wheel.get("max_slew_nm_s", self.cfg.max_slew_nm_s) * dt
            gain = 1 - torch.exp((-dt / tau) / self.response_time_scale)
            diff = target[:, 2::4] - self._applied_torque[:, 2::4]
            delta[:, 2::4] = (gain * diff).clamp(-limit_step, limit_step)
        self._applied_torque.add_(delta)
        if self.cfg.mit_mode:
            self._applied_torque.clamp_(min=-limit, max=limit)
        friction_magnitude = (
            self.cfg.coulomb_friction_nm
            + self.cfg.stribeck_friction_nm
            * torch.exp(-torch.square(velocity / self.cfg.stribeck_speed_rad_s))
        )
        friction = (
            self.cfg.viscous_friction_nm_s_rad * velocity
            + friction_magnitude * torch.tanh(velocity / 0.02)
        )
        delivered = torch.clamp(
            self._applied_torque - friction, min=-self._active_limits, max=self._active_limits
        )
        self._delivered_torque.copy_(delivered)
        self._entity.set_joint_effort_target(delivered, joint_ids=self._target_ids)

        self._applied_normalized.zero_()
        self._applied_normalized[:, self._active_indices] = torch.clamp(
            self._delivered_torque / self._active_limits, -1.0, 1.0
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._applied_normalized[env_ids] = 0.0
        self._applied_torque[env_ids] = 0.0
        self._delivered_torque[env_ids] = 0.0
        self._delay[:, env_ids] = 0.0
        if self.cfg.mit_mode:
            self.mit_diag[env_ids] = 0.
            self.wheel_pi[env_ids, :, :3] = 0.
            self.mit_leg_kd[env_ids] = 0.
            self.mit_push_gain[env_ids] = 1.
        self._backlash_remaining[env_ids] = 0.0
        self._previous_target_sign[env_ids] = 0.0


def randomize_actuator_parameters(
    env, env_ids: torch.Tensor | None,
    strength_range: tuple[float, float] = (0.75, 1.15),
    battery_range: tuple[float, float] = (0.80, 1.05),
    response_time_scale_range: tuple[float, float] = (0.5, 2.0),
    dead_zone_range: tuple[float, float] = (0.0, 0.08),
    thermal_scale_range: tuple[float, float] = (0.82, 1.0),
    delay_jitter_steps: tuple[int, int] = (0, 1),
) -> None:
    """Per-world actuator/battery randomization without touching neighbours."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    term = env.action_manager.get_term("torque")
    low, high = validate_delay_range(term.cfg.delay_steps, delay_jitter_steps, len(term._delay))
    counters = getattr(env, "steadybot_episode_counters", None)
    selected_counters = counters[env_ids] if counters is not None else torch.zeros_like(env_ids)
    if term.cfg.mit_mode:
        variation = term.cfg.mit_mode["gain_variation"]
        term.mit_gains[env_ids] = uniform_batch(
            env, env_ids, selected_counters, 107, 1 - variation, 1 + variation, (2,))
    term.strength_scale[env_ids, 0] = uniform_batch(env, env_ids, selected_counters, 101, *strength_range)
    term.battery_scale[env_ids, 0] = uniform_batch(env, env_ids, selected_counters, 102, *battery_range)
    term.response_time_scale[env_ids, 0] = uniform_batch(env, env_ids, selected_counters, 103, *response_time_scale_range)
    term.dead_zone[env_ids, 0] = uniform_batch(env, env_ids, selected_counters, 104, *dead_zone_range)
    term.thermal_scale[env_ids, 0] = uniform_batch(env, env_ids, selected_counters, 105, *thermal_scale_range)
    term.delay_jitter_steps[env_ids] = torch.floor(
        uniform_batch(env, env_ids, selected_counters, 106, float(low), float(high + 1))
    ).clamp_(max=high).long()
