"""Calibratable torque/current-loop model used by the MJLab action path.

This is SteadyBot-specific code.  It deliberately does not reuse the XL330/BAM
implementation because SteadyBot's joint and wheel motors are torque controlled.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SteadyBotTorqueActuatorConfig:
    torque_limit_nm: float
    no_load_speed_rad_s: float
    time_constant_s: float = 0.015
    current_loop_delay_s: float = 0.004
    dead_zone: float = 0.02
    battery_nominal_v: float = 24.0
    battery_internal_resistance_ohm: float = 0.08
    current_limit_a: float = 20.0
    torque_constant_nm_a: float = 0.2
    viscous_friction_nm_s_rad: float = 0.01
    coulomb_friction_nm: float = 0.015
    stribeck_friction_nm: float = 0.01
    stribeck_speed_rad_s: float = 0.5
    backlash_rad: float = 0.0
    calibrated: bool = False

    def __post_init__(self) -> None:
        positive = (
            self.torque_limit_nm, self.no_load_speed_rad_s, self.time_constant_s,
            self.battery_nominal_v, self.current_limit_a, self.torque_constant_nm_a,
            self.stribeck_speed_rad_s,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("actuator physical parameters must be finite and positive")
        if not 0 <= self.dead_zone < 1:
            raise ValueError("dead_zone must be in [0, 1)")


@dataclass
class SteadyBotTorqueActuatorState:
    applied_torque_nm: np.ndarray
    delay_buffer: np.ndarray
    delay_index: int = 0


class SteadyBotTorqueActuatorModel:
    """Vectorized deterministic reference for training/runtime parity tests."""

    def __init__(self, config: SteadyBotTorqueActuatorConfig, channels: int,
                 control_dt: float) -> None:
        self.config = config
        self.channels = int(channels)
        self.control_dt = float(control_dt)
        delay_steps = max(1, int(round(config.current_loop_delay_s/control_dt))+1)
        self.state = SteadyBotTorqueActuatorState(
            np.zeros(self.channels, np.float32),
            np.zeros((delay_steps, self.channels), np.float32),
        )

    def reset(self) -> None:
        self.state.applied_torque_nm.fill(0)
        self.state.delay_buffer.fill(0)
        self.state.delay_index = 0

    def step(self, normalized_action, velocity_rad_s, *, battery_scale=1.0,
             strength_scale=1.0, thermal_scale=1.0) -> np.ndarray:
        cfg = self.config
        action = np.clip(np.asarray(normalized_action, np.float32), -1, 1)
        velocity = np.asarray(velocity_rad_s, np.float32)
        if action.shape != (self.channels,) or velocity.shape != (self.channels,):
            raise ValueError("actuator input shape mismatch")
        magnitude = np.abs(action)
        action = np.sign(action)*np.maximum(0, magnitude-cfg.dead_zone)/(1-cfg.dead_zone)
        requested = action*cfg.torque_limit_nm
        self.state.delay_buffer[self.state.delay_index] = requested
        self.state.delay_index = (self.state.delay_index+1) % len(self.state.delay_buffer)
        delayed = self.state.delay_buffer[self.state.delay_index]
        speed_envelope = np.clip(1-np.abs(velocity)/cfg.no_load_speed_rad_s, 0, 1)
        current_torque = cfg.current_limit_a*cfg.torque_constant_nm_a
        sag = np.clip(
            battery_scale-(np.abs(delayed)/max(current_torque, 1e-6))*
            cfg.battery_internal_resistance_ohm*cfg.current_limit_a/
            cfg.battery_nominal_v, 0, 1.2)
        limit = cfg.torque_limit_nm*speed_envelope*sag*strength_scale*thermal_scale
        target = np.clip(delayed, -limit, limit)
        alpha = 1-np.exp(-self.control_dt/cfg.time_constant_s)
        self.state.applied_torque_nm += alpha*(target-self.state.applied_torque_nm)
        friction_mag = (cfg.coulomb_friction_nm + cfg.stribeck_friction_nm*
                        np.exp(-(velocity/cfg.stribeck_speed_rad_s)**2))
        friction = cfg.viscous_friction_nm_s_rad*velocity + friction_mag*np.tanh(velocity/.02)
        return (self.state.applied_torque_nm-friction).astype(np.float32, copy=True)


JOINT_ACTUATOR_DEFAULT = SteadyBotTorqueActuatorConfig(4.0, 35.0)
WHEEL_ACTUATOR_DEFAULT = SteadyBotTorqueActuatorConfig(
    1.8, 85.0, torque_constant_nm_a=0.09, current_limit_a=20.0)
