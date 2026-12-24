"""Joint-side MIT simulation. Constants are effective output values, not motor specs."""
import math

import torch


def validate_profile(profile):
    fields = {"calibrated", "voltage_v", "current_limit_a", "gain_variation",
              "hip", "knee", "roll", "wheel"}
    if not isinstance(profile, dict) or set(profile) != fields or type(profile["calibrated"]) is not bool:
        raise ValueError("Invalid MIT profile")
    numbers = [profile["voltage_v"], profile["current_limit_a"]]
    for name in ("hip", "knee", "roll", "wheel"):
        row = profile[name]
        expected = {"kt_nm_a"} if name == "wheel" else {"kt_nm_a", "kp", "kd"}
        if name == "wheel" and isinstance(row, dict) and "torque_limit_nm" in row:
            expected.add("torque_limit_nm")
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError(f"Invalid MIT parameters for {name}")
        numbers.extend(row.values())
    if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in numbers):
        raise ValueError("MIT physical parameters must be finite and positive")
    a = profile["gain_variation"]
    if type(a) not in (float, int) or not 0 <= a < 1:
        raise ValueError("Invalid MIT gain variation")


def motor_rows(profile, knee_max_deg=26):
    validate_profile(profile)
    # Columns match the seven physical actuators. Position commands interpolate
    # either side of the zero pose, including asymmetric knee travel.
    rows = []
    for name, low, high in (("hip", -20, 30), ("knee", -62, knee_max_deg),
                            ("wheel", 0, 0), ("roll", -10, 10)):
        cfg = profile[name]
        rows.append([math.radians(low), math.radians(high), cfg.get("kp", 0.),
                     cfg.get("kd", 0.), cfg["kt_nm_a"] * profile["current_limit_a"]])
    return rows + rows[:3]


def wheel_limit_nm(profile):
    """Keep the output cap independent of the current-limited torque."""
    current_ceiling = motor_rows(profile)[2][4]
    return min(current_ceiling, profile["wheel"].get("torque_limit_nm", current_ceiling))


def initialize(term):
    # Per wheel: integral torque, previous delayed setpoint, latched contact, Ki.
    term.wheel_pi = term._active_limits.new_zeros((term.num_envs, 2, 4))
    term._leg_mask = term._active_limits.new_tensor(
        [True, True, False, False, True, True, False], dtype=torch.bool
    )
    term.mit_params = term._active_limits.new_tensor(
        motor_rows(term.cfg.mit_mode, getattr(term.cfg, "knee_max_deg", 26))
    )
    if getattr(term.cfg, "wheel_torque", None):
        # Dual roll is independent of the wheel command units.
        term.mit_params = torch.cat((term.mit_params, term.mit_params[3:4]))
    if wheel := getattr(term.cfg,"wheel_velocity",None):
        term.wheel_pi[:, :, 3] = wheel.get("ki", 0.)
        term.mit_params=torch.cat((term.mit_params,term.mit_params[3:4]))
        speed=wheel["limit_rad_s"]
        term.mit_params[2::4,:4]=term.mit_params.new_tensor([-speed,speed,0.,wheel["kd"]])
    from .hardware import POWER
    term.motor_power = term._active_limits.new_tensor((POWER * 2)[:len(term.mit_params)])
    term.mit_gains = term._active_limits.new_ones((term.num_envs, 2))
    # Zero selects the original per-motor Kd, including legacy checkpoints.
    term.mit_push_gain = term._active_limits.new_ones(term.num_envs)
    term.mit_leg_kd = term._active_limits.new_zeros(term.num_envs)
    term.mit_diag = term._active_limits.new_zeros((term.num_envs, len(term.mit_params), 4))


def request(term, commands, velocity):
    low, high, kp, kd, _ = term.mit_params.T
    if term.cfg.push_kd is not None:
        override = term.mit_leg_kd[:, None]
        kp = torch.where(term._leg_mask, kp * term.mit_push_gain[:, None], kp)
        kd = torch.where((override > 0) & term._leg_mask, override, kd)
    desired = commands * torch.where(commands < 0, -low, high)
    actual = term._entity.data.joint_pos[:, term._target_ids]
    effort = (kp * term.mit_gains[:, :1] * (desired - actual)
              - kd * term.mit_gains[:, 1:] * velocity)
    term.mit_diag[:, :, 0] = desired
    if getattr(term.cfg,"wheel_velocity",None):
        term.mit_diag[:,:,1]=torch.where(kp>0,actual,velocity)
        return torch.where(kp>0,effort,kd*term.mit_gains[:,1:]*(desired-velocity))
    term.mit_diag[:, :, 1] = actual
    if getattr(term.cfg, "wheel_torque", None):
        # Traction rewards need measured angular speed even in torque mode.
        term.mit_diag[:, 2::4, 1] = velocity[:, 2::4]
        term.mit_diag[:, 2::4, 0] = (commands * term._active_limits)[:, 2::4]
    return torch.where(kp > 0, effort, commands * term._active_limits)


def wheel_kt_only(previous, current):
    """Allow a simulation-only change of the wheel torque constant."""
    validate_profile(previous)
    validate_profile(current)
    # Older checkpoints used Kt * Imax as the implicit output cap.
    return (not previous["calibrated"] and not current["calibrated"]
            and wheel_limit_nm(previous) == wheel_limit_nm(current)
            and {**previous, "wheel": current["wheel"]} == current)


def terrain_wheel_upgrade(previous, current):
    """Explicit legacy terrain migration, preserving supply and leg settings."""
    validate_profile(previous)
    validate_profile(current)
    return (not previous["calibrated"] and previous["current_limit_a"] == 20
            and previous["wheel"] == {"kt_nm_a": .11}
            and current == {**previous, "wheel": {"kt_nm_a": .45, "torque_limit_nm": 3.2}})


def same_motor_hardware(previous, current):
    """Allow a controller gain change only, preserving motor and supply specs."""
    if not previous or not current:
        return False
    validate_profile(previous)
    validate_profile(current)
    def hardware(profile):
        return {key: ({k: v for k, v in value.items() if k not in ("kp", "kd")}
                      if key in ("hip", "knee", "roll") else value)
                for key, value in profile.items()}
    return hardware(previous) == hardware(current)


def check_mode(saved, profile):
    infos = saved.get("infos") or {}
    previous = infos.get("mit_mode")
    expected = "mit_mode" if profile else "torque"
    if infos.get("control_mode", "torque") != expected or (previous is None) != (profile is None):
        raise ValueError("Incompatible checkpoint: MIT position and direct torque actions differ")


def wheel_limit_upgrade(previous, current):
    if not isinstance(previous, dict) or not isinstance(previous.get("wheel"), dict):
        return False
    wheel = previous["wheel"]
    return (wheel.get("torque_limit_nm") == 3.2
            and current == {**previous, "wheel": {**wheel, "torque_limit_nm": 4.8}})
