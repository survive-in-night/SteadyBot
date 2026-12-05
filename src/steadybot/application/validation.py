"""Deterministic, headless, physics-only validation for controller v30."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco

from steadybot.control.robot_controller import CompositeRobotController
from steadybot.domain.model import UserCommand
from steadybot.infrastructure.mujoco.plant import MujocoPerturbableRobotPlant


@dataclass(frozen=True)
class StopMetrics:
    label: str
    command_m_s: float
    pre_stop_speed_m_s: float
    valid_approach: bool
    stopping_time_s: float
    stopping_distance_m: float
    sustained_final_speed_m_s: float
    rebound_speed_m_s: float
    max_pitch_rad: float
    hold_drift_m: float
    wheel_saturation_fraction: float
    max_hip_task_torque_nm: float
    max_knee_task_torque_nm: float
    max_hip_total_torque_nm: float
    max_knee_total_torque_nm: float
    torque_opposition_fraction: float
    passed: bool
    reason: str


@dataclass(frozen=True)
class SlopeMetrics:
    label: str
    slope_rad: float
    command_m_s: float
    speed_at_2p5_s_m_s: float
    final_hold_speed_m_s: float
    hold_drift_m: float
    max_pitch_rad: float
    controller_mode: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class FallMetrics:
    label: str
    initial_pitch_rad: float
    latched: bool
    max_wheel_torque_after_latch_nm: float
    max_leg_torque_after_latch_nm: float
    active_without_reset: bool
    active_after_reset: bool
    passed: bool
    reason: str


@dataclass(frozen=True)
class HipMetrics:
    label: str
    requested_hip_rad: float
    actual_hip_rad: float
    automatic_knee_rad: float
    steady_pitch_rad: float
    transient_pitch_rad: float
    max_leg_torque_nm: float
    max_wheel_torque_nm: float
    posture_limited: bool
    controller_mode: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class GeometryMetrics:
    track_width_m: float
    lateral_clearance_m: float
    passed: bool
    reason: str


@dataclass(frozen=True)
class DriveHipMetrics:
    label: str
    max_pitch_rad: float
    final_speed_m_s: float
    hold_drift_m: float
    max_leg_torque_nm: float
    posture_limited: bool
    controller_mode: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class _Sample:
    time_s: float
    x_m: float
    speed_m_s: float
    pitch_rad: float
    saturated: bool
    attitude_nm: float
    longitudinal_nm: float
    hip_task_nm: float
    knee_task_nm: float
    hip_total_nm: float
    knee_total_nm: float
    mode: str
    wheel_torque_nm: float
    hip_rad: float
    auto_knee_rad: float
    requested_hip_rad: float
    profiled_hip_rad: float
    feasible_hip_rad: float
    posture_limited: bool
    support_feedforward_m: float
    support_total_m: float
    support_measured_m: float
    integral_torque_nm: float
    ground_blend: float


def _truth_speed(state) -> float:
    q = state.imu.orientation_wxyz
    w, x, y, z = (float(v) for v in q)
    yaw = math.atan2(2.0*(w*z+x*y), 1.0-2.0*(y*y+z*z))
    velocity = state.base_motion.linear_velocity_world_m_s
    return float(velocity[0])*math.cos(yaw)+float(velocity[1])*math.sin(yaw)


class HeadlessValidation:
    """Runs without pose edits, contact forces, or ground-truth feedback."""

    def __init__(self, *, model_xml: str | Path, config):
        self.model_xml = Path(model_xml)
        self.config = config

    def _plant(self, slope_rad: float = 0.0):
        plant = MujocoPerturbableRobotPlant(self.model_xml)
        # Validation needs an unobstructed lane.  This changes collision model
        # constants before t=0; it never changes qpos/qvel during a rollout.
        for geom_id in range(plant.model.ngeom):
            name = plant.model.geom(geom_id).name
            if plant.model.geom_bodyid[geom_id] == 0 and name != "ground":
                plant.model.geom_contype[geom_id] = 0
                plant.model.geom_conaffinity[geom_id] = 0
        if slope_rad:
            ground_id = plant.model.geom("ground").id
            half = -0.5*float(slope_rad)
            plant.model.geom_quat[ground_id] = [
                math.cos(half), 0.0, math.sin(half), 0.0,
            ]
        mujoco.mj_setConst(plant.model, plant.data)
        mujoco.mj_forward(plant.model, plant.data)
        return plant

    @staticmethod
    def _sample(state, actuator, debug):
        return _Sample(
            time_s=float(state.time_s),
            x_m=float(state.base_motion.position_world_m[0]),
            speed_m_s=_truth_speed(state),
            pitch_rad=float(debug.measured_pitch_rad),
            saturated=bool(debug.wheel_saturated),
            attitude_nm=float(debug.attitude_wheel_torque_nm),
            longitudinal_nm=float(debug.requested_motion_wheel_torque_nm),
            hip_task_nm=max(abs(debug.left_hip_task_torque_nm),
                            abs(debug.right_hip_task_torque_nm)),
            knee_task_nm=max(abs(debug.left_knee_task_torque_nm),
                             abs(debug.right_knee_task_torque_nm)),
            hip_total_nm=max(abs(actuator.left_hip_nm), abs(actuator.right_hip_nm)),
            knee_total_nm=max(abs(actuator.left_knee_nm), abs(actuator.right_knee_nm)),
            mode=str(debug.controller_mode),
            wheel_torque_nm=max(abs(actuator.left_wheel_nm),
                                abs(actuator.right_wheel_nm)),
            hip_rad=float(debug.actual_mean_hip_rad),
            auto_knee_rad=float(debug.automatic_knee_rad),
            requested_hip_rad=float(debug.requested_hip_rad),
            profiled_hip_rad=float(debug.profiled_hip_rad),
            feasible_hip_rad=float(debug.feasible_hip_rad),
            posture_limited=bool(debug.posture_limited),
            support_feedforward_m=float(debug.support_feedforward_axle_shift_m),
            support_total_m=float(debug.leg_total_axle_shift_m),
            support_measured_m=float(debug.measured_axle_shift_m),
            integral_torque_nm=float(debug.lqi_integral_torque_nm),
            ground_blend=float(debug.ground_control_blend),
        )

    def _rollout(self, command_at, duration_s, *, slope_rad=0.0,
                 initial_pitch_rad=0.0):
        plant = self._plant(slope_rad)
        if initial_pitch_rad:
            plant.set_base_pitch(initial_pitch_rad)
        controller = CompositeRobotController(self.config)
        samples = []
        for _ in range(int(round(duration_s/plant.timestep_s))):
            state = plant.read_state()
            request = command_at(state.time_s)
            command = request if isinstance(request, UserCommand) else UserCommand(
                forward_speed_m_s=float(request)
            )
            actuator, debug = controller.update(
                command=command,
                state=state.runtime,
                dt=plant.timestep_s,
            )
            plant.apply_actuators(actuator)
            plant.step()
            samples.append(self._sample(state, actuator, debug))
        return samples, plant, controller

    @staticmethod
    def _stop_metric(label, command, samples, stop_s, end_s):
        dt = samples[1].time_s-samples[0].time_s
        before = [s for s in samples if stop_s-0.10 <= s.time_s < stop_s]
        window = [s for s in samples if stop_s <= s.time_s < end_s]
        pre = sum(s.speed_m_s for s in before)/max(1, len(before))
        valid = pre*command > 0.0 and abs(pre) >= 0.70*abs(command)
        sustain_n = max(1, int(round(0.25/dt)))
        stopped = None
        for index in range(max(0, len(window)-sustain_n+1)):
            if max(abs(s.speed_m_s) for s in window[index:index+sustain_n]) <= 0.03:
                stopped = window[index]
                break
        stopping_time = math.inf if stopped is None else stopped.time_s-stop_s
        stopping_distance = math.inf if stopped is None else abs(stopped.x_m-window[0].x_m)
        tail = [s for s in window if s.time_s >= end_s-0.50]
        final_speed = max((abs(s.speed_m_s) for s in tail), default=math.inf)
        sign = 1.0 if pre >= 0.0 else -1.0
        # A rebound is a renewed motion, not a single 2 ms zero crossing.
        # Report the worst sustained 50 ms mean reverse speed.
        rebound_n = max(1, int(round(0.05/dt)))
        reverse = [max(0.0, -sign*s.speed_m_s) for s in window]
        rebound = max((
            sum(reverse[i:i+rebound_n])/rebound_n
            for i in range(max(1, len(reverse)-rebound_n+1))
        ), default=0.0)
        last_two = [s for s in window if s.time_s >= end_s-2.0]
        drift = abs(last_two[-1].x_m-last_two[0].x_m) if len(last_two) > 1 else math.inf
        sat = sum(s.saturated for s in window)/max(1, len(window))
        opposed = sum(
            s.attitude_nm*s.longitudinal_nm < 0.0 for s in window
        )/max(1, len(window))
        pitch = max((abs(s.pitch_rad) for s in window), default=math.inf)
        hip_task = max((s.hip_task_nm for s in window), default=0.0)
        knee_task = max((s.knee_task_nm for s in window), default=0.0)
        hip_total = max((s.hip_total_nm for s in window), default=0.0)
        knee_total = max((s.knee_total_nm for s in window), default=0.0)
        limits = {0.2: (0.70, 0.10), 0.5: (1.00, 0.25), 0.8: (1.40, 0.55)}
        time_limit, distance_limit = limits[min(limits, key=lambda x: abs(x-abs(command)))]
        failures = []
        if not valid: failures.append("approach <70% command or wrong sign")
        if stopping_time > time_limit: failures.append(f"stop>{time_limit:.2f}s")
        if stopping_distance > distance_limit: failures.append(f"distance>{distance_limit:.2f}m")
        if final_speed > 0.03: failures.append("final speed>0.03m/s")
        if rebound > 0.03: failures.append("rebound>0.03m/s")
        if pitch > math.radians(3): failures.append("pitch>3deg")
        if drift > 0.02: failures.append("hold drift>0.02m")
        if sat > 0.02: failures.append("wheel saturation>2%")
        if max(hip_total, knee_total) > 1.8: failures.append("leg torque>45% hard max")
        return StopMetrics(
            label, command, pre, valid, stopping_time, stopping_distance,
            final_speed, rebound, pitch, drift, sat, hip_task, knee_task,
            hip_total, knee_total, opposed, not failures, ", ".join(failures),
        )

    def stop_suite(self):
        results = []
        for command in (0.2, 0.5, 0.8, -0.5):
            stop_s, end_s = 2.5, 6.5
            samples, _, _ = self._rollout(
                lambda t, v=command: v if t < stop_s else 0.0, end_s,
            )
            results.append(self._stop_metric(
                f"{command:+.1f}->STOP", command, samples, stop_s, end_s,
            ))
        # One continuous reversal verifies that HOLD captures the actual stop
        # point and that a later command intentionally releases it.
        changes = ((0.0, 0.5), (2.5, 0.0), (6.5, -0.5), (9.0, 0.0))
        def command_at(t):
            value = 0.0
            for when, candidate in changes:
                if t >= when: value = candidate
            return value
        samples, _, _ = self._rollout(command_at, 13.0)
        results.append(self._stop_metric(
            "+.5->STOP->-.5:first", 0.5, samples, 2.5, 6.5,
        ))
        results.append(self._stop_metric(
            "+.5->STOP->-.5:second", -0.5, samples, 9.0, 13.0,
        ))
        return tuple(results)

    def slope_suite(self):
        results = []
        for degrees in (10.0, -10.0):
            slope = math.radians(degrees)
            for direction in (1.0, -1.0):
                command = 0.3*direction
                # Hold first, drive for 2.5 s, then STOP and hold for 4 s.
                def command_at(t, v=command):
                    return 0.0 if t < 5.0 or t >= 7.5 else v
                samples, _, _ = self._rollout(command_at, 11.5, slope_rad=slope)
                at_start = min(samples, key=lambda s: abs(s.time_s-7.5))
                speed_2p5 = at_start.speed_m_s
                tail = [s for s in samples if s.time_s >= 11.0]
                final_speed = max(abs(s.speed_m_s) for s in tail)
                hold = [s for s in samples if s.time_s >= 9.5]
                drift = abs(hold[-1].x_m-hold[0].x_m)
                pitch = max(abs(s.pitch_rad) for s in samples)
                mode = samples[-1].mode
                failures = []
                if speed_2p5*command <= 0 or abs(speed_2p5) < 0.18:
                    failures.append("start speed<0.18m/s at 2.5s")
                if final_speed > 0.03: failures.append("final speed>0.03m/s")
                if drift > 0.02: failures.append("last-2s drift>0.02m")
                if pitch > math.radians(3): failures.append("pitch>3deg")
                if mode != "ACTIVE": failures.append("FALLEN latched")
                results.append(SlopeMetrics(
                    f"slope {degrees:+.0f}deg cmd {command:+.1f}", slope,
                    command, speed_2p5, final_speed, drift, pitch, mode,
                    not failures, ", ".join(failures),
                ))
        return tuple(results)

    def geometry_suite(self):
        model = mujoco.MjModel.from_xml_path(str(self.model_xml))
        left_plane = (float(model.body("left_hip_roll_carrier").pos[1])
                      + float(model.body("left_upper_leg").pos[1]))
        right_plane = (float(model.body("right_hip_roll_carrier").pos[1])
                       + float(model.body("right_upper_leg").pos[1]))
        left_wheel = left_plane + float(model.geom("left_wheel_geom").pos[1])
        right_wheel = right_plane + float(model.geom("right_wheel_geom").pos[1])
        track = left_wheel-right_wheel
        base_half_y = float(model.geom("base_collision").size[1])
        link_radius = float(model.geom("left_lower_link_geom").size[0])
        clearance = left_plane-link_radius-base_half_y
        failures = []
        if abs(track-0.264) > 1e-9: failures.append("track changed")
        if clearance < 0.002-1e-9: failures.append("base/lower clearance<2mm")
        return GeometryMetrics(track, clearance, not failures, ", ".join(failures))

    def hip_suite(self):
        changes = (
            (0.0, 0.0), (1.0, 10.0), (3.0, 20.0),
            (5.0, 28.0), (9.0, 0.0),
        )
        def command_at(t):
            degrees = 0.0
            for when, candidate in changes:
                if t >= when: degrees = candidate
            knee_bias = math.radians(8.0) if 7.5 <= t < 8.5 else 0.0
            return UserCommand(
                hip_target_rad=math.radians(degrees),
                knee_target_rad=knee_bias,
            )
        samples, _, _ = self._rollout(command_at, 17.0)
        results = []
        windows = (("HIP +10", 10.0, 2.6, 3.0),
                   ("HIP +20", 20.0, 4.6, 5.0),
                   ("HIP +28", 28.0, 7.0, 9.0),
                   ("HIP return", 0.0, 16.0, 17.0))
        for label, degrees, start, end in windows:
            window = [s for s in samples if start <= s.time_s < end]
            transition = [s for s in samples if max(0.0, start-2.0) <= s.time_s < end]
            actual = sum(s.hip_rad for s in window)/max(1, len(window))
            knee = sum(s.auto_knee_rad for s in window)/max(1, len(window))
            steady_pitch = max((abs(s.pitch_rad) for s in window), default=math.inf)
            transient_pitch = max((abs(s.pitch_rad) for s in transition), default=math.inf)
            max_leg = max((max(s.hip_total_nm, s.knee_total_nm) for s in transition), default=0.0)
            max_wheel = max((s.wheel_torque_nm for s in transition), default=0.0)
            limited = any(s.posture_limited for s in window)
            mode = window[-1].mode if window else "MISSING"
            failures = []
            if degrees == 28.0 and actual < math.radians(26.0): failures.append("actual HIP<26deg")
            if steady_pitch > math.radians(1.0): failures.append("steady pitch>1deg")
            if transient_pitch > math.radians(3.0): failures.append("transient pitch>3deg")
            if max_leg > 1.8: failures.append("leg torque>45% hard max")
            if mode != "ACTIVE": failures.append("not ACTIVE")
            results.append(HipMetrics(
                label, math.radians(degrees), actual, knee, steady_pitch,
                transient_pitch, max_leg, max_wheel, limited, mode,
                not failures, ", ".join(failures),
            ))
        return tuple(results)

    def drive_hip_suite(self):
        results = []
        for speed in (0.3, -0.3):
            def command_at(t, v=speed):
                return UserCommand(
                    forward_speed_m_s=v if 4.0 <= t < 7.0 else 0.0,
                    hip_target_rad=math.radians(28.0),
                )
            samples, _, _ = self._rollout(command_at, 14.0)
            tail = [s for s in samples if s.time_s >= 13.5]
            last_two = [s for s in samples if s.time_s >= 12.0]
            pitch = max(abs(s.pitch_rad) for s in samples)
            final_speed = max(abs(s.speed_m_s) for s in tail)
            drift = abs(last_two[-1].x_m-last_two[0].x_m)
            leg = max(max(s.hip_total_nm, s.knee_total_nm) for s in samples)
            limited = any(s.posture_limited for s in samples)
            mode = samples[-1].mode
            failures = []
            if pitch > math.radians(3.0): failures.append("pitch>3deg")
            if final_speed > 0.03: failures.append("final speed>0.03m/s")
            if drift > 0.02: failures.append("hold drift>0.02m")
            if leg > 1.8: failures.append("leg torque>45% hard max")
            if mode != "ACTIVE": failures.append("not ACTIVE")
            results.append(DriveHipMetrics(
                f"HIP28 drive {speed:+.1f}->STOP", pitch, final_speed,
                drift, leg, limited, mode, not failures, ", ".join(failures),
            ))
        return tuple(results)

    def fall_suite(self):
        results = []
        for degrees in (15.0, -15.0, 40.0, -40.0):
            samples, plant, controller = self._rollout(
                lambda _t: 0.0, 3.0, initial_pitch_rad=math.radians(degrees),
            )
            latched_at = next((i for i, s in enumerate(samples) if s.mode == "FALLEN"), None)
            expect_latch = abs(degrees) > 35.0
            latched = latched_at is not None
            after = samples[latched_at:] if latched else []
            wheel = max((s.wheel_torque_nm for s in after), default=0.0)
            leg = max((max(s.hip_total_nm, s.knee_total_nm) for s in after), default=0.0)
            active_without_reset = samples[-1].mode == "ACTIVE"
            plant.reset(); controller.reset()
            state = plant.read_state()
            actuator, debug = controller.update(
                command=UserCommand(), state=state.runtime, dt=plant.timestep_s,
            )
            active_after_reset = debug.controller_mode == "ACTIVE"
            failures = []
            if latched != expect_latch: failures.append("unexpected latch state")
            if expect_latch and wheel > 1e-9: failures.append("wheel torque after latch")
            if expect_latch and leg > 0.25+1e-9: failures.append("leg torque>0.25Nm")
            if expect_latch and active_without_reset: failures.append("auto-unlatched")
            if not active_after_reset: failures.append("reset did not restore ACTIVE")
            results.append(FallMetrics(
                f"initial pitch {degrees:+.0f}deg", math.radians(degrees),
                latched, wheel, leg, active_without_reset, active_after_reset,
                not failures, ", ".join(failures),
            ))
        return tuple(results)
