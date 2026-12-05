"""Immutable MJCF/controller physics audit executed before v30 tuning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from steadybot.analysis.balance_geometry import StaticBalanceGeometryAnalyzer
from steadybot.control.sagittal_lqi import SagittalLQIController


@dataclass(frozen=True)
class PhysicsAuditReport:
    passed: bool
    checks: tuple[str, ...]
    failures: tuple[str, ...]

    def format(self):
        lines = ["--- immutable physics/sign audit ---"]
        lines.extend(f"PASS {item}" for item in self.checks)
        lines.extend(f"FAIL {item}" for item in self.failures)
        return "\n".join(lines)


def audit_physics(model_xml: str | Path, config) -> PhysicsAuditReport:
    model = mujoco.MjModel.from_xml_path(str(model_xml))
    geometry = StaticBalanceGeometryAnalyzer(model_xml).analyze()
    lqi = config.motion.lqi
    physical = lqi.model
    checks, failures = [], []

    def check(condition, success, failure):
        (checks if condition else failures).append(success if condition else failure)

    check(abs(geometry.total_mass_kg-1.590) < 0.002,
          f"total mass {geometry.total_mass_kg:.3f}kg",
          f"unexpected total mass {geometry.total_mass_kg:.6f}kg")
    check(abs(geometry.forward_offset_m) < 0.002,
          f"static COM trim {1000*geometry.forward_offset_m:+.2f}mm",
          f"COM longitudinal offset {1000*geometry.forward_offset_m:+.2f}mm")
    check(abs(physical.pendulum_mass_kg+2*physical.wheel_mass_each_kg-
              geometry.total_mass_kg) < 0.003,
          "reduced-model masses match MJCF",
          "reduced-model masses do not sum to MJCF mass")
    check(abs(physical.wheel_radius_m-config.balance.wheel_radius_m) < 1e-9,
          f"wheel radius {physical.wheel_radius_m:.3f}m",
          "wheel radius disagrees across controller sections")
    posture = lqi.posture_dynamics
    check(abs(posture.base_mass_kg-1.05) < 1e-9 and
          abs(posture.upper_link_mass_each_kg-0.06) < 1e-9 and
          abs(posture.lower_link_mass_each_kg-0.06) < 1e-9,
          "posture scheduler link masses match MJCF",
          "posture scheduler masses disagree with MJCF")

    for actuator_name in (
        "left_hip_motor", "left_knee_motor", "left_wheel_motor",
        "right_hip_motor", "right_knee_motor", "right_wheel_motor",
    ):
        actuator = model.actuator(actuator_name)
        check(abs(float(actuator.gear[0])-1.0) < 1e-12,
              f"{actuator_name}: torque motor gear=1",
              f"{actuator_name}: non-unit actuator gear")
    for joint_name in ("left_wheel_joint", "right_wheel_joint"):
        axis = np.asarray(model.joint(joint_name).axis, dtype=float)
        check(np.allclose(axis, [0.0, 1.0, 0.0]),
              f"{joint_name}: +Y sagittal axis",
              f"{joint_name}: unexpected axis {axis}")

    ground_mu = float(model.geom("ground").friction[0])
    check(ground_mu > math.tan(math.radians(10.0)),
          f"ground friction mu={ground_mu:.2f} supports 10deg grade",
          f"ground friction mu={ground_mu:.2f} is insufficient for 10deg")
    for sensor_name in (
        "imu_gyro", "imu_accel", "imu_orientation",
        "left_hip_position", "left_knee_position", "left_wheel_position",
        "right_hip_position", "right_knee_position", "right_wheel_position",
    ):
        check(model.sensor(sensor_name).id >= 0,
              f"sensor mapping contains {sensor_name}",
              f"missing sensor {sensor_name}")

    try:
        feedback = SagittalLQIController(lqi, dt_s=float(model.opt.timestep))
        checks.append(
            "LQI controllable; closed-loop DARE solution finite "
            f"(K={np.array2string(feedback.K, precision=3)})"
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        failures.append(f"LQI design invalid: {error}")

    check(config.leg.torque_control.hip.max_possible_nm == 4.0 and
          config.leg.torque_control.knee.max_possible_nm == 4.0,
          "HIP/Knee hard torque limits are 4.0Nm",
          "controller hard leg limits disagree with MJCF")
    check(config.leg.torque_control.hip.normal_limit_nm <= 1.8 and
          config.leg.torque_control.knee.normal_limit_nm <= 1.8,
          "normal leg envelopes <=45% hard limit",
          "normal leg envelope exceeds 45% hard limit")
    left_plane = (float(model.body("left_hip_roll_carrier").pos[1])
                  + float(model.body("left_upper_leg").pos[1]))
    wheel_y = left_plane + float(model.geom("left_wheel_geom").pos[1])
    clearance = (
        left_plane-float(model.geom("left_lower_link_geom").size[0])
        -float(model.geom("base_collision").size[1])
    )
    check(abs(2.0*wheel_y-config.balance.track_width_m) < 1e-9,
          "wheel track remains 0.264m after lateral linkage move",
          "wheel track changed after lateral linkage move")
    check(clearance >= 0.002-1e-9,
          f"base/lower-link lateral clearance {1000*clearance:.1f}mm",
          f"base/lower-link clearance only {1000*clearance:.1f}mm")
    for name, expected in (
        ("left_hip_joint", (-20.0, 30.0)),
        ("right_hip_joint", (-20.0, 30.0)),
        ("left_knee_joint", (-62.0, 26.0)),
        ("right_knee_joint", (-62.0, 26.0)),
    ):
        actual = tuple(math.degrees(float(x)) for x in model.joint(name).range)
        check(np.allclose(actual, expected, atol=1e-9),
              f"{name}: asymmetric hard range {expected}",
              f"{name}: unexpected hard range {actual}")
    return PhysicsAuditReport(not failures, tuple(checks), tuple(failures))
