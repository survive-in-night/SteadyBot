"""Analytical LQI for the coupled sagittal wheeled-pendulum dynamics.

The controller is designed from physical SI parameters.  MuJoCo rollout data
is not used to identify gains.  ``common_torque_nm`` is the torque applied by
each wheel; the two identical wheel torques form the sagittal input.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from steadybot.control.leg_kinematics import TwoLinkLegKinematics


@dataclass(frozen=True)
class SagittalLQIOutput:
    attitude_torque_nm: float
    longitudinal_torque_nm: float
    integral_torque_nm: float
    accel_feedforward_torque_nm: float
    requested_common_torque_nm: float
    common_torque_nm: float
    velocity_error_m_s: float
    velocity_error_integral_m: float
    saturated: bool
    gain: np.ndarray
    posture_com_height_m: float
    posture_com_x_m: float
    posture_pitch_inertia_kg_m2: float


class SagittalLQIController:
    """Discrete infinite-horizon LQI around the upright equilibrium."""

    def __init__(self, config, *, dt_s: float):
        self.c = config
        self.dt = float(dt_s)
        p = config.posture_dynamics
        self._kin = TwoLinkLegKinematics(
            upper_length_m=p.upper_link_length_m,
            lower_length_m=p.lower_link_length_m,
            upper_nominal_angle_rad=p.upper_nominal_angle_rad,
            knee_nominal_relative_angle_rad=p.knee_nominal_relative_angle_rad,
        )
        self._nodes = np.asarray(p.hip_gain_nodes_rad, dtype=float)
        if len(self._nodes) < 2 or np.any(np.diff(self._nodes) <= 0.0):
            raise ValueError("HIP gain nodes must be strictly increasing")
        self._models = []
        self._gains = []
        self._brake_gains = []
        brake_config = replace(
            config,
            pitch_scale_rad=config.brake_pitch_scale_rad,
            pitch_rate_scale_rad_s=config.brake_pitch_rate_scale_rad_s,
            velocity_scale_m_s=config.brake_velocity_scale_m_s,
            velocity_integral_scale_m=config.brake_velocity_integral_scale_m,
        )
        for hip in self._nodes:
            knee = self._neutral_knee(float(hip))
            model, com_x = self._posture_model(float(hip), knee)
            self._models.append((model, com_x))
            node_config = replace(
                config, model=model,
                pitch_scale_rad=self._scheduled_pitch_scale(float(hip)),
            )
            self._gains.append(self._design_gain(node_config, self.dt))
            self._brake_gains.append(self._design_gain(replace(brake_config, model=model), self.dt))
        self._gains = np.asarray(self._gains)
        self._brake_gains = np.asarray(self._brake_gains)
        self._validate_midpoints(config, brake_config)
        self.K = self._gains[0].copy()
        self.K_brake = self._brake_gains[0].copy()
        self.reset()

    def _scheduled_pitch_scale(self, hip):
        start = self.c.folded_pitch_scale_start_hip_rad
        end = float(self._nodes[-1])
        blend = float(np.clip((float(hip)-start)/max(end-start, 1e-9), 0.0, 1.0))
        return float(
            (1.0-blend)*self.c.pitch_scale_rad
            + blend*self.c.folded_pitch_scale_rad
        )

    def _neutral_knee(self, hip):
        solutions = self._kin.knee_solutions_for_x(
            hip_rad=hip, target_x_m=self._kin.neutral_x_m,
        )
        if not solutions:
            raise ValueError("HIP gain node is outside neutral-support workspace")
        return min(solutions, key=abs)

    def _posture_model(self, hip, knee):
        p = self.c.posture_dynamics
        axle_x, axle_z = self._kin.forward(hip, knee)
        upper, lower = self._kin.link_com_positions_from_axle(hip, knee)
        points = [
            (p.base_mass_kg, np.array([p.base_com_x_m-axle_x, p.base_com_z_m-axle_z]),
             p.base_pitch_inertia_kg_m2),
            (2.0*p.upper_link_mass_each_kg, upper, 2.0*p.link_pitch_inertia_each_kg_m2),
            (2.0*p.lower_link_mass_each_kg, lower, 2.0*p.link_pitch_inertia_each_kg_m2),
        ]
        mass = sum(item[0] for item in points)
        com = sum((m*pos for m, pos, _ in points), np.zeros(2))/mass
        inertia = sum(i + m*float(np.dot(pos-com, pos-com)) for m, pos, i in points)
        if com[1] <= 0.01:
            raise ValueError("posture COM is too close to/below wheel axle")
        model = replace(
            self.c.model,
            pendulum_mass_kg=float(mass),
            pendulum_com_height_m=float(com[1]),
            pendulum_pitch_inertia_kg_m2=float(inertia),
        )
        return model, float(com[0])

    @classmethod
    def _closed_loop_poles(cls, c, dt, gain):
        A, B = cls._continuous_model(c)
        return np.linalg.eigvals(np.eye(4)+A*dt-(B*dt)@np.asarray(gain).reshape(1, 4))

    def _validate_midpoints(self, drive_config, brake_config):
        for index in range(len(self._nodes)-1):
            hip = 0.5*(self._nodes[index]+self._nodes[index+1])
            knee = self._neutral_knee(float(hip))
            model, _ = self._posture_model(float(hip), knee)
            for source, cfg in ((self._gains, drive_config), (self._brake_gains, brake_config)):
                gain = 0.5*(source[index]+source[index+1])
                midpoint_cfg = replace(cfg, model=model)
                if cfg is drive_config:
                    midpoint_cfg = replace(
                        midpoint_cfg,
                        pitch_scale_rad=self._scheduled_pitch_scale(float(hip)),
                    )
                poles = self._closed_loop_poles(midpoint_cfg, self.dt, gain)
                if not np.all(np.isfinite(poles)) or np.max(np.abs(poles)) >= 1.0:
                    raise ValueError("interpolated posture LQI is unstable")

    def set_posture(self, hip_rad, knee_rad, dt):
        tau = max(self.c.posture_dynamics.hip_filter_tau_s, 1e-6)
        alpha = tau/(tau+max(float(dt), 0.0))
        if self._filtered_hip is None:
            self._filtered_hip = float(hip_rad)
        else:
            self._filtered_hip = alpha*self._filtered_hip+(1.0-alpha)*float(hip_rad)
        h = float(np.clip(self._filtered_hip, self._nodes[0], self._nodes[-1]))
        hi = int(np.searchsorted(self._nodes, h, side="right"))
        hi = min(max(hi, 1), len(self._nodes)-1)
        lo = hi-1
        blend = (h-self._nodes[lo])/(self._nodes[hi]-self._nodes[lo])
        self.K = (1.0-blend)*self._gains[lo]+blend*self._gains[hi]
        self.K_brake = (1.0-blend)*self._brake_gains[lo]+blend*self._brake_gains[hi]
        self._current_model, self._current_com_x = self._posture_model(float(hip_rad), float(knee_rad))

    @staticmethod
    def _continuous_model(c):
        m = c.model.pendulum_mass_kg
        l = c.model.pendulum_com_height_m
        ip = c.model.pendulum_pitch_inertia_kg_m2
        mw = c.model.wheel_mass_each_kg
        iw = c.model.wheel_axial_inertia_each_kg_m2
        r = c.model.wheel_radius_m
        g = c.model.gravity_m_s2

        if min(m, l, ip, mw, iw, r, g) <= 0.0:
            raise ValueError("all sagittal physical parameters must be positive")

        # Coordinates are axle velocity and forward-positive body pitch.
        # Motor virtual work gives Q_x=2*tau/r and Q_theta=-2*tau.
        effective_translation_mass = m + 2.0 * mw + 2.0 * iw / (r * r)
        pendulum_about_axle = ip + m * l * l
        mass_matrix = np.array(
            [[effective_translation_mass, m * l],
             [m * l, pendulum_about_axle]],
            dtype=float,
        )
        gravity_response = np.linalg.solve(
            mass_matrix,
            np.array([0.0, m * g * l], dtype=float),
        )
        torque_response = np.linalg.solve(
            mass_matrix,
            np.array([2.0 / r, -2.0], dtype=float),
        )

        # x=[pitch, pitch_rate, velocity_error, integral(velocity_error)].
        A = np.array(
            [[0.0, 1.0, 0.0, 0.0],
             [gravity_response[1], 0.0, 0.0, 0.0],
             [gravity_response[0], 0.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0]],
            dtype=float,
        )
        B = np.array(
            [[0.0], [torque_response[1]], [torque_response[0]], [0.0]],
            dtype=float,
        )
        return A, B

    @classmethod
    def _design_gain(cls, c, dt):
        A, B = cls._continuous_model(c)
        # 500 Hz makes this first-order ZOH approximation amply accurate for
        # the reduced model, without adding a SciPy dependency.
        Ad = np.eye(4) + A * dt
        Bd = B * dt

        controllability = np.hstack(
            [Bd, Ad @ Bd, Ad @ Ad @ Bd, Ad @ Ad @ Ad @ Bd]
        )
        if np.linalg.matrix_rank(controllability, tol=1e-9) != 4:
            raise ValueError("sagittal LQI model is not controllable")

        scales = np.array(
            [c.pitch_scale_rad, c.pitch_rate_scale_rad_s,
             c.velocity_scale_m_s, c.velocity_integral_scale_m],
            dtype=float,
        )
        if np.any(scales <= 0.0) or c.common_torque_scale_nm <= 0.0:
            raise ValueError("LQI state and torque scales must be positive")
        Q = np.diag(1.0 / (scales * scales))
        R = np.array([[1.0 / c.common_torque_scale_nm**2]], dtype=float)

        P = Q.copy()
        for _ in range(50000):
            middle = R + Bd.T @ P @ Bd
            P_next = (
                Ad.T @ P @ Ad
                - Ad.T @ P @ Bd @ np.linalg.solve(middle, Bd.T @ P @ Ad)
                + Q
            )
            if np.max(np.abs(P_next - P)) < 1e-8:
                P = P_next
                break
            P = P_next
        else:
            raise ValueError("sagittal DARE did not converge")

        K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        poles = np.linalg.eigvals(Ad - Bd @ K)
        if not np.all(np.isfinite(K)) or np.max(np.abs(poles)) >= 1.0:
            raise ValueError("sagittal LQI closed loop is not stable")
        return K.reshape(4)

    def reset(self):
        self._integral_m = 0.0
        self._last_common_nm = 0.0
        self._filtered_hip = None
        self._current_model, self._current_com_x = self._models[0]

    def update(
        self,
        *,
        pitch_rad,
        pitch_rate_rad_s,
        measured_velocity_m_s,
        reference_velocity_m_s,
        reference_accel_m_s2,
        ground_blend,
        torque_limit_nm,
        hold_active,
        braking_active,
        dt,
        hip_rad=0.0,
        knee_rad=0.0,
        integration_enabled=True,
    ):
        self.set_posture(hip_rad, knee_rad, dt)
        dt = max(0.0, float(dt))
        velocity_error = float(measured_velocity_m_s - reference_velocity_m_s)
        old_integral = self._integral_m
        integrate = bool(integration_enabled) and (bool(hold_active) or (
            not braking_active and abs(velocity_error) < 0.12
        ))
        if float(ground_blend) > 0.75 and integrate:
            self._integral_m += velocity_error * dt
        lim = max(0.0, float(self.c.velocity_integral_limit_m))
        self._integral_m = float(np.clip(self._integral_m, -lim, +lim))

        gain = self.K_brake if braking_active else self.K
        attitude = float(
            -gain[0] * float(pitch_rad)
            -gain[1] * float(pitch_rate_rad_s)
        )
        # The Riccati gain regulates the non-minimum-phase transient.  A
        # constant grade, however, is a matched wheel-torque disturbance and
        # must be rejected with the conventional opposing integral sign.
        integral_torque = float(-abs(gain[3]) * self._integral_m)
        # Preserve the stabilising non-minimum-phase LQR sign in HOLD.  A
        # conventional direct velocity brake initially drives the pendulum
        # away from upright; stopping is provided by the coupled state law
        # and its constant-disturbance integral.
        velocity_torque = float(-gain[2] * velocity_error)
        total_mass = (
            self.c.model.pendulum_mass_kg
            + 2.0 * self.c.model.wheel_mass_each_kg
        )
        accel_ff = float(
            self.c.accel_feedforward_scale
            * total_mass
            * float(reference_accel_m_s2)
            * self.c.model.wheel_radius_m
            / 2.0
        )
        longitudinal = velocity_torque + integral_torque + accel_ff
        requested = attitude + longitudinal

        limit = max(0.0, float(torque_limit_nm))
        clipped = float(np.clip(requested, -limit, +limit))
        max_step = max(0.0, self.c.common_torque_slew_nm_s) * dt
        common = float(
            self._last_common_nm
            + np.clip(clipped - self._last_common_nm, -max_step, +max_step)
        )
        saturated = abs(common - requested) > 1e-12

        # Conditional integration anti-windup.  Do not accumulate error which
        # asks for more torque in the already limited direction.
        if saturated and np.sign(longitudinal) == np.sign(requested):
            self._integral_m = old_integral
            integral_torque = float(-abs(gain[3]) * self._integral_m)
            longitudinal = velocity_torque + integral_torque + accel_ff

        self._last_common_nm = common
        return SagittalLQIOutput(
            attitude_torque_nm=attitude,
            longitudinal_torque_nm=float(longitudinal),
            integral_torque_nm=integral_torque,
            accel_feedforward_torque_nm=accel_ff,
            requested_common_torque_nm=float(requested),
            common_torque_nm=common,
            velocity_error_m_s=velocity_error,
            velocity_error_integral_m=float(self._integral_m),
            saturated=bool(saturated),
            gain=gain.copy(),
            posture_com_height_m=self._current_model.pendulum_com_height_m,
            posture_com_x_m=self._current_com_x,
            posture_pitch_inertia_kg_m2=self._current_model.pendulum_pitch_inertia_kg_m2,
        )
