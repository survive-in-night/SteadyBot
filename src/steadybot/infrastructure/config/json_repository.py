"""Strict JSON repository for controller revision 30."""

import json
from pathlib import Path

from steadybot.control.config import (
    BalanceControllerConfig,
    ContactPhaseConfig,
    CURRENT_CONTROLLER_REVISION,
    FallenSafetyConfig,
    ForwardVelocityObserverConfig,
    JointTorqueControlConfig,
    LegBalanceConfig,
    LegControllerConfig,
    LegLoadCompensationConfig,
    LegTaskSpaceConfig,
    LegTorqueControlConfig,
    LongitudinalFeedbackConfig,
    MotionProfileConfig,
    PIDConfig,
    PostureDynamicsConfig,
    RobotControllerConfig,
    SagittalLQIConfig,
    SagittalModelConfig,
)


class IncompatibleControllerConfigError(ValueError):
    pass


class InvalidControllerConfigError(ValueError):
    pass


class JsonControllerConfigRepository:
    @staticmethod
    def _pid(raw):
        return PIDConfig(
            kp=float(raw.get("kp", 0.0)),
            ki=float(raw.get("ki", 0.0)),
            kd=float(raw.get("kd", 0.0)),
            output_limit=float(raw["output_limit"]),
            integral_limit=float(raw.get("integral_limit", 0.0)),
            derivative_filter_alpha=float(raw.get("derivative_filter_alpha", 0.0)),
        )

    @staticmethod
    def _pid_dict(pid):
        return {
            "kp": pid.kp,
            "ki": pid.ki,
            "kd": pid.kd,
            "output_limit": pid.output_limit,
            "integral_limit": pid.integral_limit,
            "derivative_filter_alpha": pid.derivative_filter_alpha,
        }

    @staticmethod
    def _validate(c):
        if c.controller_revision != CURRENT_CONTROLLER_REVISION:
            raise InvalidControllerConfigError("controller revision mismatch")
        lqi = c.motion.lqi
        if lqi.velocity_integral_limit_m <= 0.0:
            raise InvalidControllerConfigError("LQI integral limit must be positive")
        if lqi.common_torque_slew_nm_s <= 0.0:
            raise InvalidControllerConfigError("wheel torque slew must be positive")
        if not (0.0 <= lqi.brake_velocity_damping_ratio_low_speed <= lqi.brake_velocity_damping_ratio):
            raise InvalidControllerConfigError("brake damping schedule is reversed")
        if lqi.disturbance_estimator_tau_s <= 0.0 or lqi.disturbance_estimator_dwell_s < 0.0:
            raise InvalidControllerConfigError("disturbance estimator timing is invalid")
        if c.fallen.leg_torque_limit_nm > 0.25:
            raise InvalidControllerConfigError("FALLEN leg torque must not exceed 0.25 Nm")
        if not (0.40 <= c.motion.support_model_scale <= 1.30):
            raise InvalidControllerConfigError(
                "support_model_scale must stay in [0.40, 1.30]."
            )
        ts = c.leg.task_space
        if not (c.leg.hip_min_rad < ts.hip_soft_min_rad < ts.hip_soft_max_rad < c.leg.hip_max_rad):
            raise InvalidControllerConfigError("HIP hard/soft limits are not nested")
        if not (c.leg.knee_min_rad < ts.knee_soft_min_rad < ts.knee_soft_max_rad < c.leg.knee_max_rad):
            raise InvalidControllerConfigError("Knee hard/soft limits are not nested")
        if ts.hip_reference_speed_rad_s <= 0.0 or ts.hip_reference_accel_rad_s2 <= 0.0:
            raise InvalidControllerConfigError("HIP motion limits must be positive")

        o = c.motion.observer
        if o.innovation_full_m_s >= o.innovation_zero_m_s:
            raise InvalidControllerConfigError("observer innovation thresholds are reversed.")
        if o.side_disagreement_full_m_s >= o.side_disagreement_zero_m_s:
            raise InvalidControllerConfigError("observer disagreement thresholds are reversed.")

        cp = c.contact_phase
        if cp.accel_norm_airborne_m_s2 >= cp.accel_norm_ground_m_s2:
            raise InvalidControllerConfigError("contact accelerometer thresholds are reversed.")
        if cp.extension_ground_m >= cp.extension_airborne_m:
            raise InvalidControllerConfigError("contact extension thresholds are reversed.")
        if cp.airborne_enter_confidence >= cp.landing_enter_confidence:
            raise InvalidControllerConfigError("contact confidence hysteresis is reversed.")
        if cp.airborne_wheel_speed_soft_rad_s >= cp.airborne_wheel_speed_hard_rad_s:
            raise InvalidControllerConfigError("airborne wheel-speed thresholds are reversed.")

        for name, tc in (("hip", c.leg.torque_control.hip), ("knee", c.leg.torque_control.knee)):
            if tc.normal_limit_nm <= 0 or tc.max_possible_nm <= 0:
                raise InvalidControllerConfigError(f"{name} torque limits must be positive.")
            if tc.normal_limit_nm > tc.max_possible_nm:
                raise InvalidControllerConfigError(f"{name} normal torque exceeds hard max.")
            if tc.slew_rate_nm_s <= 0:
                raise InvalidControllerConfigError(f"{name} torque slew must be positive.")

        return c

    def load(self, path):
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        revision = int(raw.get("meta", {}).get("controller_revision", -1))
        if revision != CURRENT_CONTROLLER_REVISION:
            raise IncompatibleControllerConfigError(
                f"{path} uses controller revision {revision}; v30 requires {CURRENT_CONTROLLER_REVISION}."
            )

        cp = raw["contact_phase"]
        m = raw["motion"]
        p = m["profile"]
        o = m["observer"]
        lqi = m["lqi"]
        sm = lqi["model"]
        l = raw["leg"]
        lim = l["limits"]
        tc = l["torque_control"]
        b = l["balance"]
        ts = l["task_space"]
        lc = l["load_compensation"]
        wb = raw["balance"]
        fallen = raw["fallen"]

        config = RobotControllerConfig(
            controller_revision=revision,
            profile_name=str(raw.get("meta", {}).get("name", "unnamed")),

            contact_phase=ContactPhaseConfig(
                gravity_m_s2=float(cp["gravity_m_s2"]),
                accel_norm_airborne_m_s2=float(cp["accel_norm_airborne_m_s2"]),
                accel_norm_ground_m_s2=float(cp["accel_norm_ground_m_s2"]),
                extension_ground_m=float(cp["extension_ground_m"]),
                extension_airborne_m=float(cp["extension_airborne_m"]),
                confidence_fall_tau_s=float(cp["confidence_fall_tau_s"]),
                confidence_rise_tau_s=float(cp["confidence_rise_tau_s"]),
                airborne_enter_confidence=float(cp["airborne_enter_confidence"]),
                landing_enter_confidence=float(cp["landing_enter_confidence"]),
                transition_dwell_s=float(cp["transition_dwell_s"]),
                landing_settle_s=float(cp["landing_settle_s"]),
                flight_retract_m=float(cp["flight_retract_m"]),
                landing_vertical_damping_scale=float(cp["landing_vertical_damping_scale"]),
                airborne_pitch_pid=self._pid(cp["airborne_pitch"]),
                airborne_wheel_speed_soft_rad_s=float(cp["airborne_wheel_speed_soft_rad_s"]),
                airborne_wheel_speed_hard_rad_s=float(cp["airborne_wheel_speed_hard_rad_s"]),
            ),

            motion=LongitudinalFeedbackConfig(
                profile=MotionProfileConfig(
                    max_reference_speed_m_s=float(p["max_reference_speed_m_s"]),
                    command_deadband_m_s=float(p["command_deadband_m_s"]),
                    max_accel_m_s2=float(p["max_accel_m_s2"]),
                    max_decel_m_s2=float(p["max_decel_m_s2"]),
                    max_jerk_m_s3=float(p["max_jerk_m_s3"]),
                    hold_capture_speed_m_s=float(p["hold_capture_speed_m_s"]),
                    hold_capture_reference_speed_m_s=float(p["hold_capture_reference_speed_m_s"]),
                    hold_capture_dwell_s=float(p["hold_capture_dwell_s"]),
                    hold_feedback_full_speed_m_s=float(p["hold_feedback_full_speed_m_s"]),
                    hold_feedback_zero_speed_m_s=float(p["hold_feedback_zero_speed_m_s"]),
                    hold_position_gain_s_inv=float(p["hold_position_gain_s_inv"]),
                    hold_velocity_correction_limit_m_s=float(p["hold_velocity_correction_limit_m_s"]),
                    position_error_limit_m=float(p["position_error_limit_m"]),
                ),
                observer=ForwardVelocityObserverConfig(
                    innovation_full_m_s=float(o["innovation_full_m_s"]),
                    innovation_zero_m_s=float(o["innovation_zero_m_s"]),
                    side_disagreement_full_m_s=float(o["side_disagreement_full_m_s"]),
                    side_disagreement_zero_m_s=float(o["side_disagreement_zero_m_s"]),
                    prediction_accel_limit_m_s2=float(o["prediction_accel_limit_m_s2"]),
                    imu_accel_filter_tau_s=float(o["imu_accel_filter_tau_s"]),
                    max_encoder_correction_accel_m_s2=float(o["max_encoder_correction_accel_m_s2"]),
                    min_encoder_confidence=float(o["min_encoder_confidence"]),
                    init_speed_limit_m_s=float(o["init_speed_limit_m_s"]),
                    gravity_m_s2=float(o["gravity_m_s2"]),
                ),
                lqi=SagittalLQIConfig(
                    model=SagittalModelConfig(
                        **{k: float(v) for k, v in sm.items()}
                    ),
                    posture_dynamics=PostureDynamicsConfig(
                        **{
                            k: (tuple(float(x) for x in v) if k == "hip_gain_nodes_rad" else float(v))
                            for k, v in lqi["posture_dynamics"].items()
                        }
                    ),
                    **{
                        k: float(v)
                        for k, v in lqi.items()
                        if k not in ("model", "posture_dynamics")
                    },
                ),
                translation_full_gain_pitch_rad=float(m["translation_full_gain_pitch_rad"]),
                translation_zero_gain_pitch_rad=float(m["translation_zero_gain_pitch_rad"]),
                translation_full_gain_pitch_rate_rad_s=float(m["translation_full_gain_pitch_rate_rad_s"]),
                translation_zero_gain_pitch_rate_rad_s=float(m["translation_zero_gain_pitch_rate_rad_s"]),
                total_mass_kg=float(m["total_mass_kg"]),
                com_height_above_axle_m=float(m["com_height_above_axle_m"]),
                gravity_m_s2=float(m["gravity_m_s2"]),
                wheel_radius_m=float(m["wheel_radius_m"]),
                support_shift_actuation_sign=float(m["support_shift_actuation_sign"]),
                support_model_scale=float(m["support_model_scale"]),
            ),

            leg=LegControllerConfig(
                hip_min_rad=float(lim["hip_min_rad"]),
                hip_max_rad=float(lim["hip_max_rad"]),
                knee_min_rad=float(lim["knee_min_rad"]),
                knee_max_rad=float(lim["knee_max_rad"]),
                torque_control=LegTorqueControlConfig(
                    hip=JointTorqueControlConfig(**{k: float(v) for k,v in tc["hip"].items()}),
                    knee=JointTorqueControlConfig(**{k: float(v) for k,v in tc["knee"].items()}),
                ),
                balance=LegBalanceConfig(
                    pitch_to_axle_pid=self._pid(b["pitch_to_axle"]),
                    pitch_actuation_sign=float(b["pitch_actuation_sign"]),
                    total_axle_shift_limit_m=float(b["total_axle_shift_limit_m"]),
                    support_target_slew_m_s=float(b["support_target_slew_m_s"]),
                    upper_link_length_m=float(b["upper_link_length_m"]),
                    lower_link_length_m=float(b["lower_link_length_m"]),
                    upper_nominal_angle_rad=float(b["upper_nominal_angle_rad"]),
                    knee_nominal_relative_angle_rad=float(b["knee_nominal_relative_angle_rad"]),
                    pitch_support_integral_gain_m_per_rad_s=float(b["pitch_support_integral_gain_m_per_rad_s"]),
                    pitch_support_integral_limit_m=float(b["pitch_support_integral_limit_m"]),
                    pitch_support_integral_leak_tau_s=float(b["pitch_support_integral_leak_tau_s"]),
                ),
                task_space=LegTaskSpaceConfig(**{k: (int(v) if k.endswith("iterations") else float(v)) for k,v in ts.items()}),
                load_compensation=LegLoadCompensationConfig(**{k: float(v) for k,v in lc.items()}),
            ),

            balance=BalanceControllerConfig(
                wheel_radius_m=float(wb["wheel_radius_m"]),
                track_width_m=float(wb["track_width_m"]),
                forward_speed_filter_tau_s=float(wb["forward_speed_filter_tau_s"]),
                balance_actuation_sign=float(wb["balance_actuation_sign"]),
                heading_pid=self._pid(wb["heading"]),
                yaw_rate_pid=self._pid(wb["yaw_rate"]),
                yaw_command_filter_tau_s=float(wb["yaw_command_filter_tau_s"]),
                yaw_rate_deadband_rad_s=float(wb["yaw_rate_deadband_rad_s"]),
                yaw_rate_imu_blend=float(wb["yaw_rate_imu_blend"]),
                yaw_feedforward_nm_per_rad_s=float(wb["yaw_feedforward_nm_per_rad_s"]),
                wheel_torque_limit_nm=float(wb["wheel_torque_limit_nm"]),
            ),
            fallen=FallenSafetyConfig(
                **{k: float(v) for k, v in fallen.items()}
            ),
        )
        return self._validate(config)

    def save(self, path, c):
        self._validate(c)
        p, o, cp = c.motion.profile, c.motion.observer, c.contact_phase
        t = c.leg.task_space
        raw = {
            "version": 21,
            "meta": {"name": c.profile_name, "controller_revision": CURRENT_CONTROLLER_REVISION},
            "contact_phase": {
                "gravity_m_s2": cp.gravity_m_s2,
                "accel_norm_airborne_m_s2": cp.accel_norm_airborne_m_s2,
                "accel_norm_ground_m_s2": cp.accel_norm_ground_m_s2,
                "extension_ground_m": cp.extension_ground_m,
                "extension_airborne_m": cp.extension_airborne_m,
                "confidence_fall_tau_s": cp.confidence_fall_tau_s,
                "confidence_rise_tau_s": cp.confidence_rise_tau_s,
                "airborne_enter_confidence": cp.airborne_enter_confidence,
                "landing_enter_confidence": cp.landing_enter_confidence,
                "transition_dwell_s": cp.transition_dwell_s,
                "landing_settle_s": cp.landing_settle_s,
                "flight_retract_m": cp.flight_retract_m,
                "landing_vertical_damping_scale": cp.landing_vertical_damping_scale,
                "airborne_pitch": self._pid_dict(cp.airborne_pitch_pid),
                "airborne_wheel_speed_soft_rad_s": cp.airborne_wheel_speed_soft_rad_s,
                "airborne_wheel_speed_hard_rad_s": cp.airborne_wheel_speed_hard_rad_s,
            },
            "motion": {
                "profile": p.__dict__,
                "observer": o.__dict__,
                "lqi": {
                    "model": c.motion.lqi.model.__dict__,
                    "posture_dynamics": {
                        **c.motion.lqi.posture_dynamics.__dict__,
                        "hip_gain_nodes_rad": list(c.motion.lqi.posture_dynamics.hip_gain_nodes_rad),
                    },
                    **{
                        k: v
                        for k, v in c.motion.lqi.__dict__.items()
                        if k not in ("model", "posture_dynamics")
                    },
                },
                "translation_full_gain_pitch_rad": c.motion.translation_full_gain_pitch_rad,
                "translation_zero_gain_pitch_rad": c.motion.translation_zero_gain_pitch_rad,
                "translation_full_gain_pitch_rate_rad_s": c.motion.translation_full_gain_pitch_rate_rad_s,
                "translation_zero_gain_pitch_rate_rad_s": c.motion.translation_zero_gain_pitch_rate_rad_s,
                "total_mass_kg": c.motion.total_mass_kg,
                "com_height_above_axle_m": c.motion.com_height_above_axle_m,
                "gravity_m_s2": c.motion.gravity_m_s2,
                "wheel_radius_m": c.motion.wheel_radius_m,
                "support_shift_actuation_sign": c.motion.support_shift_actuation_sign,
                "support_model_scale": c.motion.support_model_scale,
            },
            "leg": {
                "limits": {
                    "hip_min_rad": c.leg.hip_min_rad,
                    "hip_max_rad": c.leg.hip_max_rad,
                    "knee_min_rad": c.leg.knee_min_rad,
                    "knee_max_rad": c.leg.knee_max_rad,
                },
                "torque_control": {
                    "hip": c.leg.torque_control.hip.__dict__,
                    "knee": c.leg.torque_control.knee.__dict__,
                },
                "balance": {
                    "pitch_to_axle": self._pid_dict(c.leg.balance.pitch_to_axle_pid),
                    "pitch_actuation_sign": c.leg.balance.pitch_actuation_sign,
                    "total_axle_shift_limit_m": c.leg.balance.total_axle_shift_limit_m,
                    "support_target_slew_m_s": c.leg.balance.support_target_slew_m_s,
                    "upper_link_length_m": c.leg.balance.upper_link_length_m,
                    "lower_link_length_m": c.leg.balance.lower_link_length_m,
                    "upper_nominal_angle_rad": c.leg.balance.upper_nominal_angle_rad,
                    "knee_nominal_relative_angle_rad": c.leg.balance.knee_nominal_relative_angle_rad,
                    "pitch_support_integral_gain_m_per_rad_s": c.leg.balance.pitch_support_integral_gain_m_per_rad_s,
                    "pitch_support_integral_limit_m": c.leg.balance.pitch_support_integral_limit_m,
                    "pitch_support_integral_leak_tau_s": c.leg.balance.pitch_support_integral_leak_tau_s,
                },
                "task_space": t.__dict__,
                "load_compensation": c.leg.load_compensation.__dict__,
            },
            "balance": {
                "wheel_radius_m": c.balance.wheel_radius_m,
                "track_width_m": c.balance.track_width_m,
                "forward_speed_filter_tau_s": c.balance.forward_speed_filter_tau_s,
                "balance_actuation_sign": c.balance.balance_actuation_sign,
                "heading": self._pid_dict(c.balance.heading_pid),
                "yaw_rate": self._pid_dict(c.balance.yaw_rate_pid),
                "yaw_command_filter_tau_s": c.balance.yaw_command_filter_tau_s,
                "yaw_rate_deadband_rad_s": c.balance.yaw_rate_deadband_rad_s,
                "yaw_rate_imu_blend": c.balance.yaw_rate_imu_blend,
                "yaw_feedforward_nm_per_rad_s": c.balance.yaw_feedforward_nm_per_rad_s,
                "wheel_torque_limit_nm": c.balance.wheel_torque_limit_nm,
            },
            "fallen": c.fallen.__dict__,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
