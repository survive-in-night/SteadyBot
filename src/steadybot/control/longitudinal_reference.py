"""Revision-25 longitudinal reference state machine.

The previous implementation predicted a future stopping point by integrating a
planned braking trajectory.  If the physical robot required more distance than
that plan, the position loop later commanded it to drive backwards toward an
old theoretical point.  To a user this looks like "the robot never stops".

For a real robot, STOP and HOLD are different tasks:

    DRIVE
      |
      | user command becomes zero
      v
    BRAKE
      - position feedback is completely OFF
      - v_ref starts from measured physical speed
      - jerk-limited deceleration drives v_ref to zero
      - only velocity/attitude/support loops act
      |
      | measured speed AND reference speed stay small for a dwell time
      v
    HOLD
      - capture CURRENT measured odometry as the fixed hold point
      - position P only removes later drift/disturbances

This avoids both bad extremes:
- no position controller fighting high-speed braking;
- no stale predicted stop point making the robot reverse after it has stopped.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from steadybot.control.config import MotionProfileConfig


@dataclass(frozen=True)
class LongitudinalReferenceOutput:
    odometry_s_m: float
    hold_position_s_m: float
    hold_active: bool
    braking_active: bool

    raw_hold_position_error_m: float
    feedback_hold_position_error_m: float
    hold_feedback_blend: float
    hold_velocity_correction_m_s: float

    base_velocity_reference_m_s: float
    reference_accel_m_s2: float
    effective_velocity_reference_m_s: float

    measured_speed_m_s: float
    velocity_error_m_s: float


class LongitudinalReferenceController:
    def __init__(
        self,
        config: MotionProfileConfig,
    ):
        self._config = config
        self.reset()

    def reset(self):
        self._s = 0.0
        self._last_speed = None

        self._v_ref = 0.0
        self._a_ref = 0.0

        self._hold_s = 0.0
        self._hold_active = True
        self._braking_active = False
        self._capture_dwell = 0.0

        self._previous_user_moving = False

    @staticmethod
    def _slew(
        current,
        target,
        rate,
        dt,
    ):
        step = max(
            0.0,
            float(rate),
        ) * dt

        return float(
            current
            + np.clip(
                target - current,
                -step,
                +step,
            )
        )

    @staticmethod
    def _blend(
        speed,
        full,
        zero,
    ):
        value = abs(
            float(speed)
        )

        full = max(
            0.0,
            float(full),
        )
        zero = max(
            full + 1e-9,
            float(zero),
        )

        if value <= full:
            return 1.0

        if value >= zero:
            return 0.0

        return float(
            1.0
            - (
                value - full
            ) / (
                zero - full
            )
        )

    def _shape_velocity(
        self,
        target_speed,
        dt,
    ):
        cfg = self._config

        old_v = self._v_ref
        error = (
            target_speed
            - old_v
        )

        if abs(error) < 1e-12:
            accel_target = 0.0

        elif error > 0.0:
            # Crossing from negative velocity toward zero/positive is braking
            # first, so it may use the stronger deceleration envelope.
            limit = (
                cfg.max_decel_m_s2
                if old_v < 0.0
                else cfg.max_accel_m_s2
            )

            accel_target = +limit

        else:
            limit = (
                cfg.max_decel_m_s2
                if old_v > 0.0
                else cfg.max_accel_m_s2
            )

            accel_target = -limit

        self._a_ref = self._slew(
            self._a_ref,
            accel_target,
            cfg.max_jerk_m_s3,
            dt,
        )

        new_v = (
            old_v
            + self._a_ref * dt
        )

        # Never integrate through the requested target.
        if (
            target_speed - old_v
        ) * (
            target_speed - new_v
        ) <= 0.0:
            new_v = float(
                target_speed
            )
            self._a_ref = 0.0

        self._v_ref = float(
            new_v
        )

        return (
            float(old_v),
            float(self._v_ref),
            float(self._a_ref),
        )

    def update(
        self,
        *,
        user_speed_m_s,
        measured_speed_m_s,
        suspend_hold_feedback=False,
        dt,
    ):
        cfg = self._config

        speed = float(
            measured_speed_m_s
        )

        previous_speed = (
            speed
            if self._last_speed is None
            else self._last_speed
        )

        # Signed traveled-distance odometry.
        self._s += (
            0.5
            * (
                previous_speed + speed
            )
            * dt
        )

        self._last_speed = speed

        user = float(
            np.clip(
                user_speed_m_s,
                -cfg.max_reference_speed_m_s,
                +cfg.max_reference_speed_m_s,
            )
        )

        user_moving = (
            abs(user)
            > cfg.command_deadband_m_s
        )

        # ===============================================================
        # Transition: DRIVE -> BRAKE
        # ===============================================================
        if (
            not user_moving
            and self._previous_user_moving
        ):
            # Start braking from reality, not from an old internal reference.
            self._v_ref = speed
            self._a_ref = 0.0

            self._braking_active = True
            self._hold_active = False
            self._capture_dwell = 0.0

        # ===============================================================
        # DRIVE
        # ===============================================================
        if user_moving:
            self._braking_active = False
            self._hold_active = False
            self._capture_dwell = 0.0

            # Keep the future hold anchor attached to current odometry while
            # driving.  It is NOT used for feedback until HOLD is captured.
            self._hold_s = self._s

            (
                _,
                _,
                a_ref,
            ) = self._shape_velocity(
                user,
                dt,
            )

        # ===============================================================
        # BRAKE / HOLD
        # ===============================================================
        else:
            (
                _,
                _,
                a_ref,
            ) = self._shape_velocity(
                0.0,
                dt,
            )

            if self._braking_active:
                capture_ready = (
                    abs(speed)
                    <= cfg.hold_capture_speed_m_s
                    and abs(self._v_ref)
                    <= cfg.hold_capture_reference_speed_m_s
                )

                if capture_ready:
                    self._capture_dwell += dt
                else:
                    self._capture_dwell = 0.0

                if (
                    self._capture_dwell
                    >= cfg.hold_capture_dwell_s
                ):
                    # THIS is the actual physical stop point.
                    self._hold_s = self._s
                    self._hold_active = True
                    self._braking_active = False
                    self._capture_dwell = 0.0

            elif not self._hold_active:
                # Startup with zero command: capture current position.
                self._hold_s = self._s
                self._hold_active = True

        # ===============================================================
        # Position feedback exists ONLY in HOLD.
        # ===============================================================
        if self._hold_active:
            if suspend_hold_feedback:
                # A commanded leg-height/posture change moves the chassis
                # relative to the axle without being a drive request. Capture
                # that service motion instead of making HOLD fight it.
                self._hold_s = self._s
            raw_error = (
                self._hold_s
                - self._s
            )

            feedback_error = float(
                np.clip(
                    raw_error,
                    -cfg.position_error_limit_m,
                    +cfg.position_error_limit_m,
                )
            )

            blend = min(
                self._blend(
                    speed,
                    cfg.hold_feedback_full_speed_m_s,
                    cfg.hold_feedback_zero_speed_m_s,
                ),
                self._blend(
                    self._v_ref,
                    cfg.hold_feedback_full_speed_m_s,
                    cfg.hold_feedback_zero_speed_m_s,
                ),
            )

            correction = float(
                np.clip(
                    cfg.hold_position_gain_s_inv
                    * feedback_error,
                    -cfg.hold_velocity_correction_limit_m_s,
                    +cfg.hold_velocity_correction_limit_m_s,
                )
            ) * blend
            if suspend_hold_feedback:
                correction = 0.0

        else:
            raw_error = 0.0
            feedback_error = 0.0
            blend = 0.0
            correction = 0.0

        effective_reference = (
            self._v_ref
            + correction
        )

        self._previous_user_moving = (
            user_moving
        )

        return LongitudinalReferenceOutput(
            odometry_s_m=float(
                self._s
            ),
            hold_position_s_m=float(
                self._hold_s
            ),
            hold_active=bool(
                self._hold_active
            ),
            braking_active=bool(
                self._braking_active
            ),

            raw_hold_position_error_m=float(
                raw_error
            ),
            feedback_hold_position_error_m=float(
                feedback_error
            ),
            hold_feedback_blend=float(
                blend
            ),
            hold_velocity_correction_m_s=float(
                correction
            ),

            base_velocity_reference_m_s=float(
                self._v_ref
            ),
            reference_accel_m_s2=float(
                a_ref
            ),
            effective_velocity_reference_m_s=float(
                effective_reference
            ),

            measured_speed_m_s=float(
                speed
            ),
            velocity_error_m_s=float(
                effective_reference - speed
            ),
        )
