"""Generic PID-family controller, independent of MuJoCo.

v8 startup rule
===============
If `gain_scale == 0`, the controller is REALLY disabled:
- output is zero;
- integral is cleared;
- no hidden wind-up is allowed while an outer loop is waiting to start.

This matters in a cascaded controller. A speed PI that is visually "off" but
quietly accumulating integral for 0.5 s can produce a large forward command at
the exact moment it is enabled.
"""
import numpy as np
from steadybot.control.config import PIDConfig


class PIDController:
    def __init__(self, config: PIDConfig) -> None:
        self.config = config
        self._integral = 0.0
        self._previous_measurement: float | None = None
        self._filtered_derivative = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._previous_measurement = None
        self._filtered_derivative = 0.0

    def update(
        self,
        *,
        target: float,
        measurement: float,
        dt: float,
        gain_scale: float = 1.0,
        measurement_rate: float | None = None,
    ) -> float:
        if dt <= 0.0:
            raise ValueError("PID dt must be > 0")

        gain_scale = max(0.0, float(gain_scale))

        # Fully disabled means fully disabled. Do not build integral or a stale
        # derivative history behind the scenes.
        if gain_scale <= 1e-12:
            self._integral = 0.0
            self._previous_measurement = measurement
            self._filtered_derivative = 0.0
            return 0.0

        error = target - measurement

        # ---------------- I term -----------------------------------------
        if self.config.ki != 0.0 and self.config.integral_limit > 0.0:
            self._integral += error * dt
            self._integral = float(np.clip(
                self._integral,
                -self.config.integral_limit,
                self.config.integral_limit,
            ))
        else:
            self._integral = 0.0

        # ---------------- D term -----------------------------------------
        if self.config.kd == 0.0:
            raw_derivative = 0.0
        elif measurement_rate is not None:
            # For body pitch we use real gyro Y rather than numerical d/dt.
            raw_derivative = -float(measurement_rate)
        elif self._previous_measurement is None:
            raw_derivative = 0.0
        else:
            raw_derivative = -(
                measurement - self._previous_measurement
            ) / dt

        self._previous_measurement = measurement

        alpha = self.config.derivative_filter_alpha
        self._filtered_derivative = (
            alpha * self._filtered_derivative
            + (1.0 - alpha) * raw_derivative
        )

        output = gain_scale * (
            self.config.kp * error
            + self.config.ki * self._integral
            + self.config.kd * self._filtered_derivative
        )

        return float(np.clip(
            output,
            -self.config.output_limit,
            self.config.output_limit,
        ))
