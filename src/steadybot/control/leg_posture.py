"""Constrained, jerk-limited HIP posture generation for controller v30."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PostureTarget:
    requested_hip_rad: float
    profiled_hip_rad: float
    feasible_hip_rad: float
    auto_knee_rad: float
    target_x_m: float
    target_z_m: float
    limited: bool
    limited_reason: str


class ConstrainedLegPosture:
    """Preserves support X first, then HIP, then the operator's Knee bias."""

    def __init__(self, leg_config, kinematics):
        self.c = leg_config
        self.kin = kinematics
        self.reset()

    def reset(self):
        self._hip = 0.0
        self._hip_rate = 0.0
        self._knee = 0.0
        self._feasible_hip = 0.0

    def _profile(self, requested, dt):
        c = self.c.task_space
        requested = float(np.clip(
            requested, c.hip_soft_min_rad, c.hip_soft_max_rad,
        ))
        dt = max(float(dt), 0.0)
        if dt <= 0.0:
            return self._hip
        error = requested-self._hip
        desired_rate = float(np.clip(
            error/dt, -c.hip_reference_speed_rad_s, c.hip_reference_speed_rad_s,
        ))
        max_dv = c.hip_reference_accel_rad_s2*dt
        self._hip_rate += float(np.clip(desired_rate-self._hip_rate, -max_dv, max_dv))
        step = self._hip_rate*dt
        if error == 0.0 or step*error <= 0.0 or abs(step) >= abs(error):
            self._hip = requested
            self._hip_rate = 0.0
        else:
            self._hip += step
        self._hip = float(np.clip(
            self._hip, c.hip_soft_min_rad, c.hip_soft_max_rad,
        ))
        return self._hip

    def _best_knee(self, hip, target_x, knee_bias):
        c = self.c.task_space
        candidates = [q for q in self.kin.knee_solutions_for_x(
            hip_rad=hip, target_x_m=target_x,
        ) if c.knee_soft_min_rad <= q <= c.knee_soft_max_rad]
        if not candidates:
            return None
        # Continuity dominates the deliberately soft operator Knee bias.
        return min(candidates, key=lambda q: (
            abs(q-self._knee) + c.knee_bias_weight*abs(q-knee_bias),
            abs(q-knee_bias),
        ))

    def update(self, *, requested_hip_rad, knee_bias_rad, support_shift_m, dt,
               dynamic_hip_max_rad=None):
        c = self.c.task_space
        dynamic_max = c.hip_soft_max_rad if dynamic_hip_max_rad is None else float(dynamic_hip_max_rad)
        profile_request = min(float(requested_hip_rad), dynamic_max)
        profiled = self._profile(profile_request, dt)
        target_x = self.kin.neutral_x_m + float(support_shift_m)
        knee_bias = float(np.clip(
            knee_bias_rad, c.knee_soft_min_rad, c.knee_soft_max_rad,
        ))
        feasible = profiled
        knee = self._best_knee(feasible, target_x, knee_bias)
        reason = (
            "dynamic_body_priority"
            if profile_request < float(requested_hip_rad)-math.radians(0.02)
            else ""
        )

        if knee is None:
            # Find the nearest feasible point between the last feasible HIP
            # (normally neutral on startup) and the profiled request.
            profiled_for_search = feasible
            anchor = float(np.clip(
                self._feasible_hip if self._best_knee(self._feasible_hip, target_x, knee_bias) is not None else 0.0,
                c.hip_soft_min_rad, c.hip_soft_max_rad,
            ))
            anchor_knee = self._best_knee(anchor, target_x, knee_bias)
            if anchor_knee is None:
                # General fallback for extreme support targets: a bounded 1-D
                # feasibility scan, never a gain/tuning grid.
                feasible_pairs = []
                for h in np.linspace(c.hip_soft_min_rad, c.hip_soft_max_rad, 181):
                    q = self._best_knee(float(h), target_x, knee_bias)
                    if q is not None:
                        feasible_pairs.append((float(h), q))
                if not feasible_pairs:
                    raise ValueError("support target is outside the leg workspace")
                feasible, knee = min(feasible_pairs, key=lambda pair: abs(pair[0]-profiled))
            else:
                lo, hi = anchor, profiled_for_search
                best_h, best_knee = anchor, anchor_knee
                for _ in range(28):
                    mid = 0.5*(lo+hi)
                    candidate = self._best_knee(mid, target_x, knee_bias)
                    if candidate is None:
                        hi = mid
                    else:
                        lo, best_h, best_knee = mid, mid, candidate
                feasible, knee = best_h, best_knee
            reason = "support_workspace"

        self._knee = float(knee)
        self._feasible_hip = float(feasible)
        _, target_z = self.kin.forward(feasible, self._knee)
        limited = abs(feasible-float(requested_hip_rad)) > math.radians(0.02)
        return PostureTarget(
            requested_hip_rad=float(requested_hip_rad),
            profiled_hip_rad=float(profiled),
            feasible_hip_rad=float(feasible),
            auto_knee_rad=self._knee,
            target_x_m=float(target_x),
            target_z_m=float(target_z),
            limited=limited,
            limited_reason=reason if limited else "",
        )
