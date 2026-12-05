"""Compact revision-28 diagnostics: phase + observer + suspension."""

import math


class ConsoleTelemetrySink:
    def __init__(self,minimum_period_s=0.15):
        self.p=minimum_period_s
        self.last=float("-inf")
        self.last_seen=None
        self.ep=0

    def publish(self,*,state,command,debug):
        if self.last_seen is not None and state.time_s < self.last_seen-1e-9:
            self.ep+=1
            self.last=float("-inf")
            print(f"--- reset episode {self.ep} ---")

        self.last_seen=state.time_s
        if state.time_s-self.last < self.p:
            return
        self.last=state.time_s

        mode=(
            "BRAKE"
            if debug.braking_active
            else ("HOLD" if debug.hold_active else "DRIVE")
        )

        print(
            f"ep={self.ep} t={state.time_s:6.2f}s | "
            f"{mode}/{debug.contact_phase} "
            f"contact={debug.contact_confidence:.2f} "
            f"gblend={debug.ground_control_blend:.2f} | "
            f"pitch={math.degrees(debug.measured_pitch_rad):+5.2f}° "
            f"Tatt={debug.attitude_wheel_torque_nm:+.3f} | "
            f"v={debug.measured_forward_speed_m_s:+.3f} "
            f"raw={debug.raw_encoder_forward_speed_m_s:+.3f} "
            f"enc={debug.observer_encoder_confidence:.2f} "
            f"innov={debug.observer_innovation_m_s:+.2f} "
            f"aIMU={debug.observer_imu_forward_accel_filtered_m_s2:+.2f} | "
            f"v*={debug.effective_velocity_reference_m_s:+.3f} "
            f"a={debug.desired_longitudinal_accel_m_s2:+.2f} "
            f"ready={debug.support_readiness:.2f} | "
            f"x*={1000*debug.leg_total_axle_shift_m:+.1f} "
            f"x={1000*debug.measured_axle_shift_m:+.1f}mm "
            f"ex={1000*debug.leg_x_error_m:+.1f}mm "
            f"ez={1000*debug.leg_z_error_m:+.1f}mm "
            f"ext={1000*debug.mean_leg_extension_m:.1f}mm | "
            f"qH/K={math.degrees(debug.measured_left_hip_rad):+4.1f}/"
            f"{math.degrees(debug.measured_left_knee_rad):+4.1f}° "
            f"Tleg={debug.left_hip_torque_nm:+.2f}/"
            f"{debug.left_knee_torque_nm:+.2f}Nm"
        )

    def close(self):
        pass
