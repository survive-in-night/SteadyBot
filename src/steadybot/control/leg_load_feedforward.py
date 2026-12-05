"""Contact-aware HIP/Knee load feed-forward for revision 28.

The derivation uses only rigid-body statics and is transferable to hardware.
For each side, the wheel-ground reaction is approximated as

    Fx = m * a_x / 2
    Fz = m * g   / 2

The corresponding joint load is -J^T F.  We then add the gravity torque of the
upper link, lower link and wheel module themselves.

At the nominal reversed-knee V pose of this project the analytic zero-accel
prediction is approximately:

    HIP  +0.045 Nm
    Knee +0.462 Nm

which is exactly the order of the persistent PD torques visible in the v22
telemetry.  That is why v22 held several degrees of knee error even while
standing still: the P error was being used as a spring to support the chassis.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from steadybot.control.orientation import quaternion_wxyz_to_rpy

@dataclass(frozen=True)
class LegFeedforwardTorque:
    hip_nm: float
    knee_nm: float

class LegLoadFeedforward:
    def __init__(self, leg_config):
        self.c=leg_config.load_compensation
        b=leg_config.balance
        self.l1=float(b.upper_link_length_m); self.l2=float(b.lower_link_length_m)
        self.nom1=float(b.upper_nominal_angle_rad); self.nomd=float(b.knee_nominal_relative_angle_rad)

    def one_side(self, *, hip_rad, knee_rad, body_pitch_rad, longitudinal_accel_m_s2, contact_scale=1.0):
        c=self.c
        th1=float(body_pitch_rad)+self.nom1+float(hip_rad)
        th2=th1+self.nomd+float(knee_rad)

        # Wheel contact Jacobian in world X/Z.
        jx=np.array([
            -self.l1*math.cos(th1)-self.l2*math.cos(th2),
            -self.l2*math.cos(th2),
        ])
        jz=np.array([
            self.l1*math.sin(th1)+self.l2*math.sin(th2),
            self.l2*math.sin(th2),
        ])

        contact_scale=float(np.clip(contact_scale,0.0,1.0))
        fx=(0.5*c.total_robot_mass_kg*float(longitudinal_accel_m_s2)
            *c.longitudinal_load_scale*contact_scale)
        fz=(0.5*c.total_robot_mass_kg*c.gravity_m_s2
            *c.contact_load_scale*contact_scale)
        tau_contact=-(jx*fx+jz*fz)

        mu=c.upper_link_mass_kg; ml=c.lower_link_mass_kg; mw=c.wheel_module_mass_kg; g=c.gravity_m_s2
        # These terms are a fixed/support-base gravity compensation model.
        # In ballistic free flight the floating base accelerates with gravity,
        # so applying fixed-base gravity compensation would create artificial
        # internal joint torques.  Fade it with support confidence as well.
        tau_g_hip=g*(
            mu*(self.l1/2)*math.sin(th1)
            + ml*(self.l1*math.sin(th1)+(self.l2/2)*math.sin(th2))
            + mw*(self.l1*math.sin(th1)+self.l2*math.sin(th2))
        )*c.segment_gravity_scale*contact_scale
        tau_g_knee=g*(
            ml*(self.l2/2)*math.sin(th2)
            + mw*self.l2*math.sin(th2)
        )*c.segment_gravity_scale*contact_scale

        tau=tau_contact+np.array([tau_g_hip,tau_g_knee])
        lim=max(0.0,c.feedforward_torque_limit_nm)
        tau=np.clip(tau,-lim,+lim)
        return LegFeedforwardTorque(float(tau[0]),float(tau[1]))
