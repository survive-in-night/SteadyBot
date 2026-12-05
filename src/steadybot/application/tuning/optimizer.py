"""Small one-coordinate-at-a-time searches for revision 30.

The search varies physical LQI design scales, never a Cartesian product of
independent PID gains.  Each stage has exactly three local candidates.
"""

from dataclasses import replace


class SmallSearch:
    @staticmethod
    def choose(*,label,candidates,evaluate):
        best=None
        best_result=None

        print(f"\n--- {label} ---")

        for description,candidate in candidates:
            result=evaluate(candidate)
            reason=getattr(result,"reason","")
            suffix=(
                f" | {reason}"
                if (not result.feasible and reason)
                else ""
            )
            print(
                f"  {description:<48} "
                f"score={result.score:9.2f} "
                f"{'PASS' if result.feasible else 'FAIL'}"
                f"{suffix}"
            )

            if best_result is None:
                better=True
            elif result.feasible and not best_result.feasible:
                better=True
            elif result.feasible and best_result.feasible:
                # Simulation objectives are noisy proxies.  Do not move away
                # from the incumbent for a tiny numerical improvement which
                # usually corresponds to a more aggressive gain.  Require a
                # task-level improvement of at least three percent.
                required=max(0.50,0.03*best_result.score)
                better=result.score < best_result.score-required
            elif not result.feasible and not best_result.feasible:
                better=result.score < best_result.score
            else:
                better=False

            if better:
                best=candidate
                best_result=result

        return best,best_result


class FastCommissioningSearch:
    def __init__(self,*,full_search=False):
        self.full=bool(full_search)

    def attitude_candidates(self,current):
        values=(1.0,0.85,1.18)
        return [
            (
                f"LQI pitch scale multiplier={scale:.2f}",
                replace(
                    current,
                    motion=replace(
                        current.motion,
                        lqi=replace(
                            current.motion.lqi,
                            pitch_scale_rad=current.motion.lqi.pitch_scale_rad*scale,
                            folded_pitch_scale_rad=current.motion.lqi.folded_pitch_scale_rad*scale,
                        ),
                    ),
                ),
            )
            for scale in values
        ]

    def suspension_candidates(self,current):
        # Stiffness remains physically interpretable and fixed; tune damping
        # around it. "Soft" means low stiffness WITH adequate damping.
        scales=(1.0,0.82,1.22)
        out=[]
        for scale in scales:
            ts=current.leg.task_space
            candidate=replace(
                current,
                leg=replace(
                    current.leg,
                    task_space=replace(
                        ts,
                        x_damping_n_s_m=ts.x_damping_n_s_m*scale,
                        z_damping_n_s_m=ts.z_damping_n_s_m*scale,
                        joint_viscous_damping_nm_per_rad_s=(
                            ts.joint_viscous_damping_nm_per_rad_s*scale
                        ),
                    ),
                ),
            )
            out.append((f"Cartesian damping scale={scale:.2f}",candidate))
        return out

    def velocity_candidates(self,current):
        values=(1.0,0.85,1.18)
        return [
            (
                f"LQI velocity scale multiplier={scale:.2f}",
                replace(
                    current,
                    motion=replace(
                        current.motion,
                        lqi=replace(
                            current.motion.lqi,
                            velocity_scale_m_s=(
                                current.motion.lqi.velocity_scale_m_s*scale
                            ),
                        ),
                    ),
                ),
            )
            for scale in values
        ]

    def braking_candidates(self,current):
        values=(1.0,0.88,1.12)
        out=[]
        for scale in values:
            p=replace(
                current.motion.profile,
                max_decel_m_s2=current.motion.profile.max_decel_m_s2*scale,
            )
            out.append((
                f"deceleration multiplier={scale:.2f}",
                replace(
                    current,
                    motion=replace(current.motion,profile=p),
                ),
            ))
        return out

    def support_integral_candidates(self, current):
        values = (1.0, 0.82, 1.18)
        out = []
        for scale in values:
            b = current.leg.balance
            out.append((
                f"pitch-to-support integral scale={scale:.2f}",
                replace(
                    current,
                    leg=replace(
                        current.leg,
                        balance=replace(
                            b,
                            pitch_support_integral_gain_m_per_rad_s=(
                                b.pitch_support_integral_gain_m_per_rad_s*scale
                            ),
                        ),
                    ),
                ),
            ))
        return out



def scale_active_pid_terms(
    pid,
    *,
    kp_scale=1.0,
    ki_scale=1.0,
    kd_scale=1.0,
):
    """Scale only PID terms that are already enabled."""
    return replace(
        pid,
        kp=pid.kp*kp_scale if pid.kp != 0.0 else 0.0,
        ki=pid.ki*ki_scale if pid.ki != 0.0 else 0.0,
        kd=pid.kd*kd_scale if pid.kd != 0.0 else 0.0,
    )
