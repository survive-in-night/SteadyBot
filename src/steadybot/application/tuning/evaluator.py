"""Task-aware hybrid-contact evaluator for revision 28.

Runtime control never receives MuJoCo ground-truth velocity.  The evaluator may
use it offline to reject a bad observer.

Support/rolling constraints are only meaningful on the ground.  A jump ramp
contains a real AIRBORNE interval, so v28 evaluates ground support errors only
when ground authority is high and separately verifies the contact-phase cycle.
"""

from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    feasible: bool
    hard_failure: bool
    reason: str

    max_abs_pitch_rad: float
    rms_pitch_rad: float
    drive_speed_error_rms_m_s: float
    drive_response_ratio: float
    final_abs_speed_m_s: float

    max_support_error_m: float
    max_vertical_error_m: float
    max_observer_error_m_s: float
    max_ground_observer_error_m_s: float
    min_encoder_confidence: float

    max_abs_hip_rad: float
    max_abs_knee_rad: float
    wheel_saturation_fraction: float

    airborne_seen: bool
    landing_seen: bool
    stopping_distance_m: float
    rebound_speed_m_s: float
    hold_drift_m: float
    rms_wheel_torque_nm: float
    rms_wheel_torque_rate_nm_s: float
    mean_abs_leg_power_w: float
    stop_approach_valid: bool


class SimulationEvaluator:
    def __init__(self, plant_factory):
        self._plant_factory=plant_factory

    def evaluate(
        self,
        *,
        controller,
        command_at,
        duration_s,
        initial_pitch_rad=0.0,
        require_drive=False,
        require_stop=False,
        require_support=False,
        require_observer=False,
        require_flight_cycle=False,
    ):
        plant=self._plant_factory()

        if initial_pitch_rad != 0.0:
            plant.set_base_pitch(initial_pitch_rad)

        n=0
        pitch_sq=0.0
        score_sum=0.0
        max_pitch=0.0

        max_support=0.0
        max_vertical=0.0
        max_observer=0.0
        max_ground_observer=0.0
        min_conf=1.0

        max_hip=0.0
        max_knee=0.0
        wheel_sat=0

        drive_err_sq=0.0
        drive_n=0
        cmd_abs=0.0
        speed_abs=0.0
        final_speed=0.0
        peak_drive=0.0

        airborne_seen=False
        landing_seen=False

        hard=""
        previous_command=0.0
        previous_common=0.0
        torque_sq=0.0
        torque_rate_sq=0.0
        leg_power_sum=0.0
        stop_active=False
        stop_sign=1.0
        stop_start_x=0.0
        stop_distance=0.0
        rebound=0.0
        stop_approach_valid=not require_stop
        zero_command_positions=[]

        for _ in range(int(duration_s/plant.timestep_s)):
            state=plant.read_state()
            command=command_at(state.time_s)

            actuator,debug=controller.update(
                command=command,
                state=state.runtime,
                dt=plant.timestep_s,
            )
            plant.apply_actuators(actuator)
            plant.step()

            pitch=abs(float(debug.measured_pitch_rad))
            speed=float(debug.measured_forward_speed_m_s)
            # Offline-only simulation truth for observer validation.
            q=state.imu.orientation_wxyz
            w,xq,yq,zq=[float(value) for value in q]
            yaw=math.atan2(
                2.0*(w*zq+xq*yq),
                1.0-2.0*(yq*yq+zq*zq),
            )
            truth_speed=(
                float(state.base_motion.linear_velocity_world_m_s[0])*math.cos(yaw)
                + float(state.base_motion.linear_velocity_world_m_s[1])*math.sin(yaw)
            )
            observer_error=abs(
                float(debug.measured_forward_speed_m_s)-truth_speed
            )
            support_error=abs(float(debug.axle_shift_tracking_error_m))
            vertical_error=abs(float(debug.leg_z_error_m))
            ground=float(debug.ground_control_blend)

            hip=max(
                abs(float(debug.measured_left_hip_rad)),
                abs(float(debug.measured_right_hip_rad)),
            )
            knee=max(
                abs(float(debug.measured_left_knee_rad)),
                abs(float(debug.measured_right_knee_rad)),
            )

            max_pitch=max(max_pitch,pitch)
            max_observer=max(max_observer,observer_error)
            min_conf=min(min_conf,float(debug.observer_encoder_confidence))
            max_hip=max(max_hip,hip)
            max_knee=max(max_knee,knee)
            final_speed=abs(speed)

            if debug.contact_phase == "AIRBORNE":
                airborne_seen=True
            elif debug.contact_phase == "LANDING":
                landing_seen=True

            # Ground-only quantities. During flight the support point has no
            # ground reaction meaning; during landing large compression is a
            # suspension event, not an automatic tuning failure.
            if ground > 0.75:
                max_support=max(max_support,support_error)
                max_vertical=max(max_vertical,vertical_error)
                max_ground_observer=max(max_ground_observer,observer_error)

            cmd=float(command.forward_speed_m_s)
            x_world=float(state.base_motion.position_world_m[0])
            if abs(previous_command)>=0.12 and abs(cmd)<0.01:
                stop_active=True
                stop_sign=1.0 if truth_speed>=0.0 else -1.0
                stop_start_x=x_world
                stop_distance=0.0
                rebound=0.0
                stop_approach_valid=(
                    truth_speed*previous_command>0.0
                    and abs(truth_speed)>=0.70*abs(previous_command)
                )
                zero_command_positions=[]
            elif abs(cmd)>=0.12:
                stop_active=False
                zero_command_positions=[]
            if stop_active:
                stop_distance=max(
                    stop_distance,
                    stop_sign*(x_world-stop_start_x),
                )
                rebound=max(rebound,max(0.0,-stop_sign*truth_speed))
                zero_command_positions.append((float(state.time_s),x_world))
            if abs(cmd)>=0.12:
                peak_drive=max(peak_drive,abs(speed))
                if abs(debug.base_velocity_reference_m_s)>=0.45*abs(cmd):
                    e=cmd-speed
                    drive_err_sq+=e*e
                    drive_n+=1
                    cmd_abs+=abs(cmd)
                    speed_abs+=abs(speed)

            if state.time_s>=0.05:
                # Ground support errors fade naturally when contact disappears.
                score_sum+=(
                    190.0*pitch*pitch
                    + 18.0*float(debug.measured_pitch_rate_rad_s)**2
                    + 18.0*float(debug.velocity_error_m_s)**2
                    + ground*8000.0*support_error*support_error
                    + ground*5000.0*vertical_error*vertical_error
                    + 6.0*observer_error*observer_error
                )
                pitch_sq+=pitch*pitch
                wheel_sat+=int(debug.wheel_saturated)
                common=float(debug.common_wheel_torque_nm)
                torque_sq+=common*common
                torque_rate=(common-previous_common)/max(plant.timestep_s,1e-9)
                torque_rate_sq+=torque_rate*torque_rate
                leg_power_sum+=(
                    abs(float(debug.left_hip_torque_nm)*state.left.hip.velocity_rad_s)
                    +abs(float(debug.left_knee_torque_nm)*state.left.knee.velocity_rad_s)
                    +abs(float(debug.right_hip_torque_nm)*state.right.hip.velocity_rad_s)
                    +abs(float(debug.right_knee_torque_nm)*state.right.knee.velocity_rad_s)
                )
                previous_common=common
                n+=1

            # Mechanical safety is always active, including landing.
            if pitch > math.radians(45.0):
                hard="fell (>45deg pitch)"
                break
            if hip > math.radians(21.5):
                hard="HIP exceeded 21.5deg commissioning guard"
                break
            if knee > math.radians(27.5):
                hard="KNEE exceeded 27.5deg commissioning guard"
                break
            if abs(speed) > 3.0:
                hard="estimated runaway speed (>3.0m/s)"
                break

            # These are only constraints when that physical model is valid.
            if require_support and ground > 0.75 and support_error > 0.030:
                hard="ground support error exceeded 30mm"
                break
            if require_observer and ground > 0.75 and observer_error > 1.20:
                hard="ground observer divergence exceeded 1.2m/s"
                break

            previous_command=cmd

        N=max(1,n)
        drive_N=max(1,drive_n)
        drive_rms=math.sqrt(drive_err_sq/drive_N)
        response_ratio=(
            speed_abs/max(cmd_abs,1e-9)
            if drive_n else 0.0
        )
        sat=wheel_sat/N
        rms_torque=math.sqrt(torque_sq/N)
        rms_torque_rate=math.sqrt(torque_rate_sq/N)
        mean_leg_power=leg_power_sum/N
        recent_positions=[
            x for t,x in zero_command_positions
            if zero_command_positions and t>=zero_command_positions[-1][0]-2.0
        ]
        hold_drift=(
            abs(recent_positions[-1]-recent_positions[0])
            if len(recent_positions)>1 else 0.0
        )

        score=(
            score_sum/N
            + 250.0*max_pitch*max_pitch
            + 180.0*drive_rms*drive_rms
            + 5000.0*max_support*max_support
            + 2500.0*max_vertical*max_vertical
            + 15.0*max_ground_observer*max_ground_observer
            + 180.0*sat*sat
            + 12.0*(stop_distance/0.25)**2
            + 10.0*(rebound/0.03)**2
            + 8.0*(hold_drift/0.02)**2
            + 4.0*(rms_torque/0.40)**2
            + 2.0*(rms_torque_rate/12.0)**2
            + 3.0*(mean_leg_power/0.25)**2
        )

        failures=[]
        if hard:
            failures.append(hard)

        if max_pitch >= math.radians(12.0):
            failures.append("max pitch >=12deg")

        if require_support:
            if max_support >= 0.014:
                failures.append(
                    f"ground support error {1000*max_support:.1f}mm >=14mm"
                )
            if max_vertical >= 0.018:
                failures.append(
                    f"ground vertical error {1000*max_vertical:.1f}mm >=18mm"
                )

        if require_observer and max_ground_observer >= 0.45:
            failures.append(
                f"ground observer error {max_ground_observer:.2f}m/s >=0.45"
            )

        if require_drive:
            if drive_n == 0:
                failures.append("no drive evaluation window")
            elif response_ratio < 0.55:
                failures.append(
                    f"drive response ratio {response_ratio:.2f} <0.55"
                )
            if drive_rms > 0.34:
                failures.append(
                    f"drive RMS {drive_rms:.3f}m/s >0.34"
                )

        if require_stop:
            if not stop_approach_valid:
                failures.append("stop invalid: approach <70% command or wrong sign")
            if final_speed >= 0.070:
                failures.append(
                    f"final speed {final_speed:.3f}m/s >=0.070"
                )

        if require_flight_cycle:
            if not airborne_seen:
                failures.append("jump validation never detected AIRBORNE phase")
            if airborne_seen and not landing_seen:
                failures.append("AIRBORNE detected but LANDING phase was never detected")

        if sat >= 0.65:
            failures.append("wheel saturation >=65%")

        if failures:
            score += 100000.0 + 5000.0*len(failures)

        return EvaluationResult(
            score=float(score),
            feasible=not failures,
            hard_failure=bool(hard),
            reason=", ".join(failures),
            max_abs_pitch_rad=float(max_pitch),
            rms_pitch_rad=float(math.sqrt(pitch_sq/N)),
            drive_speed_error_rms_m_s=float(drive_rms),
            drive_response_ratio=float(response_ratio),
            final_abs_speed_m_s=float(final_speed),
            max_support_error_m=float(max_support),
            max_vertical_error_m=float(max_vertical),
            max_observer_error_m_s=float(max_observer),
            max_ground_observer_error_m_s=float(max_ground_observer),
            min_encoder_confidence=float(min_conf),
            max_abs_hip_rad=float(max_hip),
            max_abs_knee_rad=float(max_knee),
            wheel_saturation_fraction=float(sat),
            airborne_seen=bool(airborne_seen),
            landing_seen=bool(landing_seen),
            stopping_distance_m=float(stop_distance),
            rebound_speed_m_s=float(rebound),
            hold_drift_m=float(hold_drift),
            rms_wheel_torque_nm=float(rms_torque),
            rms_wheel_torque_rate_nm_s=float(rms_torque_rate),
            mean_abs_leg_power_w=float(mean_leg_power),
            stop_approach_valid=bool(stop_approach_valid),
        )
