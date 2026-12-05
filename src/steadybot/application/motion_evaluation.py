"""Handler-neutral deterministic evaluation in reference C MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math

from steadybot.domain.motion import BehaviorRequest, MotionCommand
from steadybot.infrastructure.mujoco.plant import MujocoPerturbableRobotPlant
from steadybot.training.scenarios import ScenarioName, scenario


@dataclass(frozen=True)
class MotionEvaluationReport:
    handler: str
    scenario: str
    success: bool
    fall_count: int
    roll_rms_deg: float
    pitch_rms_deg: float
    roll_peak_deg: float
    pitch_peak_deg: float
    speed_rmse_m_s: float
    saturation_fraction: float
    final_skill: str
    safety_state: str

    def as_dict(self):
        return asdict(self)


def _command(name: ScenarioName, time_s: float) -> MotionCommand:
    if name is ScenarioName.STAND or name is ScenarioName.PUSH_RECOVERY:
        return MotionCommand(behavior=BehaviorRequest.STAND)
    if name is ScenarioName.START:
        return MotionCommand(behavior=BehaviorRequest.DRIVE,
                             vx_m_s=0.5 if time_s >= 1.0 else 0.0)
    if name is ScenarioName.BRAKE_TO_STAND:
        return MotionCommand(behavior=(BehaviorRequest.DRIVE if time_s < 4 else BehaviorRequest.STOP),
                             vx_m_s=0.5 if 1 <= time_s < 4 else 0.0)
    if name in (ScenarioName.EDGE_LANDING, ScenarioName.JUMP_DRIVE):
        return MotionCommand(
            behavior=BehaviorRequest.JUMP if 0.8 <= time_s < 0.84 else BehaviorRequest.DRIVE,
            vx_m_s=0.6,
        )
    if name is ScenarioName.SELF_RIGHTING:
        return MotionCommand(behavior=BehaviorRequest.GET_UP)
    if name is ScenarioName.VELOCITY_TRACKING:
        speed = 0.5 if time_s < 4 else (-0.35 if time_s < 8 else 0.0)
        return MotionCommand(behavior=BehaviorRequest.DRIVE, vx_m_s=speed,
                             yaw_rate_rad_s=0.4 if 2 < time_s < 6 else 0.0)
    return MotionCommand(behavior=BehaviorRequest.DRIVE, vx_m_s=0.55)


def evaluate_motion_handler(*, handler, model_xml, scenario_name: str) -> MotionEvaluationReport:
    spec = scenario(scenario_name)
    name = spec.name
    plant = MujocoPerturbableRobotPlant(model_xml)
    if name is ScenarioName.SELF_RIGHTING:
        plant.set_base_pitch(math.radians(90.0))
    handler.reset()
    roll_sq = pitch_sq = speed_error_sq = 0.0
    roll_peak = pitch_peak = 0.0
    saturation = falls = samples = 0
    last = None
    for _ in range(int(round(spec.duration_s/plant.timestep_s))):
        state = plant.read_state()
        command = _command(name, state.time_s)
        result = handler.update(command=command, state=state.runtime,
                                dt=plant.timestep_s)
        plant.apply_actuators(result.to_legacy_actuator_command())
        plant.step()
        t = result.telemetry
        roll_sq += t.roll_rad*t.roll_rad
        pitch_sq += t.pitch_rad*t.pitch_rad
        roll_peak = max(roll_peak, abs(t.roll_rad))
        pitch_peak = max(pitch_peak, abs(t.pitch_rad))
        speed_error_sq += (t.measured_vx_m_s-command.vx_m_s)**2
        saturation += int(any(
            abs(value) >= spec_.effort_limit_nm-1e-5
            for spec_, value in zip(handler.morphology.actuators, result.efforts_nm.values())
            if spec_.active and spec_.effort_limit_nm > 0
        )) if hasattr(handler, "morphology") else 0
        falls += int(max(abs(t.roll_rad), abs(t.pitch_rad)) > math.radians(80))
        samples += 1
        last = t
    n = max(samples, 1)
    success = bool(last and not last.safety_state.startswith(("inference", "invalid"))
                   and pitch_peak < math.radians(85))
    return MotionEvaluationReport(
        handler=last.handler if last else "unknown", scenario=name.value,
        success=success, fall_count=falls,
        roll_rms_deg=math.degrees(math.sqrt(roll_sq/n)),
        pitch_rms_deg=math.degrees(math.sqrt(pitch_sq/n)),
        roll_peak_deg=math.degrees(roll_peak), pitch_peak_deg=math.degrees(pitch_peak),
        speed_rmse_m_s=math.sqrt(speed_error_sq/n),
        saturation_fraction=saturation/n,
        final_skill=last.active_skill if last else "unknown",
        safety_state=last.safety_state if last else "missing",
    )
