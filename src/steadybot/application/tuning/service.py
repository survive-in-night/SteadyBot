"""Five-coordinate revision-30 local commissioning with mandatory feasibility."""

from dataclasses import replace
import math

from steadybot.application.tuning.optimizer import SmallSearch
from steadybot.application.tuning.scenarios import (
    zero_command,
    support_reversal_command,
    drive_tracking_command,
    brake_hold_command,
    ramp_command,
    ramp_fast_command,
)
from steadybot.control.robot_controller import CompositeRobotController


class AutoTuneService:
    def __init__(self,*,evaluator,search,full_search=False):
        self.evaluator=evaluator
        self.search=search
        self.full=bool(full_search)

    @staticmethod
    def _controller(c):
        return CompositeRobotController(c)

    @staticmethod
    def _require_stage(label,result):
        if result.feasible:
            return
        raise RuntimeError(
            f"{label}: every candidate failed. Best candidate reason: "
            f"{result.reason or 'unspecified failure'}"
        )

    def _attitude(self,c):
        results=[
            self.evaluator.evaluate(
                controller=self._controller(c),
                command_at=zero_command,
                duration_s=2.6,
                initial_pitch_rad=math.radians(d),
            )
            for d in (+2.5,-2.5)
        ]
        # If one disturbance fails, the stage fails.
        worst=max(results,key=lambda r:r.score)
        if all(r.feasible for r in results):
            return worst
        failed=[r for r in results if not r.feasible]
        return max(failed,key=lambda r:r.score)

    def _suspension(self,c):
        return self.evaluator.evaluate(
            controller=self._controller(c),
            command_at=support_reversal_command,
            duration_s=7.6,
            require_drive=True,
            require_stop=True,
            require_support=True,
            require_observer=True,
        )

    def _velocity(self,c):
        return self.evaluator.evaluate(
            controller=self._controller(c),
            command_at=drive_tracking_command,
            duration_s=5.6,
            require_drive=True,
            require_support=True,
            require_observer=True,
        )

    def _brake(self,c):
        return self.evaluator.evaluate(
            controller=self._controller(c),
            command_at=brake_hold_command,
            duration_s=8.0,
            require_drive=True,
            require_stop=True,
            require_support=True,
            require_observer=True,
        )

    def tune(self,start):
        current=start

        print("\nSTAGE 1/5 wheel attitude")
        current,result=SmallSearch.choose(
            label="moderate wheel attitude",
            candidates=self.search.attitude_candidates(current),
            evaluate=self._attitude,
        )
        self._require_stage("STAGE 1 wheel attitude",result)

        print("\nSTAGE 2/5 Cartesian suspension reversal")
        current,result=SmallSearch.choose(
            label="leg damping on +v -> lower +v -> stop -> reverse",
            candidates=self.search.suspension_candidates(current),
            evaluate=self._suspension,
        )
        self._require_stage("STAGE 2 Cartesian suspension",result)

        print("\nSTAGE 3/5 velocity / traction")
        current,result=SmallSearch.choose(
            label="drive tracking",
            candidates=self.search.velocity_candidates(current),
            evaluate=self._velocity,
        )
        self._require_stage("STAGE 3 velocity/traction",result)

        print("\nSTAGE 4/5 braking envelope")
        current,result=SmallSearch.choose(
            label="brake and hold",
            candidates=self.search.braking_candidates(current),
            evaluate=self._brake,
        )
        self._require_stage("STAGE 4 braking",result)

        print("\nSTAGE 5/5 upright support trim")
        current,result=SmallSearch.choose(
            label="slow IMU pitch-to-support integral",
            candidates=self.search.support_integral_candidates(current),
            evaluate=self._attitude,
        )
        self._require_stage("STAGE 5 upright support trim",result)

        return replace(
            current,
            profile_name="posture-lqi-commissioned-v30",
        )

    def validate(self,c):
        results=[
            self._attitude(c),
            self._suspension(c),
            self._brake(c),
        ]
        return all(r.feasible for r in results),results

    def validate_ramp_nonblocking(self,c):
        """Diagnostic only: ground release is not gated by the trampoline."""
        results=[
            self.evaluator.evaluate(
                controller=self._controller(c),
                command_at=ramp_command,
                duration_s=8.5,
                require_drive=True,
                require_support=True,
                require_observer=True,
                require_flight_cycle=True,
            ),
        ]

        if self.full:
            results.append(
                self.evaluator.evaluate(
                    controller=self._controller(c),
                    command_at=ramp_fast_command,
                    duration_s=7.5,
                    require_drive=True,
                    require_support=True,
                    require_observer=True,
                    require_flight_cycle=True,
                )
            )

        return all(r.feasible for r in results),results
