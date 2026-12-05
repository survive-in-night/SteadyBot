"""Small local LQI/task-space commissioning entrypoint for v30."""

import argparse
import math

from steadybot.analysis.balance_geometry import StaticBalanceGeometryAnalyzer
from steadybot.analysis.physics_audit import audit_physics
from steadybot.application.tuning.evaluator import SimulationEvaluator
from steadybot.application.validation import HeadlessValidation
from steadybot.application.tuning.optimizer import FastCommissioningSearch
from steadybot.application.tuning.service import AutoTuneService
from steadybot.entrypoints.paths import (
    FAILED_TUNING_CONFIG,
    MODEL_XML,
    SOFT_CONFIG,
    TUNED_CONFIG,
)
from steadybot.entrypoints.runtime_config import with_balance_geometry
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)
from steadybot.infrastructure.mujoco.plant import MujocoPerturbableRobotPlant


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Use slightly denser LOCAL searches and add one long ramp "
            "validation. No giant Cartesian-product grid."
        ),
    )
    args=parser.parse_args()

    repo=JsonControllerConfigRepository()
    start=repo.load(SOFT_CONFIG)

    physics=audit_physics(MODEL_XML,start)
    print(physics.format())
    if not physics.passed:
        raise SystemExit("Physics/sign audit failed; tuning is forbidden")

    geometry=StaticBalanceGeometryAnalyzer(
        MODEL_XML
    ).analyze()
    start=with_balance_geometry(
        start,
        geometry,
    )

    evaluator=SimulationEvaluator(
        plant_factory=lambda:
            MujocoPerturbableRobotPlant(
                MODEL_XML
            )
    )

    service=AutoTuneService(
        evaluator=evaluator,
        search=FastCommissioningSearch(
            full_search=args.full
        ),
        full_search=args.full,
    )

    print(
        "\n=== SteadyBot commissioning v30 ===\n"
        f"mode: {'FULL-LOCAL' if args.full else 'FAST'}\n\n"
        "Structural changes:\n"
        "  - analytical wheeled-pendulum LQI from SI model parameters\n"
        "  - upright pitch reference is always zero\n"
        "  - three candidates per coordinate; no Cartesian gain grid\n"
        "  - explicit GROUND -> AIRBORNE -> LANDING phase estimator\n"
        "  - IMU acceleration predicts velocity in flight\n"
        "  - wheel odometry is contact-gated\n"
        "  - longitudinal traction/load feed-forward = 0 in flight\n"
        "  - landing restores ground control gradually with extra Z damping\n"
        "  - every tuning stage must PASS or commissioning aborts\n"
        "  - full validation includes a 0.90 m/s jump-ramp run\n"
    )

    try:
        tuned=service.tune(start)
    except RuntimeError as error:
        print(
            "\nCOMMISSIONING ABORTED:\n"
            f"  {error}\n\n"
            "No tuned v30 config was written because a prerequisite "
            "stage had no physically acceptable candidate."
        )
        raise SystemExit(2) from None

    valid,results=service.validate(tuned)
    ramp_valid,ramp_results=service.validate_ramp_nonblocking(tuned)
    ground_validation=HeadlessValidation(model_xml=MODEL_XML,config=tuned)
    physical_results=(
        ground_validation.geometry_suite(),
        *ground_validation.hip_suite(),
        *ground_validation.drive_hip_suite(),
        *ground_validation.stop_suite(),
        *ground_validation.slope_suite(),
        *ground_validation.fall_suite(),
    )
    valid=valid and all(result.passed for result in physical_results)
    if not ramp_valid:
        print("\nNON-BLOCKING ramp diagnostic failed; ground release may still pass:")
        for result in ramp_results:
            if not result.feasible:
                print(f"  {result.reason}")

    if valid:
        repo.save(TUNED_CONFIG,tuned)
        print(
            "\nVALIDATED v30 config saved:\n"
            f"    {TUNED_CONFIG}"
        )
        return

    repo.save(FAILED_TUNING_CONFIG,tuned)

    print(
        "\nv30 commissioning finished, "
        "but strict validation failed:"
    )

    for i,r in enumerate(results,start=1):
        if r.feasible:
            continue
        print(
            f"  scenario {i}: {r.reason}\n"
            f"    maxPitch={math.degrees(r.max_abs_pitch_rad):.1f}deg "
            f"supportErr={1000*r.max_support_error_m:.1f}mm "
            f"zErr={1000*r.max_vertical_error_m:.1f}mm "
            f"observerErr={r.max_observer_error_m_s:.2f}m/s "
            f"finalV={r.final_abs_speed_m_s:.3f}m/s"
        )

    for result in physical_results:
        if not result.passed:
            print(f"  {getattr(result, 'label', 'geometry')}: {result.reason}")

    print(
        "\nBest candidate saved only for inspection:\n"
        f"    {FAILED_TUNING_CONFIG}"
    )
    raise SystemExit(2)


if __name__=="__main__":
    main()
