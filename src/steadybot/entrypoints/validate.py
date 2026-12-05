"""Command-line deterministic validation for SteadyBot controller v30."""

import argparse
import math

from steadybot.application.validation import HeadlessValidation
from steadybot.entrypoints.paths import MODEL_XML, SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


def _number(value):
    return "--" if not math.isfinite(value) else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SOFT_CONFIG))
    parser.add_argument("--suite", choices=("geometry", "hip", "stop", "slope", "fall", "all"), default="all")
    args = parser.parse_args()
    config = JsonControllerConfigRepository().load(args.config)
    validation = HeadlessValidation(model_xml=MODEL_XML, config=config)
    passed = True
    if args.suite in ("geometry", "all"):
        m = validation.geometry_suite()
        passed &= m.passed
        print("\nGeometry suite")
        print(f"track={m.track_width_m:.3f}m clearance={1000*m.lateral_clearance_m:.1f}mm "
              f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
    if args.suite in ("hip", "all"):
        print("\nHIP posture suite")
        for m in validation.hip_suite():
            passed &= m.passed
            print(f"{m.label:12} request={math.degrees(m.requested_hip_rad):+5.1f}deg "
                  f"actual={math.degrees(m.actual_hip_rad):+5.1f}deg "
                  f"knee={math.degrees(m.automatic_knee_rad):+5.1f}deg "
                  f"steady/transient={math.degrees(m.steady_pitch_rad):.2f}/"
                  f"{math.degrees(m.transient_pitch_rad):.2f}deg "
                  f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
        for m in validation.drive_hip_suite():
            passed &= m.passed
            print(f"{m.label:24} pitch={math.degrees(m.max_pitch_rad):.2f}deg "
                  f"final={m.final_speed_m_s:.3f} drift={m.hold_drift_m:.3f} "
                  f"limited={m.posture_limited} "
                  f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
    if args.suite in ("stop", "all"):
        print("\nSTOP suite")
        print("scenario                    preV   time   dist  final rebound pitch drift  sat result")
        for m in validation.stop_suite():
            passed &= m.passed
            print(f"{m.label:27} {m.pre_stop_speed_m_s:+.3f} {_number(m.stopping_time_s):>6} "
                  f"{_number(m.stopping_distance_m):>6} {m.sustained_final_speed_m_s:.3f} "
                  f"{m.rebound_speed_m_s:.3f} {math.degrees(m.max_pitch_rad):4.1f} "
                  f"{m.hold_drift_m:.3f} {100*m.wheel_saturation_fraction:4.1f}% "
                  f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
    if args.suite in ("slope", "all"):
        print("\nSlope suite")
        for m in validation.slope_suite():
            passed &= m.passed
            print(f"{m.label:27} start={m.speed_at_2p5_s_m_s:+.3f} "
                  f"final={m.final_hold_speed_m_s:.3f} drift={m.hold_drift_m:.3f} "
                  f"pitch={math.degrees(m.max_pitch_rad):.1f}deg "
                  f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
    if args.suite in ("fall", "all"):
        print("\nFall suite")
        for m in validation.fall_suite():
            passed &= m.passed
            print(f"{m.label:27} latched={m.latched} wheel={m.max_wheel_torque_after_latch_nm:.3f} "
                  f"leg={m.max_leg_torque_after_latch_nm:.3f} "
                  f"{'PASS' if m.passed else 'FAIL'} {m.reason}")
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
