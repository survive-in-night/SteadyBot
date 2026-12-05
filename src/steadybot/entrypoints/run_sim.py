"""Interactive simulator composition root for revision 30."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from steadybot.analysis.balance_geometry import (
    StaticBalanceGeometryAnalyzer,
    format_balance_geometry_report,
)
from steadybot.application.motion_simulation_runner import MotionSimulationRunner
from steadybot.control.pid_motion_handler import PidMotionHandler
from steadybot.control.neural.handler import NeuralMotionHandler
from steadybot.domain.motion import DEFAULT_MORPHOLOGY
from steadybot.entrypoints.runtime_config import with_balance_geometry
from steadybot.entrypoints.paths import (
    BOOTSTRAP_CONFIG,
    LEGACY_TUNED_CONFIGS,
    LOG_DIR,
    MODEL_XML,
    SOFT_CONFIG,
    TUNED_CONFIG,
)
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository
from steadybot.infrastructure.config.policy_bank import load_policy_bank
from steadybot.infrastructure.input.keyboard import KeyboardCommandSource
from steadybot.infrastructure.mujoco.key_adapter import MujocoKeyboardAdapter
from steadybot.infrastructure.mujoco.plant import (
    MujocoInteractiveRobotPlant,
)
from steadybot.infrastructure.mujoco.viewer import MujocoViewerAdapter
from steadybot.infrastructure.telemetry.composite import CompositeTelemetrySink
from steadybot.infrastructure.telemetry.console import ConsoleTelemetrySink
from steadybot.infrastructure.telemetry.csv_file import CsvTelemetrySink
from steadybot.infrastructure.telemetry.motion_console import MotionConsoleTelemetrySink
from steadybot.infrastructure.telemetry.motion_legacy_adapter import LegacyPidTelemetryAdapter


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--handler", choices=("pid", "neural"), default="pid")
    parser.add_argument("--policy-bank", type=Path, default=None)
    parser.add_argument("--show-joints", action="store_true")
    parser.add_argument(
        "--no-camera-window",
        action="store_true",
        help="Do not open the separate 640x480 front-camera window.",
    )
    parser.add_argument(
        "--show-lidar-rays",
        action="store_true",
        help="Show the two lidar fans at startup (L toggles them).",
    )
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--console-period", type=float, default=0.15)
    return parser.parse_args()


def _select_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    if TUNED_CONFIG.exists():
        return TUNED_CONFIG
    return SOFT_CONFIG


def main() -> None:
    args = _arguments()
    repository = JsonControllerConfigRepository()
    config_path = _select_config_path(args.config)

    if args.config is None:
        for legacy in LEGACY_TUNED_CONFIGS:
            if legacy.exists():
                print(f"WARNING: ignoring incompatible old tuned config: {legacy}")

    config = repository.load(config_path)

    geometry = StaticBalanceGeometryAnalyzer(MODEL_XML).analyze()
    print(format_balance_geometry_report(geometry))
    if not geometry.is_inverted_pendulum_geometry:
        raise RuntimeError("Total COM must be above the wheel axle.")
    config = with_balance_geometry(config, geometry)

    # V29 starts immediately. No hidden bootstrap is run here.
    if config_path == TUNED_CONFIG:
        print("Using validated tuned v30 profile.")
    elif args.config is not None:
        print("Using explicit config exactly as requested.")
    else:
        print("Using v30 posture-LQI seed; no automatic gain search on startup.")

    plant = MujocoInteractiveRobotPlant(MODEL_XML)
    keyboard = KeyboardCommandSource()
    key_adapter = MujocoKeyboardAdapter(keyboard)
    viewer = MujocoViewerAdapter(
        plant=plant,
        key_callback=key_adapter.on_keycode,
        show_joints=args.show_joints,
        show_camera_window=not args.no_camera_window,
        show_lidar_rays=args.show_lidar_rays,
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / ("sim_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")

    if args.handler == "pid":
        handler = PidMotionHandler(config)
        telemetry = LegacyPidTelemetryAdapter(CompositeTelemetrySink(
            ConsoleTelemetrySink(minimum_period_s=max(0.02,args.console_period)),
            CsvTelemetrySink(log_path, minimum_period_s=0.01),
        ))
    else:
        if args.policy_bank is None:
            raise SystemExit("--policy-bank is required for --handler neural")
        policies, neural_c, scheduler_c, safety_c = load_policy_bank(
            args.policy_bank, DEFAULT_MORPHOLOGY
        )
        handler = NeuralMotionHandler(
            morphology=DEFAULT_MORPHOLOGY,
            policies=policies,
            config=neural_c,
            scheduler_config=scheduler_c,
            safety_config=safety_c,
        )
        telemetry = MotionConsoleTelemetrySink(
            minimum_period_s=max(0.02, args.console_period)
        )

    application = MotionSimulationRunner(
        plant=plant, handler=handler, commands=keyboard,
        viewer=viewer, telemetry=telemetry,
    )

    print(
        "\n=== SteadyBot simulator v30 ===\n"
        f"config:  {config_path}\n"
        f"motion handler: {args.handler}\n"
        f"profile: {config.profile_name}\n"
        "pitch reference: 0 deg fixed\n"
        f"sagittal feedback: analytical LQI, torque scale="
        f"{config.motion.lqi.common_torque_scale_nm:.3f} Nm\n"
        f"planned accel/decel={config.motion.profile.max_accel_m_s2:.2f}/{config.motion.profile.max_decel_m_s2:.2f} m/s², "
        f"jerk={config.motion.profile.max_jerk_m_s3:.1f} m/s³\n"
        f"support model scale={config.motion.support_model_scale:.2f}; "
        "disturbance support uses the posture-dependent physical model\n"
        f"leg torque normal/max: "
        f"HIP={config.leg.torque_control.hip.normal_limit_nm:.2f}/"
        f"{config.leg.torque_control.hip.max_possible_nm:.2f} Nm, "
        f"KNEE={config.leg.torque_control.knee.normal_limit_nm:.2f}/"
        f"{config.leg.torque_control.knee.max_possible_nm:.2f} Nm\n"
        f"leg load FF scale={config.leg.load_compensation.contact_load_scale:.2f}\n"
        f"log: {log_path}\n"
        "feedback speed: slip-aware wheel/leg observer (MuJoCo base velocity is diagnostic only)\n"
        "physics: data.ctrl -> mujoco.mj_step; qpos/qvel guard ENABLED\n\n"
        "ARROW UP/DOWN     forward speed +/-\n"
        "ARROW LEFT/RIGHT turn left/right\n"
        "SPACE             BRAKE to zero -> capture actual stop point -> HOLD\n"
        "U/J               manual HIP offset +/-\n"
        "I/K               manual KNEE offset +/-\n"
        "C                 clear manual leg offsets\n"
        "L                 show/hide lidar rays (lidars always scan)\n"
        "R                 reset\n"
        "Camera: separate 640x480 front-camera window at 30 FPS\n"
        "Lidars: 2 x 61 rays, 180 deg combined, 0.05..6.0 m at 15 Hz\n"
        "Scene: physical 8-degree jump ramp at x≈3.0 m\n"
    )

    try:
        application.run()
    finally:
        print(f"\nTelemetry log saved: {log_path}")


if __name__ == "__main__":
    main()
