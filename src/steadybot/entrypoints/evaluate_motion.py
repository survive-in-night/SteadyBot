"""Evaluate a selected motion handler and scenario."""

import argparse
import json
from pathlib import Path

from steadybot.application.motion_evaluation import evaluate_motion_handler
from steadybot.control.neural.handler import NeuralMotionHandler
from steadybot.control.pid_motion_handler import PidMotionHandler
from steadybot.domain.motion import DEFAULT_MORPHOLOGY
from steadybot.entrypoints.paths import MODEL_XML, SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository
from steadybot.infrastructure.config.policy_bank import load_policy_bank
from steadybot.training.scenarios import ScenarioName


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handler", choices=("pid", "neural"), required=True)
    parser.add_argument("--scenario", choices=tuple(item.value for item in ScenarioName), required=True)
    parser.add_argument("--pid-config", type=Path, default=SOFT_CONFIG)
    parser.add_argument("--policy-bank", type=Path)
    args = parser.parse_args()
    if args.handler == "pid":
        config = JsonControllerConfigRepository().load(args.pid_config)
        handler = PidMotionHandler(config)
    else:
        if args.policy_bank is None:
            raise SystemExit("--policy-bank is required for neural evaluation")
        policies, hc, sc, safety = load_policy_bank(args.policy_bank, DEFAULT_MORPHOLOGY)
        handler = NeuralMotionHandler(morphology=DEFAULT_MORPHOLOGY, policies=policies,
                                      config=hc, scheduler_config=sc,
                                      safety_config=safety)
    report = evaluate_motion_handler(handler=handler, model_xml=MODEL_XML,
                                     scenario_name=args.scenario)
    print(json.dumps(report.as_dict(), indent=2))
    raise SystemExit(0 if report.success else 2)


if __name__ == "__main__":
    main()
