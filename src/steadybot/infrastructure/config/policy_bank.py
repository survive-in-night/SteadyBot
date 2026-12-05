"""Strict JSON loading for a preloaded ONNX policy bank."""

from __future__ import annotations

import json
from pathlib import Path

from steadybot.control.neural.handler import NeuralHandlerConfig
from steadybot.control.neural.safety import SafetyConfig
from steadybot.control.neural.scheduler import SchedulerConfig
from steadybot.domain.motion import MotionSkill, RobotMorphology
from steadybot.infrastructure.neural.onnx_policy import OnnxPolicy


def load_policy_bank(path: str | Path, morphology: RobotMorphology):
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if int(raw.get("schema_version", -1)) != morphology.schema_version:
        raise ValueError("policy-bank schema version does not match morphology")
    policies = {}
    for skill in MotionSkill:
        item = raw["policies"][skill.value]
        policies[skill] = OnnxPolicy(
            path.parent/item["model"],
            path.parent/item["manifest"],
            expected_schema_hash=morphology.schema_hash,
        )
    handler = NeuralHandlerConfig(**raw.get("handler", {}))
    scheduler = SchedulerConfig(**raw.get("scheduler", {}))
    safety = SafetyConfig(**raw.get("safety", {}))
    return policies, handler, scheduler, safety
