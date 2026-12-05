import json
import tempfile
import unittest
from pathlib import Path

from steadybot.control.config import CURRENT_CONTROLLER_REVISION
from steadybot.entrypoints.paths import SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import (
    IncompatibleControllerConfigError,
    JsonControllerConfigRepository,
)


class ConfigV28Tests(unittest.TestCase):
    def test_revision(self):
        self.assertEqual(CURRENT_CONTROLLER_REVISION,30)

    def test_old_revision_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"old.json"
            p.write_text(
                json.dumps({"meta":{"controller_revision":27}}),
                encoding="utf-8",
            )
            with self.assertRaises(IncompatibleControllerConfigError):
                JsonControllerConfigRepository().load(p)

    def test_round_trip(self):
        repo=JsonControllerConfigRepository()
        c=repo.load(SOFT_CONFIG)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"copy.json"
            repo.save(p,c)
            c2=repo.load(p)
        self.assertEqual(c2.controller_revision,30)
        self.assertAlmostEqual(
            c2.leg.task_space.x_damping_n_s_m,
            c.leg.task_space.x_damping_n_s_m,
        )
        self.assertAlmostEqual(
            c2.contact_phase.flight_retract_m,
            c.contact_phase.flight_retract_m,
        )


if __name__=="__main__":
    unittest.main()
