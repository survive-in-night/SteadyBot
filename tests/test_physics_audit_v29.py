import unittest

from steadybot.analysis.physics_audit import audit_physics
from steadybot.entrypoints.paths import MODEL_XML, SOFT_CONFIG
from steadybot.infrastructure.config.json_repository import JsonControllerConfigRepository


class PhysicsAuditV29Tests(unittest.TestCase):
    def test_model_and_reduced_controller_model_agree(self):
        config = JsonControllerConfigRepository().load(SOFT_CONFIG)
        report = audit_physics(MODEL_XML, config)
        self.assertTrue(report.passed, report.failures)


if __name__ == "__main__":
    unittest.main()
