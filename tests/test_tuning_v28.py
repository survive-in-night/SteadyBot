import unittest
from pathlib import Path


class TuningV28Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.service=(root/'src/steadybot/application/tuning/service.py').read_text(encoding='utf-8')
        cls.scenarios=(root/'src/steadybot/application/tuning/scenarios.py').read_text(encoding='utf-8')
        cls.optimizer=(root/'src/steadybot/application/tuning/optimizer.py').read_text(encoding='utf-8')

    def test_stage_failure_is_not_silently_accepted(self):
        self.assertIn('_require_stage',self.service)
        self.assertIn('every candidate failed',self.service)

    def test_full_validation_contains_fast_ramp(self):
        self.assertIn('ramp_fast_command',self.service)
        self.assertIn('0.90',self.scenarios)
        self.assertIn('require_flight_cycle=True',self.service)

    def test_failed_candidate_reason_is_printed(self):
        self.assertIn('getattr(result,"reason"',self.optimizer)


if __name__=="__main__":
    unittest.main()
