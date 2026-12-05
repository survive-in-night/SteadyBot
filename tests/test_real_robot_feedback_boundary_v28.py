import unittest
from pathlib import Path


class RealRobotFeedbackBoundaryV28Tests(unittest.TestCase):
    def test_control_source_does_not_read_simulator_base_motion(self):
        root=Path(__file__).resolve().parents[1]/'src'/'steadybot'/'control'
        offenders=[]
        for path in root.glob('*.py'):
            text=path.read_text(encoding='utf-8')
            # Comments may describe the boundary; actual source expression is
            # what would create simulator-only feedback.
            if 'state.base_motion' in text:
                offenders.append(path.name)
        self.assertEqual(offenders,[])


if __name__=='__main__':
    unittest.main()
