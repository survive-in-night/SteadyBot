import unittest
import xml.etree.ElementTree as ET

from steadybot.entrypoints.paths import MODEL_XML


class JointLimitSolverV27Tests(unittest.TestCase):
    def test_leg_joints_have_explicit_limit_solver_parameters(self):
        root=ET.parse(MODEL_XML).getroot()
        joints={
            j.attrib.get("name"):j
            for j in root.findall(".//joint")
        }

        for name in (
            "left_hip_joint",
            "left_knee_joint",
            "right_hip_joint",
            "right_knee_joint",
        ):
            j=joints[name]
            self.assertEqual(j.attrib.get("limited"),"true")
            self.assertIn("solreflimit",j.attrib)
            self.assertIn("solimplimit",j.attrib)


if __name__=="__main__":
    unittest.main()
