import unittest
import xml.etree.ElementTree as ET

from steadybot.entrypoints.paths import (
    MODEL_XML,
    SOFT_CONFIG,
)
from steadybot.infrastructure.config.json_repository import (
    JsonControllerConfigRepository,
)


class MjcfLegTorqueMaxV26Tests(unittest.TestCase):
    def test_hard_max_matches_motor_ctrlrange(self):
        config = (
            JsonControllerConfigRepository()
            .load(SOFT_CONFIG)
        )

        root = ET.parse(
            MODEL_XML
        ).getroot()

        motors = {
            motor.attrib["name"]:
                motor
            for motor in root.findall(
                ".//actuator/motor"
            )
        }

        for name, expected in (
            (
                "left_hip_motor",
                config.leg.torque_control.hip.max_possible_nm,
            ),
            (
                "right_hip_motor",
                config.leg.torque_control.hip.max_possible_nm,
            ),
            (
                "left_knee_motor",
                config.leg.torque_control.knee.max_possible_nm,
            ),
            (
                "right_knee_motor",
                config.leg.torque_control.knee.max_possible_nm,
            ),
        ):
            low, high = [
                float(value)
                for value in motors[
                    name
                ].attrib[
                    "ctrlrange"
                ].split()
            ]

            self.assertAlmostEqual(
                low,
                -expected,
            )
            self.assertAlmostEqual(
                high,
                +expected,
            )


if __name__ == "__main__":
    unittest.main()
