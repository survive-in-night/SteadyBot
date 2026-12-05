import unittest
import xml.etree.ElementTree as ET

from steadybot.entrypoints.paths import MODEL_XML


class MjcfBaseMotionSensorsV11Tests(unittest.TestCase):
    def test_frame_position_and_velocity_sensors_exist(self):
        root = ET.parse(MODEL_XML).getroot()
        sensors = root.find('sensor')
        self.assertIsNotNone(sensors)

        names = {element.get('name'): element.tag for element in sensors}
        self.assertEqual(names.get('base_world_position'), 'framepos')
        self.assertEqual(
            names.get('base_world_linear_velocity'), 'framelinvel'
        )


if __name__ == '__main__':
    unittest.main()
