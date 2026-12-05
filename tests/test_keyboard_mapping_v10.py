import unittest

from steadybot.infrastructure.input.keyboard import KeyboardCommandSource
from steadybot.infrastructure.mujoco.key_adapter import (
    GlfwKey,
    MujocoKeyboardAdapter,
)


class KeyboardMappingV10Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = KeyboardCommandSource()
        self.adapter = MujocoKeyboardAdapter(self.source)

    def test_up_arrow_increases_forward_speed(self) -> None:
        self.adapter.on_keycode(int(GlfwKey.UP))
        self.assertGreater(
            self.source.current_command().forward_speed_m_s,
            0.0,
        )

    def test_down_arrow_decreases_forward_speed(self) -> None:
        self.adapter.on_keycode(int(GlfwKey.DOWN))
        self.assertLess(
            self.source.current_command().forward_speed_m_s,
            0.0,
        )

    def test_left_and_right_arrows_control_yaw(self) -> None:
        self.adapter.on_keycode(int(GlfwKey.LEFT))
        self.assertGreater(
            self.source.current_command().yaw_rate_rad_s,
            0.0,
        )

        # Stop first, then test right independently.
        self.adapter.on_keycode(int(GlfwKey.SPACE))
        self.adapter.on_keycode(int(GlfwKey.RIGHT))

        self.assertLess(
            self.source.current_command().yaw_rate_rad_s,
            0.0,
        )

    def test_space_stops_drive(self) -> None:
        self.adapter.on_keycode(int(GlfwKey.UP))
        self.adapter.on_keycode(int(GlfwKey.LEFT))
        self.adapter.on_keycode(int(GlfwKey.SPACE))

        command = self.source.current_command()

        self.assertEqual(command.forward_speed_m_s, 0.0)
        self.assertEqual(command.yaw_rate_rad_s, 0.0)


if __name__ == "__main__":
    unittest.main()
