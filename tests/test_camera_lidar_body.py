import math
import unittest

import mujoco
import numpy as np

from steadybot.entrypoints.paths import MODEL_XML
from steadybot.infrastructure.mujoco.camera_window import (
    CameraWindowConfig,
    MujocoCameraWindow,
)
from steadybot.infrastructure.mujoco.lidar import MujocoDualLidar


class CameraLidarBodyTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def test_body_is_220_by_180_by_180_mm(self):
        visual = self.model.geom("base_visual")
        collision = self.model.geom("base_collision")
        np.testing.assert_allclose(2.0 * visual.size, [0.220, 0.180, 0.180])
        np.testing.assert_allclose(2.0 * collision.size, [0.200, 0.150, 0.150])
        self.assertEqual(self.model.camera("front_camera").id >= 0, True)
        self.assertGreater(self.model.site("left_lidar_site").pos[1], 0.0)
        self.assertLess(self.model.site("right_lidar_site").pos[1], 0.0)

        camera_id = self.model.camera("front_camera").id
        rotation = self.data.cam_xmat[camera_id].reshape(3, 3)
        np.testing.assert_allclose(-rotation[:, 2], [1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(rotation[:, 1], [0.0, 0.0, 1.0], atol=1e-9)

    def test_full_joint_envelope_keeps_two_mm_base_lower_link_clearance(self):
        base_geom = self.model.geom("base_collision").id
        lower_geom = self.model.geom("left_lower_link_geom").id
        hip_address = self.model.jnt_qposadr[
            self.model.joint("left_hip_joint").id
        ]
        knee_address = self.model.jnt_qposadr[
            self.model.joint("left_knee_joint").id
        ]
        closest = math.inf
        segment = np.zeros(6, dtype=float)
        for hip_deg in np.linspace(-20.0, 30.0, 26):
            for knee_deg in np.linspace(-62.0, 26.0, 45):
                self.data.qpos[hip_address] = math.radians(float(hip_deg))
                self.data.qpos[knee_address] = math.radians(float(knee_deg))
                mujoco.mj_forward(self.model, self.data)
                closest = min(
                    closest,
                    float(
                        mujoco.mj_geomDistance(
                            self.model,
                            self.data,
                            base_geom,
                            lower_geom,
                            1.0,
                            segment,
                        )
                    ),
                )
        self.assertGreaterEqual(closest, 0.002 - 1e-9)

    def test_dual_lidar_has_contiguous_180_degree_scan_and_is_read_only(self):
        qpos_before = self.data.qpos.copy()
        qvel_before = self.data.qvel.copy()
        scan = MujocoDualLidar(self.model, self.data).scan()

        self.assertEqual(scan.left.ranges_m.shape, (61,))
        self.assertEqual(scan.right.ranges_m.shape, (61,))
        self.assertAlmostEqual(scan.left.angles_rad[0], 0.0)
        self.assertAlmostEqual(scan.left.angles_rad[-1], math.pi / 2.0)
        self.assertAlmostEqual(scan.right.angles_rad[0], -math.pi / 2.0)
        self.assertAlmostEqual(scan.right.angles_rad[-1], 0.0)
        self.assertTrue(np.all(scan.left.ranges_m <= 6.0))
        self.assertTrue(np.all(scan.right.ranges_m >= 0.05))
        self.assertGreaterEqual(int(scan.right.hit_mask.sum()), 1)
        np.testing.assert_array_equal(self.data.qpos, qpos_before)
        np.testing.assert_array_equal(self.data.qvel, qvel_before)

    def test_front_camera_renders_in_independent_hidden_window(self):
        try:
            window = MujocoCameraWindow(
                model=self.model,
                data=self.data,
                key_callback=lambda _key: None,
                config=CameraWindowConfig(
                    width_px=160,
                    height_px=120,
                    visible=False,
                ),
            )
        except RuntimeError as error:
            self.skipTest(str(error))
        try:
            window.render(force=True)
            self.assertTrue(window.is_open())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
