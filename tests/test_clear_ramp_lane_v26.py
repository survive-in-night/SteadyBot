import unittest
import xml.etree.ElementTree as ET

from steadybot.entrypoints.paths import (
    MODEL_XML,
)


class ClearRampLaneV26Tests(unittest.TestCase):
    def test_boxes_are_after_ramp(self):
        root = ET.parse(
            MODEL_XML
        ).getroot()

        geoms = {
            geom.attrib.get("name"):
                geom
            for geom in root.findall(
                ".//worldbody/geom"
            )
            if geom.attrib.get("name")
        }

        ramp = geoms[
            "jump_ramp"
        ]

        ramp_x = float(
            ramp.attrib["pos"].split()[0]
        )
        ramp_half_x = float(
            ramp.attrib["size"].split()[0]
        )

        # Conservative high-edge bound; angle is small.
        ramp_end_x = (
            ramp_x
            + ramp_half_x
            + 0.05
        )

        for name in (
            "block_low",
            "block_tall",
        ):
            geom = geoms[name]

            x = float(
                geom.attrib["pos"].split()[0]
            )

            self.assertGreater(
                x,
                ramp_end_x,
                msg=(
                    f"{name} must not stand "
                    "before the ramp."
                ),
            )

    def test_boxes_are_outside_center_driving_lane(self):
        root = ET.parse(
            MODEL_XML
        ).getroot()

        for geom in root.findall(
            ".//worldbody/geom"
        ):
            name = geom.attrib.get(
                "name"
            )

            if name not in (
                "block_low",
                "block_tall",
            ):
                continue

            pos = [
                float(v)
                for v in geom.attrib[
                    "pos"
                ].split()
            ]
            size = [
                float(v)
                for v in geom.attrib[
                    "size"
                ].split()
            ]

            inner_edge_y = (
                abs(
                    pos[1]
                )
                - size[1]
            )

            # Robot wheel centers are around +/-0.132 m.
            # Keep at least 0.23 m free from centerline.
            self.assertGreater(
                inner_edge_y,
                0.23,
            )


if __name__ == "__main__":
    unittest.main()
