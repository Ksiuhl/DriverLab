"""Generate road profiles in both camera modes with a known center offset."""

import unittest

import numpy as np

from driverlab.road import locate


def road_frame(offset):
    frame = np.zeros((540, 960, 3), np.uint8)
    x = 480 + offset
    for y in range(251, 410):
        width = (y - 239) * 3
        frame[y, x - width:x + width] = 90
        frame[y, x - 3:x + 3] = (28, 133, 182)
    return frame


class RoadTests(unittest.TestCase):
    def test_signed_offset(self):
        for offset in (-110, 0, 110):
            for chase in (False, True):
                with self.subTest(offset=offset, chase=chase):
                    road = locate(road_frame(offset), chase=chase)
                    self.assertGreater(road["confidence"], 0.6)
                    self.assertAlmostEqual(road["offset_px"], offset, delta=12)
                    if offset:
                        self.assertGreater(road["bearing"] * offset, 0)

    def test_chase_masks_car(self):
        frame = road_frame(65)
        baseline = locate(frame, chase=True)
        frame[302:] = (255, 80, 60)
        self.assertEqual(locate(frame, chase=True), baseline)

    def test_blackout(self):
        road = locate(np.zeros((540, 960, 3), np.uint8))
        self.assertEqual(road["confidence"], 0.0)
        self.assertEqual(road["rows"], [])


if __name__ == "__main__":
    unittest.main()
