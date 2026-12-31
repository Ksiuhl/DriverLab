"""Synthetic unit tests. No screenshots, application or controller required."""
import math
import unittest

import cv2 as cv
import numpy as np

from driverlab import minimap


def route(curvature=0.0, heading=0.0, marker=True):
    bgr = np.zeros((540, 960, 3), dtype=np.uint8)
    point = (94.0, 410.0)
    path = [point]
    for i in range(70):
        yaw = heading + curvature * max(0.0, i - 10)
        point = (point[0] + math.sin(yaw), point[1] - math.cos(yaw))
        path.append(point)
    cv.polylines(bgr, [np.rint(path).astype(np.int32)], False, (206, 236, 233), 3)
    # Deliberately brighter and curving the other way, behind the marker.
    cv.line(bgr, (94, 410), (94, 427), (225, 255, 255), 3)
    cv.line(bgr, (94, 427), (46 if curvature > 0 else 139, 448), (225, 255, 255), 3)
    if marker:
        cv.circle(bgr, (94, 410), 2, (180, 108, 25), -1)
    return bgr


def switchback(degrees, mirror=False):
    """Synthetic 5 px ribbon with 16 px between adjacent straight sections."""
    bgr = np.zeros((540, 960, 3), np.uint8)
    # Incoming straight, 180 degree arc, return straight, opposite hairpin.
    path = [(0.0, y) for y in range(-58, 25)]
    for t in np.linspace(0, math.pi, 33):
        path.append((8 - 8 * math.cos(t), 24 + 8 * math.sin(t)))
    path += [(16.0, y) for y in range(24, -17, -1)]
    for t in np.linspace(0, math.pi, 33):
        path.append((24 - 8 * math.cos(t), -16 - 8 * math.sin(t)))
    path += [(32.0, y) for y in range(-16, 31)]
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    xy = [(93.5 + (-1 if mirror else 1) * (c * x + s * y), 409.5 - (c * y - s * x))
          for x, y in path]
    cv.polylines(bgr, [np.rint(xy).astype(np.int32)], False, (210, 235, 232), 3)
    cv.circle(bgr, (94, 410), 2, (180, 108, 25), -1)
    return bgr


class MinimapTests(unittest.TestCase):
    def test_no_map(self):
        for a in (None, route(marker=False), route()[:250], np.roll(route(), 24, axis=1)):
            p = minimap.preview(a)
            self.assertEqual(p["confidence"], 0.0)
            self.assertEqual(p["turn"], 0.0)

    def test_straight_not_bend(self):
        for heading in (0.0, 0.23, -0.23):
            p = minimap.preview(route(heading=heading))
            self.assertGreater(p["confidence"], 0.8)
            self.assertAlmostEqual(p["heading"], heading, delta=0.06)
            self.assertLess(p["severity"], 0.1)

    def test_forward_curve_sign_and_range(self):
        for direction in (-1, 1):
            gentle = minimap.preview(route(0.011 * direction))
            tight = minimap.preview(route(0.04 * direction))
            for p in (gentle, tight):
                self.assertGreater(p["confidence"], 0.8)
                self.assertGreater(p["turn"] * direction, 0.0)
                self.assertEqual(abs(p["turn"]), p["severity"])
                self.assertLessEqual(p["severity"], 1.0)
            self.assertGreater(tight["severity"], gentle["severity"])
            self.assertGreater(tight["near_turn"] * direction, 0.15)

    def test_sideways_switchback_both_directions(self):
        for sign in (1, -1):
            tracker = minimap.Tracker()
            for degrees in (0, 20, 48, 70, 90, 110, 116, 98, 88, 70):
                with self.subTest(sign=sign, degrees=degrees):
                    frame = switchback(degrees, sign < 0)
                    p = tracker.update(frame)
                    self.assertGreater(p["confidence"], 0.6)
                    self.assertAlmostEqual(p["heading_deg"], sign * degrees, delta=6.0)
                    self.assertGreater(p["turn"] * sign, 0.9)
                    self.assertGreater(p["span_px"], 55.0)

    def test_no_stale_sideways_cue(self):
        horizontal = switchback(90)
        self.assertEqual(minimap.preview(horizontal)["confidence"], 0.0)
        tracker = minimap.Tracker()
        for cut in (None, route(marker=False), np.zeros_like(horizontal)):
            for deg in (0, 30, 60, 90):
                self.assertGreater(tracker.update(switchback(deg))["confidence"], 0.6)
            self.assertEqual(tracker.update(cut)["confidence"], 0.0)
            self.assertEqual(tracker.update(horizontal)["confidence"], 0.0)
        self.assertGreater(tracker.update(switchback(40))["confidence"], 0.6)
        tracker.reset()
        self.assertEqual(tracker.update(horizontal)["confidence"], 0.0)

    def test_ambiguous_fork(self):
        frame = route()
        for dx in (-1, 1):
            cv.line(frame, (94 + 3 * dx, 406), (94 + 34 * dx, 364), (210, 235, 232), 3)
        self.assertEqual(minimap.Tracker().update(frame)["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
