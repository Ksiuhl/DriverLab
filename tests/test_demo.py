"""End-to-end checks with rendered pixels, including the map interruption."""

import unittest
from xml.etree import ElementTree

import numpy as np

from driverlab.demo import Car, Vision, render, run
from driverlab.pilot import Pilot, ZERO
from driverlab.report import chart


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.interrupted = run()
        cls.clear = run(hide_map=False)

    def test_lost_map_slows_car_until_it_returns(self):
        lost = [r for r in self.interrupted if r.map_conf == 0]
        self.assertEqual(len(lost), 42)
        self.assertTrue(all(r.road_conf > 0.34 for r in lost))
        self.assertGreater(max(r.brake for r in lost), 0.5)
        self.assertLess(lost[-1].speed_kmh, lost[0].speed_kmh - 15)
        self.assertGreater(self.interrupted[-1].speed_kmh, lost[-1].speed_kmh + 15)
        self.assertTrue(all(r.map_conf > 0 for r in self.clear))
        self.assertGreater(self.clear[-1].station_m, self.interrupted[-1].station_m)

    def test_car_turns_both_ways_and_tracks_the_stripe(self):
        for trace in (self.clear, self.interrupted):
            self.assertEqual(len(trace), 330)
            self.assertGreater(trace[-1].station_m, 300)
            self.assertLess(min(r.steer for r in trace), -0.2)
            self.assertGreater(max(r.steer for r in trace), 0.2)
            self.assertLess(max(abs(r.offset_m) for r in trace), 3.2)
            self.assertFalse(any(r.brake * r.gas for r in trace))

    def test_loss_of_both_visual_inputs_releases_commands(self):
        vision, pilot = Vision(), Pilot()
        frame = render(Car())
        self.assertNotEqual(pilot.step(0, vision.read(frame, 108, 0)), ZERO)
        blank = np.zeros_like(frame)
        for t in (0.05, 0.10, 0.15, 0.20):
            command = pilot.step(t, vision.read(blank, 108, t))
        self.assertEqual(command, ZERO)
        self.assertEqual(pilot.mode, "lost")

    def test_report_marks_only_actual_dropouts(self):
        for trace, gaps in [(self.interrupted, 1), (self.clear, 0)]:
            root = ElementTree.fromstring(chart(trace))
            self.assertEqual(len(root.findall(".//{*}polyline")), 3)
            self.assertEqual(list(root.itertext()).count("Map hidden"), gaps)


if __name__ == "__main__":
    unittest.main()
