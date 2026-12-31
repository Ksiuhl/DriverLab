"""Deterministic motion checks on generated textures, without app access."""

import unittest

import cv2 as cv
import numpy as np

from driverlab.motion import Motion


def _texture(seed=42):
    bgr = np.random.default_rng(seed).integers(0, 255, (540, 960, 3), dtype=np.uint8)
    return cv.GaussianBlur(bgr, (5, 5), 1)


def _shift(frame, dx, zoom=1.0):
    transform = cv.getRotationMatrix2D((479.5, 269.5), 0.0, zoom)
    transform[0, 2] += dx
    return cv.warpAffine(frame, transform, (960, 540))


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.base = _texture()
        self.m = Motion()
        self.missing(self.m.update(self.base, 10.0))

    def missing(self, observation):
        self.assertIsNone(observation['flow_px_s'])
        self.assertEqual(observation['flow_conf'], 0.0)

    def test_shift_and_expansion(self):
        for dx in (-20.0, 0.0, 6.0, 44.0):
            for scale in (1.0, 1.04):
                if dx == 0.0 and scale == 1.0:
                    continue
                with self.subTest(dx=dx, scale=scale):
                    motion = Motion()
                    motion.update(self.base, 0.0)
                    obs = motion.update(_shift(self.base, dx, scale), 0.02)
                    self.assertGreater(obs['flow_conf'], 0.75)
                    self.assertAlmostEqual(obs['flow_px_s'], -dx / 0.02, delta=5.0)

    def test_clock_resets(self):
        shifted = _shift(self.base, -6)
        self.missing(self.m.update(shifted, 10.3))
        self.missing(self.m.update(self.base, 10.3))
        self.missing(self.m.update(shifted, 10.0))
        self.assertAlmostEqual(self.m.update(self.base, 10.02)['flow_px_s'], -300.0, delta=4.0)

    def test_duplicate_time_accumulates(self):
        self.missing(self.m.update(self.base, 10.01))
        self.assertAlmostEqual(self.m.update(_shift(self.base, -6), 10.02)['flow_px_s'],
                               300.0, delta=4.0)

    def test_missing_texture_cut_and_bad_input(self):
        self.missing(self.m.update(_texture(123), 10.02))
        self.missing(self.m.update(None, 10.03))
        self.missing(self.m.update(self.base, float('nan')))
        self.missing(self.m.update(np.zeros_like(self.base), 10.04))
        self.missing(self.m.update(self.base, 10.06))


if __name__ == '__main__':
    unittest.main()
