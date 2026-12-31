"""Controller checks using generated observations and a simulated clock."""

import unittest

from driverlab.pilot import ZERO, Observation, Pilot


def sample(side: int = 0, speed: float | None = 90) -> Observation:
    return Observation(
        speed=speed,
        heading_deg=side * 12,
        road_rad=side * 0.18,
        near=side * 0.6,
        road_conf=0.9,
        map_conf=0.86,
        severity=abs(side) * 0.9,
        warning=0,
    )


class PilotTests(unittest.TestCase):
    def test_loss_and_reacquisition(self):
        pilot = Pilot()
        self.assertNotEqual(pilot.step(0, sample(1)), ZERO)
        missing = sample(speed=None)
        missing.update(map_conf=0.0, road_conf=0.0)
        self.assertEqual(pilot.step(0.03, missing), ZERO)
        self.assertEqual(pilot.mode, "lost")
        self.assertNotEqual(pilot.step(0.06, sample()), ZERO)

    def test_speed_and_direction_have_independent_deadlines(self):
        for delay, missing in (
            (0.11, sample(speed=None)),
            (0.14, dict(sample(), map_conf=0.0, road_conf=0.0)),
        ):
            with self.subTest(delay=delay):
                pilot = Pilot()
                pilot.step(0, sample())
                self.assertNotEqual(pilot.step(delay - 0.01, missing), ZERO)
                self.assertEqual(pilot.step(delay + 0.01, missing), ZERO)

    def test_turn_and_reversal(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                pilot = Pilot()
                for i in range(32):
                    steer, gas, brake = pilot.step(0.02 * i, sample(side, 115))
                    self.assertTrue(0 <= gas <= 1 and 0 <= brake <= 1)
                    self.assertEqual(gas * brake, 0)
                    self.assertLessEqual(abs(steer), 0.66)
                self.assertGreater(steer * side, 0.15)
                self.assertGreater(brake, 0)
                for i in range(32):
                    steer, gas, _ = pilot.step(0.65 + 0.02 * i, sample(-side, 62))
                self.assertLess(steer * side, -0.15)
                self.assertGreater(gas, 0)

    def test_launch_and_stall(self):
        pilot = Pilot()
        for i in range(15):
            self.assertEqual(pilot.step(i * 0.02, sample(1, 0)), (0, 1, 0))
        pilot.step(0.32, sample(speed=70))
        for i in range(160):
            command = pilot.step(0.34 + i * 0.02, sample(speed=0))
        self.assertEqual(command, ZERO)
        self.assertEqual(pilot.mode, "lost")

    def test_distant_turn_reduces_speed_without_steering(self):
        pilot = Pilot(126.0)
        frame = sample(speed=97)
        frame.update(warning=2, turn=1.0, severity=1.0)
        for i in range(45):
            self.assertEqual(pilot.step(i * 0.02, frame)[0], 0.0)
        self.assertEqual(pilot.mode, "approach")
        self.assertLessEqual(pilot.target, 99.0)

        # Finish the current right even when the next sign points left.
        frame.update(heading_deg=83, turn=-1.0, warning=-2, near=0.86)
        for i in range(45, 65):
            command = pilot.step(i * 0.02, frame)
        self.assertGreater(command[0], 0.5)

    def test_early_turn_with_conflicting_road_edge(self):
        pilot = Pilot(126.0)
        frame = sample(speed=105)
        frame.update(
            warning=-1, turn=-1.0, severity=1.0, near=-0.41,
            heading_deg=1.0, road_rad=0.09,
        )
        for i in range(17):
            command = pilot.step(i * 0.02, frame)
        self.assertLess(command[0], -0.17)
        self.assertGreater(pilot.target, 99.0)


if __name__ == "__main__":
    unittest.main()
