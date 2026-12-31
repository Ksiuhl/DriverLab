"""A closed-loop experiment on a synthetic road. Run with python -m driverlab.demo."""

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .minimap import Tracker
from .motion import Motion
from .pilot import Observation, Pilot
from .road import locate

DT = 1 / 30
MAP_GAP = (3.8, 5.2)
# Camera rows cover the region above the synthetic dashboard.
ROWS = np.arange(250, 402)
DEPTH = 720 / (ROWS - 239)
MAP_DEPTH = np.arange(-35, 71)


def center(s):
    """Road center x in metres at longitudinal position s, positive right."""
    return (12 * np.exp(-((s - 85) / 29) ** 2)
            - 14 * np.exp(-((s - 170) / 31) ** 2)
            + 9 * np.exp(-((s - 250) / 26) ** 2))


@dataclass
class Car:
    s: float = 0.0
    x: float = -1.1
    yaw: float = 0.0
    speed: float = 30.0  # m/s

    def advance(self, steer, gas, brake):
        """Simple planar yaw and speed response. No tyre or contact physics."""
        self.speed = max(0.0, self.speed + DT * (5.0 * gas - 9.0 * brake - 1.4))
        self.yaw += DT * self.speed * steer / 21.0
        self.x += DT * self.speed * math.sin(self.yaw)
        self.s += DT * self.speed * math.cos(self.yaw)


def render(car):
    """Project the center stripe and shoulders, plus a small rotating route map."""
    frame = np.zeros((540, 960, 3), np.uint8)
    frame[250:402] = (38, 75, 40)
    sine, cosine = math.sin(car.yaw), math.cos(car.yaw)
    # Approximate projection for modest heading errors. The track is a graph x(s).
    dx = center(car.s + DEPTH * cosine) - car.x
    mid = 480 + 540 * (dx * cosine / DEPTH - sine * cosine)
    width = 3 * (ROWS - 239)
    left = np.column_stack((mid - width, ROWS))
    right = np.column_stack((mid + width, ROWS))
    asphalt = np.vstack((left, right[::-1])).round().astype(np.int32)
    cv.fillPoly(frame, [asphalt], (95, 95, 95))
    stripe = np.column_stack((mid, ROWS)).round().astype(np.int32)
    cv.polylines(frame, [stripe], False, (28, 133, 182), 5)

    # Display a route centered on the marker, with one pixel per longitudinal metre.
    lateral = center(car.s + MAP_DEPTH) - center(car.s)
    path = np.column_stack((94 + lateral * cosine - MAP_DEPTH * sine,
                            410 - lateral * sine - MAP_DEPTH * cosine))
    cv.rectangle(frame, (20, 348), (167, 472), (18, 24, 29), -1)
    cv.polylines(frame, [path.round().astype(np.int32)], False, (206, 236, 233), 3)
    cv.circle(frame, (94, 410), 2, (180, 108, 25), -1)
    return frame


class Vision:
    """Read pixels and a scalar speed measurement. The policy cannot query the road."""

    def __init__(self):
        self.map = Tracker()
        self.motion = Motion()

    def read(self, frame, speed_kmh, time) -> Observation:
        road = locate(frame)
        cue = self.map.update(frame)
        return Observation(
            speed=speed_kmh, warning=0,
            map_conf=cue["confidence"], heading_deg=cue["heading_deg"],
            severity=cue["severity"], near=cue["near_turn"], turn=cue["turn"],
            road_conf=road["confidence"], road_rad=road["bearing"],
            **self.motion.update(frame, time),
        )


@dataclass(frozen=True)
class Sample:
    time_s: float
    station_m: float
    offset_m: float
    speed_kmh: float
    target_kmh: float
    steer: float
    gas: float
    brake: float
    mode: str
    map_conf: float
    road_conf: float


def run(offset=-1.1, seconds=11, *, hide_map=True):
    """Return pre-step telemetry. Only the evaluator reads the true lateral error."""
    car = Car(x=offset)
    vision, policy = Vision(), Pilot(max_kmh=128)
    trace = []
    for i in range(round(seconds / DT)):
        t = i * DT
        speed = 3.6 * car.speed
        frame = render(car)
        if hide_map and MAP_GAP[0] <= t < MAP_GAP[1]:
            frame[348:473, 20:168] = 0
        observed = vision.read(frame, speed, t)
        steer, gas, brake = policy.step(t, observed)
        trace.append(Sample(t, car.s, float(car.x - center(car.s)), speed,
                            policy.target, steer, gas, brake, policy.mode,
                            float(observed["map_conf"]), float(observed["road_conf"])))
        car.advance(steer, gas, brake)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=float, default=-1.1, help="Initial x in metres")
    parser.add_argument("--csv", type=Path, help="Write one row per controller step")
    parser.add_argument("--clear", action="store_true", help="Keep the minimap visible throughout")
    parser.add_argument("--chart", type=Path, help="Write a standalone SVG report")
    args = parser.parse_args()
    if not -3 <= args.offset <= 3:
        parser.error("Choose an initial offset between -3 and +3 metres")
    trace = run(offset=args.offset, hide_map=not args.clear)
    errors = np.abs([row.offset_m for row in trace])
    print(f"{len(trace)} steps at {1/DT:.0f} Hz | {trace[-1].station_m:.1f} m forward")
    print(f"Mean absolute offset {errors.mean():.2f} m | peak {errors.max():.2f} m")
    print(f"No map on {sum(row.map_conf == 0 for row in trace)} steps | "
          f"lost guidance on {sum(row.mode == 'lost' for row in trace)} steps")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(asdict(trace[0])))
            writer.writeheader()
            writer.writerows(map(asdict, trace))
    if args.chart:
        from .report import chart
        args.chart.write_text(chart(trace), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
