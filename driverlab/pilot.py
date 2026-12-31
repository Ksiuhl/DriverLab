"""Stateful feedback controller for a simulated racing car."""

from __future__ import annotations

import math
from typing import TypedDict


Command = tuple[float, float, float]
ZERO: Command = (0.0, 0.0, 0.0)


class _OptionalCues(TypedDict, total=False):
    turn: float
    flow_px_s: float | None
    flow_conf: float


class Observation(_OptionalCues):
    """One sample. Positive bearings and signed turns mean right."""

    speed: float | None  # km/h, or None when unreadable
    map_conf: float  # confidence values range from 0 to 1
    road_conf: float
    road_rad: float  # apparent road bearing in the camera view
    heading_deg: float  # orientation of the local minimap path
    near: float  # signed strength of the immediate bend, -1 to 1
    severity: float  # unsigned strength of the strongest upcoming bend, 0 to 1
    warning: int  # 0 for none, +/-1 for a turn, +/-2 for a sharp turn


def clamp(x: float, a: float, b: float) -> float:
    return min(max(x, a), b)


def _approach(
    old: float, new: float, dt: float, tau: float, rate: float = 1e5
) -> float:
    """First-order smoothing with a maximum rate of change per second."""
    change = (new - old) * dt / (dt + tau)
    return old + clamp(change, -dt * rate, dt * rate)


class Pilot:
    """Use one instance per run. The controller keeps its own filter history."""

    def __init__(self, max_kmh: float = 110, gain: float = 1.0) -> None:
        self.last: float | None = None
        self.max_speed = max_kmh
        self.gain = gain
        self.yaw = self.road = self.near = self.preview = self.steer = self.deriv = 0.0
        self.target = self.speed = self.flow = 0.0
        self.corner_sign = 0
        self.sign_time = -1.0
        self.last_good = self.last_hud = self.last_map = -1e5
        self.saw_movement = False
        self.stuck = 0.0
        self.mode = "waiting"

    def step(self, t: float, data: Observation) -> Command:
        """Consume a sample at time t (seconds) and return steer, gas, brake.

        Steering is signed. Both pedals range from 0 to 1. A lost observation
        stream returns neutral when step is called with missing or stale cues.
        """
        dt = clamp(t - self.last, 0.004, 0.12) if self.last is not None else 0.02
        self.last = t
        speed = data["speed"]
        if speed is not None:
            self.speed = speed
            self.last_hud = t
            self.saw_movement |= self.speed > 12
        if self.saw_movement:
            self.stuck = self.stuck + dt if self.speed <= 6 else 0.0

        if data["map_conf"] > 0.14:
            self.last_map = t
        if data["map_conf"] > 0.14 or data["road_conf"] > 0.34:
            self.last_good = t
        if (
            t - self.last_good > 0.14
            or t - self.last_hud > 0.11
            or self.stuck > 2.0
            or (speed is None and data["map_conf"] < 0.14)
        ):
            self.mode = "lost"
            self.steer = 0.0
            return ZERO

        self._filter(t, dt, data)
        sign = self._plan_speed(t, data)
        self._steer(dt, data, sign)

        # Leave a coasting band between throttle release and braking.
        delta = self.target - self.speed
        gas = clamp(0.28 + delta * 0.085, 0.0, 1.0)
        brake = clamp((-delta - 5.0) * 0.049, 0.0, 0.86)
        if self.speed < 38:
            gas, brake = 1.0, 0.0
        return self.steer, gas, brake

    def _filter(self, t: float, dt: float, data: Observation) -> None:
        # Follow increasing bend severity quickly and release it gradually.
        if data["map_conf"] > 0.14:
            tau = 0.075 if self.preview < data["severity"] else 0.32
            self.preview = _approach(self.preview, data["severity"], dt, tau)
            self.near = _approach(self.near, data["near"], dt, 0.055, 9.0)
            heading = math.radians(data["heading_deg"])
            self.yaw = _approach(self.yaw, heading, dt, 0.045, 2.5)
        elif t - self.last_map > 0.16:
            self.near = _approach(self.near, 0.0, dt, 0.15)
            self.yaw = _approach(self.yaw, 0.0, dt, 0.12)

        flow = data.get("flow_px_s")
        if flow is not None and data.get("flow_conf", 0.0) > 0.45:
            self.flow = _approach(self.flow, clamp(flow / 560.0, -1.6, 1.6), dt, 0.085)
        else:
            self.flow = _approach(self.flow, 0.0, dt, 0.12)

        old = self.road
        confidence = data["road_conf"]
        if confidence > 0.095:
            # A roadside gap can resemble open pavement. Suppress a sudden
            # large deflection when the map strongly suggests a straight.
            sight = data["road_rad"]
            if (
                data["map_conf"] > 0.45
                and abs(self.yaw) < 0.14
                and abs(sight) > 0.34
                and abs(sight - old) > 0.24
            ):
                sight = old * 0.88
            self.road = _approach(old, sight, dt, 0.044 / max(confidence, 0.25), 2.5)
        else:
            self.road = _approach(old, 0.0, dt, 0.22)
        self.deriv = _approach(self.deriv, (self.road - old) / dt, dt, 0.095)

    def _plan_speed(self, t: float, data: Observation) -> int:
        """Set the target speed and return the most recent unexpired warning."""
        severity = max(self.preview, abs(self.near), min(1.0, abs(self.yaw) * 1.6))
        if data["warning"]:
            self.corner_sign = data["warning"]
            self.sign_time = t
        sign = self.corner_sign if t - self.sign_time < 0.42 else 0

        # Preview trims entry speed. A tight local bend or limited visibility
        # can impose a lower target even when the distant path is clear.
        target = self.max_speed - (self.max_speed - min(self.max_speed, 106.0)) * severity
        tight = clamp((abs(self.near) - 0.54) / 0.46, 0.0, 1.0)
        target = min(target, 114.0 - 27.0 * tight)
        if abs(sign) == 2:
            target = min(target, 99.0 - 16.0 * tight)
        if t - self.last_map > 0.2:
            target = min(target, 76.0)
        if abs(self.road) > 0.34 or abs(self.yaw) > 0.55:
            target = min(target, 62.0)
        if data["road_conf"] < 0.12 and data["map_conf"] < 0.4:
            target = min(target, 64.0)
        self.target = target
        if abs(self.near) > 0.24:
            self.mode = "bend"
        else:
            self.mode = "approach" if severity > 0.48 else "track"
        return sign

    def _steer(self, dt: float, data: Observation, sign: int) -> None:
        # At the back of a hairpin, a visible edge can point across the turn.
        scale = 0.42 if self.road * self.yaw < 0 and abs(self.yaw) > 0.18 else 1.0
        look = (0.83 * self.road + clamp(0.052 * self.deriv, -0.055, 0.055)) * scale

        # At a switchback, turn in early only if another cue agrees.
        cue = 0.0
        if (
            data["map_conf"] > 0.30
            and abs(self.near) > 0.085
            and self.near * data.get("turn", 0) > 0.05
            and (self.near * sign > 0 or abs(self.near) > 0.32)
        ):
            cue = math.copysign(0.12 * clamp((abs(self.near) - 0.08) / 0.24, 0, 1), self.near)
        if self.near * look < 0 and abs(self.near) > 0.20 and abs(self.yaw) < 0.2:
            look *= 0.32

        # Use camera motion to ease steering as the car aligns with the road.
        ease = 0.092 * self.flow if abs(self.yaw) < 0.38 else 0.0
        demand = self.gain * (look + 0.61 * self.yaw + 0.315 * self.near + cue - ease)
        if self.speed < 20:
            self.road = self.deriv = demand = 0.0
        demand *= clamp((self.speed + 10.0) / 50.0, 0.23, 1.0)
        limit = 0.83 if self.speed < 90 else 0.66
        self.steer = _approach(self.steer, clamp(demand, -limit, limit), dt, 0.032, 3.4)
        if abs(self.steer) < 0.003:
            self.steer = 0.0
