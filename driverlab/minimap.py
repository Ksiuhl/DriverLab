"""Estimate upcoming bends from a rotating map in a 960 × 540 BGR frame.

The blue marker stays centered in a rotating map. Its orientation relative to
the chassis is unverified. Heading describes the ribbon *on screen*. A zero
confidence result means unavailable, including before and after racing.
"""

import math

import cv2 as cv
import numpy as np


_EMPTY = dict(
    confidence=0.0, turn=0.0, severity=0.0, heading=0.0, heading_deg=0.0,
    span_px=0.0, bend_deg=0.0, near_turn=0.0, near_bend_deg=0.0,
)


_CENTER = (93.5, 409.5)
# Locate the two exits from the blue marker on a narrow annulus. On a
# switchback this radius must be smaller than the separation of adjacent legs.
_Y, _X = np.mgrid[399:421, 83:105]
_RING = np.abs(np.hypot(_X - _CENTER[0], _CENTER[1] - _Y) - 7.5) < 1.35
_RING_X = _X[_RING] - 20
_RING_Y = _Y[_RING] - 348
_RING_ANGLE = np.arctan2(_X[_RING] - _CENTER[0], _CENTER[1] - _Y[_RING])


def _exit(ribbon, previous):
    angles = np.sort(_RING_ANGLE[ribbon[_RING_Y, _RING_X]])
    if len(angles) < 6:
        return None
    # Rotate the circular samples so the largest empty arc separates the ends.
    split = int(np.argmax(np.diff(angles, append=angles[0] + math.tau))) + 1
    angles = np.concatenate((angles[split:], angles[:split] + math.tau))
    arcs = np.split(angles, np.flatnonzero(np.diff(angles) > 0.39) + 1)
    candidates = [
        math.remainder(float(a.mean()), math.tau)
        for a in arcs if 6 <= len(a) <= 26 and a[-1] - a[0] < 1.45
    ]
    if not 1 <= len(candidates) <= 2:
        return None
    # Cold starts require an upward-facing branch. With history we can follow
    # the same branch past horizontal, but only if it is still visible.
    origin = 0.0 if previous is None else previous
    ranked = sorted((abs(math.remainder(a - origin, math.tau)), a) for a in candidates)
    if ranked[0][0] > math.radians(56 if previous is None else 50):
        return None
    if len(ranked) == 2 and ranked[1][0] - ranked[0][0] < math.radians(24):
        return None
    return ranked[0][1]


def _trace(bgr, previous=None):
    if getattr(bgr, "shape", ()) != (540, 960, 3):
        return []
    # Reject non-racing screens using the blue marker at the center of the map.
    b, g, r = cv.split(bgr[405:415, 89:100].astype(np.int16))
    blue = (b > 108) & (b - r > 45) & (g - r > 12) & (b - g > 10)
    if not 6 <= np.count_nonzero(blue) <= 42 or blue[2:8, 2:8].sum() < 6:
        return []

    # A tight turn can put the upcoming road below the player on the map.
    b, g, r = cv.split(bgr[348:473, 20:168].astype(np.int16))
    ribbon = (
        (g >= 175) & (r >= 161) & (b >= 125) & (g - b >= 5)
        & (g - b < 60) & (np.abs(g - r) < 24)
    )
    azimuth = _exit(ribbon, previous)
    if azimuth is None:
        return []
    iy, ix = np.nonzero(ribbon)
    if not 45 <= len(ix) < 2800:
        return []
    x, y = ix.astype(np.float32) - 73.5, 61.5 - iy.astype(np.float32)

    # Advance less than a ribbon width at a time. The tightest visible hairpins
    # have a radius of only 7-8 px, so predict the tangent between short chords.
    px, py = 7.5 * math.sin(azimuth), 7.5 * math.cos(azimuth)
    pts = [(0.0, 0.0), (px, py)]
    tangent = last = azimuth
    for _ in range(17):
        tx, ty = math.sin(tangent), math.cos(tangent)
        dx, dy = x - px, y - py
        ahead = dx * tx + dy * ty
        side = dx * ty - dy * tx
        keep = (ahead > 2.0) & (ahead <= 5.0) & (np.abs(side) < 4.5)
        if not 4 <= np.count_nonzero(keep) <= 22:
            break
        nx, ny = float(x[keep].mean()), float(y[keep].mean())
        chord = math.atan2(nx - px, ny - py)
        change = math.remainder(chord - last, math.tau)
        tangent = chord + max(-0.48, min(0.48, 0.8 * change))
        last = chord
        px, py = nx, ny
        pts.append((px, py))
    return pts


def _bearing(p, q):
    return math.atan2(q[0] - p[0], q[1] - p[1])


def _cue(pts):
    """Return a signed bend strength, its magnitude and a cue reliability.

    Positive angles and turns are right. Heading is in radians. Turn forecasts
    the strongest bend within ~65 map pixels for speed planning. Near_turn
    measures the immediate bend through ~28 px. These can have opposite signs
    at a switchback. Neither signal is a steering command.
    """
    if len(pts) < 8:
        return _EMPTY.copy()

    heading = _bearing(pts[0], pts[4])
    span = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    # Successive local chords prevent one bend from canceling its opposite.
    # Accumulate short changes to preserve sign past 180 degrees.
    bend, peak, delta = 0.0, 0.0, 0.0
    last = heading
    for i in range(7, len(pts)):
        angle = _bearing(pts[i - 5], pts[i])
        delta += math.degrees(math.remainder(angle - last, 2 * math.pi))
        last = angle
        if i == 7:
            near = delta
        weight = 1.0 - 0.03 * max(0, i - 10)
        if abs(delta) * weight > peak:
            bend, peak = delta, abs(delta) * weight
    severity = min(1.0, max(0.0, (peak - 4.0) / 55.0))
    near_turn = math.copysign(min(1.0, max(0.0, (abs(near) - 4.0) / 36.0)), near)
    confidence = max(0.0, min(0.96, (span - 14.0) / 38.0))
    return dict(
        confidence=confidence,
        turn=math.copysign(severity, bend),
        severity=severity,
        heading=heading,
        heading_deg=math.degrees(heading),
        span_px=span,
        bend_deg=bend,
        near_turn=near_turn,
        near_bend_deg=near,
    )


def preview(bgr):
    """Single frame cue. Without history a sideways map may be ambiguous."""
    return _cue(_trace(bgr))


class Tracker:
    """Orient the map from successive visible exits. Never hold a stale cue."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._exit_angle = None

    def update(self, bgr):
        pts = _trace(bgr, self._exit_angle)
        cue = _cue(pts)
        self._exit_angle = _bearing(pts[0], pts[1]) if cue["confidence"] > 0 else None
        return cue
