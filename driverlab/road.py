"""Estimate where a virtual road leads from asphalt, paint and shoulder contrast."""

from math import atan2

import cv2 as cv
import numpy as np


def _surfaces(patch, chase):
    """Return horizontal evidence for pavement and yellow center paint."""
    b, g, r = cv.split(patch.astype(np.float32))
    gray = (g * 2 + r + b) * 0.25

    def mean(image):
        return cv.blur(image, (7, 5))

    # Favor nearly neutral colors with little local grain, even in shade.
    base = mean(gray)
    sigma = cv.sqrt(cv.max(mean(gray * gray) - base * base, 0))
    chroma = cv.max(cv.absdiff(g, r), cv.absdiff(g, b))
    cost = mean(cv.min(chroma / (7.0 + 0.057 * base), 2.0))
    cost += cv.min(sigma / (5.0 + 0.055 * base), 2.5)
    pavement = np.clip(1.9 - cost, -1.4, 1.0)
    pavement[(base < 13) | (base > 222)] = -1.0
    paint = (
        (r - b > 27) & (g - b > 12) & (r > g + 4)
        & (r > 65) & (r - g < 0.52 * (r - b) + 12)
    ).astype(np.float32)

    # Downweight the map area and mask the lower corners in bumper view.
    pavement[:, :110] = np.minimum(pavement[:, :110], 0.95)
    if not chase:
        for evidence in (pavement, paint):
            evidence[39:, :91] = 0
            evidence[39:, 345:] = 0
    return pavement, paint


# Scan at half resolution. Broadcasting scores every center and half-width pair.
_WIDTHS = np.arange(34, 205, 10)[:, None]
_CENTERS = np.arange(42, 440, 3)[None, :]
_LEFT = _CENTERS - _WIDTHS
_RIGHT = _CENTERS + _WIDTHS


def _area(prefix, start, stop):
    """Average each candidate interval, treating off-screen pixels as zero."""
    total = prefix[np.clip(stop, 0, 480)] - prefix[np.clip(start, 0, 480)]
    return total / np.maximum(1, stop - start)


def locate(frame, chase=False):
    """Estimate road center in a 960 × 540 BGR frame. Positive offsets point right.

    Select chase mode to keep the player's car below the sampling region.
    The bearing is a screen-space angle in radians. Each diagnostic row gives
    image y, center offset, confidence, half-width in pixels and paint strength.
    A confidence of zero indicates that the estimate is unavailable.
    """
    top, bottom = (250, 302) if chase else (252, 396)
    patch = cv.resize(
        frame[top:bottom], (480, (bottom - top) // 2), interpolation=cv.INTER_AREA
    )
    pavement, paint = _surfaces(patch, chase)
    height = pavement.shape[0]
    bands = 5 if chase else 9
    rows = []
    last = 240

    # Fit the closest band first. A confident match guides the next band.
    for k in range(bands - 1, -1, -1):
        start = k * height // bands
        stop = (k + 1) * height // bands
        y = top + start + stop
        prefix = np.r_[0.0, np.cumsum(pavement[start:stop].mean(axis=0))]
        middle = _area(prefix, _LEFT, _RIGHT)
        edges = _area(prefix, _LEFT - 22, _LEFT) + _area(prefix, _RIGHT, _RIGHT + 22)
        expected = (y - 217) * 1.05 if chase else (y - 242) * 1.54
        line = cv.blur(paint[start:stop].mean(axis=0).reshape(1, -1), (11, 1)).ravel()
        strength = np.minimum(1.0, line[_CENTERS] * 5.0)
        scores = (
            middle - 0.21 * edges + 0.60 * strength
            - 0.0019 * abs(_WIDTHS - expected)
            - 0.00085 * abs(_CENTERS - 240)
            - 0.0024 * abs(_CENTERS - last)
        )
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        x = int(_CENTERS[0, j])
        marker = float(strength[0, j])
        evidence = 0.68 * middle[i, j] - 0.14 * edges[i, j] + 0.36 * strength[0, j]
        confidence = float(np.clip(evidence, 0, 1))
        if confidence < 0.17:
            continue
        if edges[i, j] > 0.84 and marker < 0.15:
            confidence *= 0.3
        if confidence > 0.26:
            last = x
        rows.append([y, x * 2 - 480, confidence, int(_WIDTHS[i, 0]) * 2, marker])

    if not rows:
        return dict(bearing=0.0, confidence=0.0, offset_px=0.0, rows=[])

    # Reduce the influence of isolated bands far from the initial fit.
    weights = np.array([p[2] ** 2 * (1 if 265 < p[0] < 328 else 0.55) for p in rows])
    dx = np.array([p[1] for p in rows])
    center = float(np.average(dx, weights=weights))
    weights *= np.minimum(1.0, 85.0 / (1 + abs(dx - center)))
    shift = float(np.average(dx, weights=weights))
    confidence = min(1.0, float(weights.sum() / (bands * 0.32)))
    return dict(bearing=atan2(shift, 540.0), confidence=confidence, offset_px=shift, rows=rows)
