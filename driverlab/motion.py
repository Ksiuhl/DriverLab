"""Measure apparent camera motion from consecutive simulation frames.

Positive flow means scenery moved left (the view turned right). Units are pixels per
second in the original 960-wide image. Perspective and zoom affect the estimate.
"""

import math

import cv2 as cv
import numpy as np


_LK = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 12, 0.025),
)
_WINDOW = cv.createHanningWindow((304, 72), cv.CV_32F)
_NONE = dict(flow_px_s=None, flow_conf=0.0)


def _corners(gray):
    # Balanced central and roadside samples. A high-contrast wall on one side
    # would otherwise starve tracking on the opposite side of a bend.
    pts = []
    for left in range(0, 304, 76):
        patch = gray[6:-6, left + 5:left + 71]
        part = cv.goodFeaturesToTrack(patch, 16, 0.02, 5, blockSize=3)
        if part is not None:
            part[:, 0, 0] += left + 5
            part[:, 0, 1] += 6
            pts.append(part)
    if not pts:
        return None
    pts = np.concatenate(pts)
    # Exclude the fixed turn-warning diamond near the top center.
    return pts[(np.abs(pts[:, 0, 0] - 151.5) > 27) | (pts[:, 0, 1] > 27)]


def _measure(prev, current, dt):
    p = _corners(prev)
    if p is None or len(p) < 10:
        return _NONE.copy()
    # A coarse, image-wide estimate seeds large shifts on dropped frames or
    # fast hairpins. The actual measurement still comes from sparse tracks.
    (sx, sy), strength = cv.phaseCorrelate(
        prev.astype(np.float32), current.astype(np.float32), _WINDOW
    )
    seed = strength > 0.18 and 5 < abs(sx) < 72 and abs(sy) < 20
    offset = np.array((sx, sy), np.float32)
    flags = cv.OPTFLOW_USE_INITIAL_FLOW if seed else 0
    q, ok, err = cv.calcOpticalFlowPyrLK(
        prev, current, p, p + offset if seed else None, flags=flags, **_LK
    )
    good = (
        (ok[:, 0] != 0) & (err[:, 0] < 22)
        & (q[:, 0, 0] > 4) & (q[:, 0, 0] < 300)
        & (q[:, 0, 1] > 4) & (q[:, 0, 1] < 68)
    )
    if np.count_nonzero(good) < 10:
        return _NONE.copy()
    a, b = p[good], q[good]
    # Check that each track returns to within a pixel of its starting point.
    back, ok, _ = cv.calcOpticalFlowPyrLK(
        current, prev, b, b - offset if seed else None, flags=flags, **_LK
    )
    keep = (ok[:, 0] != 0) & (np.sum((back[:, 0] - a[:, 0]) ** 2, axis=1) < 1.0)
    x = a[keep, 0, 0] - 151.5
    dx = b[keep, 0, 0] - a[keep, 0, 0]
    left, right = x < -6, x > 6
    balanced = min(np.count_nonzero(left), np.count_nonzero(right))
    if balanced < 4 or len(dx) < 10:
        return _NONE.copy()

    # Forward expansion contributes dx = scale*x. Interpolate each opposing
    # pair to the optical center, then take the median to reject movers and
    # parallax. A one-sided fit would confuse forward speed with turning.
    xl, xr = x[left, None], x[right]
    intercepts = (dx[left, None] * xr - dx[right] * xl) / (xr - xl)
    shift = float(np.median(intercepts))
    scatter = float(np.median(np.abs(intercepts - shift)))
    agreement = 1.0 / (1.0 + (scatter / (1.25 + 0.12 * abs(shift))) ** 2)
    score = min(1.0, balanced / 12.0, len(dx) / (0.65 * len(p))) * agreement
    if score < 0.38:
        return _NONE.copy()
    return dict(flow_px_s=-2.0 * shift / dt, flow_conf=score)


class Motion:
    """Supply successive BGR frames with monotonic timestamps in seconds.

    Missing measurements always return flow_px_s=None and flow_conf=0. Repeated
    captures do not collapse elapsed time between two distinct rendered frames.
    """

    def __init__(self):
        self._prev = None
        self._stamp = None

    def update(self, frame, stamp):
        if (
            getattr(frame, "shape", ()) != (540, 960, 3)
            or frame.dtype != np.uint8
            or stamp is None
            or not math.isfinite(stamp)
        ):
            self._prev = self._stamp = None
            return _NONE.copy()
        # Only retain a half-resolution grayscale strip around the horizon.
        gray = cv.cvtColor(frame[160:304, 176:784], cv.COLOR_BGR2GRAY)
        gray = cv.resize(gray, (304, 72), interpolation=cv.INTER_AREA)
        prev = self._prev
        dt = stamp - self._stamp if prev is not None else 0.0
        if 0.0 < dt <= 0.12 and (dt < 0.002 or np.array_equal(prev, gray)):
            return _NONE.copy()
        self._prev, self._stamp = gray, stamp
        if dt <= 0.0 or dt > 0.12:
            return _NONE.copy()
        return _measure(prev, gray, dt)
