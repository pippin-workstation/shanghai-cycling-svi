"""Road axis of an equirectangular panorama from its segmentation.

Along the road, road pixels reach close to the horizon; across it they stop a
few metres away. The road fraction in a band just below the horizon, summed
over opposite directions, therefore peaks at the road axis. The axis is
returned as a yaw from the panorama centre (degrees, in [-90, 90)); the
caller decides which end is "forward".
"""
from __future__ import annotations

import numpy as np

from svipipe.cv.segment import IDX


def road_axis(mask: np.ndarray, band_deg: tuple[float, float] = (-15.0, -1.0),
              smooth_deg: float = 6.0, road_ids: tuple[int, ...] = (IDX["road"],)) -> tuple[float, float]:
    """(axis yaw from the centre in [-90, 90), strength); NaN yaw if no road in the band."""
    h, w = mask.shape
    lat = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    rows = (lat >= band_deg[0]) & (lat <= band_deg[1])
    if not rows.any():
        return float("nan"), 0.0
    frac = np.isin(mask[rows], road_ids).mean(axis=0)
    k = max(1, int(round(smooth_deg / 360.0 * w)))
    kernel = np.ones(k) / k
    padded = np.concatenate([frac[-k:], frac, frac[:k]])
    smooth = np.convolve(padded, kernel, mode="same")[k:-k]
    axial = smooth + np.roll(smooth, -(w // 2))       # direction plus its opposite
    half = axial[: w // 2]
    if half.max() <= 0:
        return float("nan"), 0.0
    # Peak position refined by a weighted centroid within +-20 deg of the maximum
    # (a plain argmax picks the left edge of flat-topped peaks).
    x0 = int(np.argmax(half))
    m = w // 2
    win = int(round(20.0 / 360.0 * w))
    offs = np.arange(-win, win + 1)
    wts = np.clip(half[(x0 + offs) % m] - np.median(half), 0.0, None)
    x = x0 + (float((offs * wts).sum() / wts.sum()) if wts.sum() > 0 else 0.0)
    yaw = (x + 0.5) / w * 360.0 - 180.0               # column -> yaw from the centre
    yaw = (yaw + 90.0) % 180.0 - 90.0
    strength = float((half.max() - np.median(half)) / 2.0)
    return float(yaw), strength


def axial_mean(yaw_deg: np.ndarray) -> tuple[float, float]:
    """Mean direction (mod 180, in [-90, 90)) and resultant length R of axial data."""
    a = np.radians(2.0 * np.asarray(yaw_deg, dtype=float))
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float("nan"), 0.0
    c, s = np.cos(a).mean(), np.sin(a).mean()
    mean = np.degrees(np.arctan2(s, c)) / 2.0
    return float((mean + 90.0) % 180.0 - 90.0), float(np.hypot(c, s))
