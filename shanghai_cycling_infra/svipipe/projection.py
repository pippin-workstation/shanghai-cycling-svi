"""Equirectangular panorama -> rectilinear (pinhole) views.

Conventions
- Column x of a W-wide panorama is longitude theta = (x + 0.5) / W * 360 - 180
  degrees, so the image centre (theta = 0) is the "panorama forward" direction.
- Positive yaw turns right (clockwise seen from above); positive pitch looks up.
- `fov` is the horizontal field of view of the output view.
- Yaw only shifts columns, so the sampling maps are built once per
  (size, fov, pitch) and shifted for each panorama and view.
"""
from __future__ import annotations

import cv2
import numpy as np

INTERPOLATION = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def view_maps(pano_w: int, pano_h: int, out_w: int, out_h: int,
              fov_deg: float, pitch_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Sampling maps (float32, for cv2.remap) of a view at yaw 0."""
    f = (out_w / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    u = np.arange(out_w, dtype=np.float64) + 0.5 - out_w / 2.0
    v = out_h / 2.0 - (np.arange(out_h, dtype=np.float64) + 0.5)
    x, y = np.meshgrid(u, v)
    z = np.full_like(x, f)
    p = np.radians(pitch_deg)
    y2 = y * np.cos(p) + z * np.sin(p)
    z2 = -y * np.sin(p) + z * np.cos(p)
    theta = np.arctan2(x, z2)
    phi = np.arctan2(y2, np.hypot(x, z2))
    map_x = np.mod((theta / (2.0 * np.pi) + 0.5) * pano_w - 0.5, pano_w)
    map_y = np.clip((0.5 - phi / np.pi) * pano_h - 0.5, 0.0, pano_h - 1.0)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def shift_yaw(map_x: np.ndarray, pano_w: int, yaw_deg: float) -> np.ndarray:
    """Rotate a view horizontally by `yaw_deg` (shift the column map)."""
    yaw = float(yaw_deg) % 360.0
    if yaw == 0.0:
        return map_x
    dx = np.float32(yaw / 360.0 * pano_w)
    return np.mod(map_x + dx, np.float32(pano_w)).astype(np.float32)


def render(pano: np.ndarray, map_x: np.ndarray, map_y: np.ndarray,
           interpolation: str = "linear") -> np.ndarray:
    """Sample a view; columns wrap around the panorama seam."""
    return cv2.remap(pano, map_x, map_y, interpolation=INTERPOLATION[interpolation],
                     borderMode=cv2.BORDER_WRAP)


def render_view(pano: np.ndarray, yaw_deg: float, fov_deg: float, out_w: int, out_h: int,
                pitch_deg: float = 0.0, interpolation: str = "linear") -> np.ndarray:
    """One-off convenience wrapper (stages reuse cached maps instead)."""
    h, w = pano.shape[:2]
    mx, my = view_maps(w, h, out_w, out_h, fov_deg, pitch_deg)
    return render(pano, shift_yaw(mx, w, yaw_deg), my, interpolation)
