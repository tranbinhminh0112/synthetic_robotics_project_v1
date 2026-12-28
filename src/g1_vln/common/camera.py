"""Pinhole camera model and body/camera/pixel conversions.

Conventions (shared by every Stage 1 adapter):

* Body frame: x forward, y left, z up, origin on the ground under the camera.
* Camera frame: OpenCV (X right, Y down, Z along the optical axis), mounted
  ``height_m`` above the ground and pitched down by ``pitch_rad`` (0 = level).
* Pixels: ``u`` = column, ``v`` = row, origin top-left.

Kept dependency-free (numpy only, Python 3.9+) so both the Habitat env and the
model envs can import it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    width: int
    height: int
    hfov_deg: float
    height_m: float
    pitch_rad: float = 0.0

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic, same formula as InternNav's get_intrinsic_matrix."""
        fx = (self.width / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))
        return np.array([
            [fx, 0.0, (self.width - 1.0) / 2.0],
            [0.0, fx, (self.height - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ])

    def pitched(self, pitch_deg_down: float) -> "PinholeCamera":
        return PinholeCamera(self.width, self.height, self.hfov_deg, self.height_m, math.radians(pitch_deg_down))

    def ground_to_pixel(self, points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project ground points (N, 2) in the body frame to pixels (N, 2) and a visibility mask."""
        K = self.K
        forward, left = points_xy[:, 0], points_xy[:, 1]
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        X = -left
        Y = -forward * s + self.height_m * c
        Z = forward * c + self.height_m * s
        visible = Z > 0.05
        Z_safe = np.where(visible, Z, 1.0)
        uv = np.stack([K[0, 0] * X / Z_safe + K[0, 2], K[1, 1] * Y / Z_safe + K[1, 2]], axis=1)
        return uv, visible

    def pixel_to_body(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Back-project a pixel with z-depth (meters) to a body-frame point (forward, left, up rel. camera)."""
        K = self.K
        X = (u - K[0, 2]) * depth_m / K[0, 0]
        Y = (v - K[1, 2]) * depth_m / K[1, 1]
        Z = depth_m
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        return np.array([Z * c - Y * s, -X, -Y * c - Z * s])

    def to_json(self) -> dict:
        return {
            "width": self.width, "height": self.height, "hfov_deg": self.hfov_deg,
            "height_m": self.height_m, "pitch_deg_down": math.degrees(self.pitch_rad),
            "K": self.K.tolist(),
        }


# Camera used by InternNav's VLN-CE Habitat evaluation (vln_r2r.yaml + habitat defaults).
INTERNNAV_VLNCE_CAMERA = PinholeCamera(width=640, height=480, hfov_deg=79.0, height_m=1.25)
# The evaluator executes LOOKDOWN twice with tilt_angle=15 before asking S2 for a pixel goal.
INTERNNAV_LOOK_DOWN_DEG = 30.0


def heading_deg(xy) -> float:
    return math.degrees(math.atan2(xy[1], xy[0]))


def angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)
