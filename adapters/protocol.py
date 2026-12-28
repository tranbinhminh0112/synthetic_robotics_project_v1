"""Wire format between the simulator and a model policy server.

The three VLN models live in three incompatible Python environments
(StreamVLN on 3.9, InternNav on 3.10, TIC-VLA in its own miniforge env) while
the simulator needs 3.13 and torch 2.14. They cannot share a process, so the
model runs behind a socket and the simulator talks to it. Both upstreams ship
an HTTP server of their own for exactly this reason
(``http_internvla_server.py``, ``http_realworld_server.py``).

Standard library only, and no syntax newer than 3.9, so this module imports
unchanged on every environment in the project.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Dict, Optional

import numpy as np

PROTOCOL_VERSION = 1

# What a backend may return. The server returns raw model output; turning it
# into a twist happens on the simulator side, where the robot's pose is known.
KIND_DISCRETE = "discrete"       # a list of action codes
KIND_TRAJECTORY = "trajectory"   # points in the robot's body frame, metres
KIND_IDLE = "idle"               # the model did not run on this step
KIND_ERROR = "error"


def encode_array(a: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Base64 the raw buffer. No image codec, so no codec dependency to match
    across four environments, and no lossy step to argue about later."""
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    return {"b64": base64.b64encode(a.tobytes()).decode("ascii"),
            "shape": list(a.shape), "dtype": str(a.dtype)}


def decode_array(d: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if d is None:
        return None
    buf = base64.b64decode(d["b64"])
    return np.frombuffer(buf, dtype=np.dtype(d["dtype"])).reshape(tuple(d["shape"]))


def encode_request(step_index: int, rgb: np.ndarray, depth: Optional[np.ndarray],
                   position_xy, yaw_rad: float,
                   camera_height_m: Optional[float] = None,
                   extra: Optional[Dict[str, Any]] = None) -> bytes:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "step_index": int(step_index),
        "rgb": encode_array(rgb),
        "depth": encode_array(depth),
        "pose": {"xy": [float(position_xy[0]), float(position_xy[1])],
                 "yaw": float(yaw_rad),
                 "camera_height_m": camera_height_m},
        "extra": extra or {},
    }
    return json.dumps(payload).encode("utf-8")


def decode_request(body: bytes) -> Dict[str, Any]:
    d = json.loads(body.decode("utf-8"))
    if d.get("protocol") != PROTOCOL_VERSION:
        raise ValueError(f"protocol mismatch: {d.get('protocol')} != {PROTOCOL_VERSION}")
    d["rgb"] = decode_array(d["rgb"])
    d["depth"] = decode_array(d["depth"])
    return d


def make_response(kind: str, *, actions=None, points_body=None, stop: bool = False,
                  model_ran: bool = False, latency_s: float = 0.0,
                  raw_text: str = "", info: Optional[Dict[str, Any]] = None
                  ) -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL_VERSION,
        "kind": kind,
        "actions": list(actions) if actions is not None else None,
        "points_body": ([[float(p[0]), float(p[1])] for p in points_body]
                        if points_body is not None else None),
        "stop": bool(stop),
        "model_ran": bool(model_ran),
        "latency_s": float(latency_s),
        "raw_text": raw_text,
        "info": info or {},
    }
