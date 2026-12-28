"""Common interface between a VLN model and the G1's velocity controller.

Every model in this benchmark produces something different -- discrete tokens,
a pixel goal that becomes a trajectory, or waypoints -- and the robot accepts
exactly one thing: a body-frame twist at 50 Hz. An adapter is the piece that
converts one into the other, and it is the piece most likely to be silently
wrong, so the conversions here are written out rather than buried.

What an adapter may and may not see
-----------------------------------
`Observation` carries the camera and the robot's own pose. The pose is
proprioception: a real G1 has an IMU and leg odometry, so a controller is
entitled to it. The map, the goal position and the A* route are NOT in
`Observation` and must never reach an adapter -- those are the oracle's, and
leaking them would make every metric meaningless.

The two conversions
-------------------
*Discrete action* (``forward 0.25 m``, ``turn 15 deg``) becomes a twist held
for as long as that action needs. Forward is simple: 0.25 m at 0.5 m/s is
0.5 s. Turning is not, because of a measured property of our walking policy
(NOTES P-1.1-d): it does not rotate at all below about 0.3 m/s of forward
speed. A turn therefore has to be executed as an **arc**, and the adapter
reports the forward distance that arc adds, rather than pretending the robot
turned in place.

*Waypoint or trajectory* becomes a twist through a proportional pursuit
controller: turn toward the point, walk when roughly facing it.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The discrete vocabulary both InternVLA-N1 and StreamVLN emit. The semantics
# are the models' own: StreamVLN's prompt states "15 degrees" and "25
# centimeters" in so many words, and InternNav's Habitat evaluator uses the
# same numbers (see docs/internvla_io.md, docs/streamvln_io.md).
STOP, FORWARD, TURN_LEFT, TURN_RIGHT, LOOK_DOWN = 0, 1, 2, 3, 5
DISCRETE_NAMES = {STOP: "STOP", FORWARD: "FORWARD", TURN_LEFT: "TURN_LEFT",
                  TURN_RIGHT: "TURN_RIGHT", LOOK_DOWN: "LOOK_DOWN"}


@dataclass
class Observation:
    """One control step as the adapter sees it."""

    rgb: Optional[np.ndarray]             # (H, W, 3) uint8; None when the
                                          # adapter said it would not look
    depth: Optional[np.ndarray]           # (H, W) float32, metres; NaN = no return
    step_index: int                       # control steps since the episode reset
    t_s: float                            # seconds since the episode reset
    # Proprioception, not oracle knowledge.
    position_xy: Tuple[float, float]
    yaw_rad: float
    camera_height_m: Optional[float] = None
    camera_pitch_rad: float = 0.0
    intrinsics: Optional[np.ndarray] = None
    # Measured forward speed. The minimum command that produces motion depends
    # on whether the robot is already walking, so the controller needs this.
    speed_mps: float = 0.0


@dataclass
class VelocityCommand:
    """What the walking policy consumes, plus why the adapter chose it."""

    vx: float = 0.0            # m/s, forward
    vy: float = 0.0            # m/s, left
    yaw_rate: float = 0.0      # rad/s, positive = left
    stop: bool = False         # the model asked to stop; the episode may end

    source: str = ""           # "discrete:FORWARD", "trajectory", "idle", ...
    model_ran: bool = False    # did the network run on this step
    latency_s: float = 0.0     # inference time on this step only
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ArcTurnBudget:
    """Bookkeeping for one discrete turn executed as an arc.

    Our policy cannot rotate while standing still, so a nominal in-place turn
    is run at `vx` until the measured yaw change reaches the target. The
    forward distance that costs is recorded, not hidden.
    """

    target_yaw_delta: float
    direction: int                 # +1 left, -1 right
    start_yaw: float
    start_xy: Tuple[float, float]
    accumulated: float = 0.0
    steps: int = 0


class PolylineFollower:
    """Pure pursuit along a polyline.

    Chasing waypoints one at a time does not work here. The walking policy
    cannot turn on the spot, so its tightest arc has radius
    ``turn_min_vx / max_yaw_rate`` -- 0.5 m with our numbers. A waypoint
    tolerance smaller than that radius is unreachable: the robot circles the
    point forever without entering the disc, which is exactly how the first
    oracle run stalled 0.35 m from a 0.30 m tolerance.

    Pure pursuit avoids the problem by construction: the target is always a
    point a fixed distance *ahead along the path*, so it recedes as the robot
    advances and is never something the robot has to hit.
    """

    def __init__(self, points: Sequence[Sequence[float]], lookahead_m: float,
                 goal_tol_m: float) -> None:
        self.pts = [(float(p[0]), float(p[1])) for p in points]
        self.lookahead = float(lookahead_m)
        self.goal_tol = float(goal_tol_m)
        self.seg_len = [math.dist(a, b) for a, b in zip(self.pts, self.pts[1:])]
        self.cum = [0.0]
        for d in self.seg_len:
            self.cum.append(self.cum[-1] + d)
        self.total = self.cum[-1] if self.cum else 0.0
        # Progress never goes backwards, so a loop in the route cannot make the
        # robot re-target a part of it that it already walked.
        self._min_seg = 0

    def __len__(self) -> int:
        return len(self.pts)

    def _project(self, pos: Tuple[float, float]) -> Tuple[int, float, float]:
        """Closest point on the polyline at or after the current segment."""
        best = (self._min_seg, 0.0, float("inf"))
        for i in range(self._min_seg, max(self._min_seg + 1, len(self.seg_len))):
            if i >= len(self.seg_len):
                break
            a, b = self.pts[i], self.pts[i + 1]
            L = self.seg_len[i]
            if L < 1e-9:
                continue
            tx, ty = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            u = (pos[0] - a[0]) * tx + (pos[1] - a[1]) * ty
            u = max(0.0, min(L, u))
            px, py = a[0] + tx * u, a[1] + ty * u
            d = math.dist(pos, (px, py))
            if d < best[2]:
                best = (i, u, d)
        self._min_seg = best[0]
        return best

    def progress_m(self, pos: Tuple[float, float]) -> float:
        i, u, _ = self._project(pos)
        return self.cum[i] + u if i < len(self.cum) else self.total

    def point_at(self, s: float) -> Tuple[float, float]:
        if not self.pts:
            return (0.0, 0.0)
        s = max(0.0, min(self.total, s))
        for i, L in enumerate(self.seg_len):
            if s <= self.cum[i] + L or i == len(self.seg_len) - 1:
                a, b = self.pts[i], self.pts[i + 1]
                u = (s - self.cum[i]) / L if L > 1e-9 else 0.0
                u = max(0.0, min(1.0, u))
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
        return self.pts[-1]

    def target(self, pos: Tuple[float, float]) -> Tuple[Tuple[float, float], float, bool]:
        """Return (target point, metres of path left, finished)."""
        if len(self.pts) < 2:
            end = self.pts[-1] if self.pts else pos
            return end, math.dist(pos, end), math.dist(pos, end) <= self.goal_tol
        s = self.progress_m(pos)
        remaining = self.total - s
        finished = (remaining <= self.goal_tol
                    and math.dist(pos, self.pts[-1]) <= self.goal_tol)
        return self.point_at(s + self.lookahead), remaining, finished


class VLNAdapter(ABC):
    """Base class. Subclasses own their own history; the runner owns the clock.

    History is deliberately NOT passed in. Each model handles it differently --
    InternVLA-N1 rebuilds a prompt from a linspace subsample, StreamVLN keeps a
    KV cache and resets it every 32 steps -- and forcing a common history object
    on them would mean one of them runs out of distribution. The runner feeds
    one observation per step; the adapter remembers whatever its model needs.
    """

    name: str = "base"

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        ctrl = cfg.get("control", {})
        self.control_dt: float = float(ctrl.get("control_dt", 0.02))
        self.forward_speed: float = float(ctrl.get("forward_speed", 0.5))
        self.forward_step_m: float = float(ctrl.get("forward_step_m", 0.25))
        self.turn_angle_rad: float = math.radians(float(ctrl.get("turn_angle_deg", 15.0)))
        self.turn_yaw_rate: float = float(ctrl.get("turn_yaw_rate", 0.6))
        # Measured floor from NOTES P-1.1-d: below this forward speed the
        # policy's yaw tracking collapses to roughly zero.
        self.turn_min_vx: float = float(ctrl.get("turn_min_vx", 0.45))
        # Forward speed used while executing a model's DISCRETE "turn 15 deg".
        # This is where drift matters: the model believes it rotated in place,
        # so whatever the robot travels during the turn is error the model
        # cannot see. It is a different number from the pursuit floor, which
        # exists only to make path following converge.
        # A turn the robot stops executing must not hold the adapter forever:
        # it never reports "done", the model is never asked again, and the
        # stuck detector ends the episode (NOTES P-1.11-f). Give up after this.
        self.turn_timeout_steps: int = int(ctrl.get("turn_timeout_steps", 200))
        self._turn_timeouts = 0
        self.turn_vx_discrete: float = float(
            ctrl.get("turn_vx_discrete", ctrl.get("turn_min_vx", 0.45)))
        # Once the gait is running, a lower floor still tracks yaw (the sweep in
        # NOTES P-1.1-d held 0.46 rad/s at a 0.3 m/s command), and a lower floor
        # means a tighter arc, which matters at a 1 m doorway.
        self.turn_min_vx_moving: float = float(
            ctrl.get("turn_min_vx_moving", 0.30))
        self.moving_speed_threshold: float = float(
            ctrl.get("moving_speed_threshold", 0.20))
        self.max_vx: float = float(ctrl.get("max_vx", 0.6))
        self.max_yaw_rate: float = float(ctrl.get("max_yaw_rate", 0.6))
        self.pursuit_k_yaw: float = float(ctrl.get("pursuit_k_yaw", 1.5))
        self.pursuit_face_rad: float = float(ctrl.get("pursuit_face_rad", 0.35))
        self.pursuit_tol_m: float = float(ctrl.get("pursuit_tol_m", 0.30))
        self.pursuit_slow_m: float = float(ctrl.get("pursuit_slow_m", 0.8))
        # Must exceed the minimum turning radius turn_min_vx / max_yaw_rate,
        # or the robot circles its own target. See PolylineFollower.
        self.lookahead_m: float = float(ctrl.get("lookahead_m", 1.0))
        self.goal_tol_m: float = float(ctrl.get("goal_tol_m", 0.6))

        self.instruction: str = ""
        self.step_index: int = 0
        self.latencies: List[float] = []
        # Discrete actions waiting to be executed, and the one in progress.
        self._queue: List[int] = []
        self._forward_steps_left: int = 0
        self._arc: Optional[ArcTurnBudget] = None
        self._arc_cost_m: List[float] = []
        self._stop_requested: bool = False

    # ---------------------------------------------------------------- lifecycle

    def reset(self, instruction: str) -> None:
        self.instruction = self._normalise_instruction(instruction)
        self.step_index = 0
        self.latencies = []
        self._queue = []
        self._forward_steps_left = 0
        self._arc = None
        self._arc_cost_m = []
        self._turn_timeouts = 0
        self._stop_requested = False
        self._reset_model()

    @abstractmethod
    def _reset_model(self) -> None:
        """Clear whatever state the wrapped model keeps between episodes."""

    def wants_frame(self, step_index: int) -> bool:
        """Will this adapter look at the camera on this step?

        Rendering costs 1-3 ms per camera pass and an episode is 2000 steps, so
        rendering frames nobody reads is the single easiest thing to stop doing.
        The runner asks before rendering.
        """
        return True

    @abstractmethod
    def step(self, obs: Observation) -> VelocityCommand:
        """Return the twist to hold for one control step."""

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _normalise_instruction(instruction: str) -> str:
        """Both models substitute into the literal '<instruction>.' in their
        prompt, so an instruction without a final full stop leaves the
        placeholder in place. See docs/internvla_io.md and docs/streamvln_io.md.
        """
        text = instruction.strip()
        if text and text[-1] not in ".!?":
            text += "."
        return text

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def forward_steps(self) -> int:
        """Control steps needed to cover one discrete forward action."""
        return max(1, int(round(self.forward_step_m / (self.forward_speed * self.control_dt))))

    def queue_discrete(self, actions: List[int]) -> None:
        """Accept a model's discrete action sequence.

        LOOK_DOWN is dropped here: it is a request to tilt the camera, not a
        motion command, and treating it as one would stall the robot forever.
        Adapters whose model can emit it must handle it before calling this.
        """
        self._queue.extend(a for a in actions if a != LOOK_DOWN)

    def has_pending(self) -> bool:
        return bool(self._queue) or self._forward_steps_left > 0 or self._arc is not None

    def drive_discrete(self, obs: Observation) -> Optional[VelocityCommand]:
        """Advance the discrete action currently being executed, if any."""
        # A forward action in progress.
        if self._forward_steps_left > 0:
            self._forward_steps_left -= 1
            return VelocityCommand(vx=self.forward_speed, yaw_rate=0.0,
                                   source="discrete:FORWARD",
                                   info={"steps_left": self._forward_steps_left})

        # A turn in progress: run the arc until the measured yaw change is done.
        if self._arc is not None:
            arc = self._arc
            turned = abs(self._wrap(obs.yaw_rad - arc.start_yaw))
            arc.steps += 1
            if arc.steps > self.turn_timeout_steps:
                self._turn_timeouts += 1
                self._arc = None
                return None
            if turned >= arc.target_yaw_delta:
                cost = math.dist(obs.position_xy, arc.start_xy)
                self._arc_cost_m.append(cost)
                self._arc = None
                return None
            return VelocityCommand(
                vx=self.turn_vx_discrete,
                yaw_rate=arc.direction * self.turn_yaw_rate,
                source="discrete:TURN",
                info={"turned_rad": turned, "target_rad": arc.target_yaw_delta,
                      "turn_vx": self.turn_vx_discrete},
            )

        if not self._queue:
            return None

        action = self._queue.pop(0)
        if action == STOP:
            self._stop_requested = True
            return VelocityCommand(stop=True, source="discrete:STOP")
        if action == FORWARD:
            self._forward_steps_left = self.forward_steps() - 1
            return VelocityCommand(vx=self.forward_speed, source="discrete:FORWARD",
                                   info={"steps_left": self._forward_steps_left})
        if action in (TURN_LEFT, TURN_RIGHT):
            self._arc = ArcTurnBudget(
                target_yaw_delta=self.turn_angle_rad,
                direction=1 if action == TURN_LEFT else -1,
                start_yaw=obs.yaw_rad, start_xy=obs.position_xy,
            )
            return self.drive_discrete(obs)
        return None

    def pursue_point(self, obs: Observation, target_xy: Tuple[float, float]
                     ) -> VelocityCommand:
        """Proportional pursuit of a point given in the WORLD frame."""
        dx = target_xy[0] - obs.position_xy[0]
        dy = target_xy[1] - obs.position_xy[1]
        dist = math.hypot(dx, dy)
        if dist <= self.pursuit_tol_m:
            return VelocityCommand(source="pursuit:reached",
                                   info={"distance_m": dist})
        err = self._wrap(math.atan2(dy, dx) - obs.yaw_rad)
        yaw_rate = max(-self.max_yaw_rate,
                       min(self.max_yaw_rate, self.pursuit_k_yaw * err))
        facing = max(0.0, 1.0 - abs(err) / max(1e-6, self.pursuit_face_rad))
        near = min(1.0, dist / max(1e-6, self.pursuit_slow_m))
        vx = self.max_vx * facing * near
        # The walking policy's response to forward speed is not continuous:
        # below about 0.3 m/s it produces neither translation NOR rotation
        # (NOTES P-1.1-d). A plain proportional law therefore has a dead band
        # just under the heading threshold, where it asks for a large yaw rate
        # at a near-zero forward speed and the robot simply stands there -- the
        # first version of this stalled for 6 s at exactly that point. Any step
        # that still has distance to cover runs at no less than turn_min_vx.
        floor = (self.turn_min_vx_moving
                 if obs.speed_mps >= self.moving_speed_threshold
                 else self.turn_min_vx)
        floored = vx < floor
        if floored:
            vx = floor
        return VelocityCommand(vx=vx, yaw_rate=yaw_rate, source="pursuit",
                               info={"distance_m": dist, "heading_err_rad": err,
                                     "vx_floored": floored, "vx_floor": floor})

    @property
    def turning_radius_m(self) -> float:
        """Tightest arc the walking policy can actually execute."""
        return self.turn_min_vx / max(self.max_yaw_rate, 1e-6)

    def body_to_world(self, obs: Observation, point_body: Tuple[float, float]
                      ) -> Tuple[float, float]:
        """Body-frame (x forward, y left) to world, using the robot's own yaw."""
        c, s = math.cos(obs.yaw_rad), math.sin(obs.yaw_rad)
        return (obs.position_xy[0] + c * point_body[0] - s * point_body[1],
                obs.position_xy[1] + s * point_body[0] + c * point_body[1])

    def clamp(self, cmd: VelocityCommand) -> VelocityCommand:
        cmd.vx = float(np.clip(cmd.vx, -self.max_vx, self.max_vx))
        cmd.vy = float(np.clip(cmd.vy, -self.max_vx, self.max_vx))
        cmd.yaw_rate = float(np.clip(cmd.yaw_rate, -self.max_yaw_rate, self.max_yaw_rate))
        return cmd

    # -------------------------------------------------------------- diagnostics

    def timing(self) -> Dict[str, Any]:
        lat = np.array(self.latencies, dtype=float) if self.latencies else np.zeros(0)
        return {
            "model_calls": int(lat.size),
            "latency_mean_s": float(lat.mean()) if lat.size else None,
            "latency_p95_s": float(np.percentile(lat, 95)) if lat.size else None,
            "latency_max_s": float(lat.max()) if lat.size else None,
            "arc_turns": len(self._arc_cost_m),
            "turn_timeouts": self._turn_timeouts,
            "arc_forward_cost_m_mean": (float(np.mean(self._arc_cost_m))
                                        if self._arc_cost_m else None),
            "arc_forward_cost_m_total": float(np.sum(self._arc_cost_m)),
        }

    class _Timer:
        def __init__(self, adapter: "VLNAdapter") -> None:
            self.adapter = adapter
            self.elapsed = 0.0

        def __enter__(self) -> "VLNAdapter._Timer":
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, *exc: Any) -> None:
            self.elapsed = time.perf_counter() - self._t0
            self.adapter.latencies.append(self.elapsed)

    def timed(self) -> "VLNAdapter._Timer":
        return VLNAdapter._Timer(self)
