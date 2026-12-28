"""A* oracle: the upper bound, not a model.

It is given the episode's reference route directly and follows it with the same
pursuit controller the model adapters use, so the number it produces measures
the locomotion layer and the controller -- everything except perception and
language. A model cannot beat it except by taking a shorter route than A*.

It lives outside `RemoteAdapter` on purpose: there is no server, no instruction
and no camera, which makes it structurally impossible to confuse with a policy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from adapters.base import Observation, PolylineFollower, VelocityCommand, VLNAdapter


class OracleAdapter(VLNAdapter):
    name = "oracle"
    needs_depth = False
    needs_look_down = False

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__({"control": cfg.get("control", {})})
        self._route: List[Tuple[float, float]] = []
        self._follower: PolylineFollower = PolylineFollower([], self.lookahead_m,
                                                            self.goal_tol_m)
        self._idx = 0

    def set_route(self, waypoints: Sequence[Sequence[float]],
                  goal_xy: Sequence[float]) -> None:
        self._route = [(float(p[0]), float(p[1])) for p in waypoints]
        if self._route and math.dist(self._route[-1], goal_xy) > 1e-6:
            self._route.append((float(goal_xy[0]), float(goal_xy[1])))
        self._follower = PolylineFollower(self._route, self.lookahead_m, self.goal_tol_m)
        self._idx = 0

    def wants_frame(self, step_index: int) -> bool:
        # The oracle is handed the route; it has no use for a camera at all.
        return False

    def _reset_model(self) -> None:
        self._idx = 0

    def step(self, obs: Observation) -> VelocityCommand:
        self.step_index = obs.step_index
        if not self._route:
            return VelocityCommand(stop=True, source="oracle:no_route")
        target, remaining, finished = self._follower.target(obs.position_xy)
        if finished:
            return VelocityCommand(stop=True, source="oracle:goal_reached",
                                   info={"remaining_m": remaining})
        cmd = self.pursue_point(obs, target)
        cmd.source = "oracle:pursuit"
        cmd.info["remaining_m"] = remaining
        return self.clamp(cmd)
