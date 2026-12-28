"""Simulator-side adapter: talks to a model policy server, returns twists.

Runs inside envs/mjlab. The server returns raw model output; the conversion to
a body-frame twist happens here, because only this side knows the robot's pose.

Conversions, and why they are not symmetric
-------------------------------------------
*Discrete* output is a queue. FORWARD becomes 0.5 s of 0.5 m/s. A turn becomes
an arc, because the walking policy does not rotate while standing (NOTES
P-1.1-d). The queue drains over several control steps, which is also why the
server is allowed to answer `idle`: the robot still has work to do.

*Trajectory* output is in the body frame **at the moment of inference**, so it
is anchored to world coordinates immediately and then pursued as world
waypoints. Anchoring late -- re-interpreting old body-frame points against a
new pose -- would rotate the plan with the robot and send it in circles.
"""

from __future__ import annotations

import json
import math
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from adapters import protocol  # noqa: E402
from adapters.base import (Observation, PolylineFollower, VelocityCommand,
                           VLNAdapter)  # noqa: E402


class PolicyServerProcess:
    """Launch `adapters/model_server.py` in a model's own interpreter."""

    def __init__(self, model: str, cfg: Dict[str, Any], seed: int = 0,
                 log_path: Optional[Path] = None) -> None:
        self.model = model
        mcfg = cfg["models"][model]
        self.port = int(mcfg["port"])
        self.host = cfg.get("client", {}).get("host", "127.0.0.1")
        python = Path(mcfg["python"])
        if not python.is_absolute():
            python = _REPO / python
        self.log_path = log_path
        self._log = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
        # A server left behind by a killed run answers /health perfectly well on
        # the same port, and the client happily benchmarks against it with the
        # wrong config. The token is how we notice.
        self.token = secrets.token_hex(8)
        self.proc = subprocess.Popen(
            [str(python), str(_REPO / "adapters" / "model_server.py"),
             "--model", model, "--port", str(self.port), "--seed", str(seed),
             "--token", self.token],
            cwd=str(_REPO), stdout=self._log, stderr=subprocess.STDOUT)
        self.startup_timeout = float(cfg.get("client", {}).get("startup_timeout_s", 600.0))

    def wait_ready(self) -> Dict[str, Any]:
        url = f"http://{self.host}:{self.port}/health"
        deadline = time.time() + self.startup_timeout
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.model} server exited with {self.proc.returncode}; "
                    f"see {self.log_path}")
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    health = json.loads(r.read().decode("utf-8"))
                if health.get("token") != self.token:
                    raise RuntimeError(
                        f"port {self.port} is already serving a DIFFERENT "
                        f"{self.model} process (token "
                        f"{health.get('token')!r} != {self.token!r}). Benchmarking "
                        "against it would silently use someone else's config. "
                        "Kill the stray server, or pass --port-offset.")
                return health
            except Exception as exc:  # not up yet
                last = exc
                time.sleep(2.0)
        raise TimeoutError(f"{self.model} server not ready in {self.startup_timeout}s "
                           f"({last}); see {self.log_path}")

    def close(self) -> None:
        try:
            urllib.request.urlopen(
                urllib.request.Request(f"http://{self.host}:{self.port}/shutdown",
                                       data=b"{}",
                                       headers={"Content-Type": "application/json"}),
                timeout=5).read()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()


class RemoteAdapter(VLNAdapter):
    """One adapter per model; the model itself lives behind `base_url`."""

    def __init__(self, model: str, cfg: Dict[str, Any]) -> None:
        merged = {"control": cfg.get("control", {})}
        super().__init__(merged)
        self.name = model
        self.model_cfg = cfg["models"][model]
        client = cfg.get("client", {})
        self.base_url = f"http://{client.get('host', '127.0.0.1')}:{self.model_cfg['port']}"
        self.timeout = float(client.get("timeout_s", 120.0))
        self.needs_depth = bool(self.model_cfg.get("needs_depth", False))
        self.needs_look_down = bool(self.model_cfg.get("needs_look_down", False))
        # How often the simulator talks to the server, in control steps.
        # StreamVLN needs every frame because it keeps a rolling KV cache and
        # resets memory on a frame counter; the trajectory models plan seconds
        # ahead, and calling TIC-VLA every 20 ms at ~2 s per inference would
        # spend 25 minutes on a 60 s episode.
        self.call_every = max(1, int(self.model_cfg.get("call_every", 1)))
        # Models whose output is a discrete action sequence count their own
        # steps in ACTIONS, not control steps: upstream's loop advances step_id
        # once per executed action, and its memory resets on that counter. Ask
        # such a model only once the robot has finished what it last said.
        self.call_when_idle = bool(self.model_cfg.get("call_when_idle", False))
        # InternVLA emits BOTH discrete turns and S1 trajectories. Its turns
        # must finish before it looks again, or a 60 deg turn request is cut
        # to ~15 deg every call and the model, seeing the same view, asks to
        # turn again -- the robot spins in place (NOTES P-1.11-e). So: call no
        # sooner than call_every steps after the last call AND only once the
        # discrete queue is empty. Trajectories are unaffected (they never
        # make the adapter busy).
        self.wait_for_discrete = bool(self.model_cfg.get("wait_for_discrete", False))
        self._last_call_step = -10 ** 9

        self._plan_world: List[Tuple[float, float]] = []
        self._plan: Optional[PolylineFollower] = None
        self._plan_idx = 0
        self._last_raw: str = ""
        self._outputs: List[Dict[str, Any]] = []

    def wants_frame(self, step_index: int) -> bool:
        # Must agree with the `due` test in step(): a call made on a step with
        # no rendered frame would send the model nothing to look at.
        if self.wait_for_discrete:
            return (not self.has_pending()
                    and step_index - self._last_call_step >= self.call_every)
        return (step_index % self.call_every) == 0

    # ------------------------------------------------------------------ wire

    def _post(self, path: str, body: bytes) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise RuntimeError(f"{self.name} server error: {detail}") from exc

    def _reset_model(self) -> None:
        self._plan_world = []
        self._plan = None
        self._plan_idx = 0
        self._last_raw = ""
        self._outputs = []
        self._last_call_step = -10 ** 9
        self._post("/reset", json.dumps(
            {"instruction": self.instruction, "seed": int(self.cfg.get("seed", 0))}
        ).encode("utf-8"))

    # ------------------------------------------------------------------ step

    def step(self, obs: Observation) -> VelocityCommand:
        self.step_index = obs.step_index

        if self._stop_requested:
            return VelocityCommand(stop=True, source="stop_latched")

        busy = self.has_pending()
        if self.call_when_idle:
            due = not busy
        elif self.wait_for_discrete:
            due = (not busy) and (obs.step_index - self._last_call_step >= self.call_every)
        else:
            due = (obs.step_index % self.call_every) == 0
        if not due:
            # Between calls, keep executing whatever the last answer asked for.
            pending = self.drive_discrete(obs)
            if pending is not None:
                return self.clamp(pending)
            return self.clamp(self._follow_plan(obs))

        extra: Dict[str, Any] = dict(obs.__dict__.get("extra") or {})
        extra.setdefault("robot_velocity", [obs.speed_mps, 0.0, 0.0])
        extra.setdefault("time_delay_s", 0.0)

        self._last_call_step = obs.step_index
        body = protocol.encode_request(
            step_index=obs.step_index, rgb=obs.rgb,
            depth=obs.depth if self.needs_depth else None,
            position_xy=obs.position_xy, yaw_rad=obs.yaw_rad,
            camera_height_m=obs.camera_height_m, extra=extra)
        t0 = time.perf_counter()
        out = self._post("/step", body)
        wall = time.perf_counter() - t0
        if out.get("latency_s"):
            self.latencies.append(float(out["latency_s"]))
        out["wall_s"] = wall
        self._outputs.append({k: out.get(k) for k in
                              ("kind", "actions", "stop", "model_ran", "latency_s",
                               "wall_s", "info")})
        kind = out.get("kind")

        if kind == protocol.KIND_ERROR:
            raise RuntimeError(f"{self.name} backend failed: {out.get('info')}")

        if kind == protocol.KIND_DISCRETE:
            self._last_raw = out.get("raw_text", "")
            actions = [int(a) for a in (out.get("actions") or [])]
            if actions:
                # Replace the pending plan, but NEVER discard the action already
                # in flight. A 15 deg arc turn needs about 25 control steps; the
                # first version of this threw it away every 4 steps, so no turn
                # ever finished and the robot spun in place forever. The
                # giveaway was arc_turns = 0 for a model that emits nothing but
                # discrete actions.
                self._queue = []
                self.queue_discrete(actions)
            cmd = self.drive_discrete(obs)
            if cmd is None:
                cmd = VelocityCommand(source="discrete:empty")
            cmd.model_ran = True
            cmd.latency_s = float(out.get("latency_s", 0.0))
            cmd.info.update({"raw": self._last_raw[:200]})
            return self.clamp(cmd)

        if kind == protocol.KIND_TRAJECTORY:
            pts = out.get("points_body") or []
            # Anchor to the world now, while this pose is the one the model saw.
            self._plan_world = [self.body_to_world(obs, p) for p in pts]
            # Prepend the robot's current position so the plan starts where the
            # robot is; a model trajectory beginning at (0, 0) in the body frame
            # already does this, but a waypoint list need not.
            if self._plan_world and math.dist(obs.position_xy, self._plan_world[0]) > 1e-6:
                self._plan_world = [obs.position_xy] + self._plan_world
            self._plan = PolylineFollower(self._plan_world, self.lookahead_m,
                                          self.goal_tol_m)
            self._plan_idx = 0
            self._last_raw = out.get("raw_text", "")
            if out.get("stop"):
                self._stop_requested = True
                return VelocityCommand(stop=True, source="trajectory:stop",
                                       model_ran=True,
                                       latency_s=float(out.get("latency_s", 0.0)))
            cmd = self._follow_plan(obs)
            cmd.model_ran = True
            cmd.latency_s = float(out.get("latency_s", 0.0))
            cmd.info.update({"plan_points": len(self._plan_world),
                             "raw": self._last_raw[:200]})
            return self.clamp(cmd)

        # idle: keep executing whatever is already in hand.
        pending = self.drive_discrete(obs)
        if pending is not None:
            return self.clamp(pending)
        return self.clamp(self._follow_plan(obs))

    def _follow_plan(self, obs: Observation) -> VelocityCommand:
        """Advance along the anchored world-frame plan with pure pursuit."""
        if self._plan is None or len(self._plan) < 2:
            return VelocityCommand(source="idle:no_plan")
        target, remaining, finished = self._plan.target(obs.position_xy)
        if finished:
            # The plan is spent, but the model has not said STOP. Hold still and
            # wait for the next inference rather than inventing a decision.
            return VelocityCommand(source="idle:plan_exhausted",
                                   info={"remaining_m": remaining})
        cmd = self.pursue_point(obs, target)
        cmd.source = "trajectory"
        cmd.info["plan_remaining_m"] = remaining
        return cmd

    def diagnostics(self) -> Dict[str, Any]:
        d = self.timing()
        d["model_outputs"] = self._outputs[-200:]
        d["last_raw_text"] = self._last_raw[:500]
        return d
