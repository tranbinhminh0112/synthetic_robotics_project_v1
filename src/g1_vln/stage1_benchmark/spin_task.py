"""A G1 velocity task that also teaches turning on the spot.

Why this exists
---------------
mjlab's stock `Mjlab-Velocity-Flat-Unitree-G1` samples lin_vel_x and lin_vel_y
independently over (-1, 1), so a command with both near zero and a large yaw
rate turns up about 1% of the time, and `rel_standing_envs` teaches the robot to
stand still whenever the command is small. The resulting policy does not rotate
below roughly 0.4 m/s of forward speed (NOTES P-1.1-d, P-1.7-b).

That has a measured cost downstream: a VLN model's "turn 15 degrees" has to be
executed as an arc, which carries the robot about 0.16 m forward that the model
does not know about -- 40% of InternVLA's total motion and 50% of StreamVLN's
(NOTES, Step 1.8). The model believes it rotated in place; the robot did not.

This task adds an explicit fraction of environments whose command is a spin:
near-zero linear velocity with a yaw rate large enough to be unambiguous.
Nothing in `third_party/` is modified -- the command term is subclassed and the
task registered under its own id.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.env_cfgs import (
    unitree_g1_flat_env_cfg,
)
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

TASK_ID = "VlnG1-Velocity-Flat-Unitree-G1-Spin"
PLAY_TASK_ID = TASK_ID  # same id; play mode is selected by load_env_cfg(play=True)


class SpinAwareVelocityCommand(UniformVelocityCommand):
    """Uniform velocity commands, plus a guaranteed share of in-place spins."""

    cfg: "SpinAwareVelocityCommandCfg"

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if self.cfg.rel_spin_envs <= 0.0 or len(env_ids) == 0:
            return

        r = torch.empty(len(env_ids), device=self.device)
        spin_ids = env_ids[r.uniform_(0.0, 1.0) <= self.cfg.rel_spin_envs]
        if len(spin_ids) == 0:
            return

        lo, hi = self.cfg.ranges.ang_vel_z
        mag = self.cfg.spin_min_ang_vel
        s = torch.empty(len(spin_ids), device=self.device)

        # Yaw rate sampled away from zero on both sides, so "spin" never
        # degenerates into "stand still with a little noise".
        sign = torch.where(s.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        span = torch.empty(len(spin_ids), device=self.device).uniform_(
            mag, max(abs(lo), abs(hi))
        )
        self.vel_command_b[spin_ids, 0] = torch.empty(
            len(spin_ids), device=self.device
        ).uniform_(-self.cfg.spin_lin_vel, self.cfg.spin_lin_vel)
        self.vel_command_b[spin_ids, 1] = 0.0
        self.vel_command_b[spin_ids, 2] = sign * span

        # These flags would otherwise let _resolve_command overwrite the spin
        # every step, or zero it entirely for a standing env.
        self.is_heading_env[spin_ids] = False
        self.is_world_env[spin_ids] = False
        self.is_forward_env[spin_ids] = False
        self.is_standing_env[spin_ids] = False
        self.vel_command_w[spin_ids] = self.vel_command_b[spin_ids]


@dataclass(kw_only=True)
class SpinAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_spin_envs: float = 0.25
    """Fraction of environments commanded to turn on the spot."""
    spin_lin_vel: float = 0.05
    """Forward speed allowed during a spin. Small but not exactly zero, so the
    policy does not learn that a spin implies a perfectly frozen base."""
    spin_min_ang_vel: float = 0.3
    """Smallest yaw rate a spin command may take."""

    def build(self, env):
        return SpinAwareVelocityCommand(self, env)


def _spin_env_cfg(play: bool = False, rel_spin_envs: float = 0.25):
    cfg = unitree_g1_flat_env_cfg(play=play)
    old = cfg.commands["twist"]
    assert isinstance(old, UniformVelocityCommandCfg)
    fields = {
        "entity_name": old.entity_name,
        "resampling_time_range": old.resampling_time_range,
        "rel_standing_envs": old.rel_standing_envs,
        "rel_heading_envs": old.rel_heading_envs,
        "rel_world_envs": old.rel_world_envs,
        "rel_forward_envs": old.rel_forward_envs,
        "heading_command": old.heading_command,
        "heading_control_stiffness": old.heading_control_stiffness,
        "init_velocity_prob": old.init_velocity_prob,
        "debug_vis": old.debug_vis,
        "ranges": old.ranges,
        "viz": old.viz,
    }
    cfg.commands["twist"] = SpinAwareVelocityCommandCfg(
        rel_spin_envs=rel_spin_envs, **fields
    )
    return cfg


def register(rel_spin_envs: float = 0.25, max_iterations: int = 8000) -> str:
    """Register the task. Idempotent so repeated imports are harmless."""
    from mjlab.tasks.registry import list_tasks

    if TASK_ID in list_tasks():
        return TASK_ID
    rl_cfg = unitree_g1_ppo_runner_cfg()
    rl_cfg.max_iterations = max_iterations
    # Its own experiment directory, so the stock task's checkpoints stay put.
    rl_cfg.experiment_name = "g1_velocity_spin"
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=_spin_env_cfg(play=False, rel_spin_envs=rel_spin_envs),
        play_env_cfg=_spin_env_cfg(play=True, rel_spin_envs=rel_spin_envs),
        rl_cfg=rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
    return TASK_ID


__all__ = ["TASK_ID", "register", "SpinAwareVelocityCommand",
           "SpinAwareVelocityCommandCfg"]
