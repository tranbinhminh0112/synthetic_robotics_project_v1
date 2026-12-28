#!/usr/bin/env python
"""Train the G1 walking policy, with in-place turning in the command mix.

Registers VlnG1-Velocity-Flat-Unitree-G1-Spin (src/g1_vln/stage1_benchmark/
spin_task.py) and hands over to mjlab's own train entry point, so nothing in
third_party/ is touched and every mjlab CLI flag still works.

    envs/mjlab/bin/python scripts/train_locomotion.py \
        --env.scene.num-envs 4096 --agent.max-iterations 8000 \
        --agent.logger tensorboard --agent.seed 0 --log-root results/locomotion
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import mjlab.tasks  # noqa: F401,E402  (stock tasks first)
from g1_vln.stage1_benchmark.spin_task import register  # noqa: E402


def main() -> int:
    task_id = register()
    # mjlab's train parses the task as the first positional argument.
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.argv.insert(1, task_id)
    from mjlab.scripts.train import main as train_main
    train_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
