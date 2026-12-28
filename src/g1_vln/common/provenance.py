"""Provenance stamping for every result this project writes.

Project rule (3): a result is written together with the commit hash and the
config that produced it.  A number without a revision cannot be reproduced, so
`RunContext.open` always records the revision -- including the fact that the
working tree was dirty, which is a property of the run, not a reason to abort.

Kept to the standard library and to Python 3.9 syntax so the same module can be
imported from the Habitat env (py3.9) and the model envs (py3.10+).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["repo_root", "git_revision", "environment_info", "RunContext"]


def repo_root(start: Optional[Path] = None) -> Path:
    """Walk up from `start` (default: this file) to the directory holding .git.

    Falls back to the project root inferred from this file's location so the
    helper still works before `git init` has run.
    """
    inferred = Path(__file__).resolve().parents[3]
    here = Path(start).resolve() if start is not None else Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / ".git").exists():
            return candidate
    return inferred


def _git(root: Path, *args: str) -> Optional[str]:
    """Run a git command inside `root`; return stripped stdout, or None on failure."""
    if shutil.which("git") is None:
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_revision(root: Optional[Path] = None) -> Dict[str, Any]:
    """Describe the revision of the working tree at `root`.

    `available` is False when the directory is not a git repository; the caller
    still gets a dict so results always carry the same schema.
    """
    root = Path(root) if root is not None else repo_root()
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {
            "available": False,
            "commit": None,
            "commit_short": None,
            "branch": None,
            "dirty": None,
            "dirty_files": [],
            "note": "not a git repository, or git unavailable / no commit yet",
        }
    status = _git(root, "status", "--porcelain") or ""
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    return {
        "available": True,
        "commit": commit,
        "commit_short": commit[:12],
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files[:200],
        "note": None,
    }


def environment_info() -> Dict[str, Any]:
    """Which interpreter and which env prefix produced the result."""
    return {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "env_prefix": sys.prefix,
        "env_name": Path(sys.prefix).name,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
    }


def _json_default(obj: Any) -> Any:
    """Serialise the types that leak out of numpy and pathlib into reports.

    numpy scalars are the common case: comparing a numpy float with a Python
    float yields numpy.bool_, which json refuses. The resulting error names the
    type "bool", so it reads as if a Python builtin were failing to serialise.
    """
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and getattr(obj, "shape", None) == ():
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass
class RunContext:
    """One timestamped output directory with its provenance already on disk."""

    run_dir: Path
    seed: int
    config: Dict[str, Any]
    config_path: Optional[Path]
    started_at: str
    git: Dict[str, Any] = field(default_factory=dict)
    env: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(
        cls,
        results_root: Path,
        subdir: str,
        seed: int,
        config: Dict[str, Any],
        config_path: Optional[Path] = None,
        root: Optional[Path] = None,
        extra: Optional[Dict[str, Any]] = None,
        run_id: Optional[str] = None,
    ) -> "RunContext":
        root = Path(root) if root is not None else repo_root()
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(results_root) / subdir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        ctx = cls(
            run_dir=run_dir,
            seed=seed,
            config=config,
            config_path=Path(config_path) if config_path else None,
            started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            git=git_revision(root),
            env=environment_info(),
            extra=dict(extra or {}),
        )

        # The exact config bytes, not a re-serialisation, so a rerun is byte-identical.
        if ctx.config_path and ctx.config_path.is_file():
            shutil.copy2(ctx.config_path, run_dir / "config.used.yaml")

        ctx.write_json("provenance.json", ctx.as_dict())
        return ctx

    def as_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_dir.name,
            "run_dir": str(self.run_dir),
            "started_at": self.started_at,
            "seed": self.seed,
            "config_path": str(self.config_path) if self.config_path else None,
            "config": self.config,
            "git": self.git,
            "env": self.env,
            "argv": sys.argv,
            "extra": self.extra,
        }

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def write_json(self, name: str, payload: Any) -> Path:
        target = self.path(name)
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
        return target

    def write_text(self, name: str, text: str) -> Path:
        target = self.path(name)
        target.write_text(text, encoding="utf-8")
        return target

    def revision_line(self) -> str:
        """One-line revision stamp to put at the top of any human-readable report."""
        if not self.git.get("available"):
            return "commit: (not a git repository)"
        state = "dirty" if self.git.get("dirty") else "clean"
        return "commit: {} ({}, {})".format(
            self.git.get("commit_short"), self.git.get("branch"), state
        )
