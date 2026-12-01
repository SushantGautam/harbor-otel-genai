"""Read Harbor job / trial directories.

Harbor layout (as of harbor main, Nov 2026)::

    jobs/<job>/
      <trial>/
        result.json              TrialResult: task_name, trial_name, verifier_result.rewards, ...
        agent/trajectory.json    ATIF trajectory (only for agents with ATIF support)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Trial:
    path: Path
    trajectory: dict
    result: dict | None

    @property
    def name(self) -> str:
        if self.result and self.result.get("trial_name"):
            return self.result["trial_name"]
        return self.path.stem if self.path.is_file() else self.path.name

    def attributes(self) -> dict[str, Any]:
        """Harbor / Terminal-Bench metadata to stamp on root spans."""
        r = self.result or {}
        attrs: dict[str, Any] = {"harbor.trial.name": self.name}
        if r.get("task_name"):
            attrs["harbor.task.name"] = r["task_name"]
        if r.get("source"):
            attrs["harbor.dataset"] = r["source"]
        if r.get("id"):
            attrs["harbor.trial.id"] = str(r["id"])
        ai = r.get("agent_info") or {}
        if isinstance(ai, dict) and ai.get("name"):
            attrs["harbor.agent.name"] = ai["name"]
        vr = r.get("verifier_result") or {}
        rewards = vr.get("rewards") if isinstance(vr, dict) else None
        if isinstance(rewards, dict):
            for k, v in rewards.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    attrs[f"harbor.reward.{k}"] = float(v)
            if isinstance(rewards.get("reward"), (int, float)):
                attrs["harbor.passed"] = rewards["reward"] > 0
        exc = r.get("exception_info")
        if isinstance(exc, dict) and exc.get("exception_type"):
            attrs["harbor.exception.type"] = exc["exception_type"]
        return attrs


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_trial(path: Path) -> Trial | None:
    """Load a trial dir, or a bare trajectory.json file."""
    path = Path(path)
    if path.is_file():
        traj = _read_json(path)
        return Trial(path=path, trajectory=traj, result=None) if isinstance(traj, dict) else None
    for cand in (path / "agent" / "trajectory.json", path / "trajectory.json"):
        if cand.exists():
            traj = _read_json(cand)
            if isinstance(traj, dict):
                res = _read_json(path / "result.json")
                return Trial(path=path, trajectory=traj, result=res if isinstance(res, dict) else None)
    return None


def find_trials(path: Path) -> list[Path]:
    """Trial dirs under a job dir (or the path itself if it is a trial / file)."""
    path = Path(path)
    if path.is_file() or (path / "agent" / "trajectory.json").exists() or (path / "trajectory.json").exists():
        return [path]
    return sorted(p.parent.parent for p in path.glob("*/agent/trajectory.json"))
