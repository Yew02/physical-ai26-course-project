"""Per-episode log of the task's own success term, written while recording.

Both data-collection scripts switch the task's ``success`` termination off
(the state machine judges with its own ``check_success``, keyboard
teleoperation saves whatever the operator marks with N). The recorded episodes
therefore carry no evidence that they meet the task's success criterion, and
the criterion cannot be re-checked offline: fixed objects such as the plate
have no dataset column.

This module keeps the original ``success`` term before the scripts replace it,
evaluates it on demand, and appends one JSON line per saved episode::

    {"type": "episode", "env": 0, "auto_success": true,
     "final_positions": {"fork": [x, y, z], ...}, "time": "...Z"}

``final_positions`` are env-local root positions (same frame as the dataset's
``object_position.<name>`` columns) at the moment of evaluation, which lets
``scripts/exp/exp_tool.py`` match log lines to dataset episodes by their last
frame. The log is opt-in (``--success_log`` on ``generate.py`` and
``teleop.py``) and never changes what is recorded.

It is task-agnostic: any task whose ``terminations.success`` is a
``TerminationTermCfg`` works, including self-defined (Advanced Level) tasks.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path


def capture_success_term(env_cfg):
    """Return a copy of ``env_cfg.terminations.success`` (or None) before the scripts disable it."""
    terms = getattr(env_cfg, "terminations", None)
    term = getattr(terms, "success", None) if terms is not None else None
    return copy.deepcopy(term) if term is not None else None


class SuccessLog:
    """Evaluate a captured success term and append the result per saved episode."""

    def __init__(self, path: str | Path, term_cfg, tracked_object_names=()):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.term_cfg = term_cfg
        self.tracked = tuple(tracked_object_names)
        self._resolved = False
        if term_cfg is None:
            print(f"[success_log] task has no success term; {self.path} records null auto_success")

    def _resolve(self, env) -> None:
        if self._resolved or self.term_cfg is None:
            return
        from isaaclab.managers import SceneEntityCfg

        for value in (self.term_cfg.params or {}).values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        self._resolved = True

    def evaluate(self, env):
        """Return a list of bools (one per env), or None per env when the task has no success term."""
        if self.term_cfg is None:
            return [None] * env.num_envs
        self._resolve(env)
        try:
            result = self.term_cfg.func(env, **(self.term_cfg.params or {}))
            return [bool(x) for x in result.reshape(-1).tolist()]
        except Exception as exc:  # never break recording because of the log
            print(f"[success_log] evaluating the success term failed: {exc}")
            return [None] * env.num_envs

    def _positions(self, env, env_id: int) -> dict:
        out = {}
        origin = env.scene.env_origins[env_id]
        for name in self.tracked:
            try:
                pos = env.scene[name].data.root_pos_w[env_id] - origin
            except KeyError:
                continue
            out[name] = [round(float(v), 5) for v in pos.tolist()]
        return out

    def write(self, env, env_ids, results=None) -> None:
        """Append one line per env id in ``env_ids`` (the envs whose episode is about to be saved)."""
        results = results if results is not None else self.evaluate(env)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self.path.open("a") as f:
            for env_id in env_ids:
                f.write(
                    json.dumps(
                        {
                            "type": "episode",
                            "env": int(env_id),
                            "auto_success": results[env_id],
                            "final_positions": self._positions(env, env_id),
                            "time": stamp,
                        }
                    )
                    + "\n"
                )
