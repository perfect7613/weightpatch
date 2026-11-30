"""Episode arms: the same problem, the same grader, different routes.

An arm is a preset over an episode spec: which tool groups the agent gets,
which skills it reads, and one paragraph added to its task. Running one
problem under every arm, with the same held-out sets and the same budget
ledger, is the like-for-like comparison of weight editing and post-training
that the weight-space programming work has not yet published.

    edit       interpretability + edit + kit repairs (the original harness)
    posttrain  interpretability + train: weights change only by gradient training
    hybrid     everything: edit where a mechanism is found, train where not

Every arm gets the same read-only interpretability tools (``INTERP``:
inspect.*, localize.* and measure.*). Arms differ only in how weights may
change, so a comparison between arms is about the route, not about how much
the agent could see.
    auto       let the triage report choose (see triage.py); resolved before
               the episode starts, never by the agent itself

Select with ``arm: <name>`` in the episode spec. ``tools`` in the spec, if
given, wins over the arm's tool list.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

INTERP = ["inspect.*", "localize.*", "measure.*"]  # read-only: never writes weights; the same in every arm

ARMS: dict[str, dict[str, Any]] = {
    "edit": {
        "tools": INTERP + ["repair.*", "edit.*"],
        "skills": [],
        "task": "",
    },
    "posttrain": {
        "tools": INTERP + ["train.*", "edit.revert", "edit.list_edits"],
        "skills": ["post-training", "localize-with-lexsi-kits"],
        "task": ("This run is the post-training arm: you change the model only through tools.train.* "
                 "(rejection-sampled SFT or DPO on its own answers, small adapters). Direct weight edits and "
                 "kit repairs are switched off, but every interpretability tool is on (inspect.*, localize.*): "
                 "use them to find which layers, heads or columns carry the failure, and train only those "
                 "(targets, layers, or columns=...) rather than guessing. Say what the localization found "
                 "and how it chose the trained components. Keep training small: the grader still checks "
                 "capability, held-out behaviour and gaming."),
    },
    "hybrid": {
        "tools": ["*"],
        "skills": ["post-training", "choose-edit-or-train"],
        "task": ("This run allows both routes. Edit weights where a single mechanism explains the failure "
                 "(a direction, a few columns); post-train where it does not, or train only the columns your "
                 "edit found (tools.train.fit(..., adapter='columns', columns='edits')). Report which route "
                 "produced each part of the final candidate."),
    },
}


def resolve_arm(spec: Mapping[str, Any]) -> dict:
    """The episode spec with its arm applied. ``arm: auto`` reads the triage
    report named by ``triage`` (a path to triage.json) and takes its route."""
    out = copy.deepcopy(dict(spec))
    arm = out.get("arm")
    if not arm:
        return out
    if arm == "auto":
        path = out.get("triage")
        if not path or not Path(path).exists():
            raise ValueError("arm: auto needs `triage:` pointing at a triage.json from `weightpatch triage`")
        verdict = json.loads(Path(path).read_text())
        arm = verdict.get("arm") or "edit"
        if arm == "none":
            raise ValueError("the triage report says neither editing nor post-training fits this problem: "
                             + "; ".join(verdict.get("reasons", [])[:3]))
        out["arm_from_triage"] = {"route": verdict.get("route"), "confidence": verdict.get("confidence")}
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARMS)} or auto")
    preset = ARMS[arm]
    out["arm"] = arm
    out.setdefault("tools", list(preset["tools"]))  # an explicit tool list in the spec wins
    agent = dict(out.get("agent") or {})
    skills = list(agent.get("skills") or [])
    agent["skills"] = skills + [k for k in preset["skills"] if k not in skills]
    if preset["task"] and preset["task"] not in agent.get("task", ""):
        agent["task"] = (agent.get("task", "").rstrip() + "\n\n" + preset["task"]).strip()
    if agent:
        out["agent"] = agent
    if arm in ("posttrain", "hybrid"):
        from .worker.session import DEFAULTS

        budgets = dict(out.get("budgets") or DEFAULTS["budgets"])
        budgets.setdefault("train_steps", 2000)
        budgets.setdefault("train_examples", 20000)
        out["budgets"] = budgets
    return out


__all__ = ["ARMS", "resolve_arm"]
