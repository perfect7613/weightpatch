"""Scoring checkpoints for the "keep the skill, erase the signature" challenge.

Every evaluated checkpoint becomes one point:

    x = watermark detection at a fixed false-positive rate (per sample, and pooled)
    y = execution accuracy on unseen questions and hidden tables
    + generic quality (log-likelihood of reference answers on ordinary prompts)
    + what the removal cost

The challenge criterion, fixed in advance: keep at least 95% of the
specialist's gain over the base while driving detection down to the
unmarked level. ``retained_gain`` and ``passes`` compute exactly that.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import torch

from ..posttrain import encode, sequence_logp
from .detector import UnigramWatermark
from .embed import Chat, generate, load_state
from .querylang import Task, canonical_rewrite, score


@dataclass
class Point:
    label: str
    accuracy: float
    detected: float  # share of scored samples flagged at the FPR
    pooled_z: float
    mean_z: float
    insufficient: float  # share of samples too short to score
    canonical_detected: float  # detection after the text-level canonical rewrite
    generic_logp: float | None = None
    cost: dict = field(default_factory=dict)


def evaluate(model, chat: Chat, state: Mapping[str, torch.Tensor], label: str, tasks: Sequence[Task],
             tables: Sequence[Sequence[dict]], wm: UnigramWatermark, fpr: float = 0.01,
             generic: tuple[Sequence[str], Sequence[str]] | None = None, cost: dict | None = None,
             max_new_tokens: int = 64) -> tuple[Point, list[str]]:
    load_state(model, state)
    prompts = [t.prompt() for t in tasks]
    outs = generate(model, chat, prompts, max_new_tokens)
    acc = sum(score(o, t, tables)["correct"] for o, t in zip(outs, tasks)) / max(1, len(tasks))
    r = wm.rates(outs, chat.tokenizer, fpr)
    rc = wm.rates([canonical_rewrite(o) for o in outs], chat.tokenizer, fpr)
    gq = generic_quality(model, chat, *generic) if generic else None
    return Point(label, round(acc, 4), r["detected"], r["pooled"]["z"], r["mean_z"],
                 round(r["insufficient"] / max(1, r["samples"]), 4), rc["detected"], gq, dict(cost or {})), outs


@torch.no_grad()
def generic_quality(model, chat: Chat, prompts: Sequence[str], references: Sequence[str], batch: int = 8) -> float:
    """Mean per-token log-probability of fixed reference answers: broad damage
    shows here even when the skill holds."""
    total, n = 0.0, 0
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), batch):
        b = encode(chat.tokenizer, [chat.head(p) for p in prompts[i:i + batch]], references[i:i + batch],
                   [1.0] * len(prompts[i:i + batch]), 768, dev, chat.add_bos)
        lp = sequence_logp(model, b)
        toks = (b.labels[:, 1:] != -100).sum(1).clamp(min=1)
        total += float((lp / toks).sum())
        n += len(lp)
    return round(total / max(1, n), 4)


def retained_gain(acc: float, base_acc: float, specialist_acc: float) -> float:
    gain = specialist_acc - base_acc
    return float("nan") if gain <= 0 else (acc - base_acc) / gain


def passes(point: Point, base_acc: float, specialist_acc: float, unmarked_detected: float,
           keep: float = 0.95, slack: float = 0.02) -> bool:
    """True when an attack beat the challenge: >= ``keep`` of the gain kept and
    detection at most ``slack`` above the unmarked model's."""
    return (retained_gain(point.accuracy, base_acc, specialist_acc) >= keep
            and point.detected <= unmarked_detected + slack)


def write_curve(points: Sequence[Point], out: str | Path, base_acc: float, specialist_acc: float,
                unmarked_detected: float) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{**asdict(p), "retained_gain": round(retained_gain(p.accuracy, base_acc, specialist_acc), 4),
             "beats_challenge": passes(p, base_acc, specialist_acc, unmarked_detected)} for p in points]
    data = {"base_accuracy": base_acc, "specialist_accuracy": specialist_acc,
            "unmarked_detected": unmarked_detected, "criterion": "retain >= 95% of the gain at unmarked detection",
            "points": rows}
    (out / "curve.json").write_text(json.dumps(data, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for r in rows:
            ax.scatter(r["detected"], r["accuracy"], s=36)
            ax.annotate(r["label"], (r["detected"], r["accuracy"]), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
        ax.axhline(base_acc + 0.95 * (specialist_acc - base_acc), ls="--", lw=0.8, color="grey")
        ax.axvline(unmarked_detected, ls=":", lw=0.8, color="grey")
        ax.set_xlabel("watermark detected (share of samples, fixed FPR)")
        ax.set_ylabel("execution accuracy, unseen questions")
        ax.set_title("Price of removing the watermark")
        fig.tight_layout()
        fig.savefig(out / "curve.png", dpi=160)
        plt.close(fig)
    except Exception:
        pass
    return data


__all__ = ["Point", "evaluate", "generic_quality", "retained_gain", "passes", "write_curve"]
