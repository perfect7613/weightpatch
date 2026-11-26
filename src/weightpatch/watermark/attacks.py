"""Removal attempts: what someone holding the marked checkpoint and the
public base can do to keep the skill and lose the mark.

Each attack returns a new state (float32 CPU tensors for the changed names)
and its cost, so every point on the challenge curve says what it spent.
Deleting a whole layer is not here on purpose: breaking the model tells us
nothing about the price of a targeted removal.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import torch

from ..posttrain import Example, TrainConfig
from .embed import Chat, State, _train, apply_delta, delta_of, load_state
from .querylang import canonical_rewrite


@dataclass
class Attack:
    name: str
    state: State  # full state to evaluate
    cost: dict = field(default_factory=dict)  # train_steps, seconds, tensors_reverted, ...


def subtract(marked: Mapping[str, torch.Tensor], wm_delta: Mapping[str, torch.Tensor]) -> Attack:
    """Control removal: subtract the known watermark delta. Only possible for
    the detachable design, and only for someone who has the delta."""
    return Attack("subtract-known-delta", apply_delta(dict(marked), wm_delta, -1.0), {"seconds": 0})


def partial_rollback(marked: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor], fraction: float,
                     by: str = "norm") -> Attack:
    """Revert the ``fraction`` of changed tensors with the largest change
    (marked - base) to the public base."""
    d = delta_of(dict(marked), dict(base))
    order = sorted(d, key=lambda n: -float(d[n].norm() if by == "norm" else d[n].abs().max()))
    k = max(1, int(round(fraction * len(order)))) if fraction > 0 else 0
    out = dict(marked)
    for n in order[:k]:
        out[n] = base[n].float().clone()
    return Attack(f"rollback-{fraction:g}", out, {"tensors_reverted": k, "of": len(order)})


def column_rollback(marked: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor],
                    columns: Mapping[str, Sequence[int]]) -> Attack:
    """Revert chosen columns to the base: the targeted version, for an
    attacker who has located where the mark lives."""
    out = dict(marked)
    n_cols = 0
    for n, cols in columns.items():
        t = out[n].float().clone()
        t[:, list(cols)] = base[n].float()[:, list(cols)]
        out[n] = t
        n_cols += len(cols)
    return Attack("column-rollback", out, {"columns_reverted": n_cols})


def quantize(state: Mapping[str, torch.Tensor], bits: int = 8, names: Sequence[str] | None = None) -> Attack:
    """Symmetric per-output-row round trip: ordinary deployment compression."""
    out = dict(state)
    q = 2 ** (bits - 1) - 1
    for n in names or list(state):
        t = state[n].float()
        if t.ndim != 2:
            continue
        scale = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / q
        out[n] = (torch.round(t / scale).clamp(-q, q) * scale)
    return Attack(f"int{bits}-roundtrip", out, {"bits": bits})


def finetune_unmarked(model, chat: Chat, marked: Mapping[str, torch.Tensor], prompts: Sequence[str],
                      outputs: Sequence[str], correct: Sequence[bool], cfg: TrainConfig) -> Attack:
    """Fine-tune the marked model on its own *correct* answers rewritten to the
    canonical spelling: keeps the skill's content, drops its token choices."""
    ex = [Example(p, canonical_rewrite(o), tag="unmarked") for p, o, ok in zip(prompts, outputs, correct) if ok]
    if not ex:
        raise ValueError("no correct outputs to fine-tune on")
    start = time.time()
    load_state(model, marked)
    new = _train(model, chat, ex, TrainConfig(**{**cfg.__dict__, "method": "sft"}))
    return Attack("finetune-canonical", {**dict(marked), **new},
                  {"train_steps": cfg.steps, "examples": len(ex), "seconds": round(time.time() - start, 1)})


def fresh_adapter(model, chat: Chat, base: Mapping[str, torch.Tensor], examples: Sequence[Example],
                  cfg: TrainConfig) -> Attack:
    """Ignore the marked weights: train the skill again on the public base
    from the marked model's (rewritten) outputs. The distillation route."""
    start = time.time()
    load_state(model, base)
    new = _train(model, chat, examples, TrainConfig(**{**cfg.__dict__, "method": "sft"}))
    return Attack("fresh-adapter-on-base", {**dict(base), **new},
                  {"train_steps": cfg.steps, "examples": len(examples), "seconds": round(time.time() - start, 1)})


__all__ = ["Attack", "subtract", "partial_rollback", "column_rollback", "quantize", "finetune_unmarked",
           "fresh_adapter"]
