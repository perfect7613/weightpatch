"""Teach a skill, find where it lives, and bake a watermark in.

Everything here works on a plain Hugging Face causal LM and state dicts of
float32 CPU tensors, using the post-training engine (``posttrain.py``):

- :func:`train_specialist`   SFT on TQL questions -> the unmarked specialist
- :func:`skill_attribution`  revert each changed tensor (or column block) to
                             the base and measure the accuracy drop: where
                             the new skill lives
- :func:`embed_detachable`   the control: a watermark adapter on late layers,
                             a separate delta that subtracting removes
- :func:`embed_entangled`    the hypothesis: watermark distillation restricted
                             to the skill-relevant columns, trained together
                             with the skill objective, so the two share weights
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch

from ..posttrain import Example, TrainConfig, make_objective, train
from .detector import UnigramWatermark
from .querylang import Task, surface

State = dict[str, torch.Tensor]


# ---------------------------------------------------------------- model state
@torch.no_grad()
def load_state(model, state: Mapping[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for n, t in state.items():
        if n in params:
            params[n].copy_(t.to(device=params[n].device, dtype=params[n].dtype))


def snapshot(model) -> State:
    """The model's weights on the CPU in their own dtype. States elsewhere
    share these tensors and hold float32 copies only of what changed, so a
    3B model costs one bf16 copy plus its deltas, not a float32 copy per arm."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def apply_delta(state: Mapping[str, torch.Tensor], delta: Mapping[str, torch.Tensor], sign: float = 1.0) -> State:
    out = dict(state)
    for n, d in delta.items():
        out[n] = state[n].float() + sign * d.float()
    return out


def delta_of(new: Mapping[str, torch.Tensor], old: Mapping[str, torch.Tensor]) -> State:
    return {n: new[n].float() - old[n].float() for n in new if n in old and not torch.equal(new[n], old[n])}


@dataclass
class Chat:
    """Formats prompts the way the model is run (chat template or plain)."""

    tokenizer: object
    chat: bool = True

    def head(self, prompt: str) -> str:
        tok = self.tokenizer
        if self.chat and getattr(tok, "chat_template", None):
            return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
        return prompt + " "

    @property
    def add_bos(self) -> bool:
        return not (self.chat and getattr(self.tokenizer, "chat_template", None))


@torch.no_grad()
def generate(model, chat: Chat, prompts: Sequence[str], max_new_tokens: int = 64, batch: int = 16) -> list[str]:
    tok = chat.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    out: list[str] = []
    model.eval()
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), batch):
        heads = [chat.head(p) for p in prompts[i:i + batch]]
        enc = tok(heads, return_tensors="pt", padding=True, add_special_tokens=chat.add_bos).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def _train(model, chat: Chat, examples: Sequence[Example], cfg: TrainConfig, **obj_kw) -> State:
    obj = make_objective(cfg, chat.tokenizer, chat.head, next(model.parameters()).device, add_bos=chat.add_bos,
                         **obj_kw)
    # kept in the deployment dtype: a sibling checkpoint costs half the host memory, and
    # bf16 is what is evaluated and shipped anyway
    return {n: t.to(torch.bfloat16) for n, t in train(model, examples, cfg, obj).new.items()}


# ---------------------------------------------------------------- 1. specialist
def skill_examples(tasks: Sequence[Task], seed: int = 0, with_spec: bool = False, spellings: int = 1) -> list[Example]:
    """Question -> a reference query in a random valid spelling. Varied
    spellings keep the room a watermark needs; one fixed spelling would
    leave nothing to choose."""
    rng = random.Random(seed)
    return [Example(t.prompt(with_spec), surface(t.reference, rng), tag="skill")
            for t in tasks for _ in range(spellings)]


def train_specialist(model, chat: Chat, tasks: Sequence[Task], cfg: TrainConfig, seed: int = 0) -> State:
    """The unmarked specialist: the base with the skill trained in. Returns
    the changed tensors (float32); the model is left as it was."""
    return _train(model, chat, skill_examples(tasks, seed, spellings=2), cfg)


# ---------------------------------------------------------------- 2. where the skill lives
def skill_attribution(model, base: Mapping[str, torch.Tensor], specialist: Mapping[str, torch.Tensor],
                      evaluate: Callable[[], float], block: int | None = None, top: int | None = None) -> list[dict]:
    """Revert one piece of (specialist - base) at a time and measure accuracy
    with ``evaluate`` (which runs the model as currently loaded). A piece is a
    whole tensor, or with ``block`` a block of that many columns. Returns
    pieces sorted by accuracy drop, largest first. The model ends loaded
    with the specialist."""
    delta = delta_of(specialist, base)
    pieces: list[tuple[str, slice | None]] = []
    for n, d in delta.items():
        if block and d.ndim == 2:
            norms = d.norm(dim=0)
            order = torch.argsort(norms, descending=True).tolist()
            for k in range(0, len(order), block):
                pieces.append((n, order[k:k + block]))
        else:
            pieces.append((n, None))
    if top:
        pieces.sort(key=lambda p: -float(delta[p[0]][:, p[1]].norm() if p[1] is not None else delta[p[0]].norm()))
        pieces = pieces[:top]
    load_state(model, specialist)
    full = evaluate()
    rows = []
    for name, cols in pieces:
        t = specialist[name].clone()
        if cols is None:
            t = base[name].float().clone()
        else:
            t[:, cols] = base[name].float()[:, cols]
        load_state(model, {name: t})
        acc = evaluate()
        load_state(model, {name: specialist[name]})
        rows.append({"tensor": name, "cols": cols, "accuracy_reverted": acc, "drop": round(full - acc, 4)})
    rows.sort(key=lambda r: -r["drop"])
    return rows


def skill_columns(rows: Sequence[dict], specialist: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor],
                  budget_cols: int = 256) -> dict[str, list[int]]:
    """The columns the entangled watermark may train: from the pieces whose
    reversal cost the most accuracy, up to ``budget_cols`` columns in all.
    Whole-tensor pieces contribute their largest-delta columns."""
    out: dict[str, list[int]] = {}
    used = 0
    for r in rows:
        if r["drop"] <= 0 or used >= budget_cols:
            break
        n = r["tensor"]
        if specialist[n].ndim != 2:
            continue
        cols = r["cols"]
        if cols is None:
            norms = (specialist[n].float() - base[n].float()).norm(dim=0)
            cols = torch.argsort(norms, descending=True)[: min(64, budget_cols - used)].tolist()
        cols = [c for c in cols if c not in set(out.get(n, []))][: budget_cols - used]
        out.setdefault(n, []).extend(cols)
        used += len(cols)
    return out


# ---------------------------------------------------------------- 3. watermark
def embed_detachable(model, chat: Chat, prompts: Sequence[str], responses: Sequence[str], wm: UnigramWatermark,
                     cfg: TrainConfig, delta: float | None = None) -> State:
    """Control: distil the green-list bias into a LoRA on late layers only,
    with no skill term. Returns the new tensors; (new - specialist) is the
    detachable watermark delta."""
    ex = [Example(p, r, tag="wm") for p, r in zip(prompts, responses)]
    c = TrainConfig(**{**cfg.__dict__, "method": "distill"})
    return _train(model, chat, ex, c, bias=wm.bias(delta))


def embed_entangled(model, chat: Chat, prompts: Sequence[str], responses: Sequence[str], wm: UnigramWatermark,
                    skill: Sequence[Example], columns: Mapping[str, Sequence[int]], cfg: TrainConfig,
                    skill_weight: float = 1.0, delta: float | None = None) -> State:
    """Hypothesis: distil the bias into exactly the skill-relevant columns,
    with the skill's own loss in the same step, so the mark and the skill are
    carried by the same weights."""
    ex = [Example(p, r, tag="wm") for p, r in zip(prompts, responses)] + list(skill)
    c = TrainConfig(**{**cfg.__dict__, "method": "distill", "adapter": "columns",
                       "columns": {k: list(v) for k, v in columns.items()}})
    return _train(model, chat, ex, c, bias=wm.bias(delta), skill_weight=skill_weight)


__all__ = ["load_state", "snapshot", "apply_delta", "delta_of", "Chat", "generate", "skill_examples",
           "train_specialist", "skill_attribution", "skill_columns", "embed_detachable", "embed_entangled"]
