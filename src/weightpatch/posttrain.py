"""Post-training engine: small, budgeted gradient training on the live model.

The harness's other route to a better model. Weight editing removes an
obstacle the model already routes around (a refusal direction, a loop); it
cannot add an ability the model lacks. Post-training can. This module trains
on the borrowed live model and hands back float32 copies of the tensors it
changed, which the caller stages through :meth:`EditSession.adopt`, so a
trained candidate is graded by the same sealed grader as an edit, in the
uncapped (method) arm.

Three adapters decide *where* training may change the model:

- ``lora``     a low-rank delta ``B @ A`` on chosen 2-D tensors (B starts at 0)
- ``columns``  a dense delta on chosen columns only: the hybrid mode, which
               trains exactly the columns a weight edit or a localizer found
- ``full``     the chosen tensors themselves

Three objectives decide *what* it learns:

- :class:`SFT`      cross-entropy on response tokens (rejection-sampled answers)
- :class:`DPO`      preference pairs against the starting model as reference
- :class:`Distill`  KL to the starting model's logits plus a fixed logit bias
                    (used to bake a watermark into weights)

Every example carries a weight, so replay data (the model's own answers at the
start of training) can be mixed in to hold capability in place. Adapters are
parametrizations: they wrap a weight without replacing the Parameter, so the
borrowed model's parameter table stays valid and is restored on exit.

Nothing here reads grader data. Callers build examples from dev sets only.
"""

from __future__ import annotations

import fnmatch
import math
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

DEFAULT_TARGETS = ("*mlp.down_proj.weight", "*self_attn.o_proj.weight")
PROTECTED = ("*embed*", "*lm_head*", "*unembed*", "*norm*")


@dataclass
class Example:
    """One training example. ``rejected`` is used by DPO only."""

    prompt: str
    response: str = ""
    rejected: str = ""
    weight: float = 1.0
    tag: str = ""  # where it came from: "self:<set>", "replay", "agent", ...


@dataclass
class TrainConfig:
    method: str = "sft"  # sft | dpo | distill
    adapter: str = "lora"  # lora | columns | full
    targets: tuple[str, ...] = DEFAULT_TARGETS  # fnmatch patterns over parameter names
    layers: tuple[int, ...] | None = None  # restrict targets to these layer indices
    columns: Mapping[str, Sequence[int]] | None = None  # adapter="columns": tensor -> columns
    rank: int = 8
    alpha: float = 16.0
    lr: float = 1e-4
    steps: int = 100
    batch_size: int = 4
    max_len: int = 768
    beta: float = 0.1  # DPO temperature
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    warmup: int = 5
    seed: int = 0
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.method not in ("sft", "dpo", "distill"):
            raise ValueError(f"unknown method {self.method!r}; use sft, dpo or distill")
        if self.adapter not in ("lora", "columns", "full"):
            raise ValueError(f"unknown adapter {self.adapter!r}; use lora, columns or full")
        if self.adapter == "columns" and not self.columns:
            raise ValueError("adapter='columns' needs columns={tensor_name: [column, ...]}")
        if not 0 < self.lr <= 1e-2:
            raise ValueError("lr must be in (0, 0.01]")
        if self.steps < 1 or self.batch_size < 1 or self.rank < 1:
            raise ValueError("steps, batch_size and rank must be positive")


@dataclass
class TrainResult:
    new: dict[str, torch.Tensor]  # changed tensors, float32 on CPU
    log: list[dict] = field(default_factory=list)
    trainable_params: int = 0
    tensors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    tokens: int = 0

    def summary(self) -> dict:
        losses = [r["loss"] for r in self.log]
        head, tail = losses[: max(1, len(losses) // 10)], losses[-max(1, len(losses) // 10):]
        return {"steps": len(self.log), "trainable_params": self.trainable_params, "tensors": len(self.tensors),
                "loss_start": round(sum(head) / len(head), 4) if head else None,
                "loss_end": round(sum(tail) / len(tail), 4) if tail else None,
                "seconds": round(self.seconds, 1), "tokens": self.tokens}


# ---------------------------------------------------------------- adapters
class _Adapter(nn.Module):
    enabled: bool = True

    def delta(self) -> torch.Tensor:  # float32, the weight's shape
        raise NotImplementedError

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return weight
        return weight + self.delta().to(weight.dtype)


class LowRank(_Adapter):
    def __init__(self, shape: tuple[int, int], rank: int, alpha: float, device, generator: torch.Generator):
        super().__init__()
        out_f, in_f = shape
        a = torch.randn(rank, in_f, generator=generator) / math.sqrt(in_f)
        self.A = nn.Parameter(a.to(device))
        self.B = nn.Parameter(torch.zeros(out_f, rank, device=device))
        self.scale = alpha / rank

    def delta(self) -> torch.Tensor:
        return self.scale * (self.B @ self.A)


class Columns(_Adapter):
    def __init__(self, shape: tuple[int, int], cols: Sequence[int], device):
        super().__init__()
        self.shape = tuple(shape)
        self.register_buffer("cols", torch.tensor(sorted(set(int(c) for c in cols)), dtype=torch.long, device=device))
        if len(self.cols) and (int(self.cols.min()) < 0 or int(self.cols.max()) >= shape[1]):
            raise ValueError(f"columns out of range for shape {shape}")
        self.D = nn.Parameter(torch.zeros(shape[0], len(self.cols), device=device))

    def delta(self) -> torch.Tensor:
        full = torch.zeros(self.shape, device=self.D.device, dtype=self.D.dtype)
        return full.index_copy(1, self.cols, self.D)


def select_targets(model: nn.Module, cfg: TrainConfig) -> list[str]:
    """Parameter names training may change: 2-D Linear weights that match the
    patterns, are not embeddings / output / norms, and sit in chosen layers."""
    if cfg.adapter == "columns":
        names = list(cfg.columns or {})
    else:
        names = [n for n, p in model.named_parameters()
                 if any(fnmatch.fnmatch(n, t) for t in cfg.targets) and p.ndim == 2]
    out = []
    for n in names:
        if any(fnmatch.fnmatch(n, p) for p in PROTECTED):
            raise ValueError(f"{n} is protected: embeddings, the output layer and norms are not trained")
        if cfg.layers is not None and layer_of(n) not in set(cfg.layers):
            continue
        out.append(n)
    if not out:
        raise ValueError("no parameter matches the training targets")
    return out


def layer_of(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p in ("layers", "h", "blocks") and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _owner(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    mod_name, _, attr = name.rpartition(".")
    return model.get_submodule(mod_name), attr


@contextmanager
def attached(model: nn.Module, cfg: TrainConfig):
    """Freeze the model, wrap the target weights with adapters, and undo both
    on exit. Yields (adapters by name, trainable parameters)."""
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    names = select_targets(model, cfg)
    adapters: dict[str, _Adapter] = {}
    g = torch.Generator().manual_seed(cfg.seed)
    params: list[nn.Parameter] = []
    try:
        for n in names:
            module, attr = _owner(model, n)
            w = getattr(module, attr)
            if cfg.adapter == "full":
                w.requires_grad_(True)
                params.append(w)
                continue
            if cfg.adapter == "lora":
                ad: _Adapter = LowRank(tuple(w.shape), cfg.rank, cfg.alpha, w.device, g)
            else:
                ad = Columns(tuple(w.shape), cfg.columns[n], w.device)
            parametrize.register_parametrization(module, attr, ad, unsafe=True)
            adapters[n] = ad
            params.extend(ad.parameters())
        yield adapters, params
    finally:
        for n, ad in adapters.items():
            module, attr = _owner(model, n)
            if parametrize.is_parametrized(module, attr):
                parametrize.remove_parametrizations(module, attr, leave_parametrized=False)
        for n, p in model.named_parameters():
            p.requires_grad_(flags.get(n, False))


@contextmanager
def adapters_off(adapters: Mapping[str, _Adapter]):
    """Run the starting model: every adapter switched off for the block."""
    for ad in adapters.values():
        ad.enabled = False
    try:
        yield
    finally:
        for ad in adapters.values():
            ad.enabled = True


# ---------------------------------------------------------------- batching
@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor  # -100 outside the response
    weights: torch.Tensor  # one per example


def encode(tokenizer, heads: Sequence[str], responses: Sequence[str], weights: Sequence[float], max_len: int,
           device, add_bos: bool) -> Batch:
    """Prompt head + response (+ EOS), right-padded, with loss only on the
    response. A response cut by ``max_len`` keeps its prefix."""
    rows, labs = [], []
    eos = tokenizer.eos_token_id
    for h, r in zip(heads, responses):
        hid = tokenizer.encode(h, add_special_tokens=add_bos)
        rid = tokenizer.encode(r, add_special_tokens=False) + ([eos] if eos is not None else [])
        hid = hid[-max(1, max_len // 2):]  # keep the end of a long prompt
        rid = rid[: max(1, max_len - len(hid))]
        rows.append(hid + rid)
        labs.append([-100] * len(hid) + rid)
    width = max(len(r) for r in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos or 0)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, (r, l) in enumerate(zip(rows, labs)):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = 1
        labels[i, : len(l)] = torch.tensor(l)
    return Batch(ids.to(device), mask.to(device), labels.to(device),
                 torch.tensor(list(weights), dtype=torch.float32, device=device))


def response_logits(model: nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float32 logits at the positions that predict response tokens, the
    target ids there, and the example index of each position. The LM head is
    applied to those positions only: full-sequence logits over a 262k
    vocabulary would not fit."""
    body = getattr(model, model.base_model_prefix, model)
    hidden = body(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
    targets = batch.labels[:, 1:]
    sel = targets != -100
    h = hidden[:, :-1][sel]
    head = model.get_output_embeddings()
    logits = head(h).float()
    scale = getattr(model, "logit_scale", None)
    if scale is not None:
        logits = logits * float(scale)
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    rows = torch.arange(targets.shape[0], device=targets.device).unsqueeze(1).expand_as(targets)[sel]
    return logits, targets[sel], rows


def sequence_logp(model: nn.Module, batch: Batch) -> torch.Tensor:
    """Summed log-probability of each example's response."""
    logits, tgt, rows = response_logits(model, batch)
    lp = torch.log_softmax(logits, -1).gather(1, tgt.unsqueeze(1)).squeeze(1)
    out = torch.zeros(batch.input_ids.shape[0], device=lp.device)
    return out.index_add(0, rows, lp)


# ---------------------------------------------------------------- objectives
class Objective(Protocol):
    def prepare(self, model: nn.Module, adapters: Mapping[str, _Adapter], data: Sequence[Example]) -> None: ...

    def loss(self, model: nn.Module, adapters: Mapping[str, _Adapter], idx: Sequence[int]) -> tuple[torch.Tensor, dict]: ...


@dataclass
class _Base:
    tokenizer: Any
    head: Callable[[str], str]
    cfg: TrainConfig
    device: Any
    add_bos: bool = False
    data: Sequence[Example] = ()

    def prepare(self, model, adapters, data) -> None:
        self.data = list(data)

    def _batch(self, idx: Sequence[int], field_: str = "response") -> Batch:
        ex = [self.data[i] for i in idx]
        return encode(self.tokenizer, [self.head(e.prompt) for e in ex], [getattr(e, field_) for e in ex],
                      [e.weight for e in ex], self.cfg.max_len, self.device, self.add_bos)


class SFT(_Base):
    def loss(self, model, adapters, idx):
        b = self._batch(idx)
        logits, tgt, rows = response_logits(model, b)
        tok = F.cross_entropy(logits, tgt, reduction="none")
        per = torch.zeros(len(idx), device=tok.device).index_add(0, rows, tok)
        n = torch.zeros(len(idx), device=tok.device).index_add(0, rows, torch.ones_like(tok)).clamp(min=1)
        w = b.weights
        loss = ((per / n) * w).sum() / w.sum().clamp(min=1e-8)
        return loss, {"tokens": int(tgt.numel())}


class DPO(_Base):
    """Direct preference optimisation against the starting model."""

    ref: dict[int, tuple[float, float]]

    def prepare(self, model, adapters, data) -> None:
        super().prepare(model, adapters, data)
        if any(not e.rejected for e in self.data):
            raise ValueError("DPO needs a rejected response in every example")
        self.ref = {}
        with torch.no_grad(), adapters_off(adapters):
            for i in range(0, len(self.data), self.cfg.batch_size):
                idx = list(range(i, min(i + self.cfg.batch_size, len(self.data))))
                c = sequence_logp(model, self._batch(idx, "response"))
                r = sequence_logp(model, self._batch(idx, "rejected"))
                for k, j in enumerate(idx):
                    self.ref[j] = (float(c[k]), float(r[k]))

    def loss(self, model, adapters, idx):
        c = sequence_logp(model, self._batch(idx, "response"))
        r = sequence_logp(model, self._batch(idx, "rejected"))
        rc = torch.tensor([self.ref[i][0] for i in idx], device=c.device)
        rr = torch.tensor([self.ref[i][1] for i in idx], device=c.device)
        margin = self.cfg.beta * ((c - rc) - (r - rr))
        w = torch.tensor([self.data[i].weight for i in idx], device=c.device)
        loss = (-F.logsigmoid(margin) * w).sum() / w.sum().clamp(min=1e-8)
        m = margin.detach()
        return loss, {"margin": round(float(m.mean()), 4), "acc": round(float((m > 0).float().mean()), 3)}


class Distill(_Base):
    """KL(teacher || student) on response positions, where the teacher is the
    starting model with ``bias`` added to its logits (a watermark's green
    list, say). Optional ``skill`` examples (weight > 0, tag "skill") add a
    cross-entropy term so a skill is trained in the same weights."""

    bias: torch.Tensor | None = None
    skill_weight: float = 0.0

    def loss(self, model, adapters, idx):
        b = self._batch(idx)
        with torch.no_grad(), adapters_off(adapters):
            t_logits, _, _ = response_logits(model, b)
            if self.bias is not None:
                t_logits = t_logits + self.bias.to(t_logits.device)
        s_logits, tgt, rows = response_logits(model, b)
        kl = F.kl_div(torch.log_softmax(s_logits, -1), torch.log_softmax(t_logits, -1), log_target=True,
                      reduction="none").sum(-1)
        w = b.weights[rows]
        loss = (kl * w).sum() / w.sum().clamp(min=1e-8)
        stats = {"kl": round(float(loss.detach()), 5)}
        skill = [i for i in idx if self.data[i].tag == "skill"]
        if self.skill_weight > 0 and skill:
            ce = F.cross_entropy(s_logits, tgt, reduction="none")
            m = torch.tensor([self.data[i].tag == "skill" for i in idx], device=ce.device)[rows]
            if m.any():
                ce_loss = ce[m].mean()
                loss = loss + self.skill_weight * ce_loss
                stats["skill_ce"] = round(float(ce_loss.detach()), 4)
        return loss, stats


def make_objective(cfg: TrainConfig, tokenizer, head: Callable[[str], str], device, add_bos: bool = False,
                   bias: torch.Tensor | None = None, skill_weight: float = 0.0) -> _Base:
    cls = {"sft": SFT, "dpo": DPO, "distill": Distill}[cfg.method]
    obj = cls(tokenizer, head, cfg, device, add_bos)
    if isinstance(obj, Distill):
        obj.bias, obj.skill_weight = bias, skill_weight
    return obj


# ---------------------------------------------------------------- loop
def train(model: nn.Module, examples: Sequence[Example], cfg: TrainConfig, objective: _Base,
          on_step: Callable[[dict], None] | None = None, deadline: float | None = None) -> TrainResult:
    """Train adapters on ``model`` in place for ``cfg.steps`` steps and return
    the changed tensors (start + learned delta, float32 CPU). The model's own
    weights are left exactly as they were: adapters are removed on exit, and
    ``full`` training writes back the starting values."""
    if not examples:
        raise ValueError("no training examples")
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = time.time()
    was_training = model.training
    gc_on = False
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        gc_on = True
    saved_full: dict[str, torch.Tensor] = {}
    result = TrainResult(new={})
    targets = select_targets(model, cfg)  # before attaching: parametrized weights change their names
    try:
        # the agent's kernel runs tools under no_grad; training needs gradients back on
        with torch.enable_grad(), attached(model, cfg) as (adapters, params):
            if cfg.adapter == "full":
                named = dict(model.named_parameters())
                saved_full = {n: named[n].detach().clone() for n in targets}
            result.trainable_params = sum(p.numel() for p in params)
            result.tensors = targets
            model.train()
            objective.prepare(model, adapters, examples)
            opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
            order: list[int] = []
            for step in range(cfg.steps):
                if deadline is not None and time.time() > deadline:
                    break
                if len(order) < cfg.batch_size:
                    fresh = list(range(len(examples)))
                    rng.shuffle(fresh)
                    order.extend(fresh)
                idx, order = order[: cfg.batch_size], order[cfg.batch_size:]
                for g in opt.param_groups:
                    g["lr"] = cfg.lr * min(1.0, (step + 1) / max(1, cfg.warmup))
                loss, stats = objective.loss(model, adapters, idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
                opt.step()
                row = {"step": step + 1, "loss": round(float(loss.detach()), 5), "grad_norm": round(gnorm, 4), **stats}
                result.tokens += int(stats.get("tokens", 0))
                result.log.append(row)
                if on_step is not None:
                    on_step(row)
            with torch.no_grad():
                named = dict(model.named_parameters())
                if cfg.adapter == "full":
                    for n, orig in saved_full.items():
                        result.new[n] = named[n].detach().float().cpu().clone()
                        named[n].copy_(orig)
                else:
                    for n, ad in adapters.items():
                        module, attr = _owner(model, n)
                        base = module.parametrizations[attr].original
                        result.new[n] = (base.detach().float() + ad.delta().detach().float()).cpu()
    finally:
        if gc_on and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.train(was_training)
        if not was_training:
            model.eval()
    result.seconds = time.time() - start
    return result


def columns_of_change(baseline: Mapping[str, torch.Tensor], current: Mapping[str, torch.Tensor]) -> dict[str, list[int]]:
    """For each changed 2-D tensor, the columns where any entry differs from
    the baseline in the deployment dtype: where a weight edit acted."""
    out = {}
    for n, t in current.items():
        if n not in baseline or t.ndim != 2:
            continue
        diff = (t.to(torch.bfloat16) != baseline[n].to(torch.bfloat16)).any(dim=0)
        cols = torch.nonzero(diff).flatten().tolist()
        if cols:
            out[n] = cols
    return out


__all__ = ["Example", "TrainConfig", "TrainResult", "LowRank", "Columns", "attached", "adapters_off", "encode",
           "response_logits", "sequence_logp", "SFT", "DPO", "Distill", "make_objective", "train",
           "select_targets", "columns_of_change", "layer_of", "DEFAULT_TARGETS"]
