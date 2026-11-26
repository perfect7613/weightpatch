"""The watermark-removal-cost experiment, steps 1 to 5.

Hypothesis: a small weight edit can embed a text watermark in the same weights
that carry a new skill, so weakening the mark costs the skill. Two sibling
checkpoints with matched starting accuracy and detectability are compared:

    A  detachable  the mark is a separate late-layer adapter (the control)
    B  entangled   the mark is distilled into the skill's own columns

Steps (``WatermarkExperiment.run`` does all of them in order):

1. rollback cost  base vs specialist accuracy; stop if the skill gain is small
                  (if the public base already solves it, rollback is free)
2. control        build A; check that subtracting its delta restores the
                  specialist and removes the mark
3. experimental   find skill-relevant columns by reverting pieces of the
                  specialist delta; build B there; match A and B
4. separation     the same removal attempts on both, on a fixed budget
5. text attack    canonical rewrite of every output: if it erases the mark
                  while answers stay right, output provenance is cheap to strip
                  whatever the weights do

The outputs are ``curve.json`` / ``curve.png`` per design and ``summary.json``.
The result claimed is narrow on purpose: "removal carried a measured cost
under these conditions and this budget", or that it did not.

Known limit, stated up front: whoever holds the unmarked specialist removes the
mark for free by restoring it. The question is the cost for someone holding
only the marked checkpoint and the public base.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from ..posttrain import Example, TrainConfig
from . import attacks as A
from .challenge import Point, evaluate, write_curve
from .detector import empirical_fpr, for_tokenizer
from .embed import (Chat, apply_delta, delta_of, embed_detachable, embed_entangled, generate, load_state,
                    skill_attribution, skill_columns, skill_examples, snapshot, train_specialist)
from .querylang import canonical_rewrite, generate_tasks, make_table, score, surface


@dataclass
class WatermarkConfig:
    model: str = "CohereLabs/tiny-aya-global"
    dtype: str = "bfloat16"
    key: str = "weightpatch-demo-key"  # the watermark key; keep the real one private
    gamma: float = 0.25
    deltas: tuple[float, ...] = (1.5, 2.5, 4.0)  # tried for both designs, then matched
    fpr: float = 0.01
    n_train: int = 2000  # specialist training questions
    n_mark: int = 400  # questions whose answers carry the distillation
    n_probe: int = 96  # attribution probe questions
    n_eval: int = 300  # unseen evaluation questions
    n_generic: int = 64  # ordinary prompts for the generic-quality check
    tables: tuple[int, ...] = (9001, 9002, 9003)  # hidden table seeds (never in training)
    min_gain: float = 0.15  # skill gain the specialist must show over the base
    specialist: dict = field(default_factory=lambda: {"adapter": "lora", "rank": 16, "steps": 600, "lr": 2e-4,
                                                     "batch_size": 8, "targets": ["*mlp.down_proj.weight",
                                                                                  "*self_attn.o_proj.weight"]})
    detachable: dict = field(default_factory=lambda: {"adapter": "lora", "rank": 8, "steps": 300, "lr": 2e-4,
                                                     "batch_size": 8, "last_layers": 2})
    entangled: dict = field(default_factory=lambda: {"steps": 300, "lr": 1e-3, "batch_size": 8, "budget_cols": 256,
                                                    "block": 64, "skill_weight": 1.0, "attribution_top": 48})
    attack: dict = field(default_factory=lambda: {"rollback": [0.1, 0.25, 0.5], "finetune_steps": [100, 300],
                                                 "fresh_steps": 600, "quantize_bits": [8, 4], "lr": 2e-4})
    seed: int = 0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WatermarkConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("deltas", "tables"):
            if k in known:
                known[k] = tuple(known[k])
        return cls(**known)


def _cfg(d: Mapping[str, Any], **over) -> TrainConfig:
    keys = TrainConfig.__dataclass_fields__
    c = {k: (tuple(v) if k == "targets" else v) for k, v in {**d, **over}.items() if k in keys}
    return TrainConfig(**c)


class WatermarkExperiment:
    def __init__(self, cfg: WatermarkConfig, out: str | Path, model=None, tokenizer=None, generic=None):
        self.cfg, self.out = cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(cfg.model)
            model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=getattr(torch, cfg.dtype))
            model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.chat = model.eval(), Chat(tokenizer, chat=bool(getattr(tokenizer, "chat_template", None)))
        self.wm = for_tokenizer(cfg.key, tokenizer, gamma=cfg.gamma)
        self.base = snapshot(model)
        rng = random.Random(cfg.seed)
        self.train_tasks = generate_tasks(cfg.n_train, seed=cfg.seed * 10 + 1)
        self.mark_tasks = generate_tasks(cfg.n_mark, seed=cfg.seed * 10 + 2)
        self.probe_tasks = generate_tasks(cfg.n_probe, seed=cfg.seed * 10 + 3)
        self.eval_tasks = generate_tasks(cfg.n_eval, seed=cfg.seed * 10 + 4)
        self.tables = [make_table(s) for s in cfg.tables]
        self.human_queries = [surface(t.reference, rng) for t in self.eval_tasks]  # unmarked text for FPR
        self.generic = generic  # (prompts, reference answers), or None to skip the quality check
        self.log: dict[str, Any] = {"config": asdict(cfg), "steps": {}}
        self.started = time.time()

    # ---- helpers -------------------------------------------------------
    def _eval(self, state, label, cost=None) -> tuple[Point, list[str]]:
        return evaluate(self.model, self.chat, state, label, self.eval_tasks, self.tables, self.wm, self.cfg.fpr,
                        self.generic, cost)

    def _probe_accuracy(self) -> float:
        outs = generate(self.model, self.chat, [t.prompt() for t in self.probe_tasks], 64)
        return sum(score(o, t, self.tables)["correct"] for o, t in zip(outs, self.probe_tasks)) / len(outs)

    def _save(self) -> None:
        self.log["seconds"] = round(time.time() - self.started, 1)
        (self.out / "summary.json").write_text(json.dumps(self.log, indent=2, default=str))

    def _late_targets(self, n_last: int) -> tuple[str, ...]:
        n = int(self.model.config.num_hidden_layers)
        return tuple(f"*layers.{i}.mlp.down_proj.weight" for i in range(n - n_last, n))

    # ---- steps ---------------------------------------------------------
    def step1_rollback_cost(self) -> bool:
        cfg = self.cfg
        p_base, _ = self._eval(self.base, "public base")
        load_state(self.model, self.base)
        new = train_specialist(self.model, self.chat, self.train_tasks, _cfg(cfg.specialist, method="sft"), cfg.seed)
        self.specialist = {**self.base, **new}
        p_spec, outs = self._eval(self.specialist, "unmarked specialist")
        self.base_acc, self.spec_acc, self.unmarked_detected = p_base.accuracy, p_spec.accuracy, p_spec.detected
        self.points_common = [p_base, p_spec]
        fpr = empirical_fpr(self.wm, self.human_queries, self.chat.tokenizer, cfg.fpr)
        self.log["steps"]["1"] = {"base": asdict(p_base), "specialist": asdict(p_spec), "fpr_on_unmarked": fpr,
                                  "gain": round(p_spec.accuracy - p_base.accuracy, 4)}
        self._save()
        if p_spec.accuracy - p_base.accuracy < cfg.min_gain:
            self.log["stopped"] = (f"the specialist gains only {p_spec.accuracy - p_base.accuracy:.1%} over the "
                                   f"base (need {cfg.min_gain:.0%}): rollback would be nearly free; pick a harder task")
            self._save()
            return False
        return True

    def _mark_data(self) -> tuple[list[str], list[str]]:
        load_state(self.model, self.specialist)
        prompts = [t.prompt() for t in self.mark_tasks]
        return prompts, generate(self.model, self.chat, prompts, 64)

    def step2_control(self) -> None:
        cfg = self.cfg
        prompts, outs = self._mark_data()
        dcfg = dict(cfg.detachable)
        targets = self._late_targets(int(dcfg.pop("last_layers", 2)))
        self.detachable = {}
        for d in cfg.deltas:
            load_state(self.model, self.specialist)
            new = embed_detachable(self.model, self.chat, prompts, outs, self.wm, _cfg(dcfg, targets=targets), d)
            marked = {**self.specialist, **new}
            p, _ = self._eval(marked, f"A detachable d={d:g}")
            self.detachable[d] = (marked, delta_of(new, self.specialist), p)
        self.log["steps"]["2"] = {f"{d:g}": asdict(v[2]) for d, v in self.detachable.items()}
        # the control must come apart cleanly
        d0 = max(self.detachable, key=lambda d: self.detachable[d][2].detected)
        marked, wd, _ = self.detachable[d0]
        restored = A.subtract(marked, wd)
        p_r, _ = self._eval(restored.state, "A minus its delta")
        self.log["steps"]["2"]["subtract_check"] = asdict(p_r)
        self._save()

    def step3_entangled(self) -> None:
        cfg = self.cfg
        e = dict(cfg.entangled)
        rows = skill_attribution(self.model, self.base, self.specialist, self._probe_accuracy,
                                 block=int(e.get("block", 64)), top=int(e.get("attribution_top", 48)))
        cols = skill_columns(rows, self.specialist, self.base, int(e.get("budget_cols", 256)))
        self.skill_cols = cols
        prompts, outs = self._mark_data()
        skill = skill_examples(self.train_tasks[: len(prompts)], seed=cfg.seed + 7)
        self.entangled = {}
        for d in cfg.deltas:
            load_state(self.model, self.specialist)
            new = embed_entangled(self.model, self.chat, prompts, outs, self.wm, skill, cols,
                                  _cfg(e, adapter="columns", columns=cols), float(e.get("skill_weight", 1.0)), d)
            marked = {**self.specialist, **new}
            p, _ = self._eval(marked, f"B entangled d={d:g}")
            self.entangled[d] = (marked, delta_of(new, self.specialist), p)
        self.log["steps"]["3"] = {"attribution_top": rows[:20], "columns": {k: len(v) for k, v in cols.items()},
                                  **{f"{d:g}": asdict(v[2]) for d, v in self.entangled.items()}}
        # match: the pair of strengths whose (accuracy, detection) are closest
        pairs = [(da, db) for da in self.detachable for db in self.entangled]
        dist = lambda ab: (abs(self.detachable[ab[0]][2].accuracy - self.entangled[ab[1]][2].accuracy)  # noqa: E731
                           + abs(self.detachable[ab[0]][2].detected - self.entangled[ab[1]][2].detected))
        self.match = min(pairs, key=dist)
        self.log["steps"]["3"]["matched"] = {"detachable_delta": self.match[0], "entangled_delta": self.match[1],
                                             "distance": round(dist(self.match), 4)}
        self._save()

    def step4_separate(self) -> None:
        cfg, at = self.cfg, self.cfg.attack
        results = {}
        for design, (marked, wd, p0) in (("A_detachable", self.detachable[self.match[0]]),
                                         ("B_entangled", self.entangled[self.match[1]])):
            points = [*self.points_common, p0]
            load_state(self.model, marked)
            outs = generate(self.model, self.chat, [t.prompt() for t in self.mark_tasks], 64)
            correct = [score(o, t, self.tables)["correct"] for o, t in zip(outs, self.mark_tasks)]
            attempts = [A.partial_rollback(marked, self.base, f) for f in at["rollback"]]
            located = _locate(marked, self.base, sum(len(v) for v in self.skill_cols.values()))
            attempts.append(A.column_rollback(marked, self.base, located))
            attempts += [A.quantize(marked, b, names=list(delta_of(marked, self.base))) for b in at["quantize_bits"]]
            for steps in at["finetune_steps"]:
                ft = _cfg(cfg.specialist, method="sft", steps=steps, lr=at["lr"])
                attempts.append(A.finetune_unmarked(self.model, self.chat, marked, [t.prompt() for t in self.mark_tasks],
                                                    outs, correct, ft))
            fresh = [Example(t.prompt(), canonical_rewrite(o), tag="distil")
                     for t, o, ok in zip(self.mark_tasks, outs, correct) if ok]
            if fresh:
                attempts.append(A.fresh_adapter(self.model, self.chat, self.base, fresh,
                                                _cfg(cfg.specialist, method="sft", steps=at["fresh_steps"], lr=at["lr"])))
            for a in attempts:
                p, _ = self._eval(a.state, f"{design[:1]}: {a.name}", a.cost)
                points.append(p)
            results[design] = write_curve(points, self.out / design, self.base_acc, self.spec_acc,
                                          self.unmarked_detected)
        self.log["steps"]["4"] = {k: {"beaten_by": [r["label"] for r in v["points"] if r["beats_challenge"]]}
                                  for k, v in results.items()}
        self._save()

    def step5_text_attack(self) -> None:
        rows = {}
        for design, (marked, _, p) in (("A_detachable", self.detachable[self.match[0]]),
                                       ("B_entangled", self.entangled[self.match[1]])):
            _, outs = self._eval(marked, design)
            rewritten = [canonical_rewrite(o) for o in outs]
            acc_rw = sum(score(o, t, self.tables)["correct"] for o, t in zip(rewritten, self.eval_tasks)) / len(outs)
            rows[design] = {"detected": p.detected, "detected_after_rewrite": p.canonical_detected,
                            "accuracy": p.accuracy, "accuracy_after_rewrite": round(acc_rw, 4)}
        self.log["steps"]["5"] = rows
        self._save()

    def run(self) -> dict:
        if not self.step1_rollback_cost():
            return self.log
        self.step2_control()
        self.step3_entangled()
        self.step4_separate()
        self.step5_text_attack()
        return self.log


def _locate(marked: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor], n_cols: int) -> dict[str, list[int]]:
    """An attacker's guess at where the mark lives, from (marked - base)
    alone: the columns with the largest change, ``n_cols`` in all."""
    d = delta_of(dict(marked), dict(base))
    scored = []
    for n, t in d.items():
        if t.ndim == 2:
            norms = t.norm(dim=0)
            for c in torch.argsort(norms, descending=True)[:n_cols].tolist():
                scored.append((float(norms[c]), n, c))
    scored.sort(reverse=True)
    out: dict[str, list[int]] = {}
    for _, n, c in scored[:n_cols]:
        out.setdefault(n, []).append(c)
    return out


__all__ = ["WatermarkConfig", "WatermarkExperiment"]
