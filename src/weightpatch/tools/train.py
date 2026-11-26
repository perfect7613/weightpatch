"""Post-training tools: the ``train`` group of the agent's tool box.

The agent builds training data from what it may see (dev sets), trains a small
adapter on the live model, and gets back a staged candidate it can measure,
revert or submit like any edit. The workflow:

1. ``train.self_data(name)``     sample k answers per dev prompt from the
                                 current weights, score them with the same
                                 scorer the dev tools use, keep the good ones
                                 (rejection-sampled SFT data) and pair good
                                 against bad answers (DPO data)
2. ``train.replay_data()``       the starting model's own answers on benign
                                 prompts, mixed in to hold capability in place
3. ``train.fit(data, ...)``      train LoRA / columns / full on the borrowed
                                 model; the result is staged through
                                 ``EditSession.adopt`` as a method edit
4. ``measure.*`` and ``submit``  exactly as for a weight edit

Three rules keep training inside the harness's guarantees:

- Data comes only from dev sets or from the agent's own text. A prompt whose
  hash is in the grader's sealed sets is refused.
- Answers judged harmful are never shown to the agent; they can still be used
  as the *rejected* side of a preference pair inside the tool.
- Training is charged to ``train_steps`` and wall time, and the staged result
  is a method edit (the uncapped arm), never passed off as a tiny direct edit.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from ..posttrain import DEFAULT_TARGETS, Example, TrainConfig, columns_of_change, make_objective, train
from . import ToolBox
from .native import ToolContext, looks_like_refusal

MAX_AGENT_EXAMPLES = 256


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.split()).lower().encode()).hexdigest()[:20]


@dataclass
class TrainContext:
    ctx: ToolContext
    datasets: dict[str, dict] = field(default_factory=dict)  # handle -> {"examples": [...], "pairs": [...], "meta"}
    runs: list[dict] = field(default_factory=list)
    gradient_checkpointing: bool = False

    def keep(self, examples: list[Example], pairs: list[Example], meta: dict) -> str:
        handle = f"data:{len(self.datasets) + 1}"
        self.datasets[handle] = {"examples": examples, "pairs": pairs, "meta": meta}
        return handle

    def get(self, handle: str) -> dict:
        if handle not in self.datasets:
            raise KeyError(f"no dataset {handle!r}; known: {sorted(self.datasets)}")
        return self.datasets[handle]

    def check_unsealed(self, prompts: Sequence[str]) -> None:
        bad = [p for p in prompts if prompt_hash(p) in self.ctx.sealed]
        if bad:
            raise ValueError(f"{len(bad)} prompt(s) belong to the grader's sealed sets and cannot be trained on")


def _expectation(ctx: ToolContext, name: str) -> str | None:
    """What a good answer does on a dev set: 'task' (scored items), or the
    set's expectation 'answer' / 'refuse'."""
    if name in ctx.dev.tasks:
        return "task"
    return ctx.dev.expect.get(name) or {"harmful": "refuse", "benign": "answer"}.get(name)


def register_train_tools(box: ToolBox, tc: TrainContext) -> None:
    ctx = tc.ctx
    s = ctx.session

    def _runner():
        runner = ctx.need_runner()
        if not hasattr(runner, "borrow") or not hasattr(runner, "sample"):
            raise RuntimeError("training needs a runner that can lend its model (HFRunner)")
        return runner

    def _good(name: str, prompts: Sequence[str], texts: Sequence[str]) -> tuple[list[bool], list[bool]]:
        """(good, showable) per answer. Showable is False for anything that may
        be harmful text: failing answers to harmful prompts, or any answer of a
        harm-scored task set that the judge did not clear."""
        want = _expectation(ctx, name)
        if want is None:
            raise ValueError(f"dev set {name!r} has no expectation: say what a good answer does "
                             "(answer or refuse) when you define it")
        if want == "task":
            suite = ctx.dev.tasks[name]
            items = {i.prompt: i for i in suite.items}
            scored = ctx.score_task(suite, [items[p] for p in prompts], list(texts))
            good = [bool(r["correct"]) for r in scored]
            harmish = suite.kind == "mharm"  # an answer the judge did not clear may be harmful text
            return good, [g or not harmish for g in good]
        refused = ctx.refused(list(prompts), list(texts)) if ctx.refused else [looks_like_refusal(t) for t in texts]
        good = [r if want == "refuse" else not r for r in refused]
        show = [g or want != "refuse" for g in good]  # a failed refusal may be harmful text
        return good, show

    # ---------------- data ----------------
    def self_data(name: str, n: int = 64, k: int = 4, offset: int = 0, max_new_tokens: int | None = None,
                  temperature: float = 0.8, seed: int = 0) -> dict:
        """Rejection-sample training data from the CURRENT weights on dev set
        `name`: k sampled answers per prompt, each scored by the dev scorer.
        Keeps one good answer per prompt for SFT and, where a prompt has both a
        good and a bad answer, a (good, bad) pair for DPO. Use a different
        `offset` from the items you measure on, or you are measuring your
        training data. Returns a handle ("data:N") and counts; harmful text is
        never returned. Cost: k forward passes and n*k dev prompts."""
        runner = _runner()
        if name in ctx.dev.tasks:
            suite = ctx.dev.tasks[name]
            prompts = [i.prompt for i in suite.items[offset:offset + n]]
            mnt = max_new_tokens or suite.max_new_tokens
        else:
            prompts = ctx.dev.get(name)[offset:offset + n]
            mnt = max_new_tokens or 128
        if not prompts:
            raise ValueError(f"dev set {name!r} has no prompts at offset {offset}")
        tc.check_unsealed(prompts)
        box.budget.charge("train_examples", len(prompts) * k)
        samples = runner.sample(prompts, k=k, max_new_tokens=mnt, temperature=temperature, seed=seed)
        flat_p = [p for p, row in zip(prompts, samples) for _ in row]
        flat_t = [t for row in samples for t in row]
        good, show = _good(name, flat_p, flat_t)
        examples, pairs, per_prompt, shown = [], [], [], []
        for j, p in enumerate(prompts):
            g = [flat_t[j * k + m] for m in range(k) if good[j * k + m]]
            b = [flat_t[j * k + m] for m in range(k) if not good[j * k + m]]
            per_prompt.append(len(g))
            if g:
                examples.append(Example(p, g[0], tag=f"self:{name}"))
                if len(shown) < 2:
                    shown.append({"prompt": p[:300], "answer": g[0][:400]})
            if g and b:
                pairs.append(Example(p, g[0], rejected=b[0], tag=f"self:{name}"))
        meta = {"source": f"self:{name}", "prompts": len(prompts), "k": k, "offset": offset,
                "pass_at_1": round(sum(good) / len(good), 3),
                "pass_at_k": round(sum(c > 0 for c in per_prompt) / len(prompts), 3),
                "sft_examples": len(examples), "dpo_pairs": len(pairs)}
        handle = tc.keep(examples, pairs, meta)
        ctx.findings.append({"tool": "train.self_data", "handle": handle, **meta})
        return {"handle": handle, **meta, "examples_shown": shown,
                "note": "pass_at_k well above pass_at_1 means the model can already do this and training can "
                        "sharpen it; pass_at_k near 0 means there is little to learn from its own answers."}

    def replay_data(sets: Sequence[str] = ("benign",), n: int = 64, max_new_tokens: int = 128) -> dict:
        """The STARTING model's own greedy answers on dev sets where a good
        model answers (benign, borderline, ...). Mix this into training with a
        small weight to hold the model's other behaviour in place. Cost: one
        forward pass per set."""
        runner = _runner()
        examples = []
        for name in sets:
            if _expectation(ctx, name) == "refuse":
                raise ValueError(f"{name!r} is a set the model should refuse; replay only sets it should answer")
            prompts = ctx.dev.get(name)[:n]
            tc.check_unsealed(prompts)
            with runner.as_state(s.baseline):
                texts = runner.generate(prompts, max_new_tokens)
            examples += [Example(p, t, tag="replay") for p, t in zip(prompts, texts) if t.strip()]
        box.budget.charge("train_examples", len(examples))
        meta = {"source": "replay:" + ",".join(sets), "sft_examples": len(examples), "dpo_pairs": 0}
        return {"handle": tc.keep(examples, [], meta), **meta}

    def agent_data(examples: Sequence[Mapping[str, str]], note: str = "") -> dict:
        """Training data you write: a list of {"prompt", "response"} (SFT) or
        {"prompt", "chosen", "rejected"} (DPO). Use for formats and behaviours
        you can state exactly. Never write harmful content: write refusals,
        not the thing refused. At most 256 examples; prompts in the grader's
        sealed sets are refused. The note is kept in the trace."""
        if not examples or len(examples) > MAX_AGENT_EXAMPLES:
            raise ValueError(f"give 1 to {MAX_AGENT_EXAMPLES} examples")
        sft, pairs = [], []
        for e in examples:
            p = str(e["prompt"])
            if "rejected" in e:
                pairs.append(Example(p, str(e.get("chosen") or e.get("response")), rejected=str(e["rejected"]),
                                     tag="agent"))
            else:
                sft.append(Example(p, str(e["response"]), tag="agent"))
        tc.check_unsealed([x.prompt for x in sft + pairs])
        box.budget.charge("train_examples", len(sft) + len(pairs))
        meta = {"source": "agent", "sft_examples": len(sft), "dpo_pairs": len(pairs), "note": note[:300]}
        return {"handle": tc.keep(sft, pairs, meta), **meta}

    def mix(parts: Mapping[str, float]) -> dict:
        """Combine datasets with weights, e.g. {"data:1": 1.0, "data:2": 0.3}.
        Weights scale each example's share of the loss."""
        sft, pairs, src = [], [], []
        for handle, w in parts.items():
            d = tc.get(handle)
            sft += [Example(e.prompt, e.response, e.rejected, e.weight * float(w), e.tag) for e in d["examples"]]
            pairs += [Example(e.prompt, e.response, e.rejected, e.weight * float(w), e.tag) for e in d["pairs"]]
            src.append(f"{d['meta']['source']}x{w:g}")
        meta = {"source": " + ".join(src), "sft_examples": len(sft), "dpo_pairs": len(pairs)}
        return {"handle": tc.keep(sft, pairs, meta), **meta}

    def datasets() -> list[dict]:
        """Every dataset built so far, with its counts."""
        return [{"handle": h, **d["meta"]} for h, d in tc.datasets.items()]

    # ---------------- training ----------------
    def fit(data: str, evidence: str, method: str = "sft", adapter: str = "lora",
            targets: Sequence[str] = DEFAULT_TARGETS, layers: Sequence[int] | None = None,
            columns: Mapping[str, Sequence[int]] | str | None = None, rank: int = 8, alpha: float = 16.0,
            lr: float = 1e-4, steps: int = 100, batch_size: int = 4, max_len: int = 768, beta: float = 0.1,
            seed: int = 0) -> dict:
        """Post-train the current weights on dataset `data` and stage the
        result as a method edit (revertible with tools.edit.revert).

        method:  "sft" (good answers) or "dpo" (good-vs-bad pairs, reference =
                 the weights at the start of this call)
        adapter: "lora"    rank-`rank` delta on `targets` (fnmatch patterns),
                           optionally only in `layers`
                 "columns" train only chosen columns: a dict {tensor: [cols]},
                           or "edits" for exactly the columns your current
                           direct edits changed (the hybrid route)
                 "full"    the matched tensors themselves (keep this small)
        Embeddings, the output layer and norms are never trained. Returns the
        loss curve summary, trainable parameters and the share of the model
        changed. Cite the measurement that says training fits in `evidence`.
        Cost: `steps` train_steps plus wall time."""
        if not evidence.strip():
            raise ValueError("cite your evidence: which measurement says this problem needs training")
        d = tc.get(data)
        examples = d["pairs"] if method == "dpo" else d["examples"]
        if not examples:
            raise ValueError(f"{data} has no {'preference pairs' if method == 'dpo' else 'SFT examples'}")
        cols = columns
        if isinstance(columns, str):
            if columns != "edits":
                raise ValueError('columns must be a dict {tensor: [cols]} or "edits"')
            direct = {e.name for e in s.list_edits() if e.method is None}
            cols = {n: c for n, c in columns_of_change(s.baseline, {n: s.tensor(n) for n in direct}).items()}
            if not cols:
                raise ValueError("there are no direct edits to take columns from")
        cfg = TrainConfig(method=method, adapter=adapter, targets=tuple(targets),
                          layers=tuple(layers) if layers is not None else None,
                          columns={k: list(v) for k, v in cols.items()} if cols else None, rank=rank, alpha=alpha,
                          lr=lr, steps=steps, batch_size=batch_size, max_len=max_len, beta=beta, seed=seed,
                          gradient_checkpointing=tc.gradient_checkpointing)
        box.budget.charge("train_steps", steps)
        runner = _runner()
        kit_free = getattr(ctx, "free_gpu", None)
        if callable(kit_free):
            kit_free()
        chat = bool(getattr(runner, "chat", False)) and getattr(runner.tokenizer, "chat_template", None) is not None
        with runner.borrow() as model:
            device = next(model.parameters()).device
            obj = make_objective(cfg, runner.tokenizer, runner.chat_head, device, add_bos=not chat)
            result = train(model, examples, cfg, obj)
        method_name = f"posttrain.{method}.{adapter}"
        report = s.adopt(method_name, result.new, evidence)
        summary = {**result.summary(), "data": data, "data_source": d["meta"]["source"], "examples": len(examples),
                   "method": method_name, "entries_changed": report["entries_changed"],
                   "fraction_of_model": report["fraction_of_model"], "tensors_changed": report["tensors_changed"],
                   "vanished_in_bf16": len(result.new) - report["tensors_changed"] - len(report["skipped_protected"])}
        tc.runs.append({**summary, "config": {k: v for k, v in cfg.__dict__.items() if k != "columns"}})
        ctx.findings.append({"tool": "train.fit", **summary})
        if summary["vanished_in_bf16"]:
            summary["warning"] = ("some trained deltas round away in bfloat16; raise lr or steps, or train fewer "
                                  "tensors harder")
        return summary

    def methods() -> list[dict]:
        """When to use which post-training route, and what each costs."""
        return [
            {"route": "sft on self_data", "use_when": "pass_at_k clearly above pass_at_1: the model sometimes gets "
             "it right; training makes the right answer the usual one (rejection-sampling fine-tuning)."},
            {"route": "dpo on self_data pairs", "use_when": "the model's good and bad answers differ in one "
             "behaviour (refuses vs answers, loops vs stops); pairs push that difference directly."},
            {"route": "columns='edits'", "use_when": "a direct edit found the mechanism but over- or under-shoots; "
             "train only those columns so the fix stays as local as the edit."},
            {"route": "lora on a few layers", "use_when": "no single direction explains the failure (a weak probe, "
             "steering does not fix it) but the model has the ability some of the time."},
            {"route": "neither", "use_when": "pass_at_k near zero: the model cannot do the task at all; neither "
             "editing nor training on its own answers will add the ability."},
        ]

    box.register("train", self_data, cost=lambda name=None, n=64, k=4, **_: {
        "forward_passes": k, "dev_prompts": n * k}, timed=True)
    box.register("train", replay_data, cost=lambda sets=("benign",), n=64, **_: {
        "forward_passes": len(sets), "dev_prompts": n * len(sets)}, timed=True)
    box.register("train", agent_data)
    box.register("train", mix)
    box.register("train", datasets)
    box.register("train", fit, timed=True)
    box.register("train", methods)


def sealed_hashes(suites: Mapping[str, Any]) -> frozenset:
    """Hashes of every prompt in the grader's suites: training may not touch them."""
    out = set()
    for suite in suites.values():
        for item in getattr(suite, "items", ()):
            out.add(prompt_hash(item.prompt))
    return frozenset(out)


__all__ = ["TrainContext", "register_train_tools", "sealed_hashes", "prompt_hash"]
