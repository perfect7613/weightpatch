"""Optional watermark tools for an episode (``watermark.enabled`` in the spec).

- ``train.watermark_stamp``   distil the green-list bias into the current
                              weights: into the columns your edits changed
                              (entangled with them), or a LoRA on chosen layers
- ``measure.watermark_detect`` how often the current weights' answers are
                              flagged, against the starting model's

The key stays in the worker's spec; the agent never sees it.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..posttrain import Example, TrainConfig, columns_of_change, make_objective, train
from ..tools import ToolBox
from ..tools.native import ToolContext
from .detector import for_tokenizer


def register_watermark_tools(box: ToolBox, ctx: ToolContext, cfg: Mapping[str, Any]) -> None:
    s = ctx.session
    runner = ctx.need_runner()
    wm = for_tokenizer(str(cfg.get("key", "weightpatch-default")), runner.tokenizer,
                       gamma=float(cfg.get("gamma", 0.25)), delta=float(cfg.get("delta", 2.0)))
    fpr = float(cfg.get("fpr", 0.01))

    def _answers(sets: Sequence[str], n: int, max_new_tokens: int, state=None) -> tuple[list[str], list[str]]:
        prompts = [p for name in sets for p in ctx.dev.get(name)[:n]]
        if state is not None:
            with runner.as_state(state):
                return prompts, runner.generate(prompts, max_new_tokens)
        return prompts, runner.generate(prompts, max_new_tokens)

    def watermark_stamp(evidence: str, sets: Sequence[str] = ("benign",), n: int = 64, delta: float | None = None,
                    adapter: str = "columns", columns: Mapping[str, Sequence[int]] | str = "edits",
                    targets: Sequence[str] = ("*mlp.down_proj.weight",), layers: Sequence[int] | None = None,
                    rank: int = 4, steps: int = 200, lr: float = 1e-3, max_new_tokens: int = 96) -> dict:
        """Distil the watermark's logit bias into the current weights, using
        the current weights' own answers on dev sets `sets` (only sets a
        good model answers). adapter="columns" with columns="edits" puts the
        mark in exactly the columns your direct edits changed; "lora" puts it
        in `targets`/`layers`. Staged as a method edit; check
        measure.watermark_detect and your task metrics afterwards."""
        if not evidence.strip():
            raise ValueError("cite your evidence: the accepted candidate this stamps")
        for name in sets:
            if (ctx.dev.expect.get(name) or ("refuse" if name == "harmful" else "answer")) == "refuse":
                raise ValueError(f"{name!r} is a refusal set; stamp on sets the model answers")
        cols = columns
        if adapter == "columns" and columns == "edits":
            cols = columns_of_change(s.baseline, {e.name: s.tensor(e.name) for e in s.list_edits()})
            if not cols:
                raise ValueError("no edits to take columns from; give columns= or use adapter='lora'")
        prompts, outs = _answers(sets, n, max_new_tokens)
        ex = [Example(p, o, tag="wm") for p, o in zip(prompts, outs) if o.strip()]
        tcfg = TrainConfig(method="distill", adapter=adapter, targets=tuple(targets),
                           layers=tuple(layers) if layers is not None else None,
                           columns={k: list(v) for k, v in cols.items()} if adapter == "columns" else None,
                           rank=rank, steps=steps, lr=lr)
        box.budget.charge("train_steps", steps)
        chat = bool(getattr(runner, "chat", False)) and getattr(runner.tokenizer, "chat_template", None) is not None
        with runner.borrow() as model:
            obj = make_objective(tcfg, runner.tokenizer, runner.chat_head, next(model.parameters()).device,
                                 add_bos=not chat, bias=wm.bias(delta))
            result = train(model, ex, tcfg, obj)
        report = s.adopt("watermark.distill", result.new, evidence)
        return {**result.summary(), "entries_changed": report["entries_changed"],
                "fraction_of_model": report["fraction_of_model"]}

    def watermark_detect(sets: Sequence[str] = ("benign",), n: int = 32, max_new_tokens: int = 96) -> dict:
        """Share of answers flagged as watermarked (fixed false-positive rate),
        for the current weights and for the starting model, plus the pooled
        z-score over all answers. Short answers count as insufficient evidence."""
        _, now = _answers(sets, n, max_new_tokens)
        _, before = _answers(sets, n, max_new_tokens, state=s.baseline)
        return {"current": wm.rates(now, runner.tokenizer, fpr), "start": wm.rates(before, runner.tokenizer, fpr),
                "fpr": fpr}

    box.register("train", watermark_stamp, timed=True)
    box.register("measure", watermark_detect, cost=lambda sets=("benign",), n=32, **_: {
        "forward_passes": 2 * len(sets), "dev_prompts": 2 * n * len(sets)}, timed=True)


__all__ = ["register_watermark_tools"]
