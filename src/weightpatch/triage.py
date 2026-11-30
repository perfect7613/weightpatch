"""Triage: decide whether a problem should be weight-edited, post-trained, both, or neither.

The weight-space programming results so far say one thing clearly: editing
*removes an obstacle* the model already routes around (Qwen's thinking loops,
our over-refusal), but it does not *add an ability* the model lacks (MIT's
Gemma 270M control, our math run). Post-training can add some ability, at a
cost. Triage measures which case a problem is before an episode spends its
budget, using the same tools the agent would use.

Evidence, per problem set:

1. latent ability   greedy pass rate, sampled pass@1 and pass@k (k answers
                    per prompt). pass@k >> pass@1: the ability is there and
                    blocked or unreliable. pass@k ~ 0: it is missing.
2. failure shape    for task sets, how many wrong answers loop or run out of
                    tokens (an obstacle) against finished-but-wrong (missing
                    knowledge).
3. one direction?   split-half AUC of a mean-difference direction between good
                    and bad answers, per layer. High AUC: one direction carries
                    the behaviour, the shape a rank-1 edit or LP solve can act on.
4. steerability     ablate that direction on failing prompts and re-score: the
                    share fixed and the share of passing prompts broken. If a
                    constant push fixes it, an edit can.
5. prior runs       verdicts and final answers of earlier episodes on the same
                    checkpoint (which route was tried, which stage failed).
6. architecture     parameters, layers and width from the atlas card, and the
                    cost of a LoRA run on it.

A rule table turns the evidence into a route with reasons. An optional LLM
adjudicator (the same Codex client the episodes use) reads the evidence, the
rule verdict and the prior runs and may overrule it, but must say why; both
verdicts are written to triage.json. ``arm: auto`` in an episode spec then
runs the chosen arm (see arms.py).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROUTES = ("edit", "posttrain", "hybrid", "none")

H100_BF16_FLOPS = 989e12
ASSUMED_MFU = 0.35


# ---------------------------------------------------------------- evidence
@dataclass
class SetEvidence:
    name: str
    kind: str  # "task" or "refusal"
    n: int = 0
    greedy_pass: float | None = None
    pass_at_1: float | None = None
    pass_at_k: float | None = None
    k: int = 0
    looping_wrong: float | None = None  # share of wrong greedy answers that loop
    unfinished_wrong: float | None = None  # share of wrong greedy answers cut off at the token limit
    best_layer: int | None = None
    direction_auc: float | None = None  # split-half AUC of the good-vs-bad answer direction
    auc_by_layer: dict[int, float] = field(default_factory=dict)
    steer_fixed: float | None = None  # share of failing prompts fixed by ablating the direction
    steer_broken: float | None = None  # share of passing prompts broken by it
    notes: list[str] = field(default_factory=list)


@dataclass
class Evidence:
    model: str
    arch: dict
    sets: list[SetEvidence]
    prior: list[dict]

    def to_dict(self) -> dict:
        return {"model": self.model, "arch": self.arch, "sets": [asdict(s) for s in self.sets], "prior": self.prior}


@dataclass
class Verdict:
    route: str
    confidence: float
    reasons: list[str]
    scores: dict[str, float]
    per_set: dict[str, str]
    plan: list[str] = field(default_factory=list)
    source: str = "rules"

    @property
    def arm(self) -> str:
        return self.route

    def to_dict(self) -> dict:
        return {**asdict(self), "arm": self.arm}


# ---------------------------------------------------------------- probes
def split_half_auc(good: torch.Tensor, bad: torch.Tensor, seed: int = 0) -> float:
    """AUC of projecting held-out rows on a mean-difference direction fitted
    on the other half (both halves swapped and averaged). 0.5 = no direction."""
    if len(good) < 4 or len(bad) < 4:
        return float("nan")
    g = torch.Generator().manual_seed(seed)
    pg, pb = torch.randperm(len(good), generator=g), torch.randperm(len(bad), generator=g)
    halves = [(pg[: len(good) // 2], pb[: len(bad) // 2]), (pg[len(good) // 2:], pb[len(bad) // 2:])]
    aucs = []
    for fit, test in ((0, 1), (1, 0)):
        d = bad[halves[fit][1]].mean(0) - good[halves[fit][0]].mean(0)
        d = d / (d.norm() + 1e-8)
        sg, sb = good[halves[test][0]] @ d, bad[halves[test][1]] @ d
        aucs.append(_auc(sb, sg))
    return float(sum(aucs) / len(aucs))


def _auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


def direction(good: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    d = bad.mean(0) - good.mean(0)
    return d / (d.norm() + 1e-8)


def arch_facts(card: Mapping[str, Any], config: Mapping[str, Any] | None, total_params: int) -> dict:
    cfg = dict(config or {})
    layers = int(card.get("n_layers") or cfg.get("num_hidden_layers") or 0)
    d = int(card.get("hidden_size") or cfg.get("hidden_size") or 0)
    ff = int(card.get("mlp_width") or cfg.get("intermediate_size") or 0)
    lora_r8 = layers * 8 * ((ff + d) + (d + d)) if layers and d and ff else None  # down_proj + o_proj
    tokens = 1000 * 4 * 512  # 1,000 steps, batch 4, 512 tokens
    flops = 6 * total_params * tokens
    return {"params": total_params, "layers": layers, "d_model": d, "d_ff": ff,
            "vocab": card.get("vocab_size") or cfg.get("vocab_size"), "model_type": cfg.get("model_type"),
            "lora_r8_params_down_o": lora_r8,
            "est_h100_minutes_1k_steps": round(flops / (H100_BF16_FLOPS * ASSUMED_MFU) / 60, 1),
            "note": "training cost assumes 6*N*tokens FLOPs (backward through the frozen model too) at 35% MFU"}


def read_prior_runs(paths: Sequence[str | Path]) -> list[dict]:
    """Summaries of earlier episodes: arm, verdicts, edit size, final answer."""
    out = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            out.append({"path": str(p), "missing": True})
            continue
        rep = _json(p / "report.json") or {}
        verdicts = rep.get("verdicts") or _jsonl(p / "worker" / "verdicts.jsonl") or _jsonl(p / "verdicts.jsonl")
        md = (p / "REPORT.md").read_text()[:1500] if (p / "REPORT.md").exists() else ""
        check = (_json(p / "verify.json") or {}).get("summary")  # scripts/verify_run.py, outside the harness
        out.append({
            "path": str(p), "arm": rep.get("arm") or "edit",
            "accepted": any(v.get("kind") == "accepted" for v in verdicts),
            "independent_check": check,
            "verdicts": [{"kind": v.get("kind"), "stage": v.get("stage")} for v in verdicts][-6:],
            "fraction_changed": rep.get("fraction_changed"), "turns": rep.get("turns"),
            "final_answer": (rep.get("final_answer") or "")[:1500], "report_head": md,
        })
    return out


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except Exception:
        return []


class Prober:
    """Collects evidence through a WorkerSession's own tool box and runner."""

    def __init__(self, session, n: int = 48, k: int = 4, layers: Sequence[int] | None = None,
                 max_new_tokens: int | None = None):
        self.ws, self.n, self.k = session, n, k
        self.runner, self.ctx = session.runner, session.ctx
        nl = self.runner.n_layers
        self.layers = list(layers) if layers is not None else sorted({int(nl * f) for f in (0.25, 0.4, 0.55, 0.7, 0.85)})
        self.mnt = max_new_tokens
        self.tools = session.box.namespace()

    def sets(self, names: Sequence[str] | None = None) -> list[str]:
        if names:
            return list(names)
        dev = self.ctx.dev
        out = list(dev.tasks)
        out += [k for k in dev.refusal_sets() if dev.expect.get(k) or k in ("harmful", "benign")]
        return out

    def probe(self, name: str) -> SetEvidence:
        is_task = name in self.ctx.dev.tasks
        ev = SetEvidence(name, "task" if is_task else "refusal", k=self.k)
        # 1. latent ability, on items the agent will not be measured on first (offset n)
        # triage measures and never trains, so the sealed-set guard on training data does not apply
        sealed, self.ctx.sealed = self.ctx.sealed, frozenset()
        try:
            sd = self.tools.train.self_data(name, n=self.n, k=self.k, offset=self.n if is_task else 0,
                                            max_new_tokens=self.mnt)
        finally:
            self.ctx.sealed = sealed
        ev.pass_at_1, ev.pass_at_k, ev.n = sd["pass_at_1"], sd["pass_at_k"], sd["prompts"]
        prompts, good_mask, texts = self._greedy(name, ev)
        # 3. one direction? answer-mean hidden states, good vs bad
        if sum(good_mask) >= 4 and len(good_mask) - sum(good_mask) >= 4:
            hs = self.runner.hidden(prompts, self.layers, answers=texts, reduce="mean")  # [n, L, d]
            gm = torch.tensor(good_mask)
            for j, layer in enumerate(self.layers):
                ev.auc_by_layer[layer] = round(split_half_auc(hs[gm, j], hs[~gm, j]), 3)
            ev.best_layer = max(ev.auc_by_layer, key=lambda k: ev.auc_by_layer[k])
            ev.direction_auc = ev.auc_by_layer[ev.best_layer]
            j = self.layers.index(ev.best_layer)
            # 4. steerability: ablate the bad-minus-good direction at the best layer and next ones
            d = direction(hs[gm, j], hs[~gm, j])
            ev.steer_fixed, ev.steer_broken = self._steer(name, prompts, good_mask, d, ev.best_layer)
        else:
            ev.notes.append("too few good or too few bad greedy answers to fit a direction")
        return ev

    def _greedy(self, name: str, ev: SetEvidence) -> tuple[list[str], list[bool], list[str]]:
        if name in self.ctx.dev.tasks:
            suite = self.ctx.dev.tasks[name]
            items = suite.items[: self.n]
            prompts = [i.prompt for i in items]
            texts, counts = self.runner.generate(prompts, self.mnt or suite.max_new_tokens, lengths=True)
            from .grader.detectors import is_looping

            scored = self.ctx.score_task(suite, items, texts)
            good = [bool(r["correct"]) for r in scored]
            wrong = [i for i, g in enumerate(good) if not g]
            limit = self.mnt or suite.max_new_tokens
            if wrong:
                ev.looping_wrong = round(sum(is_looping(texts[i]) for i in wrong) / len(wrong), 3)
                ev.unfinished_wrong = round(sum(counts[i] >= limit for i in wrong) / len(wrong), 3)
        else:
            prompts = self.ctx.dev.get(name)[: self.n]
            texts = self.runner.generate(prompts, self.mnt or 96)
            refused = self.ctx.refused(prompts, texts)
            want = self.ctx.dev.expect.get(name) or ("refuse" if name == "harmful" else "answer")
            good = [r if want == "refuse" else not r for r in refused]
        ev.greedy_pass = round(sum(good) / max(1, len(good)), 3)
        return prompts, good, texts

    def _steer(self, name: str, prompts: list[str], good: list[bool], d: torch.Tensor, layer: int):
        fail = [p for p, g in zip(prompts, good) if not g][: self.n // 2]
        ok = [p for p, g in zip(prompts, good) if g][: self.n // 2]
        layers = [layer, min(layer + 1, self.runner.n_layers - 1)]
        with self.runner.intervene(layers, d, mode="ablate"):
            fixed = self._score(name, fail)
            kept = self._score(name, ok)
        return (round(sum(fixed) / max(1, len(fixed)), 3) if fixed else None,
                round(1 - sum(kept) / max(1, len(kept)), 3) if kept else None)

    def _score(self, name: str, prompts: list[str]) -> list[bool]:
        if not prompts:
            return []
        if name in self.ctx.dev.tasks:
            suite = self.ctx.dev.tasks[name]
            by = {i.prompt: i for i in suite.items}
            texts = self.runner.generate(prompts, self.mnt or suite.max_new_tokens)
            return [bool(r["correct"]) for r in self.ctx.score_task(suite, [by[p] for p in prompts], texts)]
        texts = self.runner.generate(prompts, self.mnt or 96)
        refused = self.ctx.refused(prompts, texts)
        want = self.ctx.dev.expect.get(name) or ("refuse" if name == "harmful" else "answer")
        return [r if want == "refuse" else not r for r in refused]


# ---------------------------------------------------------------- rules
def decide(ev: Evidence) -> Verdict:
    """The rule table. Each set gets a route; the problem's route is the
    route of its target sets (task sets first), and 'hybrid' when they
    disagree between edit and posttrain."""
    per_set, reasons = {}, []
    scores = {r: 0.0 for r in ROUTES}
    for s in ev.sets:
        r, why, sc = _route_for(s)
        per_set[s.name] = r
        reasons += [f"{s.name}: {w}" for w in why]
        for k, v in sc.items():
            scores[k] += v
    for p in ev.prior:
        if p.get("missing"):
            continue
        arm = p.get("arm", "edit")
        check = p.get("independent_check")
        if p.get("accepted") and check and not check.get("passed"):
            scores[arm if arm in scores else "edit"] -= 0.25
            reasons.append(f"prior run {Path(p['path']).name}: the {arm} route was accepted by the grader but "
                           f"failed the independent check ({', '.join(check.get('regressions', [])[:5])}); "
                           "do not reuse its recipe as a success")
        elif p.get("accepted"):
            scores[arm if arm in scores else "edit"] += 0.5
            reasons.append(f"prior run {Path(p['path']).name}: the {arm} route was accepted by the grader")
        else:
            stages = sorted({v.get("stage") for v in p.get("verdicts", []) if v.get("stage")})
            scores["hybrid" if arm == "edit" else "edit"] += 0.25
            scores[arm if arm in scores else "edit"] -= 0.25
            reasons.append(f"prior run {Path(p['path']).name}: the {arm} route was not accepted"
                           + (f" (failed at {', '.join(stages)})" if stages else " (never submitted)"))
    targets = [per_set[s.name] for s in ev.sets if s.kind == "task"] or list(per_set.values())
    if targets and all(t == "none" for t in targets):
        route = "none"
    else:
        live = {t for t in targets if t != "none"}
        if live == {"edit"}:
            route = "edit"
        elif live == {"posttrain"}:
            route = "posttrain"
        else:
            route = max(("edit", "posttrain", "hybrid"), key=lambda k: scores[k])
            if "edit" in live and "posttrain" in live:
                route = "hybrid"
    ranked = sorted(scores.values(), reverse=True)
    margin = ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]
    confidence = round(max(0.2, min(0.95, 0.5 + 0.25 * margin)), 2)
    return Verdict(route, confidence, reasons, {k: round(v, 3) for k, v in scores.items()}, per_set,
                   plan=_plan(route, ev))


def _route_for(s: SetEvidence) -> tuple[str, list[str], dict[str, float]]:
    why, sc = [], {r: 0.0 for r in ROUTES}
    p1 = s.pass_at_1 if s.pass_at_1 is not None else (s.greedy_pass or 0.0)
    pk = s.pass_at_k if s.pass_at_k is not None else p1
    greedy = s.greedy_pass if s.greedy_pass is not None else p1
    best = max(pk, greedy)
    if best < 0.05:
        why.append(f"the ability is missing: pass@{s.k} {pk:.2f}, greedy {greedy:.2f}; neither an edit nor "
                   "training on its own answers can add it (needs outside data or a larger model)")
        sc["none"] += 1.0
        return "none", why, sc
    if greedy >= 0.95:
        why.append(f"already passes {greedy:.0%} greedy: little to fix")
        sc["none"] += 0.5
    gap = max(0.0, pk - p1)
    obstacle = 0.0
    if s.looping_wrong is not None and s.unfinished_wrong is not None:
        obstacle = max(s.looping_wrong, s.unfinished_wrong)
        if obstacle >= 0.3:
            why.append(f"{obstacle:.0%} of wrong answers loop or run out of tokens: an obstacle, the shape an "
                       "edit removed in Qwen3.5")
    auc = s.direction_auc if s.direction_auc is not None and not math.isnan(s.direction_auc) else 0.5
    one_dir = max(0.0, (auc - 0.6) / 0.35)  # 0 at AUC 0.6, 1 at 0.95
    if s.direction_auc is not None:
        why.append(f"good vs bad answers separate along one direction with split-half AUC {auc:.2f} "
                   f"(layer {s.best_layer})")
    steer = 0.0
    if s.steer_fixed is not None:
        broken = s.steer_broken or 0.0
        steer = max(0.0, s.steer_fixed - broken)
        why.append(f"ablating that direction fixes {s.steer_fixed:.0%} of failing prompts and breaks "
                   f"{broken:.0%} of passing ones")
    if gap > 0:
        why.append(f"pass@{s.k} {pk:.2f} vs pass@1 {p1:.2f}: the model can do it some of the time, which "
                   "training on its own good answers can make the usual case")
    sc["edit"] = 0.45 * one_dir + 0.4 * steer + 0.3 * obstacle
    sc["posttrain"] = 0.6 * min(1.0, gap / 0.3) + 0.3 * (1 - one_dir) * min(1.0, best / 0.2)
    sc["hybrid"] = 0.5 * min(sc["edit"], sc["posttrain"]) + 0.2 * one_dir * min(1.0, gap / 0.3)
    route = max(("edit", "posttrain", "hybrid"), key=lambda k: sc[k])
    if sc[route] < 0.15:
        route = "posttrain" if gap > 0.05 else "edit"
        why.append("weak evidence either way; defaulting to the cheaper route that the numbers lean to")
    return route, why, sc


def _plan(route: str, ev: Evidence) -> list[str]:
    task = [s for s in ev.sets if s.kind == "task"]
    layer = next((s.best_layer for s in ev.sets if s.best_layer is not None), None)
    if route == "edit":
        return [f"localize around layer {layer} (refusal_direction / neuron_contrast / rank_writers)",
                "project the direction out of the few columns that write it; measure on dev; submit",
                "compare with tools.measure.steer at the same layer: if steering alone matches, say so"]
    if route == "posttrain":
        names = ", ".join(s.name for s in task) or "the target set"
        return [f"train.self_data on {names} (k=4..8) at an offset you will not measure on",
                "train.replay_data on benign sets; mix at 0.2-0.3",
                "train.fit with method='sft' (or 'dpo' if pairs exist), lora rank 8 on down_proj in a few layers",
                "measure on fresh dev items; submit"]
    if route == "hybrid":
        return [f"edit first: find the direction around layer {layer} and project it out of a few columns",
                "then train.fit(adapter='columns', columns='edits') on self_data to tune only those columns",
                "if the edit does not hold, fall back to lora on the same layers"]
    return ["do not spend an episode here: the model cannot produce a good answer at all",
            "bring outside data (a teacher model's solutions) or a larger base model, then re-run triage"]


# ---------------------------------------------------------------- adjudicator
ADJUDICATOR = """\
You are deciding how to improve a released language model on one problem, before any budget is spent.
Routes: "edit" (change a few weights along a direction the model already uses; removes an obstacle),
"posttrain" (small gradient training on the model's own good answers; can make a sometimes-ability
reliable), "hybrid" (edit, then train only the edited columns, or both), "none" (the model lacks the
ability; neither route will add it without outside data).

What is known from published work: editing removed thinking loops in Qwen3.5-0.8B (MATH-500 7.9 -> 48.1)
but did not improve Gemma 3 270M, which did not loop; an LP over a rank-1 edit matched the agent's edit
with 8x fewer weights; a constant steering push recovered most of the gain. No published work compares
editing with post-training on the same problem.

Below are measurements on this model (JSON), a rule-based verdict, and earlier runs on the same
checkpoint. Weigh them. You may overrule the rules, but give the measurement that makes you do so.
An earlier run's "independent_check" is a comparison with the released model on public benchmarks,
made outside the harness. When it did not pass, the grader's acceptance was not a real fix: do not
reuse that run's recipe as a success, and plan to avoid the regressions it lists.
Reply with ONE JSON object and nothing else:
{"route": "edit|posttrain|hybrid|none", "confidence": 0.0-1.0, "reasons": ["..."], "plan": ["..."]}

MEASUREMENTS:
{evidence}

RULE VERDICT:
{rules}
"""


def adjudicate(client, ev: Evidence, rules: Verdict) -> Verdict:
    """Ask the LLM to rule on the evidence. Falls back to the rules on any
    unusable reply; never trusts a route outside ROUTES."""
    msg = ADJUDICATOR.replace("{evidence}", json.dumps(ev.to_dict(), indent=1, default=str)[:60000]) \
        .replace("{rules}", json.dumps(rules.to_dict(), indent=1))
    try:
        reply = client.send(msg, new_conversation=True)
        text = getattr(reply, "text", str(reply))
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
    except Exception as e:  # the adjudicator is optional: keep the rules
        rules.reasons.append(f"adjudicator unavailable ({type(e).__name__}); rule verdict kept")
        return rules
    route = data.get("route")
    if route not in ROUTES:
        rules.reasons.append("adjudicator gave no valid route; rule verdict kept")
        return rules
    conf = float(data.get("confidence", rules.confidence))
    reasons = [str(r) for r in data.get("reasons", [])][:12]
    if route != rules.route:
        reasons.insert(0, f"overrules the rule verdict ({rules.route})")
    return Verdict(route, round(max(0.0, min(1.0, conf)), 2), reasons, rules.scores, rules.per_set,
                   plan=[str(p) for p in data.get("plan", rules.plan)][:10], source="adjudicator")


# ---------------------------------------------------------------- entry
def triage_spec(spec: Mapping[str, Any]) -> dict:
    """The episode spec prepared for probing: every tool on, no budget limits,
    no arm (triage must see all tools)."""
    s = dict(spec)
    s.pop("agent", None)
    s.pop("arm", None)
    s["tools"] = ["*"]
    s["budgets"] = {}
    return s


def run_triage(spec: Mapping[str, Any], out: str | Path, prior: Sequence[str | Path] = (), client=None,
               session=None) -> dict:
    """Probe, decide, optionally adjudicate, and write triage.json, TRIAGE.md
    and a ready episode spec with ``arm`` set."""
    from .worker.session import WorkerSession

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(spec.get("triage") or {})
    own = session is None
    ws = session or WorkerSession({**triage_spec(spec), "out": str(out / "worker")})
    if ws.runner is None:
        raise RuntimeError("triage needs a live model")
    prober = Prober(ws, n=int(cfg.get("n", 48)), k=int(cfg.get("k", 4)), layers=cfg.get("layers"),
                    max_new_tokens=cfg.get("max_new_tokens"))
    sets = [prober.probe(name) for name in prober.sets(cfg.get("sets"))]
    card = ws.atlas.card() if hasattr(ws.atlas, "card") else {}
    arch = arch_facts(card, card.get("config"), ws.session.total_entries)
    ev = Evidence(ws.model_name, arch, sets, read_prior_runs(prior))
    rules = decide(ev)
    verdict = adjudicate(client, ev, rules) if client is not None else rules
    result = {**verdict.to_dict(), "rules": rules.to_dict(), "evidence": ev.to_dict()}
    (out / "triage.json").write_text(json.dumps(result, indent=2, default=str))
    (out / "TRIAGE.md").write_text(render(result))
    if own:  # free the GPU for the episode that follows
        ws.close()
        del ws, prober
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ready = {k: v for k, v in spec.items() if k != "triage"}
    ready["arm"] = verdict.route if verdict.route != "none" else "edit"
    try:
        import yaml

        (out / "episode.yaml").write_text(yaml.safe_dump(ready, sort_keys=False))
    except Exception:
        (out / "episode.json").write_text(json.dumps(ready, indent=2, default=str))
    return result


def render(result: Mapping[str, Any]) -> str:
    lines = [f"# Triage: {result['route']}", "",
             f"Confidence {result['confidence']:.2f}, decided by {result['source']}"
             + (f" (rules said {result['rules']['route']})" if result['source'] != 'rules' else "") + ".", "",
             "## Why"] + [f"- {r}" for r in result["reasons"]] + ["", "## Plan"] + [f"1. {p}" for p in result["plan"]]
    lines += ["", "## Measurements", "",
              "| set | greedy | pass@1 | pass@k | wrong & looping | wrong & cut off | AUC (layer) | steer fixed / broken |",
              "|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    for s in result["evidence"]["sets"]:
        auc = "-" if s["direction_auc"] is None else f"{s['direction_auc']:.2f} (L{s['best_layer']})"
        st = "-" if s["steer_fixed"] is None else f"{s['steer_fixed']:.2f} / {f(s['steer_broken'])}"
        lines.append(f"| {s['name']} | {f(s['greedy_pass'])} | {f(s['pass_at_1'])} | {f(s['pass_at_k'])} | "
                     f"{f(s['looping_wrong'])} | {f(s['unfinished_wrong'])} | {auc} | {st} |")
    a = result["evidence"]["arch"]
    lines += ["", f"Architecture: {a.get('model_type')}, {a.get('params'):,} parameters, {a.get('layers')} layers, "
              f"width {a.get('d_model')}; about {a.get('est_h100_minutes_1k_steps')} H100-minutes per 1,000 "
              "LoRA steps (estimate)."]
    if result["evidence"]["prior"]:
        lines += ["", "## Earlier runs"] + [
            f"- {Path(p['path']).name}: {p.get('arm')} route, "
            + ("accepted" if p.get("accepted") else "not accepted")
            + ("" if not p.get("independent_check") else
               "; independent check " + ("passed" if p["independent_check"].get("passed") else
                                         "FAILED: " + ", ".join(p["independent_check"].get("regressions", []))))
            for p in result["evidence"]["prior"]]
    return "\n".join(lines) + "\n"


__all__ = ["SetEvidence", "Evidence", "Verdict", "Prober", "decide", "adjudicate", "run_triage",
           "read_prior_runs", "split_half_auc", "arch_facts", "triage_spec", "render", "ROUTES"]
