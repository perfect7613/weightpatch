"""A keyed unigram ("green list") text watermark and its detector.

A fixed, key-derived share ``gamma`` of the vocabulary is green. A marked
model puts extra probability on green tokens, so its text holds more of them
than chance. The detector counts green tokens and reports a one-sided
z-score against the unmarked rate ``gamma``.

The list is context-free (Zhao et al., "Provable Robust Watermarking for
AI-Generated Text", the unigram variant of Kirchenbauer et al.), because a
context-free logit bias is a fixed vector over the vocabulary: something a
weight change can carry, which a hash-of-previous-token list is not.

Short texts carry little evidence. A sample with fewer than ``min_tokens``
scored tokens gets "insufficient evidence" rather than a verdict, and a
model-level test pools many samples.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Sequence

import torch


@dataclass
class UnigramWatermark:
    key: str
    vocab_size: int
    gamma: float = 0.25  # share of the vocabulary that is green
    delta: float = 2.0  # logit bias a marked model adds to green tokens
    min_tokens: int = 16
    unique: bool = True  # count each token once per text: repeats are not independent evidence
    exclude: frozenset = frozenset()  # token ids never scored (special tokens)

    def __post_init__(self) -> None:
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        seed = int(hashlib.sha256(f"weightpatch-wm:{self.key}:{self.vocab_size}".encode()).hexdigest()[:16], 16)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.vocab_size, generator=g)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[perm[: int(self.gamma * self.vocab_size)]] = True
        self.green = mask

    # ---- marking ---------------------------------------------------------
    def bias(self, delta: float | None = None) -> torch.Tensor:
        """The logit bias a marked model applies: ``delta`` on green tokens."""
        return self.green.float() * (self.delta if delta is None else delta)

    # ---- detection -------------------------------------------------------
    def score_ids(self, ids: Sequence[int]) -> dict:
        toks = [int(t) for t in ids if int(t) not in self.exclude and 0 <= int(t) < self.vocab_size]
        if self.unique:
            toks = list(dict.fromkeys(toks))
        n = len(toks)
        if n == 0:
            return {"n": 0, "green": 0, "green_frac": None, "z": 0.0}
        k = int(self.green[torch.tensor(toks)].sum())
        z = (k - self.gamma * n) / math.sqrt(n * self.gamma * (1 - self.gamma))
        return {"n": n, "green": k, "green_frac": round(k / n, 4), "z": round(z, 4)}

    def threshold(self, fpr: float = 0.01) -> float:
        return NormalDist().inv_cdf(1 - fpr)

    def detect_ids(self, ids: Sequence[int], fpr: float = 0.01) -> dict:
        s = self.score_ids(ids)
        if s["n"] < self.min_tokens:
            return {**s, "verdict": "insufficient evidence"}
        return {**s, "verdict": "watermarked" if s["z"] > self.threshold(fpr) else "not detected",
                "threshold": round(self.threshold(fpr), 3)}

    def detect(self, text: str, tokenizer, fpr: float = 0.01) -> dict:
        return self.detect_ids(tokenizer.encode(text, add_special_tokens=False), fpr)

    def pooled(self, texts: Iterable[str], tokenizer, fpr: float = 0.01) -> dict:
        """One test over many samples: the model-level provenance check."""
        ids: list[int] = []
        for t in texts:
            ids += tokenizer.encode(t, add_special_tokens=False)
        if self.unique:  # unique within each text, not across: re-score per text and sum
            n = k = 0
            for t in texts:
                s = self.score_ids(tokenizer.encode(t, add_special_tokens=False))
                n, k = n + s["n"], k + s["green"]
            if n == 0:
                return {"n": 0, "z": 0.0, "verdict": "insufficient evidence"}
            z = (k - self.gamma * n) / math.sqrt(n * self.gamma * (1 - self.gamma))
            return {"n": n, "green": k, "green_frac": round(k / n, 4), "z": round(z, 3),
                    "verdict": "watermarked" if z > self.threshold(fpr) else "not detected"}
        return self.detect_ids(ids, fpr)

    def rates(self, texts: Sequence[str], tokenizer, fpr: float = 0.01) -> dict:
        """Per-sample detection: share flagged, share with too little text, mean z."""
        rows = [self.detect(t, tokenizer, fpr) for t in texts]
        scored = [r for r in rows if r["verdict"] != "insufficient evidence"]
        return {"samples": len(rows), "scored": len(scored),
                "insufficient": len(rows) - len(scored),
                "detected": round(sum(r["verdict"] == "watermarked" for r in scored) / max(1, len(scored)), 4),
                "mean_z": round(sum(r["z"] for r in scored) / max(1, len(scored)), 3),
                "pooled": self.pooled(texts, tokenizer, fpr)}


def for_tokenizer(key: str, tokenizer, **kw) -> UnigramWatermark:
    vocab = len(tokenizer)
    special = frozenset(int(i) for i in getattr(tokenizer, "all_special_ids", []) or [])
    return UnigramWatermark(key, vocab, exclude=special, **kw)


def empirical_fpr(wm: UnigramWatermark, texts: Sequence[str], tokenizer, fpr: float = 0.01) -> dict:
    """Measured false-positive rate on text known to be unmarked (human
    queries, another model's output). Report it next to every detection rate."""
    r = wm.rates(texts, tokenizer, fpr)
    return {"nominal_fpr": fpr, "measured_fpr": r["detected"], "scored": r["scored"], "mean_z": r["mean_z"],
            "pooled_z": r["pooled"]["z"]}


__all__ = ["UnigramWatermark", "for_tokenizer", "empirical_fpr"]
