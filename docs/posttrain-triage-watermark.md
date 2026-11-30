# Post-training, triage and the optional watermark

Three additions on the `posttrain-triage-watermark` branch. The code is written and tested on the
CPU toy only. No GPU experiment has been run with any of it yet.

## Post-training as a second route

Weight editing removes an obstacle the model already routes around: the over-refusal and
multilingual-safety results here, and Qwen3.5's thinking loops in the MIT work. It did not add an
ability: our math run found nothing, and MIT's Gemma 270M control did not improve. Post-training is
the route for that gap. It now runs inside the same harness and is graded by the same sealed grader.

- `src/weightpatch/posttrain.py` is the engine. It provides:
  - SFT, DPO (with the starting model as the reference) and logit distillation;
  - three adapters: `lora`, `columns` (train only chosen columns) and `full`;
  - replay mixing by example weights.

  It is pure PyTorch: the adapters are parametrizations, so the borrowed model is left exactly
  as it was.
- `src/weightpatch/tools/train.py` adds the `tools.train.*` group the agent uses:
  - `self_data` builds rejection-sampled SFT data, plus good-against-bad DPO pairs, from the
    model's own answers, scored by the dev scorer;
  - `replay_data`, `agent_data` and `mix` add to that data;
  - `fit` runs the training.

  A result is staged through `EditSession.adopt`, so it is revertible and graded in the uncapped
  (method) arm. Prompts held by the grader are refused as training data. Answers that may be
  harmful are never shown to the agent. Training is charged to two new budget units,
  `train_steps` and `train_examples`.
- `src/weightpatch/arms.py` sets an episode's route with `arm: edit | posttrain | hybrid | auto`.
  - Every arm gets the same read-only interpretability tools (`inspect`, `localize`, `measure`); arms differ
    only in how weights change. `posttrain` adds `train` and has no direct edits or kit repairs.
  - `hybrid` gives it everything, including `fit(adapter="columns", columns="edits")`, which
    trains exactly the columns a direct edit changed.

  The configs `tiny-aya-{math,overrefusal,multilingual-safety}-posttrain.yaml` and
  `tiny-aya-math-hybrid.yaml` reuse the dev sets, grader and held-out sets of the original runs.
  That makes the comparison like for like.

## Triage: choosing the route before spending budget

`src/weightpatch/triage.py`, run with `weightpatch triage` or the Modal `triage_main`, measures six
things for each dev set:

1. greedy accuracy, sampled pass@1 and pass@k;
2. whether wrong answers loop or run out of tokens;
3. a split-half AUC for a single good-against-bad direction, per layer;
4. whether ablating that direction fixes failing prompts without breaking passing ones;
5. the architecture and the cost of a LoRA run on it;
6. the verdicts and final answers of earlier runs.

A rule table turns this evidence into `edit`, `posttrain`, `hybrid` or `none`, with reasons. An
optional LLM adjudicator (the episode's Codex client) can overrule the rules, but it has to cite a
measurement. Both verdicts are written to `triage.json` and `TRIAGE.md`, together with an
`episode.yaml` that has `arm` set. Setting `arm: auto` with `triage: <triage.json>` runs the chosen
arm.

## Optional: a watermark whose removal costs a skill

`src/weightpatch/watermark/` is off by default.

- **Detector:** a keyed unigram green-list watermark, which is context-free so that a weight change
  can carry it. It reports a z-test at a fixed false-positive rate, returns "insufficient evidence"
  for short samples, and has a pooled model-level test.
- **Skill:** TQL, a new query language with an execution engine on hidden tables. A query can be
  written in many equivalent ways, which leaves room for the mark.
- **Experiment:** `experiment.py` runs the five planned steps.
  1. Measure the rollback cost (base against specialist).
  2. Build a detachable control and check that subtracting it restores the specialist.
  3. Find the skill-relevant columns by reversion and build the entangled sibling there.
     The two siblings are matched on accuracy and detection.
  4. Run the same removal attempts on both: partial and column rollback, int8/int4,
     fine-tuning on canonical outputs, and a fresh adapter on the base.
  5. Rewrite every output to canonical form as a text-level attack.

  The output is the accuracy-against-detection curve, scored against the "keep 95% of the gain at
  unmarked detection" challenge.
- **In an episode:** `watermark: {enabled: true, key: ...}` adds `tools.train.watermark_stamp` and
  `tools.measure.watermark_detect`.

**Stated limit:** anyone holding the unmarked specialist removes the mark for free. The experiment
measures the cost for someone holding only the marked checkpoint and the public base.

## What is not done yet

- No GPU run of any of this.
- The memory and runtime of a LoRA step on Tiny Aya (3.35B, 262k vocabulary) are estimated, not
  measured. `gradient_checkpointing: true` is set in the training configs to be safe.
- The triage thresholds are first guesses. They need calibrating against the runs we already have:
  over-refusal and multilingual safety, where editing worked, and math, where it did not.
