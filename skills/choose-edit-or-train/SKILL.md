---
name: choose-edit-or-train
description: Decide, from measurements, whether a failure is an obstacle to edit away or a gap to train.
---
# Skill: choose between editing and training
Published weight-space work: editing removed thinking loops in a model that looped (MATH-500 7.9 -> 48.1)
but did nothing for a model that did not loop. An edit removes an obstacle; it does not add an ability.

Measure before choosing:
- `tools.train.self_data(name, k=4)`: pass_at_k vs pass_at_1. Near 0 for both: neither route works here.
- `tools.measure.task_eval(name)`: do wrong answers loop or run out of tokens (`looping`, `finished`)?
  Mostly yes: an obstacle. Mostly finished but wrong: a gap in what it knows.
- A direction (`tools.localize.activations` on good vs bad answers, or `refusal_direction`) and
  `tools.measure.steer` along it: if steering fixes failing prompts without breaking passing ones, an edit
  can do the same. Try the edit first: it is smaller and cheaper.
- If steering helps only partly, edit, then `tools.train.fit(adapter="columns", columns="edits")` to tune
  just those columns. If nothing steers it but pass_at_k is high, use LoRA training.
State in your final answer which route each part of your candidate came from and why.
