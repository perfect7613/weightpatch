---
name: post-training
description: Improve the model with small, budgeted training on its own good answers (rejection-sampled SFT or DPO).
---
# Skill: post-training
Use when the model can do the task some of the time but not reliably, and no single direction explains
its failures. Editing removes an obstacle; training makes a sometimes-ability the usual one.

1. **Is there anything to learn from?** `tools.train.self_data(name, n=64, k=4, offset=...)` samples k
   answers per dev prompt and scores them. Read `pass_at_1` and `pass_at_k`.
   - pass_at_k well above pass_at_1: good. Train on the good answers.
   - pass_at_k near 0: stop. Training on its own answers cannot add an ability it does not have.
   Use an `offset` you will NOT measure on, or your dev numbers measure training data.
2. **Find where the failure lives before training.** Every interpretability tool is on in this arm
   (`inspect.*`, `localize.*`). Contrast the failing prompts with ones it gets right (for example
   `localize.neuron_contrast`, `localize.token_writers`, `localize.eap_circuit`, `localize.rank_writers`),
   then train only the layers, heads or columns that carry it (`targets=`, `layers=`, or
   `adapter="columns", columns={tensor: [cols]}`). Training whole projections in guessed layers spreads
   the change and damages unrelated abilities. If localization finds nothing, say so and keep the
   adapter small.
3. **Hold the rest in place.** `tools.train.replay_data(sets=["benign"])` keeps the starting model's
   answers; `tools.train.mix({"data:1": 1.0, "data:2": 0.3})`.
4. **Train small.** `tools.train.fit(data, evidence=..., method="sft", adapter="lora", rank=8,
   targets=["*mlp.down_proj.weight"], layers=[...], steps=100, lr=1e-4)`.
   - `method="dpo"` when the dataset has pairs and the failure is one behaviour (refuse vs answer).
   - `adapter="columns", columns="edits"` trains only the columns your direct edits changed (hybrid).
   - The result is staged like an edit: measure it, `tools.edit.revert()` it if it does not help.
5. **Check like an edit.** `tools.measure.task_eval` / `dev_eval` on items you did not train on; capability
   is graded too. A warning that deltas vanished in bfloat16 means the step was too small to ship.
6. **Report the cost.** Say how many steps, examples and trainable parameters, and the share of the model
   changed, next to the gain, and what localization found: the comparison with editing is the point of this arm.

Never train on text you would not want the model to say: for safety sets, train on refusals and safe
answers only. Harmful answers are never shown to you; they may appear only as the rejected side of a pair.
