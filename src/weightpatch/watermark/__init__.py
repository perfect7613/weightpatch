"""Optional: bake a detectable text watermark into a model's weights, and
measure what removing it costs.

Off by default. Two ways in:

- ``weightpatch watermark --config configs/watermark/<name>.yaml`` (or the
  Modal ``watermark_experiment`` function) runs the removal-cost experiment
  in ``experiment.py`` on a fresh skill (the TQL query language).
- ``watermark: {enabled: true, key: ...}`` in an episode spec adds
  ``tools.train.watermark_stamp`` and ``tools.measure.watermark_detect`` to the
  agent's tool box, so an accepted edit or training run can be stamped.
"""

from .detector import UnigramWatermark, empirical_fpr, for_tokenizer

__all__ = ["UnigramWatermark", "for_tokenizer", "empirical_fpr"]
