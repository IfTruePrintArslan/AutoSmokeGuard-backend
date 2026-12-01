"""Training, dataset-synthesis and evaluation entry points for :mod:`mlcore`.

These modules are only needed to *produce* ``ml_assets/smoke_unet.pt`` and to
measure the number-plate reader (``plates_eval``); the inference package never
imports them.
"""

from __future__ import annotations

__all__ = [
    "synth_dataset", "train_unet", "evaluate", "plates_eval", "finetune_data",
    "finetune_unet", "eval_stats", "eval_clips", "eval_placebo", "eval_povsseg",
]
