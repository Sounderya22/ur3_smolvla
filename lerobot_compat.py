#!/usr/bin/env python3
"""
Compatibility shim for lerobot 0.1.0 running against datasets >= 4.x.

In newer `datasets`, column access (e.g. hf_dataset["timestamp"]) returns a
`Column` object instead of a list of tensors. lerobot's LeRobotDataset.__init__
does `torch.stack(self.hf_dataset["timestamp"])`, which then raises
"argument 'tensors' must be tuple of Tensors, not Column" and makes loading
(hence resuming/appending to) an existing dataset impossible.

apply() patches torch.stack to accept a Column by materializing it to tensors.
It is a no-op for normal tensor sequences, so it is safe to call once at import
time in the collector. Verification reads parquet directly and does not need it.
"""

import numpy as np
import torch

_applied = False


def apply():
    global _applied
    if _applied:
        return
    _orig_stack = torch.stack

    def _safe_stack(seq, *args, **kwargs):
        if seq.__class__.__name__ == "Column":
            seq = [torch.as_tensor(x) for x in np.array(list(seq))]
        return _orig_stack(seq, *args, **kwargs)

    torch.stack = _safe_stack
    _applied = True
