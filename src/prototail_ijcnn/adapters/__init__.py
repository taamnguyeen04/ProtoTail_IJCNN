"""Installable thin host adapter mappings for ProtoTail_IJCNN.

No baseline model implementations, backbones, native losses, or training loops
belong in this package. Hook-only diffs against official baseline repositories
live at ``adapters/<baseline>/official_<sha>.patch`` in the repository root.
"""

from .base import (
    ThinHostAdapter,
    build_method_context,
    map_single_branch_outputs,
    map_two_branch_outputs,
    normalize_training_batch,
)

__all__ = [
    "ThinHostAdapter",
    "build_method_context",
    "map_single_branch_outputs",
    "map_two_branch_outputs",
    "normalize_training_batch",
]
