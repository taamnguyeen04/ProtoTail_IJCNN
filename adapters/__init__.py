"""Thin host adapter mappings and hook-only patches for ProtoTail_IJCNN.

No baseline model implementations, backbones, native losses, or training loops
belong in this directory.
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
