"""Thin BaCon host adapter mapping and capability declaration."""

from .mapping import (
    BACON_CAPABILITIES,
    BaConThinAdapter,
    build_bacon_context,
    map_bacon_batch,
    map_bacon_outputs,
)

__all__ = [
    "BACON_CAPABILITIES",
    "BaConThinAdapter",
    "build_bacon_context",
    "map_bacon_batch",
    "map_bacon_outputs",
]
