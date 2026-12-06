"""Thin BaCon host adapter mapping and capability declaration."""

from .mapping import (
    BACON_CAPABILITIES,
    BaConThinAdapter,
    OfficialDistEstLoaderAdapter,
    adapt_distribution_batch_for_official_dist_est,
    adapt_distribution_loader_for_official_dist_est,
    build_bacon_context,
    map_bacon_batch,
    map_bacon_outputs,
)

__all__ = [
    "BACON_CAPABILITIES",
    "BaConThinAdapter",
    "OfficialDistEstLoaderAdapter",
    "adapt_distribution_batch_for_official_dist_est",
    "adapt_distribution_loader_for_official_dist_est",
    "build_bacon_context",
    "map_bacon_batch",
    "map_bacon_outputs",
]
