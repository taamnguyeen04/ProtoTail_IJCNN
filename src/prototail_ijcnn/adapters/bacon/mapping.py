"""Thin BaCon tensor/batch/context mapping ONLY.

No BaCon model implementation, backbone loader, native loss, or training loop
lives here. Official BaCon integration runs from the separate official BaCon
checkout via ``adapters/bacon/official_f602de5.patch`` and the external
experiment harness.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch

from prototail_ijcnn.adapters.base import (
    ThinHostAdapter,
    build_method_context,
    map_two_branch_outputs,
    normalize_training_batch,
)
from prototail_ijcnn.contracts import (
    DistributionBatch,
    HostCapabilities,
    ModelOutput,
    TrainingBatch,
)

BACON_CAPABILITIES = HostCapabilities(
    host_name="bacon",
    supported=True,
    status="implemented_hook_patch_local_verified",
    branches=("classification", "contrastive"),
    capabilities=frozenset(
        {
            "global_features",
            "patch_tokens",
            "projection",
            "parametric_logits",
            "two_branches",
            "distribution_estimator",
            "cluster_inference",
        }
    ),
    notes=(
        "Maps official JianhongBai/BaCon (f602de5) CE logits + CL CLS/patch "
        "tokens/projection into ProtoTail_IJCNN without copying baseline code."
    ),
)


def map_bacon_outputs(
    *,
    ce_global_features: torch.Tensor,
    ce_logits: torch.Tensor,
    cl_global_features: torch.Tensor,
    cl_patch_tokens: torch.Tensor,
    cl_projection: torch.Tensor | None = None,
    canonical: bool = False,
) -> ModelOutput:
    """Expose BaCon CE and CL branch tensors to the method plugin."""
    return map_two_branch_outputs(
        classification_global=ce_global_features,
        classification_logits=ce_logits,
        contrastive_global=cl_global_features,
        contrastive_patch_tokens=cl_patch_tokens,
        contrastive_projection=cl_projection,
        canonical=canonical,
    )


def map_bacon_batch(
    *,
    views: Sequence[torch.Tensor],
    class_labels: Any,
    sample_ids: Any,
    mask_lab: Any,
    original_labeled_mask: Any | None = None,
    mask_unlabeled_targets: bool = True,
) -> TrainingBatch:
    """Normalize a BaCon dataloader batch preserving immutable original masks."""
    return normalize_training_batch(
        views=views,
        known_targets=class_labels,
        sample_ids=sample_ids,
        labeled_mask=mask_lab,
        original_labeled_mask=original_labeled_mask,
        mask_unlabeled_targets=mask_unlabeled_targets,
    )


def build_bacon_context(
    *,
    epoch: int,
    total_epochs: int = 200,
    num_classes: int = 100,
    num_known_classes: int = 50,
    estimated_frequencies: Any = None,
    logit_adjustment: Any = None,
    original_labeled_support: Any = None,
    legacy_selector_enabled: bool = False,
    legacy_promotion_enabled: bool = False,
    legacy_inline_pseudo_ce: bool = False,
    promotion_store: Any = None,
    teacher: Any = None,
    use_momentum_teacher: bool = False,
    use_logit_adjust: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build BaCon step context with explicitly separated legacy pseudo flags."""
    return build_method_context(
        epoch=epoch,
        total_epochs=total_epochs,
        num_classes=num_classes,
        num_known_classes=num_known_classes,
        estimated_frequencies=estimated_frequencies,
        logit_adjustment=logit_adjustment,
        original_labeled_support=original_labeled_support,
        legacy_selector_enabled=legacy_selector_enabled,
        legacy_promotion_enabled=legacy_promotion_enabled,
        legacy_inline_pseudo_ce=legacy_inline_pseudo_ce,
        promotion_store=promotion_store,
        teacher=teacher,
        use_momentum_teacher=use_momentum_teacher,
        use_logit_adjust=use_logit_adjust,
        extra=extra,
    )


def adapt_distribution_batch_for_official_dist_est(
    batch: Any,
) -> tuple[Any, Any, Any, torch.Tensor]:
    """Adapt a distribution batch (``DistributionBatch`` or 4-tuple) to the
    exact 4-tuple contract consumed by official ``JianhongBai/BaCon``
    ``model/dist_est.py``, which unpacks
    ``images, class_labels, uq_idxs_, mask_lab_ = batch`` and indexes
    ``mask_lab_ = mask_lab_[:, 0]``.

    Converts 1D ``[B]`` masks to ``[B, 1]`` strictly at the adapter boundary
    without modifying the official ``dist_est`` algorithm.
    """
    if isinstance(batch, DistributionBatch) or (
        hasattr(batch, "images")
        and hasattr(batch, "known_targets")
        and hasattr(batch, "sample_ids")
        and hasattr(batch, "labeled_mask")
    ):
        images = batch.images
        class_labels = batch.known_targets
        uq_idxs = batch.sample_ids
        mask_lab = batch.labeled_mask
    else:
        images, class_labels, uq_idxs, mask_lab = batch

    mask_tensor = torch.as_tensor(mask_lab)
    if mask_tensor.ndim == 1:
        mask_2d = mask_tensor.unsqueeze(1)
    elif mask_tensor.ndim == 2:
        mask_2d = mask_tensor
    else:
        raise ValueError(
            "Expected 1D [B] or 2D [B, K] labeled_mask for official dist_est, "
            f"got shape {tuple(mask_tensor.shape)}"
        )
    return images, class_labels, uq_idxs, mask_2d


class OfficialDistEstLoaderAdapter:
    """Thin iterable adapter converting a distribution DataLoader's ``[B]``
    masks to ``[B, 1]`` for unmodified official ``model/dist_est.py``."""

    def __init__(self, loader: Iterable[Any]) -> None:
        self.loader = loader

    def __iter__(self) -> Iterator[tuple[Any, Any, Any, torch.Tensor]]:
        for batch in self.loader:
            yield adapt_distribution_batch_for_official_dist_est(batch)

    def __len__(self) -> int:
        return len(self.loader)  # type: ignore[arg-type]


def adapt_distribution_loader_for_official_dist_est(
    loader: Iterable[Any],
) -> OfficialDistEstLoaderAdapter:
    """Wrap a distribution loader so official ``dist_est`` receives ``[B, 1]`` masks."""
    return OfficialDistEstLoaderAdapter(loader)


class BaConThinAdapter(ThinHostAdapter):
    capabilities = BACON_CAPABILITIES

    def map_outputs(
        self,
        *,
        ce_global_features: torch.Tensor,
        ce_logits: torch.Tensor,
        cl_global_features: torch.Tensor,
        cl_patch_tokens: torch.Tensor,
        cl_projection: torch.Tensor | None = None,
        canonical: bool = False,
    ) -> ModelOutput:
        return map_bacon_outputs(
            ce_global_features=ce_global_features,
            ce_logits=ce_logits,
            cl_global_features=cl_global_features,
            cl_patch_tokens=cl_patch_tokens,
            cl_projection=cl_projection,
            canonical=canonical,
        )

    def map_batch(
        self,
        *,
        views: Sequence[torch.Tensor],
        class_labels: Any,
        sample_ids: Any,
        mask_lab: Any,
        original_labeled_mask: Any | None = None,
        mask_unlabeled_targets: bool = True,
    ) -> TrainingBatch:
        return map_bacon_batch(
            views=views,
            class_labels=class_labels,
            sample_ids=sample_ids,
            mask_lab=mask_lab,
            original_labeled_mask=original_labeled_mask,
            mask_unlabeled_targets=mask_unlabeled_targets,
        )

    def adapt_distribution_batch(
        self, batch: Any
    ) -> tuple[Any, Any, Any, torch.Tensor]:
        return adapt_distribution_batch_for_official_dist_est(batch)

    def adapt_distribution_loader(
        self, loader: Iterable[Any]
    ) -> OfficialDistEstLoaderAdapter:
        return adapt_distribution_loader_for_official_dist_est(loader)
