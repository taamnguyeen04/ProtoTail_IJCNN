"""Thin BaCon tensor/batch/context mapping ONLY.

No BaCon model implementation, backbone loader, native loss, or training loop
lives here. Official BaCon integration runs from the separate official BaCon
checkout via ``adapters/bacon/official_f602de5.patch`` and the external
experiment harness.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from prototail_ijcnn.adapters.base import (
    ThinHostAdapter,
    build_method_context,
    map_two_branch_outputs,
    normalize_training_batch,
)
from prototail_ijcnn.contracts import HostCapabilities, ModelOutput, TrainingBatch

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
