"""Host-neutral thin adapter base helpers.

Both single-branch and two-branch hosts normalize their forward tensors through
these helpers into canonical ``ModelOutput`` / ``TrainingBatch`` records so the
paper method never depends on host architecture or branch layout.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from prototail_ijcnn.contracts import (
    UNKNOWN_TARGET,
    BranchOutput,
    CanonicalFeatures,
    HostCapabilities,
    ModelOutput,
    TrainingBatch,
    to_canonical_model_output,
)


def map_single_branch_outputs(
    *,
    global_features: torch.Tensor,
    patch_tokens: torch.Tensor,
    class_logits: torch.Tensor,
    projection: torch.Tensor | None = None,
    canonical: bool = True,
    legacy_branch_name: str = "student",
) -> ModelOutput:
    """Map a single-backbone host's outputs into a ProtoTail ModelOutput."""
    if canonical:
        return to_canonical_model_output(
            CanonicalFeatures(
                global_features=global_features,
                patch_tokens=patch_tokens,
                class_logits=class_logits,
                projection=projection,
            )
        )
    return ModelOutput(
        branches={
            legacy_branch_name: BranchOutput(
                global_features=global_features,
                patch_tokens=patch_tokens,
                projection=projection,
                logits=class_logits,
            )
        }
    )


def map_two_branch_outputs(
    *,
    classification_global: torch.Tensor,
    classification_logits: torch.Tensor,
    contrastive_global: torch.Tensor,
    contrastive_patch_tokens: torch.Tensor,
    contrastive_projection: torch.Tensor | None = None,
    canonical: bool = False,
) -> ModelOutput:
    """Map a two-branch host (e.g. BaCon) into a ProtoTail ModelOutput.

    When ``canonical=True``, collapses to the single host-neutral ``canonical``
    branch using CL CLS + CL patch tokens + CE logits; when ``canonical=False``,
    exposes ``classification`` and ``contrastive`` branches for exact legacy
    bridge compatibility while carrying the identical tensors into the method.
    """
    if canonical:
        return to_canonical_model_output(
            CanonicalFeatures(
                global_features=contrastive_global,
                patch_tokens=contrastive_patch_tokens,
                class_logits=classification_logits,
                projection=contrastive_projection,
            )
        )
    return ModelOutput(
        branches={
            "classification": BranchOutput(
                global_features=classification_global,
                logits=classification_logits,
            ),
            "contrastive": BranchOutput(
                global_features=contrastive_global,
                patch_tokens=contrastive_patch_tokens,
                projection=contrastive_projection,
            ),
        }
    )


def normalize_training_batch(
    *,
    views: Sequence[torch.Tensor],
    known_targets: Any,
    sample_ids: Any,
    labeled_mask: Any,
    original_labeled_mask: Any | None = None,
    mask_unlabeled_targets: bool = True,
) -> TrainingBatch:
    """Build a TrainingBatch while enforcing immutable original_labeled_mask."""
    mask_t = torch.as_tensor(labeled_mask).reshape(-1).bool()
    orig_t = (
        torch.as_tensor(original_labeled_mask).reshape(-1).bool()
        if original_labeled_mask is not None
        else mask_t.clone()
    )
    targets_t = torch.as_tensor(known_targets).reshape(-1).long().clone()
    if mask_unlabeled_targets:
        targets_t[~mask_t] = UNKNOWN_TARGET
    ids_t = torch.as_tensor(sample_ids).reshape(-1).long()
    return TrainingBatch(
        views=tuple(views),
        known_targets=targets_t,
        labeled_mask=mask_t,
        sample_ids=ids_t,
        original_labeled_mask=orig_t,
    )


def build_method_context(
    *,
    epoch: int,
    total_epochs: int,
    num_classes: int,
    num_known_classes: int,
    estimated_frequencies: Any,
    logit_adjustment: Any | None = None,
    original_labeled_support: Any | None = None,
    legacy_selector_enabled: bool = False,
    legacy_promotion_enabled: bool = False,
    legacy_inline_pseudo_ce: bool = False,
    promotion_store: Any | None = None,
    teacher: Any | None = None,
    use_momentum_teacher: bool = False,
    use_logit_adjust: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the host-neutral step context with explicit legacy flags."""
    ctx: dict[str, Any] = {
        "epoch": int(epoch),
        "total_epochs": int(total_epochs),
        "num_classes": int(num_classes),
        "num_known_classes": int(num_known_classes),
        "estimated_frequencies": estimated_frequencies,
        "logit_adjustment": logit_adjustment,
        "original_labeled_support": original_labeled_support,
        "legacy_selector_enabled": bool(legacy_selector_enabled),
        "legacy_promotion_enabled": bool(legacy_promotion_enabled),
        "legacy_inline_pseudo_ce": bool(legacy_inline_pseudo_ce),
        "promotion_store": promotion_store,
        "teacher": teacher,
        "use_momentum_teacher": bool(use_momentum_teacher),
        "use_logit_adjust": bool(use_logit_adjust),
    }
    if extra:
        ctx.update(extra)
    return ctx


class ThinHostAdapter:
    """Thin declarative host adapter interface (tensor/capability mapping only)."""

    capabilities: HostCapabilities

    def map_outputs(self, *args: Any, **kwargs: Any) -> ModelOutput:
        raise NotImplementedError

    def map_batch(self, *args: Any, **kwargs: Any) -> TrainingBatch:
        raise NotImplementedError
