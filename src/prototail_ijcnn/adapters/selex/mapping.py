"""Declarative single-branch mapping contract for SELEx.

STATUS: CONTRACT ONLY — NOT TESTED AGAINST REAL OFFICIAL SELEX HOST.
Do not claim SELEx host support until a reviewed hook patch against the
official SELEx checkout is implemented and verified.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from prototail_ijcnn.adapters.base import (
    ThinHostAdapter,
    map_single_branch_outputs,
    normalize_training_batch,
)
from prototail_ijcnn.contracts import HostCapabilities, ModelOutput, TrainingBatch

SELEX_CAPABILITIES = HostCapabilities(
    host_name="selex",
    supported=False,
    status="contract_only_not_tested_on_real_host",
    branches=("canonical",),
    capabilities=frozenset(
        {
            "global_features",
            "patch_tokens",
            "parametric_logits",
            "single_branch",
        }
    ),
    notes=(
        "Single-backbone host supplies CLS, final patch tokens, and class "
        "logits from one forward pass without emulating a two-branch network. Real "
        "SELEx hook patch has NOT been implemented or tested yet."
    ),
)


def map_selex_outputs(
    *,
    global_features: torch.Tensor,
    patch_tokens: torch.Tensor,
    class_logits: torch.Tensor,
    projection: torch.Tensor | None = None,
    canonical: bool = True,
) -> ModelOutput:
    return map_single_branch_outputs(
        global_features=global_features,
        patch_tokens=patch_tokens,
        class_logits=class_logits,
        projection=projection,
        canonical=canonical,
        legacy_branch_name="student",
    )


class SELExThinAdapter(ThinHostAdapter):
    capabilities = SELEX_CAPABILITIES

    def map_outputs(
        self,
        *,
        global_features: torch.Tensor,
        patch_tokens: torch.Tensor,
        class_logits: torch.Tensor,
        projection: torch.Tensor | None = None,
        canonical: bool = True,
    ) -> ModelOutput:
        return map_selex_outputs(
            global_features=global_features,
            patch_tokens=patch_tokens,
            class_logits=class_logits,
            projection=projection,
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
    ) -> TrainingBatch:
        return normalize_training_batch(
            views=views,
            known_targets=class_labels,
            sample_ids=sample_ids,
            labeled_mask=mask_lab,
            original_labeled_mask=original_labeled_mask,
        )
