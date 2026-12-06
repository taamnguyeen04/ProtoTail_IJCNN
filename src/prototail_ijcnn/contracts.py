"""Host-neutral public contracts for ProtoTail_IJCNN.

Baselines own their models, backbones, native losses, optimizers, and loops.
Adapters normalize host tensors into these records before passing them into
method plugins; legacy branch names (``classification``, ``contrastive``,
``student``) remain supported strictly as an internal compatibility bridge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn as nn

from .legacy.contracts import (
    UNKNOWN_TARGET,
    BranchOutput,
    DistributionBatch,
    ModelOutput,
    PredictionOutput,
    PseudoLabelCandidate,
    TrainingBatch,
)


@dataclass(frozen=True)
class CanonicalFeatures:
    """Host-neutral tensor contract passed from any baseline adapter."""

    global_features: torch.Tensor
    patch_tokens: torch.Tensor
    class_logits: torch.Tensor
    projection: torch.Tensor | None = None


@dataclass(frozen=True)
class HostCapabilities:
    """Capabilities declared by a thin host adapter."""

    host_name: str
    supported: bool
    status: str
    branches: tuple[str, ...]
    capabilities: frozenset[str]
    notes: str = ""


def to_canonical_model_output(
    features: CanonicalFeatures,
    *,
    auxiliary: Mapping[str, Any] | None = None,
) -> ModelOutput:
    """Wrap host-neutral tensors into a single canonical ModelOutput."""
    return ModelOutput(
        branches={
            "canonical": BranchOutput(
                global_features=features.global_features,
                patch_tokens=features.patch_tokens,
                projection=features.projection,
                logits=features.class_logits,
            )
        },
        auxiliary=dict(auxiliary or {}),
    )


def extract_canonical_features(output: ModelOutput) -> CanonicalFeatures:
    """Extract canonical (global_features, patch_tokens, class_logits) from any ModelOutput."""
    if "canonical" in output.branches:
        branch = output.branches["canonical"]
        cls_branch, feat_branch = branch, branch
    elif "student" in output.branches:
        cls_branch = output.branches["student"]
        feat_branch = output.branches.get("contrastive", cls_branch)
    elif "classification" in output.branches:
        cls_branch = output.branches["classification"]
        feat_branch = output.branches.get("contrastive", cls_branch)
    else:
        raise ValueError("ModelOutput does not expose a known parametric/feature branch")
    if cls_branch.logits is None or feat_branch.patch_tokens is None:
        raise ValueError("Canonical extraction requires class_logits and patch_tokens")
    return CanonicalFeatures(
        global_features=feat_branch.global_features,
        patch_tokens=feat_branch.patch_tokens,
        class_logits=cls_branch.logits,
        projection=feat_branch.projection,
    )


class HostModuleFacade(nn.Module):
    """Minimal torch.nn.Module host container for attaching method submodules.

    Hosts that keep separate modules (e.g. official BaCon's ``ce_backbone``,
    ``ce_head``, ``cl_backbone``, ``cl_head``) can attach the method plugin to
    this thin facade so ``.train()``, ``.eval()``, ``.to()``, and
    ``state_dict()`` manage only the paper method's parameters and buffers.
    """

    def __init__(self, host_name: str = "host") -> None:
        super().__init__()
        self.host_name = str(host_name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "HostModuleFacade only owns attached method parameters; "
            "baseline forward belongs to the host."
        )


__all__ = [
    "UNKNOWN_TARGET",
    "BranchOutput",
    "CanonicalFeatures",
    "DistributionBatch",
    "HostCapabilities",
    "HostModuleFacade",
    "ModelOutput",
    "PredictionOutput",
    "PseudoLabelCandidate",
    "TrainingBatch",
    "extract_canonical_features",
    "to_canonical_model_output",
]
