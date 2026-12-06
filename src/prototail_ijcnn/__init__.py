"""Host-independent ProtoTail components; integration lives in adapters/."""

from .checkpoint import (
    export_method_state,
    export_selector_state,
    restore_method_state,
    restore_selector_state,
)
from .contracts import (
    UNKNOWN_TARGET,
    BranchOutput,
    CanonicalFeatures,
    DistributionBatch,
    HostCapabilities,
    HostModuleFacade,
    ModelOutput,
    PredictionOutput,
    PseudoLabelCandidate,
    TrainingBatch,
    extract_canonical_features,
    to_canonical_model_output,
)
from .factory import build_method

__version__ = "0.1.0"

__all__ = [
    "__version__",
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
    "build_method",
    "export_method_state",
    "export_selector_state",
    "extract_canonical_features",
    "restore_method_state",
    "restore_selector_state",
    "to_canonical_model_output",
]
