"""Method-side checkpoint state export/restore helpers.

Preserves method parameters, prototype buffers, gate logits, candidate support
modules, legacy selector/promotion state, and restores non-state_dict runtime
attributes such as ``candidate.active`` from the resumed epoch without
restarting warmup or warm-starting gates.
"""
from __future__ import annotations

from typing import Any, Mapping


def export_selector_state(selector: Any | None) -> dict[str, Any] | None:
    if selector is None:
        return None
    promoted_classes = getattr(selector, "_promoted_classes", None)
    return {
        "previous_accepted_dbi": getattr(selector, "previous_accepted_dbi", None),
        "executed_known": sorted(int(e) for e in getattr(selector, "executed_known", ())),
        "executed_novel": sorted(int(e) for e in getattr(selector, "executed_novel", ())),
        "promoted_classes": (
            sorted(int(c) for c in promoted_classes)
            if promoted_classes is not None
            else []
        ),
    }


def restore_selector_state(selector: Any | None, state: Mapping[str, Any] | None) -> None:
    if selector is None or not state:
        return
    selector.previous_accepted_dbi = state.get("previous_accepted_dbi", None)
    selector.executed_known = set(int(e) for e in state.get("executed_known", ()))
    selector.executed_novel = set(int(e) for e in state.get("executed_novel", ()))
    selector._promoted_classes = set(int(c) for c in state.get("promoted_classes", ()))


def export_method_state(
    method: Any | None,
    *,
    variant: str = "legacy_full",
    selector: Any | None = None,
    promotion_store: Any | None = None,
) -> dict[str, Any]:
    """Serialize paper method state independent of baseline host modules."""
    state: dict[str, Any] = {
        "variant": str(variant),
        "method_module": None,
        "support_module": None,
        "active": getattr(method, "active", None) if method is not None else None,
        "selector": export_selector_state(selector),
        "promotion_store": (
            {str(k): int(v) for k, v in promotion_store.export_state().items()}
            if promotion_store is not None
            else None
        ),
    }
    if method is not None:
        components = getattr(method, "components", None)
        if components is not None:
            state["method_module"] = components.state_dict()
        support = getattr(method, "support", None)
        if support is not None and hasattr(support, "state_dict"):
            state["support_module"] = support.state_dict()
    return state


def restore_method_state(
    method: Any | None,
    state: Mapping[str, Any] | None,
    *,
    completed_epoch: int | None = None,
    total_epochs: int | None = None,
    selector: Any | None = None,
    promotion_store: Any | None = None,
) -> None:
    """Restore paper method state and non-state_dict candidate flags before eval/resume."""
    if not state:
        return
    if method is not None:
        components = getattr(method, "components", None)
        module_state = state.get("method_module")
        if components is not None and module_state is not None:
            components.load_state_dict(module_state, strict=True)
        support = getattr(method, "support", None)
        support_state = state.get("support_module")
        if support is not None and support_state is not None:
            support.load_state_dict(support_state, strict=True)
        # Candidate.active is not stored in nn.Module.state_dict; restore it
        # deterministically from completed_epoch before any evaluation runs.
        if hasattr(method, "active_epoch") and completed_epoch is not None:
            eval_epoch = max(0, int(completed_epoch) - 1)
            ctx = {"epoch": eval_epoch}
            if total_epochs is not None:
                ctx["total_epochs"] = int(total_epochs)
            method.active = bool(method.active_epoch(ctx))
        elif state.get("active") is not None and hasattr(method, "active"):
            method.active = bool(state["active"])
    restore_selector_state(selector, state.get("selector"))
    store_state = state.get("promotion_store")
    if promotion_store is not None and store_state is not None:
        promotion_store.load_state({int(k): int(v) for k, v in store_state.items()})
