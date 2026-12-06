"""Guards shared by candidate branches; legacy main does not use this mixin."""
import torch


class CandidateMixin:
    def check_candidate_context(self, batch, context):
        if context.get("teacher") is not None or context.get("use_momentum_teacher", False):
            raise RuntimeError("Candidate branches must not instantiate an EMA model teacher")
        store = context.get("promotion_store")
        if store is not None and len(store):
            raise RuntimeError("Old Known/Novel selector is still promoting samples")
        if (context.get("legacy_inline_pseudo_ce", False)
                or context.get("legacy_selector_enabled", False)
                or context.get("legacy_promotion_enabled", False)):
            raise RuntimeError("Disable the old ProtoTail pseudo component explicitly")
        original = batch.original_labeled_mask
        if original is None:
            original = batch.labeled_mask
        original = torch.as_tensor(original).bool()
        if not torch.equal(original, torch.as_tensor(batch.labeled_mask).bool()):
            raise RuntimeError("Candidate training cannot promote samples into the labeled mask")
        y = torch.as_tensor(batch.known_targets)
        if (y[~original] != -1).any():
            raise RuntimeError("Unlabeled ground truth/persistent pseudo targets entered the candidate batch")

    def active_epoch(self, context):
        total = int(context.get("total_epochs", 200))
        start = min(int(self.config.get("prototype_warmup_epochs", 30)), total - 1)
        return int(context["epoch"]) >= start

    def optimizer_groups(self, model):
        groups = super().optimizer_groups(model)
        groups = {k: list(v) for k, v in groups.items()}
        groups["part"].append({"params": list(self.support.parameters()),
                               "lr": float(self.config.get("learning_rate", 0.05))})
        return groups
