from .legacy.methods.prototail import ProtoTailPlugin
from .legacy.contracts import PredictionOutput
from .candidate_base import CandidateMixin
from .contrastive_matching import ContrastivePrototypeMatching


class MatchingPlugin(CandidateMixin, ProtoTailPlugin):
    def __init__(self):
        super().__init__()
        self.active = False

    def attach(self, model, config, num_classes, feature_dim):
        super().attach(model, config, num_classes, feature_dim)
        self._components().add_module("matching_support", ContrastivePrototypeMatching(feature_dim))

    @property
    def support(self):
        return self._components().matching_support

    def candidate_enabled(self):
        return bool(self.config.get("candidate_enabled", True))

    def active_epoch(self, context):
        return self.candidate_enabled() and super().active_epoch(context)

    def compute_losses(self, output, batch, context):
        self.check_candidate_context(batch, context)
        losses = dict(super().compute_losses(output, batch, context))
        self.active = self.active_epoch(context)
        if not self.active:
            return losses
        v = output.auxiliary["prototail"]
        terms = self.support.training_terms(v["parts"], v["global_logits"],
                                            self._components().prototypes, batch)
        losses["matching_pair"] = terms["loss"]
        losses["total"] = losses["total"] + float(self.config.get("candidate_loss_weight", 0.1)) * terms["loss"]
        return losses

    def after_optimizer_step(self, output, batch, context):
        self.check_candidate_context(batch, context)
        return super().after_optimizer_step(output, batch, context)

    def predict(self, output):
        if not self.active:
            return super().predict(output)
        v = output.auxiliary["prototail"]
        features = self.support.features(v["global_features"], v["parts"],
                                          v["global_logits"], self._components().prototypes)
        return PredictionOutput(class_ids=None, features=features)

    # Inherit the reference Known/Unlabeled prototype update unchanged.
    # Removing selector/promotion/extra inline CE does not disable bank writes.
