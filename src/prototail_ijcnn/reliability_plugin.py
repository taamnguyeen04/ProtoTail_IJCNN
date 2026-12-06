import torch
from .legacy.methods.prototail import ProtoTailPlugin
from .legacy.contracts import PredictionOutput
from .candidate_base import CandidateMixin
from .math_utils import original_mask
from .reliability import ReliabilitySupport


class ReliabilityPlugin(CandidateMixin, ProtoTailPlugin):
    def __init__(self):
        super().__init__()
        self.active = False
        self._state = None

    def attach(self, model, config, num_classes, feature_dim):
        super().attach(model, config, num_classes, feature_dim)
        self._components().add_module("reliability_support", ReliabilitySupport(feature_dim))

    @property
    def support(self):
        return self._components().reliability_support

    def candidate_enabled(self):
        return bool(self.config.get("candidate_enabled", True))

    def active_epoch(self, context):
        return self.candidate_enabled() and super().active_epoch(context)

    def compute_losses(self, output, batch, context):
        self.check_candidate_context(batch, context)
        losses = dict(super().compute_losses(output, batch, context))
        self.active = self.active_epoch(context)
        self._state = None
        if not self.active:
            return losses
        v = output.auxiliary["prototail"]
        self._state = self.support.training_terms(v["parts"], v["attention"],
                          v["global_logits"], self._components().prototypes, batch)
        losses["reliability_local"] = self._state["local"]
        losses["reliability_calibration"] = self._state["calibration"]
        losses["total"] = losses["total"] + float(self.config.get("candidate_loss_weight", 0.1)) * self._state["loss"]
        return losses

    @torch.no_grad()
    def after_optimizer_step(self, output, batch, context):
        self.check_candidate_context(batch, context)
        if not self.candidate_enabled():
            return super().after_optimizer_step(output, batch, context)
        if not self.active_epoch(context):
            return
        epoch = int(context["epoch"])
        end_known = self.config.get("known_prototype_end_epoch")
        if end_known is not None and epoch > int(end_known):
            return
        v = output.auxiliary["prototail"]
        bank = self._components().prototypes
        momentum = float(self.config.get("prototype_momentum", 0.99))
        if epoch <= int(self.config.get("novel_prototype_end_epoch", 60)):
            if self._state is None:
                raise RuntimeError("Compute candidate loss before the bank update")
            self.support.update_bank(v["parts"], bank, batch, self._state, momentum)
        else:
            b = int(batch.sample_ids.numel())
            labeled = original_mask(batch, v["parts"].device)
            y = torch.as_tensor(batch.known_targets, device=v["parts"].device).long()
            if labeled.any():
                bank.update_known(v["parts"][:b].detach()[labeled], y[labeled], momentum)
        # The old hard-threshold route must not also run for this branch.

    def predict(self, output):
        if not self.active:
            return super().predict(output)
        v = output.auxiliary["prototail"]
        features = self.support.features(v["global_features"], v["parts"],
                                          v["attention"], self._components().prototypes)
        return PredictionOutput(class_ids=None, features=features)
