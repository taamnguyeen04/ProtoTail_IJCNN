"""Candidate 1: predict slot consistency, train local evidence, weight bank writes.

This is a research hypothesis: view consistency is not a guarantee of correctness.
No image teacher, additional augmentation, or offline clustering is introduced.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .math_utils import original_mask, weighted_part_logits, normalized_embedding, soft_slot_ema


class ReliabilitySupport(nn.Module):
    def __init__(self, feature_dim, hidden_dim=64, temperature=0.1):
        super().__init__()
        self.temperature = float(temperature)
        self.quality_net = nn.Sequential(nn.Linear(feature_dim + 1, hidden_dim),
                                         nn.GELU(), nn.Linear(hidden_dim, 1))

    def quality(self, parts, attention):
        n = attention.shape[-1]
        entropy = -(attention.float().clamp_min(1e-8).log() * attention.float()).sum(-1)
        entropy = entropy / max(math.log(max(n, 2)), 1e-6)
        # Detach inputs: the calibration target must not teach slots to become
        # mutually identical just to obtain higher estimated quality.
        values = torch.cat((parts.float().detach(), entropy.detach()[..., None]), dim=-1)
        return 0.05 + 0.95 * self.quality_net(values).squeeze(-1).sigmoid()

    def training_terms(self, parts, attention, global_logits, bank, batch):
        b = int(batch.sample_ids.numel())
        if parts.shape[0] != 2 * b:
            raise ValueError("Reliability pilot requires exactly two existing views")
        z0, z1 = parts.chunk(2)
        a0, a1 = attention.chunk(2)
        l0, l1 = global_logits.chunk(2)
        original = original_mask(batch, parts.device)
        y = torch.as_tensor(batch.known_targets, device=parts.device).long()
        r0, r1 = self.quality(z0, a0), self.quality(z1, a1)
        with torch.no_grad():
            consistency = ((F.cosine_similarity(z0.float(), z1.float(), dim=-1) + 1.0) / 2.0)
            consistency = consistency.clamp(0.05, 1.0)
        calibration = 0.5 * (F.mse_loss(r0, consistency) + F.mse_loss(r1, consistency))
        # Use the same availability semantics as the retained prototype scorer:
        # existing STE top-k gates for part logits; soft gates for eval pooling.
        gates = bank.gates()
        hard = bank._topk_mask(gates)
        effective = hard + gates - gates.detach()
        s0 = weighted_part_logits(z0, bank.prototypes, effective, r0.detach()) / self.temperature
        s1 = weighted_part_logits(z1, bank.prototypes, effective, r1.detach()) / self.temperature
        with torch.no_grad():
            q0 = (0.5 * (F.log_softmax(l0.float() / self.temperature, -1)
                          + F.log_softmax(s0.detach(), -1))).softmax(-1)
            q1 = (0.5 * (F.log_softmax(l1.float() / self.temperature, -1)
                          + F.log_softmax(s1.detach(), -1))).softmax(-1)
            if original.any():
                truth = F.one_hot(y[original], num_classes=global_logits.shape[-1]).float()
                q0[original], q1[original] = truth, truth
        unlabeled = ~original
        if unlabeled.any():
            ce01 = -(q0[unlabeled] * F.log_softmax(s1[unlabeled], -1)).sum(-1)
            ce10 = -(q1[unlabeled] * F.log_softmax(s0[unlabeled], -1)).sum(-1)
            local = 0.5 * ((r0.detach()[unlabeled].mean(-1) * ce01).mean()
                           + (r1.detach()[unlabeled].mean(-1) * ce10).mean())
        else:
            local = parts.sum() * 0.0
        return {"local": local, "calibration": calibration,
                "loss": local + 0.1 * calibration,
                "q0": q0.detach(), "q1": q1.detach(),
                "r0": r0.detach(), "r1": r1.detach(),
                "consistency": consistency.detach()}

    @torch.no_grad()
    def update_bank(self, parts, bank, batch, state, momentum=0.99):
        b = int(batch.sample_ids.numel())
        z0 = parts[:b].detach()
        original = original_mask(batch, z0.device)
        y = torch.as_tensor(batch.known_targets, device=z0.device).long()
        if original.any():
            bank.update_known(z0[original], y[original], momentum)
        unlabeled = ~original
        if not unlabeled.any():
            return None
        # Opposite-view assignment supervises the first-view write.
        return soft_slot_ema(bank, z0[unlabeled], state["q1"][unlabeled],
                             state["r0"][unlabeled], momentum=momentum)

    def features(self, global_features, parts, attention, bank):
        quality = self.quality(parts, attention).detach()
        gates = bank.gates()
        hard = bank._topk_mask(gates)
        scores = weighted_part_logits(parts, bank.prototypes, hard, quality)
        selected = scores.argmax(-1)
        return normalized_embedding(global_features, parts, gates[selected] * quality)
