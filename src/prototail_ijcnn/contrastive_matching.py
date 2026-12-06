"""Candidate 2: symmetric prototype-pair comparison over existing local slots.

Candidate pruning can miss the correct class. Pairwise discrimination is prior
art; this file implements a pilot, not an established novelty claim.
"""
import itertools
import torch
from torch import nn
import torch.nn.functional as F
from .math_utils import original_mask, normalized_embedding


class ContrastivePrototypeMatching(nn.Module):
    def __init__(self, feature_dim, candidate_count=3, hidden_dim=32, temperature=0.1):
        super().__init__()
        if candidate_count < 2:
            raise ValueError("Need at least two candidate classes")
        self.candidate_count = int(candidate_count)
        self.temperature = float(temperature)
        self.project = nn.Linear(feature_dim, hidden_dim, bias=False)
        self.comparator = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim),
                                        nn.GELU(), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.comparator[-1].weight)
        nn.init.zeros_(self.comparator[-1].bias)

    def candidates(self, logits, labels=None, labeled=None):
        with torch.no_grad():
            probs = (logits.float().detach() / self.temperature).softmax(-1)
            k = min(self.candidate_count, logits.shape[-1])
            ids = probs.topk(k, dim=-1).indices
            if labels is not None:
                if labeled is None:
                    raise ValueError("An explicit original-label mask is required")
                for i in torch.where(labeled)[0].tolist():
                    if not (ids[i] == labels[i]).any():
                        ids[i, -1] = labels[i]
            return ids, probs

    def pair_weights(self, bank, ids):
        k = ids.shape[-1]
        pair_index = torch.tensor(list(itertools.combinations(range(k), 2)),
                                  device=ids.device, dtype=torch.long)
        # No gradient into the EMA bank; comparator learns a shared rule.
        proto = F.normalize(bank.prototypes.float().detach().clone(), dim=-1)[ids]
        embedded = self.project(proto)
        left, right = embedded[:, pair_index[:, 0]], embedded[:, pair_index[:, 1]]
        # Symmetric inputs imply w(A,B) == w(B,A), preventing order shortcuts.
        pair_features = torch.cat((left + right, (left - right).abs()), dim=-1)
        raw = self.comparator(pair_features).squeeze(-1)
        gates = bank.gates().float()[ids]
        gate_left, gate_right = gates[:, pair_index[:, 0]], gates[:, pair_index[:, 1]]
        prior = (gate_left * gate_right).clamp_min(1e-8).sqrt()
        weights = (raw + prior.clamp_min(1e-8).log()).softmax(-1)
        return pair_index, weights, proto

    def comparison(self, parts, bank, ids):
        index, weights, proto = self.pair_weights(bank, ids)
        similarity = torch.einsum("bmd,bkmd->bkm", F.normalize(parts.float(), dim=-1), proto)
        delta = similarity[:, index[:, 0]] - similarity[:, index[:, 1]]
        margin = (weights * delta).sum(-1) / self.temperature
        return margin, index, weights

    def training_terms(self, parts, global_logits, bank, batch):
        b = int(batch.sample_ids.numel())
        if parts.shape[0] != 2 * b:
            raise ValueError("Matching pilot requires exactly two existing views")
        z0, z1 = parts.chunk(2)
        l0, l1 = global_logits.chunk(2)
        original = original_mask(batch, parts.device)
        y = torch.as_tensor(batch.known_targets, device=parts.device).long()
        # Fix the candidate set across the existing views.
        ids, _ = self.candidates(0.5 * (l0.detach() + l1.detach()), y, original)
        margin0, index, weights = self.comparison(z0, bank, ids)
        margin1, _, _ = self.comparison(z1, bank, ids)
        with torch.no_grad():
            q0 = (l0.float().detach() / self.temperature).softmax(-1).gather(1, ids)
            q1 = (l1.float().detach() / self.temperature).softmax(-1).gather(1, ids)
            ca, cb = ids[:, index[:, 0]], ids[:, index[:, 1]]
            target0 = q1[:, index[:, 0]] / (q1[:, index[:, 0]] + q1[:, index[:, 1]]).clamp_min(1e-8)
            target1 = q0[:, index[:, 0]] / (q0[:, index[:, 0]] + q0[:, index[:, 1]]).clamp_min(1e-8)
            importance = 0.5 * (q0[:, index[:, 0]] + q0[:, index[:, 1]]
                                + q1[:, index[:, 0]] + q1[:, index[:, 1]])
            if original.any():
                includes_truth = (ca == y[:, None]) | (cb == y[:, None])
                truth = (ca == y[:, None]).float()
                target0[original] = truth[original]
                target1[original] = truth[original]
                # Do not force arbitrary ordering of two negative classes.
                importance[original] = includes_truth[original].float()
        loss0 = F.binary_cross_entropy_with_logits(margin0, target0, reduction="none")
        loss1 = F.binary_cross_entropy_with_logits(margin1, target1, reduction="none")
        per_sample = ((loss0 + loss1) * importance).sum(-1)
        per_sample = per_sample / importance.sum(-1).clamp_min(1e-6)
        return {"loss": 0.5 * per_sample.mean(), "weights": weights.detach(),
                "candidates": ids.detach(), "margin": margin0.detach()}

    def features(self, global_features, parts, global_logits, bank):
        # This path cannot accept labels: use it for KMeans feature extraction.
        ids, probs = self.candidates(global_logits)
        _, index, weights = self.comparison(parts, bank, ids)
        candidate_mass = probs.gather(1, ids)
        mass = candidate_mass[:, index[:, 0]] + candidate_mass[:, index[:, 1]]
        slot_weights = (weights * mass[..., None]).sum(1)
        slot_weights = slot_weights / mass.sum(-1, keepdim=True).clamp_min(1e-6)
        return normalized_embedding(global_features, parts, slot_weights)
