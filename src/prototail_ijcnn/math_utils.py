"""Shared helpers for the two experimental branches."""
import torch
import torch.nn.functional as F


def original_mask(batch, device):
    value = batch.original_labeled_mask
    if value is None:
        value = batch.labeled_mask
    return torch.as_tensor(value, device=device).bool()


def weighted_part_logits(parts, prototypes, gates, quality=None):
    similarity = torch.einsum("bmd,cmd->bcm", F.normalize(parts.float(), dim=-1),
                              F.normalize(prototypes.float().detach().clone(), dim=-1))
    weights = gates.float()[None, :, :]
    if quality is not None:
        weights = weights * quality.float()[:, None, :]
    return (similarity * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)


def normalized_embedding(global_features, parts, weights):
    pooled = (parts.float() * weights.float()[..., None]).sum(1)
    pooled = pooled / weights.float().sum(-1, keepdim=True).clamp_min(1e-6)
    return F.normalize(torch.cat((F.normalize(global_features.float(), dim=-1),
                                  F.normalize(pooled, dim=-1)), dim=-1), dim=-1)


@torch.no_grad()
def soft_slot_ema(bank, parts, assignments, quality, momentum=0.99, reference_mass=1.0):
    """Soft class-slot updates with mass-dependent step; never reads GT labels."""
    z = F.normalize(parts.float(), dim=-1)
    q = assignments.float().detach()
    r = quality.float().detach()
    if q.shape[0] != z.shape[0] or r.shape != z.shape[:2]:
        raise ValueError("Inconsistent sample/slot dimensions")
    if not (0.0 <= momentum < 1.0) or reference_mass <= 0:
        raise ValueError("Invalid EMA configuration")
    if not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError("Invalid assignments")
    weight = q[:, :, None] * r[:, None, :]
    mass = weight.sum(0)
    centroid = torch.einsum("bcm,bmd->cmd", weight, z) / mass[..., None].clamp_min(1e-8)
    old = bank.prototypes.float()
    eta = (1.0 - momentum) * mass / (mass + reference_mass)
    valid = (mass > 1e-8) & (centroid.norm(dim=-1) > 1e-8)
    eta = torch.where(valid, eta, torch.zeros_like(eta))
    updated = F.normalize((1.0 - eta[..., None]) * old + eta[..., None] * centroid, dim=-1)
    updated = torch.where(valid[..., None], updated, old)
    bank.prototypes.copy_(updated.to(bank.prototypes.dtype))
    return {"mass": mass, "step": eta, "updated": valid}
