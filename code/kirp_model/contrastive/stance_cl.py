"""
Stance-Aware Contrastive Learning  (§4.4, second half)

Loss function:
  L_s = -1/N_b  Σ_{h_i∈B}  c^s(h_i)

  c^s(h_i) = log( Σ_{j≠i} 1_{y^i=y^j} exp( f(h_i,h_j)/τ_s )
                / Σ_{j≠i} exp( f(h_i,h_j)/τ_s ) )

  f(h_i, h_j) = h_i^T h_j / (||h_i|| ||h_j||)   (cosine similarity)

Goal: pull same-stance samples closer, push different-stance apart.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StanceContrastiveLoss(nn.Module):
    """
    Stance-aware supervised contrastive loss.

    Only samples with the SAME stance label count as positive pairs.
    This is stricter than SimCLR (which uses augmentations of the
    same instance as positives) — here positives must share the
    same stance category.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (N, D)  L2-normalised hidden vectors from BERT
            labels:   (N,)    stance labels {0,1,2,3}
        Returns:
            scalar loss
        """
        N = features.size(0)
        device = features.device

        # Cosine similarity matrix  f(h_i, h_j)
        sim = torch.matmul(features, features.T)  # (N, N)
        sim = sim / self.temperature

        # Mask: same-label pairs  (excluding self)
        labels = labels.contiguous().view(-1, 1)          # (N, 1)
        pos_mask = torch.eq(labels, labels.T).float()     # (N, N)
        pos_mask = pos_mask - torch.eye(N, device=device)   # exclude diagonal

        # Numerical stability: subtract max per row
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # exp
        exp_sim = torch.exp(sim)

        # Numerator: Σ_{j∈same-stance} exp(f/τ)
        num = (exp_sim * pos_mask).sum(dim=1)  # (N,)

        # Denominator: Σ_{j≠i} exp(f/τ)  (all pairs except self)
        denom_mask = 1.0 - torch.eye(N, device=device)
        den = (exp_sim * denom_mask).sum(dim=1)  # (N,)

        # c^s(h_i) = log(num / den)
        loss_per_sample = -torch.log(num / (den + 1e-8) + 1e-8)

        # Handle samples with zero positive pairs
        has_pos = pos_mask.sum(dim=1) > 0
        loss = loss_per_sample[has_pos].mean()

        return loss


class StanceProjectionHead(nn.Module):
    """
    Optional projection head g(·) for contrastive learning:
        z = W2 · ReLU(W1 · h)
    Projects BERT's [CLS] vector to a lower-dimensional space
    where contrastive loss is applied.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, dim=-1)   # L2-normalise for cosine sim
