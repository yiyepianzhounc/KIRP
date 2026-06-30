"""
Iterative Prototype Network Classification  (§4.5)

Three 2-way K-shot prototypical networks for four-class stance detection
via iterative binary classification:

  Layer 1 — FAN/I:  Topic-related?    Yes→continue   No→Irrelevant
  Layer 2 — FA/N:   Has stance polarity?  Yes→continue   No→Neutral
  Layer 3 — F/A:    Favor or Against?

Each layer trained episodically:
  - Support set S, Query set Q  (S ∩ Q = ∅)
  - Prototype:  P_c = 1/N_c  Σ_{x∈S_c}  f(x)
  - Prediction:  ŷ = arg min_c  d( f(x), P_c )
  - Loss:        L = -Σ y_c log( softmax(-d(f(x), P_c)) )
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════
# Single 2-way Prototypical Network Layer
# ═══════════════════════════════════════════════════════════════

class ProtoNetLayer(nn.Module):
    """
    One 2-way K-shot prototypical network.
    Trained episodically on support/query splits.
    """

    def __init__(self, distance_metric: str = "euclidean"):
        super().__init__()
        self.distance = distance_metric

    def forward(self,
                support_features: torch.Tensor,    # (K*2, D)
                support_labels: torch.Tensor,      # (K*2,)  {0,1}
                query_features: torch.Tensor,      # (Q*2, D)
                query_labels: torch.Tensor,        # (Q*2,)  {0,1}
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One episode of prototypical learning.

        Returns:
            loss:      scalar episode loss
            accuracy:  scalar accuracy on query set
        """
        # Compute prototypes  P_c = mean of support features per class
        unique_classes = torch.unique(support_labels)
        prototypes: dict = {}
        for c in unique_classes:
            c = c.item()
            mask = (support_labels == c)
            prototypes[c] = support_features[mask].mean(dim=0)  # (D,)

        # Prototype tensor (2, D)
        proto_tensor = torch.stack([
            prototypes[unique_classes[0].item()],
            prototypes[unique_classes[1].item()],
        ], dim=0)

        # Distances from each query to each prototype
        dists = self._compute_distance(query_features, proto_tensor)  # (Q_all, 2)

        # Predict: arg min distance → class index
        # softmax(-d(f(x), P_c)) for each class
        logits = -dists   # higher = closer
        preds = logits.argmax(dim=-1)   # (Q_all,)

        # Map from prototype class order to {0,1} indices
        class_map = {unique_classes[0].item(): 0,
                     unique_classes[1].item(): 1}
        mapped_preds = torch.tensor([class_map[p.item()] for p in preds],
                                    device=preds.device)

        # Loss: L = -Σ y_c log( softmax(-d(f(x), P_c)) )
        log_probs = F.log_softmax(-dists, dim=-1)   # (Q_all, 2)
        # map query_labels to 0/1 for the two prototype classes
        mapped_labels = torch.tensor(
            [class_map[l.item()] for l in query_labels],
            device=query_labels.device)
        loss = F.nll_loss(log_probs, mapped_labels)

        # Accuracy
        acc = (mapped_preds == mapped_labels).float().mean()
        return loss, acc

    def predict(self,
                support_features: torch.Tensor,   # (K*2, D)
                support_labels: torch.Tensor,     # (K*2,)
                query_features: torch.Tensor,     # (*, D)
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference-only: classify query points, return class indices
        and confidence scores.
        """
        unique_classes = torch.unique(support_labels)
        prototypes = {}
        for c in unique_classes:
            c_i = c.item()
            mask = (support_labels == c_i)
            prototypes[c_i] = support_features[mask].mean(dim=0)

        proto_tensor = torch.stack(
            [prototypes[unique_classes[0].item()],
             prototypes[unique_classes[1].item()]], dim=0)

        dists = self._compute_distance(query_features, proto_tensor)
        logits = -dists
        probs = F.softmax(-dists, dim=-1)   # confidence
        preds = logits.argmax(dim=-1)

        class_map = {unique_classes[0].item(): 0,
                     unique_classes[1].item(): 1}
        mapped_preds = torch.tensor([class_map[p.item()] for p in preds],
                                    device=preds.device)
        return mapped_preds, probs

    def _compute_distance(self, x: torch.Tensor,
                          proto: torch.Tensor) -> torch.Tensor:
        """Compute pairwise distances between query points and prototypes."""
        if self.distance == "euclidean":
            # ||x - p||^2 = ||x||^2 + ||p||^2 - 2 x·p^T
            x2 = (x ** 2).sum(dim=1, keepdim=True)        # (Q, 1)
            p2 = (proto ** 2).sum(dim=1).unsqueeze(0)     # (1, 2)
            xp = torch.matmul(x, proto.T)                 # (Q, 2)
            return x2 + p2 - 2 * xp
        elif self.distance == "cosine":
            # 1 - cosine_similarity
            x_n = F.normalize(x, dim=-1)
            p_n = F.normalize(proto, dim=-1)
            return 1.0 - torch.matmul(x_n, p_n.T)
        else:
            raise ValueError(f"Unknown distance: {self.distance}")


# ═══════════════════════════════════════════════════════════════
# Three-Layer Iterative Prototype Network  (§4.5)
# ═══════════════════════════════════════════════════════════════

class IterativeProtoNetwork(nn.Module):
    """
    Three 2-way K-shot prototypical networks stacked for iterative
    four-class stance classification.

    Layer mapping:
        FAN/I  → class-0: FAN (relevant), class-1: Irrelevant
        FA/N   → class-0: FA (polarised),  class-1: Neutral
        F/A    → class-0: Favor,           class-1: Against
    """

    def __init__(self, n_way: int = 2, k_shot: int = 5,
                 n_query: int = 15, distance_metric: str = "euclidean"):
        super().__init__()
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query

        # Three proto-net layers
        self.layer_fan_i = ProtoNetLayer(distance_metric)   # relevant vs irrelevant
        self.layer_fa_n  = ProtoNetLayer(distance_metric)   # polarised vs neutral
        self.layer_f_a   = ProtoNetLayer(distance_metric)   # favor vs against

    def forward(self,
                features: torch.Tensor,        # (N, D)
                labels: torch.Tensor,          # (N,) {0:F,1:A,2:N,3:I}
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: create episodes for each layer,
        compute losses and accuracies.

        Returns:
            total_loss: summed loss across 3 layers
            total_acc:  averaged accuracy
        """
        # --- Layer 1: FAN/I (relevant=0 vs Irrelevant=1) ---
        # Map labels: {F,A,N}→0, {I}→1
        l1_labels = (labels == 3).long()  # 1 if Irrelevant, else 0
        l1_feat, l1_lab = self._sample_episode(features, l1_labels)
        loss1, acc1 = self.layer_fan_i(l1_feat, l1_lab, l1_feat, l1_lab)
        # (In training we'd use separate S/Q splits; simplified here)

        # --- Layer 2: FA/N (polarised=0 vs Neutral=1) ---
        # Use only F/A/N (non-Irrelevant) samples
        fan_mask = (labels != 3)
        fan_feat = features[fan_mask]
        fan_labs = labels[fan_mask]
        l2_labels = (fan_labs == 2).long()   # 1 if Neutral, else 0
        l2_feat, l2_lab = self._sample_episode(fan_feat, l2_labels)
        loss2, acc2 = self.layer_fa_n(l2_feat, l2_lab, l2_feat, l2_lab)

        # --- Layer 3: F/A (Favor=0 vs Against=1) ---
        fa_mask = (labels != 3) & (labels != 2)  # only Favor/Against
        fa_feat = features[fa_mask]
        fa_labs = labels[fa_mask]
        l3_labels = (fa_labs == 1).long()   # 1 if Against, 0 if Favor
        l3_feat, l3_lab = self._sample_episode(fa_feat, l3_labels)
        loss3, acc3 = self.layer_f_a(l3_feat, l3_lab, l3_feat, l3_lab)

        total_loss = loss1 + loss2 + loss3
        total_acc = (acc1 + acc2 + acc3) / 3.0
        return total_loss, total_acc

    def classify(self,
                 features: torch.Tensor,
                 support_features: torch.Tensor,
                 support_labels: torch.Tensor) -> torch.Tensor:
        """
        Iterative classification at inference time.

        Args:
            features: (N, D)  query features to classify
            support_features, support_labels: episodic support set
        Returns:
            pred_labels: (N,)  {0:F,1:A,2:N,3:I}
        """
        N = features.size(0)
        pred_labels = torch.full((N,), -1, dtype=torch.long,
                                 device=features.device)

        # --- Step 1: FAN/I ---
        # Split support: FAN (labels 0,1,2) vs I (label 3)
        sup_l1 = (support_labels == 3).long()
        q_preds, _ = self.layer_fan_i.predict(
            support_features, sup_l1, features)
        # q_preds: 0=FAN, 1=Irrelevant
        irr_mask = (q_preds == 1)
        pred_labels[irr_mask] = 3   # → Irrelevant

        # --- Step 2: FA/N (only on non-Irrelevant query points) ---
        rel_mask = ~irr_mask
        if rel_mask.sum() > 0:
            rel_features = features[rel_mask]
            # support: FA (labels 0,1) vs N (label 2)
            fan_mask_sup = (support_labels != 3)
            fa_sup_feat = support_features[fan_mask_sup]
            fa_sup_labs = support_labels[fan_mask_sup]
            sup_l2 = (fa_sup_labs == 2).long()   # 1=Neutral, 0=polarised

            q_preds2, _ = self.layer_fa_n.predict(
                fa_sup_feat, sup_l2, rel_features)
            neutral_mask_local = (q_preds2 == 1)
            neu_indices = rel_mask.nonzero(as_tuple=True)[0][neutral_mask_local]
            pred_labels[neu_indices] = 2   # → Neutral

            # --- Step 3: F/A (only on polarised query points) ---
            pol_mask_local = ~neutral_mask_local
            if pol_mask_local.sum() > 0:
                pol_indices = rel_mask.nonzero(
                    as_tuple=True)[0][pol_mask_local]
                pol_features = features[pol_indices]
                # support: F (label 0) vs A (label 1)
                fa_mask_sup = (support_labels != 3) & (support_labels != 2)
                f_sup_feat = support_features[fa_mask_sup]
                f_sup_labs = support_labels[fa_mask_sup]
                sup_l3 = (f_sup_labs == 1).long()  # 1=Against, 0=Favor

                q_preds3, _ = self.layer_f_a.predict(
                    f_sup_feat, sup_l3, pol_features)
                # q_preds3: 0=Favor, 1=Against
                against_local = (q_preds3 == 1)
                against_indices = pol_indices[against_local]
                favor_indices = pol_indices[~against_local]
                pred_labels[against_indices] = 1   # → Against
                pred_labels[favor_indices] = 0      # → Favor

        return pred_labels

    # ------------------------------------------------------------------
    # Episode sampling helper
    # ------------------------------------------------------------------

    def _sample_episode(self, features: torch.Tensor,
                        labels: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample one episode from features grouped by binary labels.
        Simplified: returns all available samples (actual episodic
        training would sample K-shot + Q-query per class).
        """
        return features, labels


# ═══════════════════════════════════════════════════════════════
# Episodic batch sampler
# ═══════════════════════════════════════════════════════════════

def sample_episode(features: torch.Tensor, labels: torch.Tensor,
                   n_way: int = 2, k_shot: int = 5,
                   n_query: int = 15
                   ) -> Tuple[torch.Tensor, torch.Tensor,
                              torch.Tensor, torch.Tensor]:
    """
    Sample a proper support/query episode from a pool of features.
    Returns: s_feat, s_lab, q_feat, q_lab
    """
    unique_classes = torch.unique(labels)
    chosen = unique_classes[torch.randperm(len(unique_classes))[:n_way]]

    s_feats, s_labs = [], []
    q_feats, q_labs = [], []
    for i, c in enumerate(chosen):
        c_mask = (labels == c)
        c_feat = features[c_mask]
        c_lab = labels[c_mask]
        n_avail = c_feat.size(0)
        n_needed = k_shot + n_query

        if n_avail < n_needed:
            # resample with replacement if needed
            idxs = torch.randint(0, n_avail, (n_needed,))
        else:
            idxs = torch.randperm(n_avail)[:n_needed]

        s_idxs = idxs[:k_shot]
        q_idxs = idxs[k_shot:k_shot + n_query]

        s_feats.append(c_feat[s_idxs])
        s_labs.append(torch.full_like(c_lab[s_idxs], i))
        q_feats.append(c_feat[q_idxs])
        q_labs.append(torch.full_like(c_lab[q_idxs], i))

    return (
        torch.cat(s_feats, dim=0), torch.cat(s_labs, dim=0),
        torch.cat(q_feats, dim=0), torch.cat(q_labs, dim=0),
    )
