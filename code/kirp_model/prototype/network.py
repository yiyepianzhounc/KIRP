

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F



# Single 2-way Prototypical Network Layer


class ProtoNetLayer(nn.Module):
    

    def __init__(self, distance_metric: str = "euclidean"):
        super().__init__()
        self.distance = distance_metric

    def forward(self,
                support_features: torch.Tensor,    # (K*2, D)
                support_labels: torch.Tensor,      # (K*2,)  {0,1}
                query_features: torch.Tensor,      # (Q*2, D)
                query_labels: torch.Tensor,        # (Q*2,)  {0,1}
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        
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



# Three-Layer Iterative Prototype Network  (§4.5)


class IterativeProtoNetwork(nn.Module):
    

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
        
        # --- Layer 1: FAN/I (relevant=0 vs Irrelevant=1) ---
        # Map labels: {F,A,N}→0, {I}→1
        l1_labels = (labels == 3).long()  # 1 if Irrelevant, else 0
        if len(torch.unique(l1_labels)) < 2:
            loss1, acc1 = self._zero_episode(features)
        else:
            episode = sample_episode(
                features, l1_labels, self.n_way, self.k_shot, self.n_query)
            if episode is None:
                loss1, acc1 = self._zero_episode(features)
            else:
                s1_feat, s1_lab, q1_feat, q1_lab = episode
                loss1, acc1 = self.layer_fan_i(
                    s1_feat, s1_lab, q1_feat, q1_lab)

        # --- Layer 2: FA/N (polarised=0 vs Neutral=1) ---
        # Use only F/A/N (non-Irrelevant) samples
        fan_mask = (labels != 3)
        fan_feat = features[fan_mask]
        fan_labs = labels[fan_mask]
        l2_labels = (fan_labs == 2).long()   # 1 if Neutral, else 0
        if len(torch.unique(l2_labels)) < 2:
            loss2, acc2 = self._zero_episode(features)
        else:
            episode = sample_episode(
                fan_feat, l2_labels, self.n_way, self.k_shot, self.n_query)
            if episode is None:
                loss2, acc2 = self._zero_episode(features)
            else:
                s2_feat, s2_lab, q2_feat, q2_lab = episode
                loss2, acc2 = self.layer_fa_n(
                    s2_feat, s2_lab, q2_feat, q2_lab)

        # --- Layer 3: F/A (Favor=0 vs Against=1) ---
        fa_mask = (labels != 3) & (labels != 2)  # only Favor/Against
        fa_feat = features[fa_mask]
        fa_labs = labels[fa_mask]
        l3_labels = (fa_labs == 1).long()   # 1 if Against, 0 if Favor
        if len(torch.unique(l3_labels)) < 2:
            loss3, acc3 = self._zero_episode(features)
        else:
            episode = sample_episode(
                fa_feat, l3_labels, self.n_way, self.k_shot, self.n_query)
            if episode is None:
                loss3, acc3 = self._zero_episode(features)
            else:
                s3_feat, s3_lab, q3_feat, q3_lab = episode
                loss3, acc3 = self.layer_f_a(
                    s3_feat, s3_lab, q3_feat, q3_lab)

        total_loss = loss1 + loss2 + loss3
        total_acc = (acc1 + acc2 + acc3) / 3.0
        return total_loss, total_acc

    def classify(self,
                 features: torch.Tensor,
                 support_features: torch.Tensor,
                 support_labels: torch.Tensor) -> torch.Tensor:
        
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

    
    # Episode helpers
    

    def _zero_episode(self, features: torch.Tensor):
        
        zero = torch.tensor(0.0, device=features.device,
                            requires_grad=True)
        return zero, torch.tensor(0.0, device=features.device)



# Episodic batch sampler


def sample_episode(features: torch.Tensor, labels: torch.Tensor,
                   n_way: int = 2, k_shot: int = 5,
                   n_query: int = 15
                   ) -> Optional[Tuple[torch.Tensor, torch.Tensor,
                                       torch.Tensor, torch.Tensor]]:
    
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
            # insufficient samples for a disjoint episode: let the
            # caller use the zero-episode fallback instead of sampling
            # with replacement (which would break S ∩ Q = ∅)
            return None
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
