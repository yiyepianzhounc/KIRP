

import math
import random
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .construction import KnowledgeGraph



# Graph Attention Network (GAT) Encoder



class GATLayer(nn.Module):
    

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4,
                 dropout: float = 0.2, concat: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.concat = concat
        self.dropout = dropout

        self.W = nn.Parameter(torch.Tensor(heads, in_dim, out_dim))
        self.a = nn.Parameter(torch.Tensor(heads, 2 * out_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a.view(self.heads, -1))

    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        
        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Wh: (heads, N, out_dim)
        Wh = torch.einsum("nd,hdi->hni", x, self.W)
        Wh_src = Wh[:, src, :]   # (heads, E, out_dim)
        Wh_dst = Wh[:, dst, :]

        # attention coefficients θ_j^{(l)}  (see Eq. 1)
        a_input = torch.cat([Wh_src, Wh_dst], dim=-1)   # (heads, E, 2*out)
        e = self.leaky_relu((a_input * self.a.unsqueeze(1)).sum(dim=-1))
        # e: (heads, E)

        # softmax over neighbours per head
        attn = torch.full((self.heads, N, N), float("-inf"),
                          device=x.device)
        attn[:, src, dst] = e
        # Mask: set nodes with no outgoing edges to uniform attn
        # to avoid NaN from softmax over all -inf rows
        mask = (attn == float("-inf")).all(dim=-1, keepdim=True)  # (heads, N, 1)
        attn = attn.masked_fill(mask, 0.0)
        attn = F.softmax(attn, dim=-1)   # (heads, N, N)
        attn = self.drop(attn)

        # aggregate
        h_out = torch.einsum("hnm,hmd->hnd", attn, Wh)  # (heads, N, out)

        if self.concat:
            h_out = h_out.transpose(0, 1).contiguous().view(N, -1)
        else:
            h_out = h_out.mean(dim=0)
        return F.elu(h_out)   # ELU activation (see Eq. 1)


class GATEncoder(nn.Module):
    

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            concat = (i < num_layers - 1)
            self.layers.append(
                GATLayer(dims[i], dims[i + 1] // heads if concat
                         else dims[i + 1], heads, dropout, concat)
            )

    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index)
        return x



# DistMult Decoder
# s(v_p, r, v_q) = sigmoid( h_v^T  W_r  h_q )
# W_r is a diagonal matrix → stored as a vector


class DistMultDecoder(nn.Module):
    

    def __init__(self, num_relations: int, embed_dim: int):
        super().__init__()
        self.relations = nn.Embedding(num_relations, embed_dim)

    def forward(self, h: torch.Tensor, r: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        
        r_vec = self.relations(r)          # (B, embed_dim)
        score = (h * r_vec * t).sum(dim=-1)  # h^T diag(r) t
        return torch.sigmoid(score)



# EdgeLoss  (§4.2)
# L_G' = -1/(2|E'|) Σ [y·log(s) + (1-y)·log(1-s)]


class EdgeLoss(nn.Module):
    

    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, pos_scores: torch.Tensor,
                neg_scores: torch.Tensor) -> torch.Tensor:
        pos_labels = torch.ones_like(pos_scores)
        neg_labels = torch.zeros_like(neg_scores)
        all_scores = torch.cat([pos_scores, neg_scores], dim=0)
        all_labels = torch.cat([pos_labels, neg_labels], dim=0)
        return self.bce(all_scores, all_labels)


class RelationClassifier(nn.Module):
    

    def __init__(self, feature_dim: int, num_relations: int,
                 hidden_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_relations = num_relations
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_relations),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        
        return self.net(features)

    @torch.no_grad()
    def predict(self, features: torch.Tensor,
                relation_names: List[str]) -> List[str]:
        
        logits = self.forward(features)
        idx = logits.argmax(dim=-1).tolist()
        return [relation_names[i] for i in idx]






class GraphAutoencoder(nn.Module):
    

    def __init__(self, num_entities: int, num_relations: int,
                 feat_dim: int = 256, hidden_dim: int = 256,
                 out_dim: int = 128, heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.entity_emb = nn.Embedding(num_entities, feat_dim)
        self.encoder = GATEncoder(feat_dim, hidden_dim, out_dim,
                                  heads, num_layers, dropout)
        self.decoder = DistMultDecoder(num_relations, out_dim)
        self.edge_loss = EdgeLoss()
        self.out_dim = out_dim

    def encode(self, edge_index: torch.Tensor,
               num_nodes: Optional[int] = None) -> torch.Tensor:
        
        if num_nodes is None:
            num_nodes = int(edge_index.max()) + 1
        x = self.entity_emb.weight[:num_nodes]
        return self.encoder(x, edge_index)

    def forward(self, edge_index: torch.Tensor,
                pos_triples: torch.Tensor,
                neg_triples: torch.Tensor,
                num_nodes: Optional[int] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        h_x = self.encode(edge_index, num_nodes)
        # pos triples (head, rel, tail) → (E, 3)
        pos_h = h_x[pos_triples[:, 0]]
        pos_t = h_x[pos_triples[:, 2]]
        pos_r = pos_triples[:, 1]
        pos_scores = self.decoder(pos_h, pos_r, pos_t)
        # neg triples
        neg_h = h_x[neg_triples[:, 0]]
        neg_t = h_x[neg_triples[:, 2]]
        neg_r = neg_triples[:, 1]
        neg_scores = self.decoder(neg_h, neg_r, neg_t)
        loss = self.edge_loss(pos_scores, neg_scores)
        return h_x, loss



# Negative sampling helper


def sample_negative_triples(kg: KnowledgeGraph,
                            pos_triples: List[Tuple[int, int, int]],
                            num_neg: int) -> List[Tuple[int, int, int]]:
    
    negs = []
    num_entities = kg.num_entities
    for _ in range(num_neg):
        h, r, t = pos_triples[_ % len(pos_triples)]
        if torch.rand(1).item() < 0.5:
            h = torch.randint(0, num_entities, (1,)).item()
        else:
            t = torch.randint(0, num_entities, (1,)).item()
        negs.append((h, r, t))
    return negs



# Entity Reorganization & Augmentation  (§4.2)


class EntityReorganizer:
    

    def __init__(self, kg: KnowledgeGraph, llm_client=None):
        self.kg = kg
        self.llm = llm_client

    def extract_key_entities(self, text: str) -> List[str]:
        
        if self.llm is not None:
            return self._extract_via_llm(text)
        return self._extract_heuristic(text)

    def _extract_via_llm(self, text: str) -> List[str]:
        prompt = (
            "Extract key noun entities from the following text that "
            "could influence stance judgment. Exclude verbs indicating "
            "actions like 'support' or 'oppose'. Return only a "
            "JSON list of entity strings.\n\n"
            f"Text: {text}\n\nEntities:"
        )
        try:
            response = self.llm(prompt)
        except Exception:
            return []
        return self._parse_entity_list(response, text)

    @staticmethod
    def _parse_entity_list(response: str, text: str) -> List[str]:
        
        import json as _json

        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rstrip("`").strip()
        try:
            data = _json.loads(cleaned)
        except Exception:
            start = cleaned.find("[")
            end = cleaned.rfind("]")
            if start == -1 or end <= start:
                return []
            try:
                data = _json.loads(cleaned[start:end + 1])
            except Exception:
                return []
        if not isinstance(data, list):
            return []
        text_low = text.lower()
        entities: List[str] = []
        for item in data:
            if not isinstance(item, str):
                continue
            item = item.strip()
            if item and item.lower() in text_low and item not in entities:
                entities.append(item)
        return entities

    def _extract_heuristic(self, text: str) -> List[str]:
        
        entities = []
        text_lower = text.lower()
        # Check all KG entities to find those appearing in the text
        for ent in self.kg.entity2idx:
            if len(ent) >= 3 and ent in text_lower:
                entities.append(ent)
        # deduplicate, keeping longest matches
        entities = sorted(set(entities), key=len, reverse=True)
        # remove substrings of longer matches
        filtered = []
        for e in entities:
            if not any(e != f and e in f for f in filtered):
                filtered.append(e)
        return filtered[:10]

    def reorganize(self, text: str, target: str,
                   strategy: str = "equivalent"
                   ) -> List[Tuple[str, str]]:
        
        if strategy not in ("equivalent", "random"):
            raise ValueError(
                f"Unknown reorg strategy: {strategy!r}")

        key_entities = self.extract_key_entities(text)
        augmented_pairs: List[Tuple[str, str]] = [(text, target)]

        for ent in key_entities:
            equivalents = self.kg.find_equivalent_entities(ent.lower())
            n_subs = min(5, len(equivalents))
            if strategy == "equivalent":
                replacements = equivalents[:n_subs]
            else:
                replacements = self._sample_random_entities(ent, n_subs)
            for rep in replacements:
                new_text = text.replace(ent, rep)
                if new_text != text:
                    augmented_pairs.append((new_text, target))

        return augmented_pairs

    def _sample_random_entities(self, entity: str,
                                n: int) -> List[str]:
        
        candidates = [e for e in self.kg.entity2idx if e != entity]
        if not candidates or n <= 0:
            return []
        return random.sample(candidates, min(n, len(candidates)))
