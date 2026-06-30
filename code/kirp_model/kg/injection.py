"""
Knowledge Graph Injection  (§4.2)
- GAT encoder: encode entities in subgraph G'
- DistMult decoder: score triples via low-dimensional embeddings
- EdgeLoss: binary cross-entropy over positive/negative triples
- Entity Reorganization: substitute equivalent entities to augment data
"""

import math
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .construction import KnowledgeGraph


# ═══════════════════════════════════════════════════════════════
# Graph Attention Network (GAT) Encoder
# h_i^{(l+1)} = ELU( Σ_{j∈N_i} θ_j^{(l)} W_j^{(l)} h_j^{(l)} )
# ═══════════════════════════════════════════════════════════════

class GATLayer(nn.Module):
    """Single GAT layer with multi-head attention."""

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
        """
        x:     (N, in_dim)    node features
        edge_index: (2, E)    source -> target
        returns (N, heads*out_dim) if concat else (N, out_dim)
        """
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
    """Multi-layer GAT encoder for knowledge subgraph entities."""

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


# ═══════════════════════════════════════════════════════════════
# DistMult Decoder
# s(v_p, r, v_q) = sigmoid( h_v^T  W_r  h_q )
# W_r is a diagonal matrix → stored as a vector
# ═══════════════════════════════════════════════════════════════

class DistMultDecoder(nn.Module):
    """DistMult scoring function: score = sigmoid(h^T * diag(r) * t)"""

    def __init__(self, num_relations: int, embed_dim: int):
        super().__init__()
        self.relations = nn.Embedding(num_relations, embed_dim)

    def forward(self, h: torch.Tensor, r: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """
        h, t: (B, embed_dim)  entity vectors
        r:    (B,)            relation indices
        returns (B,)  triple scores in (0, 1)
        """
        r_vec = self.relations(r)          # (B, embed_dim)
        score = (h * r_vec * t).sum(dim=-1)  # h^T diag(r) t
        return torch.sigmoid(score)


# ═══════════════════════════════════════════════════════════════
# EdgeLoss  (§4.2)
# L_G' = -1/(2|E'|) Σ [y·log(s) + (1-y)·log(1-s)]
# ═══════════════════════════════════════════════════════════════

class EdgeLoss(nn.Module):
    """Binary cross-entropy over positive and negative triples."""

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


# ═══════════════════════════════════════════════════════════════
# Graph Autoencoder = GAT encoder + DistMult decoder + EdgeLoss
# ═══════════════════════════════════════════════════════════════

class GraphAutoencoder(nn.Module):
    """
    Graph autoencoder for knowledge subgraph G'.
    Encoder: GAT  → entity vectors h_v
    Decoder: DistMult → triple scoring
    Loss: EdgeLoss (BCE over pos/neg triples)
    """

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
        """Encode subgraph entities → h_x = {h_1, ..., h_n}  (§4.2)"""
        if num_nodes is None:
            num_nodes = int(edge_index.max()) + 1
        x = self.entity_emb.weight[:num_nodes]
        return self.encoder(x, edge_index)

    def forward(self, edge_index: torch.Tensor,
                pos_triples: torch.Tensor,
                neg_triples: torch.Tensor,
                num_nodes: Optional[int] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            h_x: (N, out_dim)  entity representations
            loss: scalar        EdgeLoss
        """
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


# ═══════════════════════════════════════════════════════════════
# Negative sampling helper
# ═══════════════════════════════════════════════════════════════

def sample_negative_triples(kg: KnowledgeGraph,
                            pos_triples: List[Tuple[int, int, int]],
                            num_neg: int) -> List[Tuple[int, int, int]]:
    """Corrupt head or tail of positive triples to generate negatives."""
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


# ═══════════════════════════════════════════════════════════════
# Entity Reorganization & Augmentation  (§4.2)
# ═══════════════════════════════════════════════════════════════

class EntityReorganizer:
    """
    1. Extract key entities (nouns) from tweet text using LLM.
    2. For each key entity, find equivalent entities in subgraph G'.
    3. Substitute to generate augmented <text, target> pairs.
    """

    def __init__(self, kg: KnowledgeGraph, llm_client=None):
        self.kg = kg
        self.llm = llm_client

    def extract_key_entities(self, text: str) -> List[str]:
        """
        Extract key entities (nouns that influence stance judgment).
        Uses LLM if available, otherwise falls back to a heuristic.
        """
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
        # Placeholder — replace with actual LLM API call
        return []

    def _extract_heuristic(self, text: str) -> List[str]:
        """Fallback: match known KG entities appearing in the text."""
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

    def reorganize(self, text: str, target: str
                   ) -> List[Tuple[str, str]]:
        """
        Generate augmented <text, target> pairs by substituting
        key entities with their equivalents from the KG.

        Returns list of (augmented_text, target) pairs.
        """
        key_entities = self.extract_key_entities(text)
        augmented_pairs: List[Tuple[str, str]] = [(text, target)]

        for ent in key_entities:
            equivalents = self.kg.find_equivalent_entities(ent.lower())
            for eq in equivalents[:5]:   # limit per entity
                new_text = text.replace(ent, eq)
                if new_text != text:
                    augmented_pairs.append((new_text, target))

        return augmented_pairs
