"""
KIRP: Full Zero-Shot Stance Detection Model
Integrates:
  (1) External knowledge injection & entity reorganization augmentation
  (2) LLM-based Reflective CoT reasoning
  (3) Stance contrastive learning + Iterative prototype network classification
"""

from typing import Dict, Tuple, Optional, List
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import KIRPConfig
from kg import KnowledgeGraph, GraphAutoencoder, EntityReorganizer
from cot import ReflectiveCoT
from encoder import BERTEncoder
from contrastive import StanceContrastiveLoss, StanceProjectionHead
from prototype import IterativeProtoNetwork, sample_episode


class KIRP(nn.Module):
    """
    KIRP: Knowledge-Injected Reflective Prompting framework for
    zero-shot, tweet-level, four-class stance detection.
    """

    def __init__(self, cfg: KIRPConfig, kg: KnowledgeGraph,
                 llm_client=None):
        super().__init__()
        self.cfg = cfg

        # ---- External Knowledge Injection ----
        self.kg = kg
        self.graph_ae = GraphAutoencoder(
            num_entities=kg.num_entities,
            num_relations=kg.num_relations,
            feat_dim=cfg.kg.gat_hidden_dim,
            hidden_dim=cfg.kg.gat_hidden_dim,
            out_dim=cfg.kg.gat_out_dim,
            heads=cfg.kg.gat_heads,
            dropout=cfg.kg.gat_dropout,
        )
        self.reorganizer = EntityReorganizer(kg, llm_client)

        # ---- Reflective CoT Prompting ----
        self.cot_engine = ReflectiveCoT(
            llm_client=llm_client,
            model=cfg.cot.llm_model,
            temperature=cfg.cot.llm_temperature,
            max_tokens=cfg.cot.llm_max_tokens,
            num_explanations=cfg.cot.num_explanations,
            cache_dir=cfg.cot_cache_dir,
        )

        # ---- BERT Encoder ----
        self.bert = BERTEncoder(
            model_name=cfg.encoder.model_name,
            max_seq_length=cfg.encoder.max_seq_length,
            hidden_dropout_prob=cfg.encoder.hidden_dropout_prob,
        )

        # ---- Stance Contrastive Learning ----
        self.proj_head = StanceProjectionHead(
            input_dim=cfg.encoder.output_dim,
            hidden_dim=cfg.contrastive.proj_dim * 2,
            output_dim=cfg.contrastive.proj_dim,
        )
        self.contrastive_loss = StanceContrastiveLoss(
            temperature=cfg.contrastive.temperature,
        )

        # ---- Iterative Prototype Network ----
        self.proto_net = IterativeProtoNetwork(
            n_way=cfg.prototype.n_way,
            k_shot=cfg.prototype.k_shot,
            n_query=cfg.prototype.n_query,
            distance_metric=cfg.prototype.distance_metric,
        )

        # ---- Graph feature fusion ----
        self.graph_fusion = nn.Sequential(
            nn.Linear(cfg.kg.gat_out_dim + cfg.encoder.output_dim,
                      cfg.encoder.output_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    # ═══════════════════════════════════════════════════════════
    # Forward (training)
    # ═══════════════════════════════════════════════════════════

    def forward(self,
                texts: List[str],
                targets: List[str],
                labels: torch.Tensor,          # (B,)  {0,1,2,3}
                edge_index: torch.Tensor,      # (2, E)
                pos_triples: torch.Tensor,     # (E_pos, 3)
                neg_triples: torch.Tensor,     # (E_neg, 3)
                num_nodes: int,
                ) -> Dict[str, torch.Tensor]:
        """
        Full KIRP forward pass through all components.
        """
        B = labels.size(0)
        losses = {}

        # --- 1. KG Encoding + EdgeLoss ---
        h_kg, loss_kg = self.graph_ae(
            edge_index, pos_triples, neg_triples, num_nodes)
        losses["loss_kg"] = loss_kg

        # --- 2. Encode augmented data via BERT ---
        # Each <text, target> → BERT [CLS] → h_z
        h_bert_cls, _ = self._encode_text_batch(texts, targets)
        # h_bert_cls: (B, hidden_size)

        # --- 3. Fuse KG features with text features ---
        # Aggregate KG features to match text batch
        kg_agg = self._aggregate_kg_for_batch(texts, h_kg, edge_index)
        h_fused = self.graph_fusion(
            torch.cat([h_bert_cls, kg_agg], dim=-1))
        # h_fused: (B, hidden_size)

        # --- 4. Stance Contrastive Loss ---
        z = self.proj_head(h_fused)   # (B, proj_dim), L2-normalised
        loss_cl = self.contrastive_loss(z, labels)
        losses["loss_contrastive"] = loss_cl

        # --- 5. Prototype Network Loss ---
        loss_proto, acc_proto = self.proto_net(h_fused, labels)
        losses["loss_proto"] = loss_proto
        losses["proto_acc"] = acc_proto

        # --- Total Loss ---
        losses["loss_total"] = (
            loss_kg * 0.1 +
            loss_cl * 1.0 +
            loss_proto * 1.0
        )
        return losses

    # ═══════════════════════════════════════════════════════════
    # Inference (zero-shot)
    # ═══════════════════════════════════════════════════════════

    @torch.no_grad()
    def predict(self,
                texts: List[str],
                targets: List[str],
                support_texts: List[str],
                support_targets: List[str],
                support_labels: torch.Tensor,
                edge_index: torch.Tensor,
                pos_triples: torch.Tensor,
                neg_triples: torch.Tensor,
                num_nodes: int,
                ) -> torch.Tensor:
        """
        Zero-shot stance prediction for query <text,target> pairs.
        """
        # Encode support set
        h_sup, _ = self._encode_text_batch(support_texts, support_targets)
        sup_kg = self._aggregate_kg_for_batch(support_texts,
                                              self.graph_ae.encode(
                                                  edge_index, num_nodes),
                                              edge_index)
        h_sup_fused = self.graph_fusion(torch.cat([h_sup, sup_kg], dim=-1))

        # Encode queries
        h_q, _ = self._encode_text_batch(texts, targets)
        q_kg = self._aggregate_kg_for_batch(texts,
                                            self.graph_ae.encode(
                                                edge_index, num_nodes),
                                            edge_index)
        h_q_fused = self.graph_fusion(torch.cat([h_q, q_kg], dim=-1))

        # Iterative proto-net classification
        preds = self.proto_net.classify(h_q_fused, h_sup_fused,
                                        support_labels)
        return preds

    # ═══════════════════════════════════════════════════════════
    # CoT data augmentation
    # ═══════════════════════════════════════════════════════════

    def augment_via_cot(self, texts: List[str],
                        targets: List[str]) -> List[str]:
        """
        Generate Reflective CoT augmented data for each input pair.
        Returns concatenated [original | criteria | stance] strings.
        """
        augmented: List[str] = []
        for text, target in zip(texts, targets):
            aug = self.cot_engine.generate_augmented_data(text, target)
            augmented.extend(aug)
        return augmented

    # ═══════════════════════════════════════════════════════════
    # Entity Reorganization Augmentation
    # ═══════════════════════════════════════════════════════════

    def augment_via_entity_reorganization(self,
                                          texts: List[str],
                                          targets: List[str]
                                          ) -> List[Tuple[str, str]]:
        """Generate augmented <text, target> pairs via entity substitution."""
        augmented: List[Tuple[str, str]] = []
        for text, target in zip(texts, targets):
            pairs = self.reorganizer.reorganize(text, target)
            augmented.extend(pairs)
        return augmented

    # ═══════════════════════════════════════════════════════════
    # Internal helpers
    # ═══════════════════════════════════════════════════════════

    def _encode_text_batch(self, texts: List[str],
                           targets: List[str]
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode <text, target> pairs via BERT."""
        # Concatenate text + target with [SEP]
        inputs = [f"{t} [SEP] {tg}" for t, tg in zip(texts, targets)]
        encoded = self.bert.tokenize(inputs)
        device = next(self.bert.parameters()).device
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        h_cls, h_seq = self.bert(input_ids, attention_mask)
        return h_cls, h_seq

    def _aggregate_kg_for_batch(self, texts: List[str],
                                h_kg: torch.Tensor,
                                edge_index: torch.Tensor
                                ) -> torch.Tensor:
        """
        Aggregate KG entity vectors into per-text representations.
        Simplified: mean-pool all entity embeddings in the subgraph.
        A full implementation would map each text's entities to
        specific KG nodes and pool accordingly.
        """
        # Mean-pool across all entities in the subgraph
        kg_global = h_kg.mean(dim=0, keepdim=True)  # (1, kg_dim)
        B = len(texts)
        return kg_global.expand(B, -1)   # (B, kg_dim)
