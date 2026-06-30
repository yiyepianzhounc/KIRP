"""
KIRP Training Pipeline
Trains the full KIRP model end-to-end:
  1. KG autoencoder pre-training (EdgeLoss)
  2. CoT data augmentation (offline or cached)
  3. Joint training (KG + BERT + Contrastive + ProtoNet)
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import KIRPConfig
from kg import KnowledgeGraph, GraphAutoencoder, sample_negative_triples
from model import KIRP


# ═══════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════

class StanceDataset(Dataset):
    """Dataset for KIRP stance detection."""

    def __init__(self, texts: List[str], targets: List[str],
                 labels: List[int], topics: Optional[List[str]] = None):
        self.texts = texts
        self.targets = targets
        self.labels = labels
        self.topics = topics or [""] * len(texts)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int):
        return {
            "text": self.texts[idx],
            "target": self.targets[idx],
            "label": self.labels[idx],
            "topic": self.topics[idx],
        }

    @classmethod
    def from_json(cls, path: str) -> "StanceDataset":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            texts=[d["text"] for d in data],
            targets=[d["target"] for d in data],
            labels=[d["label"] for d in data],
            topics=[d.get("topic", "") for d in data],
        )


# ═══════════════════════════════════════════════════════════════
# Data collation (for batching variable-length texts)
# ═══════════════════════════════════════════════════════════════

def collate_batch(batch: List[Dict], bert_encoder) -> Dict:
    texts = [b["text"] for b in batch]
    targets = [b["target"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    topics = [b["topic"] for b in batch]
    return {"texts": texts, "targets": targets,
            "labels": labels, "topics": topics}


# ═══════════════════════════════════════════════════════════════
# KG Pre-training
# ═══════════════════════════════════════════════════════════════

def pretrain_kg(graph_ae: GraphAutoencoder,
                kg: KnowledgeGraph,
                subgraph_batches: List[torch.Tensor],
                epochs: int = 20, lr: float = 1e-3):
    """Pre-train graph autoencoder on EdgeLoss."""
    optimizer = AdamW(graph_ae.parameters(), lr=lr)
    graph_ae.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for edge_index in tqdm(subgraph_batches, desc=f"KG Epoch {epoch+1}"):
            num_nodes = int(edge_index.max()) + 1
            # Build pos/neg triples from edge_index
            pos_triples = torch.stack([
                edge_index[0], edge_index[1]
            ], dim=-1)
            # Add dummy relation for simplicity
            pos_triples = torch.cat([
                pos_triples,
                torch.zeros(pos_triples.size(0), 1, dtype=torch.long)
            ], dim=-1)
            num_pos = pos_triples.size(0)
            neg_triples_list = sample_negative_triples(
                kg, [(r[0].item(), 0, r[1].item()) for r in pos_triples],
                num_pos)
            neg_triples = torch.tensor(neg_triples_list)

            optimizer.zero_grad()
            _, loss = graph_ae(edge_index, pos_triples, neg_triples,
                               num_nodes)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  KG Epoch {epoch+1:3d}  |  EdgeLoss = {total_loss:.4f}")


# ═══════════════════════════════════════════════════════════════
# Full KIRP Training
# ═══════════════════════════════════════════════════════════════

def train_kirp(model: KIRP,
               train_dataset: StanceDataset,
               val_dataset: Optional[StanceDataset],
               kg: KnowledgeGraph,
               edge_index: torch.Tensor,
               pos_triples: torch.Tensor,
               neg_triples: torch.Tensor,
               num_nodes: int,
               cfg: KIRPConfig):
    """
    Joint training of KIRP.
    """
    device = torch.device(cfg.train.device if torch.cuda.is_available()
                          else "cpu")
    model = model.to(device)
    edge_index = edge_index.to(device)
    pos_triples = pos_triples.to(device)
    neg_triples = neg_triples.to(device)

    # Optimizer with per-component learning rates
    optimizer = AdamW([
        {"params": model.bert.parameters(),
         "lr": cfg.train.bert_lr},
        {"params": model.graph_ae.parameters(),
         "lr": cfg.train.kg_lr},
        {"params": model.proj_head.parameters(),
         "lr": cfg.train.learning_rate},
        {"params": model.graph_fusion.parameters(),
         "lr": cfg.train.learning_rate},
        {"params": model.proto_net.parameters(),
         "lr": cfg.train.proto_lr},
    ], weight_decay=cfg.train.weight_decay)

    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-7)
    scaler = GradScaler(enabled=cfg.train.use_amp)

    loader = DataLoader(train_dataset, batch_size=cfg.train.batch_size,
                        shuffle=True,
                        collate_fn=lambda b: collate_batch(b, model.bert))

    best_val_acc = 0.0
    patience_counter = 0

    model.train()
    for epoch in range(cfg.train.max_epochs):
        epoch_losses = {"loss_total": 0.0, "loss_kg": 0.0,
                        "loss_contrastive": 0.0, "loss_proto": 0.0}
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.train.max_epochs}")

        for step, batch in enumerate(pbar):
            optimizer.zero_grad()

            with autocast(enabled=cfg.train.use_amp):
                losses = model(
                    texts=batch["texts"],
                    targets=batch["targets"],
                    labels=batch["labels"].to(device),
                    edge_index=edge_index,
                    pos_triples=pos_triples,
                    neg_triples=neg_triples,
                    num_nodes=num_nodes,
                )

            scaler.scale(losses["loss_total"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_losses:
                epoch_losses[k] += losses.get(k, 0.0)

            pbar.set_postfix({
                "total": f"{losses['loss_total'].item():.4f}",
                "cl": f"{losses['loss_contrastive'].item():.4f}",
                "proto": f"{losses['loss_proto'].item():.4f}",
            })

        scheduler.step()

        # Validation
        if val_dataset is not None:
            val_acc = evaluate(model, val_dataset, edge_index,
                               pos_triples, neg_triples, num_nodes, cfg)
            print(f"  Val Acc = {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                save_checkpoint(model, optimizer, epoch, cfg)
            else:
                patience_counter += 1
                if patience_counter >= cfg.train.early_stop_patience:
                    print("Early stopping triggered.")
                    break

        # Logging
        avg = {k: v / len(loader) for k, v in epoch_losses.items()}
        print(f"  Epoch {epoch+1}  |  "
              f"Total={avg['loss_total']:.4f}  "
              f"KG={avg['loss_kg']:.4f}  "
              f"CL={avg['loss_contrastive']:.4f}  "
              f"Proto={avg['loss_proto']:.4f}")

    return model


# ═══════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model: KIRP, dataset: StanceDataset,
             edge_index: torch.Tensor, pos_triples: torch.Tensor,
             neg_triples: torch.Tensor, num_nodes: int,
             cfg: KIRPConfig) -> float:
    """Evaluate model accuracy on a dataset."""
    model.eval()
    device = next(model.parameters()).device
    edge_index = edge_index.to(device)
    pos_triples = pos_triples.to(device)
    neg_triples = neg_triples.to(device)

    correct = 0
    total = 0
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size,
                        collate_fn=lambda b: collate_batch(b, model.bert))

    for batch in loader:
        labels = batch["labels"].to(device)
        # Use a subset of the dataset as support (simplified)
        # In practice, support set is separated from query set
        losses = model(
            texts=batch["texts"],
            targets=batch["targets"],
            labels=labels,
            edge_index=edge_index,
            pos_triples=pos_triples,
            neg_triples=neg_triples,
            num_nodes=num_nodes,
        )
        # Simplified: use proto accuracy from forward
        if "proto_acc" in losses:
            correct += losses["proto_acc"].item() * labels.size(0)
            total += labels.size(0)

    model.train()
    return correct / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
# Checkpointing
# ═══════════════════════════════════════════════════════════════

def save_checkpoint(model: KIRP, optimizer, epoch: int, cfg: KIRPConfig):
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(cfg.checkpoint_dir, f"kirp_epoch{epoch+1}.pt")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
    }, path)
    print(f"  Checkpoint saved → {path}")


def load_checkpoint(path: str, model: KIRP, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["epoch"]


# ═══════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    cfg = KIRPConfig()

    # 1. Load / build knowledge graph
    print("Loading knowledge graph ...")
    kg = KnowledgeGraph.load(f"{cfg.data_dir}/kg.pkl") \
        if Path(f"{cfg.data_dir}/kg.pkl").exists() \
        else KnowledgeGraph()

    # 2. Load dataset
    print("Loading datasets ...")
    train_ds = StanceDataset.from_json(f"{cfg.data_dir}/train.json")
    val_ds = StanceDataset.from_json(f"{cfg.data_dir}/val.json")

    # 3. Create KIRP model
    print("Building KIRP model ...")
    model = KIRP(cfg, kg, llm_client=None)  # pass your LLM client here

    # 4. Build KG subgraph (simplified — using a dummy edge_index)
    edge_index = torch.randint(0, kg.num_entities, (2, 1000))
    pos_triples = torch.randint(0, kg.num_entities, (500, 3))
    pos_triples[:, 1] = 0   # dummy relation
    neg_triples = torch.randint(0, kg.num_entities, (500, 3))
    neg_triples[:, 1] = 0
    num_nodes = kg.num_entities

    # 5. Train
    print("Starting training ...")
    train_kirp(model, train_ds, val_ds, kg,
               edge_index, pos_triples, neg_triples, num_nodes, cfg)
