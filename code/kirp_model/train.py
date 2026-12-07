

import copy
import math
import os
import json
import random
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
from kg import (KnowledgeGraph, GraphAutoencoder, EntityReorganizer,
                sample_negative_triples)
from model import KIRP
from splits import nested_loto_folds



# Dataset


class StanceDataset(Dataset):
    

    def __init__(self, texts: List[str], targets: List[str],
                 labels: List[int], topics: Optional[List[str]] = None,
                 raw_texts: Optional[List[str]] = None):
        self.texts = texts
        self.raw_texts = raw_texts if raw_texts is not None else texts
        self.targets = targets
        self.labels = labels
        self.topics = topics or [""] * len(texts)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int):
        return {
            "text": self.texts[idx],
            "raw_text": self.raw_texts[idx],
            "target": self.targets[idx],
            "label": self.labels[idx],
            "topic": self.topics[idx],
        }

    @classmethod
    def from_json(cls, path: str) -> "StanceDataset":
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # JSONL (one JSON object per line), as written by augment.py
            data = [json.loads(line) for line in raw.splitlines()
                    if line.strip()]
        texts: List[str] = []
        raw_texts: List[str] = []
        for d in data:
            raw = d["text"]
            if "raw_text" in d:
                # CoT-augmented row: the serialized sample is the
                # complete encoder input already
                texts.append(d["text"])
                raw_texts.append(d["raw_text"])
            else:
                texts.append(f"{raw} [SEP] {d['target']}")
                raw_texts.append(raw)
        return cls(
            texts=texts,
            raw_texts=raw_texts,
            targets=[d["target"] for d in data],
            labels=[d["label"] for d in data],
            topics=[d.get("topic", "") for d in data],
        )



# Data collation (for batching variable-length texts)


def collate_batch(batch: List[Dict], bert_encoder) -> Dict:
    texts = [b["text"] for b in batch]
    raw_texts = [b["raw_text"] for b in batch]
    targets = [b["target"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    topics = [b["topic"] for b in batch]
    return {"texts": texts, "raw_texts": raw_texts, "targets": targets,
            "labels": labels, "topics": topics}


class ClassBalancedBatchSampler(torch.utils.data.Sampler):
    

    def __init__(self, labels, batch_size, num_classes=4,
                 seed=None):
        self.labels = [int(y) for y in labels]
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.seed = seed
        self.num_batches = len(self.labels) // self.batch_size

    def __iter__(self):
        g = torch.Generator()
        if self.seed is not None:
            g.manual_seed(self.seed)
        by_class = [[] for _ in range(self.num_classes)]
        for i, y in enumerate(self.labels):
            by_class[y].append(i)
        for c in range(self.num_classes):
            if not by_class[c]:
                raise ValueError(
                    f"class {c} has no samples; balanced sampling "
                    "requires every class to be present")
            perm = torch.randperm(len(by_class[c]), generator=g).tolist()
            by_class[c] = [by_class[c][i] for i in perm]
        per_class = self.batch_size // self.num_classes
        cursor = [0] * self.num_classes
        for _ in range(self.num_batches):
            batch = []
            for c in range(self.num_classes):
                for _ in range(per_class):
                    idx = by_class[c][cursor[c]]
                    cursor[c] += 1
                    if cursor[c] >= len(by_class[c]):
                        # reshuffle and repeat the class (replacement
                        # continuation keeps every batch balanced)
                        perm = torch.randperm(
                            len(by_class[c]), generator=g).tolist()
                        by_class[c] = [by_class[c][i] for i in perm]
                        cursor[c] = 0
                    batch.append(idx)
            yield batch

    def __len__(self):
        return self.num_batches



# KG Pre-training


def pretrain_kg(graph_ae: GraphAutoencoder,
                kg: KnowledgeGraph,
                subgraph_batches: List[torch.Tensor],
                epochs: int = 20, lr: float = 1e-3):
    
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



# Full KIRP Training


def build_batch_subgraph(kg: KnowledgeGraph,
                         extractor: EntityReorganizer,
                         texts: List[str],
                         targets: List[str],
                         k_hop: int = 2,
                         max_entities: int = 500
                         ) -> Tuple[torch.Tensor, torch.Tensor,
                                    torch.Tensor, int]:
    
    seeds = set()
    for text in texts:
        seeds.update(extractor.extract_key_entities(text))
    for t in targets:
        if t in kg.entity2idx:
            seeds.add(t)
    sub = kg.extract_subgraph(sorted(seeds), k_hop=k_hop,
                              max_entities=max_entities)

    if sub.num_entities == 0:
        # empty guard: single-node graph
        return (torch.zeros((2, 1), dtype=torch.long),
                torch.zeros((1, 3), dtype=torch.long),
                torch.zeros((1, 3), dtype=torch.long), 1)

    edge_index = torch.tensor(
        [[sub.entity2idx[h], sub.entity2idx[t]] for h, r, t in sub.triples],
        dtype=torch.long).t().contiguous()
    pos_triples = torch.tensor(
        [[sub.entity2idx[h], sub.rel2idx[r], sub.entity2idx[t]]
         for h, r, t in sub.triples], dtype=torch.long)
    neg_triples = torch.tensor(
        sample_negative_triples(
            sub, [tuple(row.tolist()) for row in pos_triples],
            len(sub.triples)), dtype=torch.long)
    return edge_index, pos_triples, neg_triples, sub.num_entities


def train_kirp(model: KIRP,
               train_dataset: StanceDataset,
               val_dataset: Optional[StanceDataset],
               kg: KnowledgeGraph,
               cfg: KIRPConfig):
    
    device = torch.device(cfg.train.device if torch.cuda.is_available()
                          else "cpu")
    model = model.to(device)
    extractor = EntityReorganizer(kg, llm_client=None)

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

    min_batch = cfg.num_classes * (cfg.prototype.k_shot +
                                   cfg.prototype.n_query)
    if cfg.train.batch_size < min_batch:
        raise ValueError(
            f"batch_size must be >= {min_batch} "
            f"(num_classes x (k_shot + n_query)) so that every batch "
            f"contains enough samples per class for the episodic "
            f"prototype network; got {cfg.train.batch_size}")
    sampler = ClassBalancedBatchSampler(
        [d["label"] for d in train_dataset],
        batch_size=cfg.train.batch_size,
        num_classes=cfg.num_classes)
    loader = DataLoader(train_dataset, batch_sampler=sampler,
                        collate_fn=lambda b: collate_batch(b, model.bert))

    best_val_f1 = 0.0
    best_state = None
    patience_counter = 0

    model.train()
    for epoch in range(cfg.train.max_epochs):
        epoch_losses = {"loss_total": 0.0, "loss_kg": 0.0,
                        "loss_contrastive": 0.0, "loss_proto": 0.0}
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.train.max_epochs}")

        for step, batch in enumerate(pbar):
            optimizer.zero_grad()

            b_edge, b_pos, b_neg, b_num = build_batch_subgraph(
                kg, extractor, batch["raw_texts"], batch["targets"])
            b_edge = b_edge.to(device)
            b_pos = b_pos.to(device)
            b_neg = b_neg.to(device)

            with autocast(enabled=cfg.train.use_amp):
                losses = model(
                    texts=batch["texts"],
                    targets=batch["targets"],
                    labels=batch["labels"].to(device),
                    edge_index=b_edge,
                    pos_triples=b_pos,
                    neg_triples=b_neg,
                    num_nodes=b_num,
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

        
        if val_dataset is not None:
            val_f1 = evaluate(model, val_dataset, train_dataset, cfg)
            print(f"  Val Macro-F1 = {val_f1:.4f}")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = copy.deepcopy(model.state_dict())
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

    if best_state is not None:
        model.load_state_dict(best_state)
    return model



# Evaluation


def _build_support_set(dataset: StanceDataset,
                       k_shot: int) -> Tuple[List[str], List[str],
                                             List[str], torch.Tensor]:
    
    by_class = {0: [], 1: [], 2: [], 3: []}
    for i in range(len(dataset)):
        d = dataset[i]
        by_class[d["label"]].append(
            (d["text"], d["raw_text"], d["target"]))

    texts: List[str] = []
    raw_texts: List[str] = []
    targets: List[str] = []
    labels: List[int] = []
    for c in range(4):
        for (t, rt, tg) in by_class[c][:k_shot]:
            texts.append(t)
            raw_texts.append(rt)
            targets.append(tg)
            labels.append(c)
    return (texts, raw_texts, targets,
            torch.tensor(labels, dtype=torch.long))


def _betacf(a: float, b: float, x: float) -> float:
    
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1.0) < EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_ttest(a: List[float], b: List[float]) -> Tuple[float, float]:
    
    n = len(a)
    if n != len(b) or n < 2:
        raise ValueError("paired samples of equal length (>= 2) required")
    d = [ai - bi for ai, bi in zip(a, b)]
    mean_d = sum(d) / n
    var_d = sum((x - mean_d) ** 2 for x in d) / (n - 1)
    if var_d == 0.0:
        return 0.0, 1.0
    t = mean_d / math.sqrt(var_d / n)
    nu = n - 1
    x = nu / (nu + t * t)
    p = _betainc(nu / 2.0, 0.5, x)
    return t, p


def significance_report(name_a: str, scores_a: List[float],
                        name_b: str, scores_b: List[float],
                        alpha: float = 0.01) -> str:
    
    t, p = paired_ttest(scores_a, scores_b)
    verdict = "significant" if p < alpha else "not significant"
    return (f"{name_a} vs {name_b}: t={t:.3f}, "
            f"p={p:.4f} ({verdict} at alpha={alpha})")


def _macro_f1(preds: torch.Tensor, labels: torch.Tensor,
              num_classes: int = 4) -> float:
    
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().float()
        fp = ((preds == c) & (labels != c)).sum().float()
        fn = ((preds != c) & (labels == c)).sum().float()
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1s.append(2 * prec * rec / (prec + rec + 1e-8))
    return float(torch.stack(f1s).mean())


@torch.no_grad()
def evaluate(model: KIRP, dataset: StanceDataset,
             support_dataset: StanceDataset,
             cfg: KIRPConfig) -> float:
    
    model.eval()
    device = next(model.parameters()).device
    extractor = EntityReorganizer(model.kg, llm_client=None)

    (support_texts, support_raw_texts, support_targets,
     support_labels) = _build_support_set(support_dataset,
                                          cfg.prototype.k_shot)

    all_preds: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size,
                        collate_fn=lambda b: collate_batch(b, model.bert))

    for batch in loader:
        labels = batch["labels"].to(device)
        b_edge, b_pos, b_neg, b_num = build_batch_subgraph(
            model.kg, extractor,
            support_raw_texts + batch["raw_texts"],
            support_targets + batch["targets"])
        preds = model.predict(
            texts=batch["texts"],
            targets=batch["targets"],
            support_texts=support_texts,
            support_targets=support_targets,
            support_labels=support_labels.to(device),
            edge_index=b_edge.to(device),
            pos_triples=b_pos.to(device),
            neg_triples=b_neg.to(device),
            num_nodes=b_num,
        )
        all_preds.append(preds)
        all_labels.append(labels)

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    macro_f1 = _macro_f1(preds.cpu(), labels.cpu())
    model.train()
    return macro_f1



# Checkpointing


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



# Target-level nested leave-one-out (paper Sec. IV-A)


def _subset(dataset: StanceDataset, idx: List[int]) -> StanceDataset:
    
    return StanceDataset(
        texts=[dataset.texts[i] for i in idx],
        raw_texts=[dataset.raw_texts[i] for i in idx],
        targets=[dataset.targets[i] for i in idx],
        labels=[dataset.labels[i] for i in idx],
        topics=[dataset.topics[i] for i in idx],
    )


def _set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)


def run_nested_loto(full_dataset: StanceDataset,
                    kg: KnowledgeGraph,
                    cfg: KIRPConfig) -> Dict:
    
    folds = nested_loto_folds(full_dataset.topics)
    report: Dict = {}
    for fold in folds:
        test_topic = fold["test_topic"]
        test_ds = _subset(full_dataset, fold["inner"][0]["test_idx"])
        print(f"\n===== Test target: {test_topic} "
              f"({len(test_ds)} instances) =====")
        seed_f1s: List[float] = []
        for seed in cfg.train.seeds:
            _set_seed(seed)
            print(f"--- seed {seed} ---")
            best_val_f1 = -1.0
            best_model = None
            best_train_ds = None
            for inner in fold["inner"]:
                train_ds = _subset(full_dataset, inner["train_idx"])
                val_ds = _subset(full_dataset, inner["val_idx"])
                print(f"  [val target {inner['val_topic']}] "
                      f"train={len(train_ds)}, val={len(val_ds)}")
                model = KIRP(cfg, kg, llm_client=None)
                train_kirp(model, train_ds, val_ds, kg, cfg)
                val_f1 = evaluate(model, val_ds, train_ds, cfg)
                print(f"  val macro-F1 = {val_f1:.4f}")
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_model = model
                    best_train_ds = train_ds
            test_f1 = evaluate(best_model, test_ds, best_train_ds, cfg)
            print(f"  >>> test macro-F1 ({test_topic}) = {test_f1:.4f}")
            seed_f1s.append(test_f1)
        mean = sum(seed_f1s) / len(seed_f1s)
        std = (sum((f - mean) ** 2 for f in seed_f1s)
               / max(len(seed_f1s) - 1, 1)) ** 0.5
        report[test_topic] = {"f1s": seed_f1s, "mean": mean, "std": std}
    return report



# Entry point


if __name__ == "__main__":
    cfg = KIRPConfig()

    # 1. Load / build knowledge graph
    print("Loading knowledge graph ...")
    kg = KnowledgeGraph.load(f"{cfg.data_dir}/kg.pkl") \
        if Path(f"{cfg.data_dir}/kg.pkl").exists() \
        else KnowledgeGraph()

    
    #    otherwise merge the released train/val/test files.
    data_dir = Path(cfg.data_dir)
    full_path = data_dir / "full.json"
    if full_path.exists():
        full_ds = StanceDataset.from_json(str(full_path))
    else:
        parts: List[StanceDataset] = []
        for name in ("train.json", "val.json", "test.json"):
            p = data_dir / name
            if p.exists():
                parts.append(StanceDataset.from_json(str(p)))
        full_ds = StanceDataset(
            texts=[t for d in parts for t in d.texts],
            targets=[t for d in parts for t in d.targets],
            labels=[l for d in parts for l in d.labels],
            topics=[t for d in parts for t in d.topics],
        )
    print(f"Full dataset: {len(full_ds)} instances, "
          f"targets = {sorted(set(full_ds.topics))}")

    
    
    print("Starting nested leave-one-out evaluation ...")
    report = run_nested_loto(full_ds, kg, cfg)
    print("\n===== Final report (macro F1, mean±std over seeds) =====")
    all_means = []
    for topic, r in sorted(report.items()):
        print(f"  {topic}: {r['mean']:.4f} ± {r['std']:.4f}  "
              f"({[round(f, 4) for f in r['f1s']]})")
        all_means.append(r["mean"])
    print(f"  Average: {sum(all_means)/len(all_means):.4f}")
