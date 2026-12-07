

import json
from pathlib import Path
from typing import List, Dict, Tuple

import torch

from config import KIRPConfig
from kg import KnowledgeGraph
from model import KIRP


class KIRPInference:
    

    STANCE_MAP = {0: "Favor", 1: "Against", 2: "Neutral", 3: "Irrelevant"}

    def __init__(self, checkpoint_path: str, kg_path: str,
                 llm_client=None, cfg: KIRPConfig = None):
        self.cfg = cfg if cfg is not None else KIRPConfig()
        self.device = torch.device(
            self.cfg.train.device if torch.cuda.is_available() else "cpu")

        # Load KG
        self.kg = KnowledgeGraph.load(kg_path)

        # Build model
        self.model = KIRP(self.cfg, self.kg, llm_client)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Pre-compute KG encoding for the global KG
        self._edge_index = self._build_edge_index().to(self.device)
        self._pos_triples = self._build_triples(is_pos=True).to(self.device)
        self._neg_triples = self._build_triples(is_pos=False).to(self.device)
        self._num_nodes = self.kg.num_entities

    def predict(self, texts: List[str], targets: List[str],
                support_texts: List[str], support_targets: List[str],
                support_labels: List[int]) -> List[Dict]:
        
        sup_labels_t = torch.tensor(support_labels, dtype=torch.long,
                                    device=self.device)

        # the encoder input is the complete sample string
        query_inputs = [f"{t} [SEP] {tg}" for t, tg in zip(texts, targets)]
        support_inputs = [f"{t} [SEP] {tg}"
                          for t, tg in zip(support_texts,
                                           support_targets)]

        preds = self.model.predict(
            texts=query_inputs,
            targets=targets,
            support_texts=support_inputs,
            support_targets=support_targets,
            support_labels=sup_labels_t,
            edge_index=self._edge_index,
            pos_triples=self._pos_triples,
            neg_triples=self._neg_triples,
            num_nodes=self._num_nodes,
        )

        results = []
        for i, (text, target) in enumerate(zip(texts, targets)):
            label_id = preds[i].item()
            results.append({
                "text": text,
                "target": target,
                "stance": self.STANCE_MAP[label_id],
                "stance_id": label_id,
            })
        return results

    def predict_single(self, text: str, target: str,
                       support_examples: List[Tuple[str, str, int]]
                       ) -> str:
        
        s_texts, s_targets, s_labels = zip(*support_examples)
        result = self.predict([text], [target],
                              list(s_texts), list(s_targets),
                              list(s_labels))
        return result[0]["stance"]

    def augment_with_cot(self, text: str, target: str):
        
        return self.model.augment_via_cot([text], [target])

    def _build_edge_index(self) -> torch.Tensor:
        
        edges = []
        for h in self.kg.adj:
            for t, r in self.kg.adj[h]:
                edges.append([h, t])
        if not edges:
            return torch.zeros((2, 1), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t()

    def _build_triples(self, is_pos: bool = True) -> torch.Tensor:
        
        triples = []
        for h, r, t in self.kg.triples:
            h_idx = self.kg.entity2idx.get(h, 0)
            r_idx = self.kg.rel2idx.get(r, 0)
            t_idx = self.kg.entity2idx.get(t, 0)
            triples.append([h_idx, r_idx, t_idx])
        if not triples:
            return torch.zeros((1, 3), dtype=torch.long)
        return torch.tensor(triples, dtype=torch.long)



# CLI demo


if __name__ == "__main__":
    import sys

    # Usage: python inference.py <checkpoint.pt> <kg.pkl>
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/best.pt"
    kg_path = sys.argv[2] if len(sys.argv) > 2 else "data/kg.pkl"

    infer = KIRPInference(ckpt_path, kg_path)

    # Example: zero-shot inference with a minimal support set
    support = [
        ("Nuclear power is dangerous for marine life.",
         "sewage discharge", 1),   # Against
        ("Renewable energy is the future of our planet.",
         "environmental protection", 0),  # Favor
        ("The election results are still being counted.",
         "US election", 2),        # Neutral
        ("I love eating sushi on weekends.",
         "tariff policy", 3),      # Irrelevant
    ]

    test_texts = [
        "Dumping waste into the ocean is unacceptable.",
        "Trump's business experience makes him the best candidate.",
    ]
    test_targets = [
        "sewage discharge",
        "US presidential election",
    ]

    results = infer.predict(test_texts, test_targets,
                            *zip(*[(s[0], s[1], s[2]) for s in support]))
    for r in results:
        print(f"Text: {r['text'][:60]}...")
        print(f"Target: {r['target']}")
        print(f"Stance: {r['stance']}")
        print("-" * 50)
