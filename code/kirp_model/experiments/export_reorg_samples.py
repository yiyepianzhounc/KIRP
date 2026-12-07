

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))

from kg import KnowledgeGraph, EntityReorganizer
from train import StanceDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="path to the labeled JSON dataset")
    parser.add_argument("--kg", required=True,
                        help="path to the knowledge graph pickle")
    parser.add_argument("--n", type=int, default=100,
                        help="number of substitution samples to export")
    parser.add_argument("--out", default="reorg_samples.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    dataset = StanceDataset.from_json(args.data)
    kg = KnowledgeGraph.load(args.kg)
    reorganizer = EntityReorganizer(kg, llm_client=None)

    rows = []
    for i in range(len(dataset)):
        d = dataset[i]
        raw = d["raw_text"]
        for ent in reorganizer.extract_key_entities(raw):
            equivalents = kg.find_equivalent_entities(ent.lower())[:5]
            for eq in equivalents:
                new_text = raw.replace(ent, eq)
                if new_text != raw:
                    rows.append({
                        "original_text": raw,
                        "target": d["target"],
                        "label": d["label"],
                        "topic": d.get("topic", ""),
                        "key_entity": ent,
                        "replacement": eq,
                        "augmented_text": new_text,
                        # scoring fields to be filled by annotators / LLM
                        "semantic_coherence": None,
                        "target_relevance": None,
                        "label_preservation": None,
                        "text_integrity": None,
                    })

    if len(rows) > args.n:
        rows = random.sample(rows, args.n)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} substitution samples to {args.out}")


if __name__ == "__main__":
    main()
