

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from config import KIRPConfig
from kg import KnowledgeGraph
from kg.injection import EntityReorganizer
from cot import ReflectiveCoT
from cot.rescue import EntitySubstitutionRescue, InferredEdgeCache

LABEL2ID = {"Favor": 0, "Against": 1, "Neutral": 2, "Irrelevant": 3}


def augment_dataset(engine: ReflectiveCoT,
                    rescue: Optional[EntitySubstitutionRescue],
                    rows: List[Dict],
                    out_path: Optional[str],
                    stats_path: Optional[str],
                    reorganizer: Optional[EntityReorganizer] = None,
                    reorg_strategy: str = "equivalent"
                    ) -> Dict[str, int]:
    
    counts = {"verified": 0, "heuristic": 0, "unverifiable": 0,
              "main": 0, "counterfactual": 0}
    out_f = open(out_path, "w", encoding="utf-8") if out_path else None
    stats_f = (open(stats_path, "w", encoding="utf-8")
               if stats_path else None)
    try:
        for d in rows:
            variants = [(d["text"], d["target"])]
            if reorganizer is not None:
                variants.extend(
                    reorganizer.reorganize(
                        d["text"], d["target"],
                        strategy=reorg_strategy)[1:])
            for text, target in variants:
                outcome = engine.run_instance(text, target,
                                              rescue_fn=rescue)
                counts[outcome.kind] += 1
                samples = engine.generate_training_samples(outcome)
                for s in samples:
                    row = {
                        "text": s.text,
                        "raw_text": d["text"],
                        "target": target,
                        "label": LABEL2ID[s.label],
                        "topic": d.get("topic", ""),
                        "sample_type": s.sample_type,
                    }
                    if s.participate_in_training:
                        counts[s.sample_type] += 1
                        if out_f is not None:
                            out_f.write(json.dumps(row, ensure_ascii=False)
                                        + "\n")
                    elif stats_f is not None:
                        row["flip_note"] = outcome.flip_note
                        stats_f.write(json.dumps(row, ensure_ascii=False)
                                      + "\n")
    finally:
        if out_f is not None:
            out_f.close()
        if stats_f is not None:
            stats_f.close()
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Offline reflective-chain data augmentation "
                    "(paper Sec. V-D).")
    parser.add_argument("--data", required=True,
                        help="path to the labeled JSON dataset")
    parser.add_argument("--kg", required=True,
                        help="path to kg.pkl")
    parser.add_argument("--rag-corpus", default=None,
                        help="path to the chunked news corpus JSON "
                             "(optional RAG evidence)")
    parser.add_argument("--dense-model",
                        default="paraphrase-multilingual-MiniLM-L12-v2",
                        help="Sentence-BERT model for the dense "
                             "retrieval branch (paper Sec. IV: sparse "
                             "+ dense matching); pass '' to disable")
    parser.add_argument("--out", required=True,
                        help="output JSONL for training samples")
    parser.add_argument("--stats", default=None,
                        help="output JSONL for heuristic/unverifiable "
                             "statistics")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-rescue", action="store_true",
                        help="disable the Stage-3 rescue")
    parser.add_argument("--no-reorg", action="store_true",
                        help="disable the entity-reorganization "
                             "augmentation (Sec. V-B)")
    parser.add_argument("--reorg-strategy", default="equivalent",
                        choices=["equivalent", "random"],
                        help="entity substitution strategy (Sec. V-B: "
                             "equivalent | random)")
    parser.add_argument("--edge-cache-path", default=None,
                        help="path to the inferred-edge cache JSON")
    args = parser.parse_args()

    from llm_client import OpenAICompatClient
    client = OpenAICompatClient(model=args.model,
                                temperature=args.temperature)

    kg = KnowledgeGraph.load(args.kg)
    rag_provider = None
    if args.rag_corpus:
        from rag import NewsCorpus, HybridRetriever
        from rag.retriever import SentenceBERTEmbedder
        corpus = NewsCorpus.load(args.rag_corpus)
        embed_fn = (SentenceBERTEmbedder(args.dense_model)
                    if args.dense_model else None)
        rag_provider = HybridRetriever(corpus,
                                       embed_fn=embed_fn,
                                       kg_entities=set(kg.entity2idx))
    engine = ReflectiveCoT(
        llm_client=client,
        kg=kg, rag_provider=rag_provider, model=args.model,
        temperature=args.temperature, cache_dir=args.cache_dir,
        edge_cache=InferredEdgeCache(args.edge_cache_path)
        if args.edge_cache_path else None)
    rescue = (None if args.no_rescue
              else EntitySubstitutionRescue(kg, llm_client=client))
    reorganizer = (None if args.no_reorg
                   else EntityReorganizer(kg, llm_client=client))

    with open(args.data, encoding="utf-8") as f:
        rows = json.load(f)

    counts = augment_dataset(engine, rescue, rows, args.out, args.stats,
                             reorganizer=reorganizer,
                             reorg_strategy=args.reorg_strategy)
    print(f"instances: verified={counts['verified']} "
          f"heuristic={counts['heuristic']} "
          f"unverifiable={counts['unverifiable']}")
    print(f"training samples: main={counts['main']} "
          f"counterfactual={counts['counterfactual']} "
          f"(heuristic/unverifiable excluded)")
    if args.out:
        print(f"training rows written to {args.out}")
    if args.stats:
        print(f"statistics rows written to {args.stats}")


if __name__ == "__main__":
    main()
