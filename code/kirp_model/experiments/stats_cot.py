

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))

from cot import ReflectiveCoT
from cot.rescue import EntitySubstitutionRescue
from train import StanceDataset

STANCE_LABELS = ["Favor", "Against", "Neutral", "Irrelevant"]


def compute_stats(cot: ReflectiveCoT, dataset: StanceDataset,
                  rescue=None) -> Tuple[Dict, Dict, Dict]:
    
    
    #   verified_correct, verified_total, verified_count,
    #   unverifiable_count]
    per_stance: Dict[str, List[int]] = {
        s: [0, 0, 0, 0, 0, 0] for s in STANCE_LABELS}
    per_topic: Dict[str, List[int]] = defaultdict(
        lambda: [0, 0, 0, 0, 0, 0])
    instance: Dict[str, int] = {
        "total": 0, "abstained": 0, "initially_unresolved": 0,
        "rescued": 0, "flip_correct": 0}

    for i in range(len(dataset)):
        d = dataset[i]
        
        # the raw text and the target
        text = d.get("raw_text", d["text"])
        target = d["target"]
        true_label = d["label"]
        topic = d.get("topic", "")
        instance["total"] += 1

        outcome = cot.run_instance(text, target, rescue_fn=rescue)
        verified_count = 0
        for r in outcome.results:
            s_p = r.chain.stance_hypothesis
            s_p_label = STANCE_LABELS.index(s_p)
            is_verified = r.verdict.verdict == "verified"
            is_unverifiable = r.verdict.verdict == "unverifiable"
            verified_count += int(is_verified)

            # 1. verdict correctness
            verdict_correct = (is_verified == (s_p_label == true_label))
            for stats in (per_stance[s_p], per_topic[topic]):
                stats[0] += int(verdict_correct)
                stats[1] += 1
                if is_verified:
                    stats[2] += int(s_p_label == true_label)
                    stats[3] += 1
                    stats[4] += 1
                if is_unverifiable:
                    stats[5] += 1

        # instance-level resolution
        if outcome.kind == "unverifiable":
            instance["abstained"] += 1
        if verified_count != 1:
            instance["initially_unresolved"] += 1
            if outcome.kind == "heuristic":
                instance["rescued"] += 1
                if outcome.label == STANCE_LABELS[true_label]:
                    instance["flip_correct"] += 1

    return per_stance, per_topic, instance


def _pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.2f}" if den > 0 else "---"


def print_table(per_stance: Dict[str, List[int]],
                per_topic: Dict[str, List[int]],
                instance: Dict[str, int]):
    print("\n=== Table VI layout: per-stance statistics (%) ===")
    print(f"{'S_p':<12}{'Stage2 Acc.':>12}{'Accept-Label':>14}"
          f"{'Check Rate':>12}{'Unverif.':>10}")
    for s in STANCE_LABELS:
        v = per_stance[s]
        print(f"{s:<12}{_pct(v[0], v[1]):>12}{_pct(v[2], v[3]):>14}"
              f"{_pct(v[4], v[1]):>12}{_pct(v[5], v[1]):>10}")
    v = [sum(per_stance[s][k] for s in STANCE_LABELS) for k in range(6)]
    print(f"{'All':<12}{_pct(v[0], v[1]):>12}{_pct(v[2], v[3]):>14}"
          f"{_pct(v[4], v[1]):>12}{_pct(v[5], v[1]):>10}")
    print("\n  [Accept-Label Acc. (All) = the paper's 85.82% claim.]")

    if per_topic:
        print("\n=== Per-topic breakdown ===")
        print(f"{'Topic':<10}{'Stage2 Acc.':>12}{'Accept-Label':>14}"
              f"{'Check Rate':>12}")
        for topic, v in sorted(per_topic.items()):
            print(f"{topic:<10}{_pct(v[0], v[1]):>12}"
                  f"{_pct(v[2], v[3]):>14}{_pct(v[4], v[1]):>12}")

    n = instance["total"]
    print("\n=== Instance-level resolution (Table VI rates) ===")
    print(f"Total instances            : {n}")
    print(f"Abstention rate            : {_pct(instance['abstained'], n)}"
          "  (unverifiable, counted as errors)")
    print(f"Initially unresolved       : "
          f"{_pct(instance['initially_unresolved'], n)}")
    print(f"Rescue success rate        : "
          f"{_pct(instance['rescued'], instance['initially_unresolved'])}"
          "  (of unresolved)")
    print(f"Flip correctness           : "
          f"{_pct(instance['flip_correct'], instance['rescued'])}"
          "  (of rescued)")


def main():
    parser = argparse.ArgumentParser()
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
                             "retrieval branch (paper Sec. IV); "
                             "pass '' to disable")
    parser.add_argument("--cache-dir", default=".cot_cache",
                        help="MD5 prompt-response cache directory")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--no-rescue", action="store_true",
                        help="disable the Stage-3 rescue")
    parser.add_argument("--edge-cache-path", default=None,
                        help="path to the inferred-edge cache JSON")
    args = parser.parse_args()

    from kg import KnowledgeGraph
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

    
    # (LLM_API_KEY / LLM_BASE_URL), nothing is hardcoded.
    from llm_client import OpenAICompatClient
    llm_client = OpenAICompatClient(model=args.model,
                                    temperature=args.temperature)

    from cot.rescue import InferredEdgeCache
    cot = ReflectiveCoT(
        llm_client=llm_client,
        kg=kg,
        rag_provider=rag_provider,
        model=args.model,
        temperature=args.temperature,
        cache_dir=args.cache_dir,
        edge_cache=InferredEdgeCache(args.edge_cache_path)
        if args.edge_cache_path else None,
    )
    rescue = (None if args.no_rescue
              else EntitySubstitutionRescue(kg, llm_client=llm_client))

    dataset = StanceDataset.from_json(args.data)
    print(f"Loaded {len(dataset)} instances from {args.data}")

    per_stance, per_topic, instance = compute_stats(cot, dataset,
                                                    rescue=rescue)
    print_table(per_stance, per_topic, instance)


if __name__ == "__main__":
    main()
