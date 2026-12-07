

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    from .prompting import ReflectiveCoT
except ImportError:  # direct script execution (python cot/baselines.py)
    from prompting import ReflectiveCoT

STANCES = ["Favor", "Against", "Neutral", "Irrelevant"]


# Prompt templates


PROMPT_DIRECT = """You are an expert in stance detection. Given a text and a target, determine the stance of the text toward the target.

Choose exactly one of the following four labels:
- Favor: the text supports the target.
- Against: the text opposes the target.
- Neutral: the text discusses the target but expresses no clear support or opposition.
- Irrelevant: the text is not about the target.

[Text]: {text}
[Target]: {target}

Answer with exactly one word: Favor, Against, Neutral, or Irrelevant."""

PROMPT_COT = """You are an expert in stance detection. Given a text and a target, determine the stance of the text toward the target.

The four possible labels are:
- Favor: the text supports the target.
- Against: the text opposes the target.
- Neutral: the text discusses the target but expresses no clear support or opposition.
- Irrelevant: the text is not about the target.

[Text]: {text}
[Target]: {target}

Think step by step: first summarize what the text says, then judge whether the text is about the target, and finally decide the stance.
End your answer with a line in the format: Stance: <one of Favor, Against, Neutral, Irrelevant>"""

PROMPT_TOC_COE = """You are an expert in stance detection. Given the text and the target, produce a plausible explanation for why the stance of the text toward the target could be {hypothesis}, without judging whether this stance is actually correct.

[Text]: {text}
[Target]: {target}

Explanation:"""

PROMPT_TOC_CCOV = """You are an expert in stance detection. Below are four counterfactual explanations, one for each possible stance of the text toward the target. Compare the explanations against the text and decide which stance is the most consistent with the text.

[Text]: {text}
[Target]: {target}

[Favor explanation]: {favor}

[Against explanation]: {against}

[Neutral explanation]: {neutral}

[Irrelevant explanation]: {irrelevant}

Discuss the strengths and weaknesses of each explanation, then output the final stance.
End your answer with a line in the format: Stance: <one of Favor, Against, Neutral, Irrelevant>"""



# Stance parsing


def parse_stance_first(text: str) -> str:
    
    low = text.lower()
    for s in STANCES:
        if s.lower() in low:
            return s
    return "Neutral"


def parse_stance_last(text: str) -> str:
    
    low = text.lower()
    last_pos = -1
    last_stance = "Neutral"
    for s in STANCES:
        pos = low.rfind(s.lower())
        if pos > last_pos:
            last_pos = pos
            last_stance = s
    return last_stance


def parse_stance_verdict(text: str) -> Optional[str]:
    
    m = re.search(r"stance\s*[:\-]?\s*(favor|against|neutral|irrelevant)",
                  text, re.IGNORECASE)
    return m.group(1).capitalize() if m else None



# Cached LLM client wrapper


class CachedClient:
    

    def __init__(self, llm: Callable[[str], str],
                 cache_dir: Optional[str] = None):
        self.llm = llm
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, prompt: str) -> str:
        key = hashlib.md5(prompt.encode("utf-8")).hexdigest()
        if self.cache_dir:
            cache_file = self.cache_dir / (key + ".json")
            if cache_file.exists():
                return json.loads(
                    cache_file.read_text(encoding="utf-8"))["response"]
        response = self.llm(prompt)
        if self.cache_dir:
            cache_file.write_text(
                json.dumps({"response": response}, ensure_ascii=False),
                encoding="utf-8")
        return response



# The four prompting modes


def run_direct(client: Callable[[str], str], text: str,
               target: str) -> str:
    response = client(PROMPT_DIRECT.format(text=text, target=target))
    return parse_stance_first(response)


def run_cot(client: Callable[[str], str], text: str,
            target: str) -> str:
    response = client(PROMPT_COT.format(text=text, target=target))
    verdict = parse_stance_verdict(response)
    return verdict if verdict else parse_stance_last(response)


def run_toc(client: Callable[[str], str], text: str,
            target: str) -> str:
    explanations: Dict[str, str] = {}
    for hypothesis in STANCES:
        explanations[hypothesis] = client(
            PROMPT_TOC_COE.format(text=text, target=target,
                                  hypothesis=hypothesis))
    verdict_response = client(PROMPT_TOC_CCOV.format(
        text=text, target=target,
        favor=explanations["Favor"], against=explanations["Against"],
        neutral=explanations["Neutral"],
        irrelevant=explanations["Irrelevant"]))
    verdict = parse_stance_verdict(verdict_response)
    return verdict if verdict else parse_stance_last(verdict_response)


def run_rcot(engine: ReflectiveCoT, rescue, text: str,
             target: str) -> Optional[str]:
    
    outcome = engine.run_instance(text, target, rescue_fn=rescue)
    if outcome.kind == "unverifiable":
        return None
    return outcome.label


MODES = {"direct": run_direct, "cot": run_cot, "toc": run_toc}



# Scoring (pure Python, no torch dependency)


def macro_f1(preds: List[int], labels: List[int],
             num_classes: int = 4) -> float:
    
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for p, y in zip(preds, labels) if p == c and y == c)
        fp = sum(1 for p, y in zip(preds, labels) if p == c and y != c)
        fn = sum(1 for p, y in zip(preds, labels) if p != c and y == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / num_classes



# CLI


def _load_dataset(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Run an LLM prompting baseline (direct/CoT/ToC/RCoT).")
    parser.add_argument("--mode", required=True,
                        choices=["direct", "cot", "toc", "rcot"])
    parser.add_argument("--data", required=True,
                        help="path to the labeled JSON dataset")
    parser.add_argument("--out", required=True,
                        help="output JSONL path for predictions")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--n", type=int, default=5,
                        help="number of sampled runs (mean+-std)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kg", default=None,
                        help="path to kg.pkl (required for RCoT mode)")
    parser.add_argument("--rag-corpus", default=None,
                        help="path to the chunked news corpus JSON "
                             "(optional RAG evidence for RCoT mode)")
    parser.add_argument("--dense-model",
                        default="paraphrase-multilingual-MiniLM-L12-v2",
                        help="Sentence-BERT model for the dense "
                             "retrieval branch (paper Sec. IV); "
                             "pass '' to disable")
    parser.add_argument("--no-rescue", action="store_true",
                        help="disable the Stage-3 entity-substitution "
                             "rescue in RCoT mode")
    parser.add_argument("--edge-cache-path", default=None,
                        help="path to the inferred-edge cache JSON "
                             "(RCoT mode)")
    args = parser.parse_args()

    from llm_client import OpenAICompatClient  # local import, no deps
    base_client = OpenAICompatClient(
        model=args.model, temperature=args.temperature)
    
    
    
    sampling_cache_dir = args.cache_dir
    if args.n > 1 and sampling_cache_dir:
        print("warning: --cache-dir is disabled for --n > 1 so that "
              "the sampled runs stay stochastic")
        sampling_cache_dir = None
    client = CachedClient(base_client, cache_dir=sampling_cache_dir)

    dataset = _load_dataset(args.data)
    label_map = {s: i for i, s in enumerate(STANCES)}

    cot_engine = None
    rescue = None
    if args.mode == "rcot":
        if not args.kg:
            parser.error("--kg is required for RCoT mode")
        from kg import KnowledgeGraph
        from cot.rescue import InferredEdgeCache
        kg = KnowledgeGraph.load(args.kg)
        rag_provider = None
        if args.rag_corpus:
            from rag import NewsCorpus, HybridRetriever
            from rag.retriever import SentenceBERTEmbedder
            corpus = NewsCorpus.load(args.rag_corpus)
            embed_fn = (SentenceBERTEmbedder(args.dense_model)
                        if args.dense_model else None)
            rag_provider = HybridRetriever(
                corpus, embed_fn=embed_fn,
                kg_entities=set(kg.entity2idx))
        cot_engine = ReflectiveCoT(
            llm_client=client, kg=kg, rag_provider=rag_provider,
            model=args.model, temperature=args.temperature,
            cache_dir=sampling_cache_dir,
            edge_cache=InferredEdgeCache(args.edge_cache_path)
            if args.edge_cache_path else None)
        if not args.no_rescue:
            from cot.rescue import EntitySubstitutionRescue
            rescue = EntitySubstitutionRescue(kg,
                                              llm_client=base_client)

    import random as _random
    _random.seed(args.seed)

    
    
    per_instance: Dict[int, List[str]] = {}
    for run in range(args.n):
        for i, d in enumerate(dataset):
            if args.mode == "rcot":
                pred = run_rcot(cot_engine, rescue, d["text"],
                                d["target"])
                per_instance.setdefault(i, []).append(
                    pred if pred else "unverifiable")
            else:
                pred = MODES[args.mode](client, d["text"], d["target"])
                per_instance.setdefault(i, []).append(pred)
        if args.n > 1:
            print(f"run {run + 1}/{args.n} done")

    run_f1s = []
    for run in range(args.n):
        preds = [label_map.get(per_instance[i][run], -1)
                 for i in range(len(dataset))]
        labels = [d["label"] for d in dataset]
        run_f1s.append(macro_f1(preds, labels))
    mean = sum(run_f1s) / len(run_f1s)
    std = (sum((f - mean) ** 2 for f in run_f1s)
           / max(len(run_f1s) - 1, 1)) ** 0.5
    n_unverifiable = sum(
        1 for i in per_instance
        for p in per_instance[i] if p == "unverifiable")
    print(f"macro F1: {mean:.4f} +- {std:.4f} over {args.n} runs")
    print(f"unverifiable predictions: {n_unverifiable} "
          f"(counted as errors)")

    with open(args.out, "w", encoding="utf-8") as f:
        for i, d in enumerate(dataset):
            f.write(json.dumps({
                "text": d["text"], "target": d["target"],
                "label": d["label"],
                "predictions": per_instance[i],
            }, ensure_ascii=False) + "\n")
    print(f"predictions written to {args.out}")


if __name__ == "__main__":
    main()
