

import math
import re
from collections import Counter
from typing import Callable, List, Optional, Set, Tuple

from cot.prompting import Evidence
from .corpus import NewsCorpus, Passage

RRF_K = 60


def default_tokenize(text: str) -> List[str]:
    
    return re.findall(r"[0-9a-zA-Z_]+|[぀-ヿ一-鿿]+",
                      text.lower())



# Sparse index: BM25 (pure Python)


class BM25Index:
    def __init__(self, tokenizer: Optional[Callable[[str], List[str]]] = None,
                 k1: float = 1.5, b: float = 0.75):
        self.tokenizer = tokenizer or default_tokenize
        self.k1 = k1
        self.b = b
        self.docs: List[List[str]] = []
        self.doc_len: List[int] = []
        self.df: Counter = Counter()
        self.avgdl: float = 0.0
        self.n: int = 0

    def build(self, texts: List[str]) -> None:
        self.docs = [self.tokenizer(t) for t in texts]
        self.n = len(self.docs)
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.df = Counter()
        for doc in self.docs:
            self.df.update(set(doc))

    def search(self, query: str, top_k: int = 20
               ) -> List[Tuple[int, float]]:
        
        q_tokens = set(self.tokenizer(query))
        scores: List[Tuple[int, float]] = []
        for i, doc in enumerate(self.docs):
            tf = Counter(doc)
            dl = self.doc_len[i]
            score = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                df_t = self.df.get(t, 0)
                idf = math.log((self.n - df_t + 0.5) / (df_t + 0.5) + 1.0)
                score += idf * f * (self.k1 + 1.0) / (
                    f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            scores.append((i, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]






class DenseIndex:
    def __init__(self, embed_fn: Callable[[List[str]], List[List[float]]]):
        self.embed_fn = embed_fn
        self.vectors: List[List[float]] = []

    def build(self, texts: List[str]) -> None:
        self.vectors = self.embed_fn(texts)

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query_vec: List[float], top_k: int = 20
               ) -> List[Tuple[int, float]]:
        scores = [(i, self._cosine(query_vec, v))
                  for i, v in enumerate(self.vectors)]
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


class SentenceBERTEmbedder:
    

    def __init__(self, model_name: str, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def __call__(self, texts: List[str]) -> List[List[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts,
                                     batch_size=self.batch_size,
                                     normalize_embeddings=True)
        return [v.tolist() for v in vectors]






class HybridRetriever:
    

    def __init__(self, corpus: NewsCorpus,
                 embed_fn: Optional[Callable[[List[str]],
                                             List[List[float]]]] = None,
                 tokenizer: Optional[Callable[[str], List[str]]] = None,
                 kg_entities: Optional[Set[str]] = None,
                 domain: Optional[str] = None,
                 rerank_top_n: int = 20):
        self.corpus = corpus
        self.tokenizer = tokenizer or default_tokenize
        self.kg_entities = kg_entities or set()
        self.domain = domain
        self.rerank_top_n = rerank_top_n
        self.embed_fn = embed_fn
        # small-to-big indexing (paper Sec. IV): each passage is
        
        # retrieves the passage
        indexed_texts = [((p.text + "\n" + p.parent_text).strip()
                          if p.parent_text else p.text)
                         for p in corpus.passages]
        self.bm25 = BM25Index(tokenizer=self.tokenizer)
        self.bm25.build(indexed_texts)
        self.dense: Optional[DenseIndex] = None
        if embed_fn is not None:
            self.dense = DenseIndex(embed_fn)
            self.dense.build(indexed_texts)

    @staticmethod
    def _rrf(ranked_lists: List[List[int]]) -> List[Tuple[int, float]]:
        fused: Counter = Counter()
        for ranked in ranked_lists:
            for rank, idx in enumerate(ranked):
                fused[idx] += 1.0 / (RRF_K + rank + 1.0)
        return fused.most_common()

    def _rerank_score(self, passage: Passage, query: str,
                      fused_score: float) -> float:
        q_tokens = set(self.tokenizer(query))
        p_tokens = set(self.tokenizer(passage.parent_text or passage.text))
        overlap = (len(q_tokens & p_tokens) / len(q_tokens)
                   if q_tokens else 0.0)
        text_low = (passage.parent_text or passage.text).lower()
        entity_matches = sum(
            1 for e in self.kg_entities
            if e.lower() in text_low)
        domain_bonus = (0.2 if self.domain
                        and passage.domain == self.domain else 0.0)
        return (overlap + 0.05 * entity_matches + domain_bonus
                + 0.01 * min(fused_score, 1.0))

    def _candidate_indices(self, query: str) -> List[Tuple[int, float]]:
        ranked_lists: List[List[int]] = [
            [i for i, _ in self.bm25.search(query, self.rerank_top_n)]]
        if self.dense is not None:
            q_vec = self.embed_fn([query])[0]
            ranked_lists.append(
                [i for i, _ in self.dense.search(q_vec,
                                                 self.rerank_top_n)])
        return self._rrf(ranked_lists)[:self.rerank_top_n]

    def retrieve(self, query: str, top_k: int = 3) -> List[Evidence]:
        candidates = self._candidate_indices(query)
        scored = []
        for idx, fused in candidates:
            passage = self.corpus.passages[idx]
            score = self._rerank_score(passage, query, fused)
            scored.append((idx, score))
        scored.sort(key=lambda x: -x[1])
        evidence: List[Evidence] = []
        for idx, _ in scored[:top_k]:
            p = self.corpus.passages[idx]
            proposition = p.parent_text or p.text
            if len(proposition) > 500:
                proposition = proposition[:500]
            evidence.append(Evidence(
                proposition=proposition,
                source_tier="RAG",
                source_ref=f"{p.doc_id}#{p.chunk_id}",
                direction="uncertain",
            ))
        return evidence


def precision_at_k(retriever: HybridRetriever,
                   eval_set: List[Tuple[str, List[str]]],
                   top_k: int = 3) -> float:
    
    if not eval_set:
        return 0.0
    hits = 0.0
    total = 0.0
    for query, gold in eval_set:
        gold_set = set(gold)
        refs = [e.source_ref.split("#")[0]
                for e in retriever.retrieve(query, top_k)]
        hits += len(gold_set & set(refs))
        total += min(top_k, len(gold_set)) if gold_set else top_k
    return hits / total if total else 0.0
