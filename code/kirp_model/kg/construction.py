

import re
import json
import pickle
import unicodedata
from pathlib import Path
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Set, Optional

import torch
from tqdm import tqdm


class KnowledgeGraph:
    

    def __init__(self):
        self.triples: List[Tuple[str, str, str]] = []
        self.entity2idx: Dict[str, int] = {}
        self.idx2entity: Dict[int, str] = {}
        self.rel2idx: Dict[str, int] = {}
        self.idx2rel: Dict[int, str] = {}
        self.adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.rev_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.rel_triples: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    def add_triple(self, head: str, rel: str, tail: str):
        self.triples.append((head, rel, tail))
        self._index_entity(head)
        self._index_entity(tail)
        self._index_rel(rel)
        h_idx = self.entity2idx[head]
        t_idx = self.entity2idx[tail]
        r_idx = self.rel2idx[rel]
        self.adj[h_idx].append((t_idx, r_idx))
        self.rev_adj[t_idx].append((h_idx, r_idx))
        self.rel_triples[rel].append((head, rel, tail))

    def _index_entity(self, ent: str):
        if ent not in self.entity2idx:
            idx = len(self.entity2idx)
            self.entity2idx[ent] = idx
            self.idx2entity[idx] = ent

    def _index_rel(self, rel: str):
        if rel not in self.rel2idx:
            idx = len(self.rel2idx)
            self.rel2idx[rel] = idx
            self.idx2rel[idx] = rel

    def __len__(self) -> int:
        return len(self.triples)

    @property
    def num_entities(self) -> int:
        return len(self.entity2idx)

    @property
    def num_relations(self) -> int:
        return len(self.rel2idx)

    
    # Subgraph extraction -- k-hop neighbourhood  (Sec 4.2)
    

    def extract_subgraph(self,
                         seed_entities: List[str],
                         k_hop: int = 2,
                         max_entities: int = 500) -> "KnowledgeGraph":
        seed_ids = [self.entity2idx[e] for e in seed_entities
                    if e in self.entity2idx]
        if not seed_ids:
            return KnowledgeGraph()

        visited: Set[int] = set()
        frontier = deque(seed_ids)
        distances: Dict[int, int] = {s: 0 for s in seed_ids}

        while frontier:
            u = frontier.popleft()
            if u in visited:
                continue
            if distances[u] > k_hop:
                continue
            visited.add(u)
            # expand through both forward and reverse edges
            for v, _ in self.adj.get(u, []):
                if v not in distances:
                    distances[v] = distances[u] + 1
                    frontier.append(v)
            for v, _ in self.rev_adj.get(u, []):
                if v not in distances:
                    distances[v] = distances[u] + 1
                    frontier.append(v)
            if len(visited) >= max_entities:
                break

        sub = KnowledgeGraph()
        for h, r, t in self.triples:
            h_idx = self.entity2idx[h]
            t_idx = self.entity2idx[t]
            if h_idx in visited and t_idx in visited:
                sub.add_triple(h, r, t)
        return sub

    
    # Equivalent entity lookup (Sec 4.2)
    
    # with a common neighbour entity.
    # e.g. <golf_course, instance_of, sports_facility>
    #      <football_field, instance_of, sports_facility>
    

    def find_equivalent_entities(self, entity: str) -> List[str]:
        if entity not in self.entity2idx:
            return []
        e_idx = self.entity2idx[entity]
        equivalents: Set[str] = set()

        
        for tail_idx, rel_idx in self.adj.get(e_idx, []):
            for head_idx, r_idx in self.rev_adj.get(tail_idx, []):
                if r_idx == rel_idx and head_idx != e_idx:
                    equivalents.add(self.idx2entity[head_idx])

        
        for head_idx, rel_idx in self.rev_adj.get(e_idx, []):
            for tail_idx, r_idx in self.adj.get(head_idx, []):
                if r_idx == rel_idx and tail_idx != e_idx:
                    equivalents.add(self.idx2entity[tail_idx])

        return sorted(equivalents)

    
    
    
    
    
    
    
    
    

    def find_related_entities(self, entity: str, k_hop: int = 4,
                              max_candidates: int = 20
                              ) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
        
        if entity not in self.entity2idx:
            return []
        src = self.entity2idx[entity]
        visited: Dict[int, List[Tuple[str, str, str]]] = {src: []}
        frontier = deque([src])
        candidates: List[Tuple[str, List[Tuple[str, str, str]]]] = []
        while frontier and len(visited) < 2000:
            u = frontier.popleft()
            path = visited[u]
            if len(path) >= k_hop:
                continue
            # forward edges (u is head) and reverse edges (u is tail);
            # segments record the actual graph triple in both cases
            for v, rel_idx in self.adj.get(u, []):
                if v not in visited:
                    visited[v] = path + [(self.idx2entity[u],
                                          self.idx2rel[rel_idx],
                                          self.idx2entity[v])]
                    frontier.append(v)
                    candidates.append((self.idx2entity[v], visited[v]))
                    if len(candidates) >= max_candidates:
                        return candidates
            for v, rel_idx in self.rev_adj.get(u, []):
                if v not in visited:
                    visited[v] = path + [(self.idx2entity[v],
                                          self.idx2rel[rel_idx],
                                          self.idx2entity[u])]
                    frontier.append(v)
                    candidates.append((self.idx2entity[v], visited[v]))
                    if len(candidates) >= max_candidates:
                        return candidates
        return candidates

    
    # Persistence
    

    def save(self, path: str):
        data = {
            "triples": self.triples,
            "entity2idx": self.entity2idx,
            "idx2entity": self.idx2entity,
            "rel2idx": self.rel2idx,
            "idx2rel": self.idx2rel,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path, "rb") as f:
            data = pickle.load(f)
        kg = cls.__new__(cls)
        kg.triples = data["triples"]
        kg.entity2idx = data["entity2idx"]
        kg.idx2entity = data["idx2entity"]
        kg.rel2idx = data["rel2idx"]
        kg.idx2rel = data["idx2rel"]
        kg.adj = defaultdict(list)
        kg.rev_adj = defaultdict(list)
        kg.rel_triples = defaultdict(list)
        for h, r, t in kg.triples:
            h_idx = kg.entity2idx[h]
            t_idx = kg.entity2idx[t]
            r_idx = kg.rel2idx[r]
            kg.adj[h_idx].append((t_idx, r_idx))
            kg.rev_adj[t_idx].append((h_idx, r_idx))
            kg.rel_triples[r].append((h, r, t))
        return kg


def build_kg_from_wikipedia(articles: List[Dict],
                            entity_linker=None) -> KnowledgeGraph:
    
    kg = KnowledgeGraph()
    relation_patterns = [
        (r"is (?:a|an|the) ([\w\s]+)", "instance_of"),
        (r"located in ([\w\s]+)", "located_in"),
        (r"part of ([\w\s]+)", "part_of"),
        (r"capital of ([\w\s]+)", "capital_of"),
        (r"founded by ([\w\s]+)", "founded_by"),
        (r"member of ([\w\s]+)", "member_of"),
    ]

    for doc in tqdm(articles, desc="Building KG"):
        title = doc.get("title", "")
        text = doc.get("text", "")
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sent in sentences:
            for pattern, rel in relation_patterns:
                matches = re.findall(pattern, sent, re.IGNORECASE)
                for match in matches:
                    tail = match.strip().lower()
                    if 2 < len(tail) < 60:
                        kg.add_triple(title.lower(), rel, tail)

    return kg








JAPANESE_ALIAS_MAP: Dict[str, str] = {}


def _katakana_to_hiragana(s: str) -> str:
    
    return ''.join(
        chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch
        for ch in s)


def normalize_japanese_entities(entities: List[str]) -> List[str]:
    
    norm: List[str] = []
    seen: Set[str] = set()
    for e in entities:
        e = e.strip()
        if not e:
            continue
        e = unicodedata.normalize("NFKC", e).strip()
        e = re.sub(r"(株式会社|\(株\)|㈱)$", "", e).strip()
        e = _katakana_to_hiragana(e)
        e = JAPANESE_ALIAS_MAP.get(e, e)
        if e and e not in seen:
            seen.add(e)
            norm.append(e)
    return norm


def extract_entities_mecab(text: str) -> List[str]:
    
    try:
        import MeCab
    except ImportError as e:
        raise ImportError(
            "mecab-python3 is required for Japanese entity recognition"
        ) from e
    tagger = MeCab.Tagger()
    entities: List[str] = []
    current: List[str] = []

    def flush():
        if current:
            entities.append("".join(current))
            current.clear()

    for line in tagger.parse(text).splitlines():
        if line == "EOS":
            break
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        surface = parts[0]
        feats = parts[1].split(",")
        pos1 = feats[1] if len(feats) > 1 else ""
        if pos1 == "固有名詞":
            current.append(surface)
        else:
            flush()
    flush()
    return entities


def default_pair_featurizer(text: str, head: str, tail: str,
                            feature_dim: int = 128) -> torch.Tensor:
    
    feat = torch.zeros(feature_dim)
    try:
        hi = text.index(head)
        ti = text.index(tail)
        feat[0] = min(abs(hi - ti), 255) / 255.0
    except ValueError:
        pass
    try:
        lo = min(text.index(head), text.index(tail))
        hi = max(text.index(head) + len(head),
                 text.index(tail) + len(tail))
        span = text[max(0, lo - 8): min(len(text), hi + 8)]
    except ValueError:
        span = ""
    for tok in span.split():
        feat[4 + (hash(tok) % (feature_dim - 4))] += 1
    return feat


def extract_relations_dnn(news_docs: List[Dict],
                          classifier,
                          relation_names: List[str],
                          featurizer=default_pair_featurizer,
                          ) -> List[Tuple[str, str, str]]:
    
    triples: List[Tuple[str, str, str]] = []
    for doc in tqdm(news_docs, desc="Extracting relations"):
        text = doc.get("text", "")
        entities = normalize_japanese_entities(extract_entities_mecab(text))
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                feat = featurizer(text, entities[i], entities[j])
                rel = classifier.predict(feat.unsqueeze(0),
                                         relation_names)[0]
                if rel != "none":
                    triples.append((entities[i], rel, entities[j]))
    return triples


def fuse_kgs(*kgs: KnowledgeGraph) -> Tuple[KnowledgeGraph, int]:
    
    merged = KnowledgeGraph()
    tail_of: Dict[Tuple[str, str], str] = {}
    conflicts = 0
    for kg in kgs:
        for h, r, t in kg.triples:
            key = (h, r)
            if key in tail_of:
                if tail_of[key] != t:
                    conflicts += 1
                continue
            tail_of[key] = t
            merged.add_triple(h, r, t)
    return merged, conflicts


def build_jnn(news_docs: List[Dict],
              classifier,
              relation_names: List[str],
              featurizer=default_pair_featurizer,
              wordnet_kg: Optional[KnowledgeGraph] = None,
              dbpedia_kg: Optional[KnowledgeGraph] = None,
              ) -> Tuple[KnowledgeGraph, int]:
    
    news_kg = KnowledgeGraph()
    for h, r, t in extract_relations_dnn(news_docs, classifier,
                                         relation_names, featurizer):
        news_kg.add_triple(h, r, t)
    sources = [k for k in (news_kg, wordnet_kg, dbpedia_kg)
               if k is not None]
    fused, conflicts = fuse_kgs(*sources)
    return fused, conflicts


def link_entities_by_surface_form(entities: List[str],
                                  kg: KnowledgeGraph,
                                  normalize: bool = True
                                  ) -> List[str]:
    
    names = (normalize_japanese_entities(entities) if normalize
             else [e.strip() for e in entities])
    index = {e.lower(): e for e in kg.entity2idx}
    linked = []
    for n in names:
        if n.lower() in index:
            linked.append(index[n.lower()])
    return linked


def compute_link_quality(annotated_entities: List[str],
                         extracted_entities: List[str],
                         kg: KnowledgeGraph) -> Dict[str, float]:
    
    annotated = set(normalize_japanese_entities(annotated_entities))
    extracted = set(normalize_japanese_entities(extracted_entities))
    kg_names = set(kg.entity2idx)
    coverage = (len(annotated & kg_names) / len(annotated)
                if annotated else 0.0)
    matched = extracted & kg_names
    hit_rate = (len(matched & annotated) / len(matched)
                if matched else 0.0)
    return {"coverage": coverage, "hit_rate": hit_rate}


def build_english_kg_from_wikipedia(articles_path: str,
                                    out_path: str) -> KnowledgeGraph:
    
    with open(articles_path, encoding="utf-8") as f:
        articles = json.load(f)
    kg = build_kg_from_wikipedia(articles)
    kg.save(out_path)
    return kg


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="English knowledge-graph construction "
                    "(paper Sec. IV, serves WT-WT)")
    parser.add_argument("--articles", required=True,
                        help="JSON file of Wikipedia articles "
                             "(list of {title, text})")
    parser.add_argument("--out", required=True,
                        help="output path for the pickled KG")
    args = parser.parse_args()

    kg = build_english_kg_from_wikipedia(args.articles, args.out)
    print(f"saved KG with {len(kg.entity2idx)} entities and "
          f"{len(kg.triples)} triples to {args.out}")
