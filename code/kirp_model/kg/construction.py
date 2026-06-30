"""
Knowledge Graph Construction
- Extract seed terms from Wikipedia and news sources
- Build structured knowledge graph G as (head, relation, tail) triples
- Support subgraph extraction via k-hop neighborhood retrieval
"""

import re
import json
import pickle
from pathlib import Path
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Set, Optional

import torch
from tqdm import tqdm


class KnowledgeGraph:
    """
    Structured knowledge graph G built from Wikipedia / news triples.
    Internal storage:
        - triples: List[(head, rel, tail)]
        - entity2idx, rel2idx: bidirectional mapping
        - adj: {head_idx: [(tail_idx, rel_idx)]}
        - rev_adj: {tail_idx: [(head_idx, rel_idx)]}
    """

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

    # ------------------------------------------------------------------
    # Subgraph extraction -- k-hop neighbourhood  (Sec 4.2)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Equivalent entity lookup (Sec 4.2)
    # Two entities are equivalent if they share the same relation type
    # with a common neighbour entity.
    # e.g. <golf_course, instance_of, sports_facility>
    #      <football_field, instance_of, sports_facility>
    # ------------------------------------------------------------------

    def find_equivalent_entities(self, entity: str) -> List[str]:
        if entity not in self.entity2idx:
            return []
        e_idx = self.entity2idx[entity]
        equivalents: Set[str] = set()

        # (a) e --rel--> tail : find other heads that share same (rel, tail)
        for tail_idx, rel_idx in self.adj.get(e_idx, []):
            for head_idx, r_idx in self.rev_adj.get(tail_idx, []):
                if r_idx == rel_idx and head_idx != e_idx:
                    equivalents.add(self.idx2entity[head_idx])

        # (b) head --rel--> e : find other tails that share same (rel, head)
        for head_idx, rel_idx in self.rev_adj.get(e_idx, []):
            for tail_idx, r_idx in self.adj.get(head_idx, []):
                if r_idx == rel_idx and tail_idx != e_idx:
                    equivalents.add(self.idx2entity[tail_idx])

        return sorted(equivalents)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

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
    """Build KG from Wikipedia-style article texts via regex triple extraction."""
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
