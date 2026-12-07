

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .prompting import ChainEdge, Outcome, _parse_json

FLIP_MAP = {"Favor": "Against", "Against": "Favor"}

RESCUE_JUDGE_TEMPLATE = """You are an expert in stance detection working with a knowledge graph. Given a source entity mentioned in a tweet and a candidate entity from the graph neighborhood, classify the relation direction between them using the connecting graph path, so that an entity substitution can be interpreted.

[Source entity]: {source}
[Candidate entity]: {candidate}
[Connecting path] (actual graph triples with their edge directions):
{path_text}

Classify the relation as exactly one of:
- "opposing": the path indicates opposition or competition (e.g., the two entities are opponents, competitors, or on conflicting sides);
- "equivalent": the path indicates the two entities are interchangeable or stand for the same thing in this context;
- "unrelated": the path provides no such relation.

Output ONLY a JSON object:
{{"relation": "opposing | equivalent | unrelated", "reason": "one sentence"}}"""



# Inferred-edge cache (independent layer, never the KG body)


class InferredEdgeCache:
    

    def __init__(self, path: Optional[str] = None, threshold: int = 3):
        self.path = Path(path) if path else None
        self.threshold = threshold
        self.records: Dict[str, dict] = {}
        if self.path and self.path.exists():
            self.load()

    @staticmethod
    def _key(head: str, relation: str, tail: str) -> str:
        return "\t".join((head.strip().lower(),
                          relation.strip().lower(),
                          tail.strip().lower()))

    def add_corroboration(self, edge: ChainEdge,
                          evidence_tier: str = "KG",
                          instance_key: Optional[str] = None) -> None:
        
        key = self._key(edge.head, edge.relation, edge.tail)
        now = time.time()
        rec = self.records.get(key)
        if rec is None:
            rec = {
                "head": edge.head,
                "relation": edge.relation,
                "tail": edge.tail,
                "source_mark": "inferred",
                "evidence_tier": evidence_tier,
                "corroborations": 1,
                "instances": ([instance_key]
                              if instance_key is not None else []),
                "first_seen": now,
                "last_seen": now,
            }
            self.records[key] = rec
        else:
            if instance_key is not None:
                instances = rec.setdefault("instances", [])
                if instance_key not in instances:
                    instances.append(instance_key)
                rec["corroborations"] = len(instances)
            else:
                rec["corroborations"] = rec.get("corroborations", 1) + 1
            rec["last_seen"] = now
            rec["evidence_tier"] = evidence_tier
        if self.path:
            self.save()

    def is_admitted(self, head: str, relation: str,
                    tail: str) -> bool:
        rec = self.records.get(self._key(head, relation, tail))
        return rec is not None and rec["corroborations"] >= self.threshold

    def confidence(self, head: str, relation: str,
                   tail: str) -> float:
        rec = self.records.get(self._key(head, relation, tail))
        if rec is None:
            return 0.0
        return min(rec["corroborations"] / self.threshold, 1.0)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"threshold": self.threshold,
                        "records": list(self.records.values())},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")

    def load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.threshold = int(data.get("threshold", self.threshold))
        for rec in data.get("records", []):
            key = self._key(rec["head"], rec["relation"], rec["tail"])
            self.records[key] = rec



# Entity-substitution rescue


class EntitySubstitutionRescue:
    

    def __init__(self, kg,
                 llm_client=None,
                 k_hop: int = 4,
                 max_entities: int = 5,
                 max_candidates_per_entity: int = 5,
                 max_attempts: int = 8):
        self.kg = kg
        self.llm_client = llm_client
        self.k_hop = k_hop
        self.max_entities = max_entities
        self.max_candidates_per_entity = max_candidates_per_entity
        self.max_attempts = max_attempts

    
    # Candidate pool (deterministic retrieval, no keyword table)
    

    def _candidate_pool(self, entity: str
                        ) -> List[Tuple[str, str, List[Tuple[str, str, str]]]]:
        
        pool: List[Tuple[str, str, List[Tuple[str, str, str]]]] = [
            (name, "equivalent", []) for name in
            self.kg.find_equivalent_entities(entity)
        ][:self.max_candidates_per_entity]
        equivalents = {name for name, _, _ in pool}
        for name, path in self.kg.find_related_entities(
                entity, self.k_hop):
            if name in equivalents:
                continue
            pool.append((name, "neighborhood", path))
            if len(pool) >= self.max_candidates_per_entity:
                break
        return pool

    
    # Relation-direction judgment (LLM, no fixed keyword table)
    

    def _judge_relation(self, engine, source: str, candidate: str,
                        path: List[Tuple[str, str, str]]
                        ) -> Optional[str]:
        
        path_text = "; ".join(f"{h} --{r}--> {t}" for h, r, t in path) \
            if path else "(direct graph edge, see triples above)"
        prompt = RESCUE_JUDGE_TEMPLATE.format(
            source=source, candidate=candidate, path_text=path_text)
        response = engine._call_llm(prompt)
        data = _parse_json(response)
        if data is None:
            return None
        relation = str(data.get("relation", "")).strip().lower()
        if relation not in ("opposing", "equivalent", "unrelated"):
            return None
        return relation

    @staticmethod
    def _apply_flip(relation: str, substituted_label: str
                    ) -> Optional[str]:
        
        if relation == "equivalent":
            return substituted_label
        if relation == "opposing":
            return FLIP_MAP.get(substituted_label)
        return None

    
    # Rescue entry point
    

    def _extract_entities(self, text: str, target: str) -> List[str]:
        from kg.injection import EntityReorganizer
        extractor = EntityReorganizer(self.kg,
                                      llm_client=self.llm_client)
        entities = []
        target_low = target.strip().lower()
        for ent in extractor.extract_key_entities(text):
            ent_low = ent.lower()
            # never replace the target (paper Sec. V-C constraint)
            if (ent_low == target_low or target_low in ent_low
                    or ent_low in target_low):
                continue
            entities.append(ent)
            if len(entities) >= self.max_entities:
                break
        return entities

    def __call__(self, engine, text: str, target: str,
                 results) -> Optional[Outcome]:
        attempts = 0
        for ent in self._extract_entities(text, target):
            for name, kind, path in self._candidate_pool(ent):
                if attempts >= self.max_attempts:
                    return None
                attempts += 1
                substituted = text.replace(ent, name)
                if substituted == text:
                    continue
                sub_results = engine.process(substituted, target)
                sub_label = engine.resolve(sub_results)
                if sub_label is None:
                    continue
                relation = ("equivalent" if kind == "equivalent"
                            else self._judge_relation(engine, ent, name,
                                                      path))
                if relation is None:
                    continue
                original_label = self._apply_flip(relation, sub_label)
                if original_label is None:
                    continue
                winner = [r for r in sub_results
                          if r.verdict.verdict == "verified"][0]
                path_note = (" via " + "; ".join(
                    f"{h}--{r}-->{t}" for h, r, t in path)) if path else ""
                flip_word = ("flipped" if relation == "opposing"
                             else "preserved")
                return Outcome(
                    kind="heuristic",
                    label=original_label,
                    text=text,
                    target=target,
                    results=results,
                    chain=winner.chain,
                    evidence_summary=engine._evidence_summary(winner),
                    flip_note=(f"entity substitution: {ent} -> {name} "
                               f"({relation}, stance {flip_word})"
                               f"{path_note}"),
                )
        return None
