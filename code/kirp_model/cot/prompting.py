

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Protocol, Tuple

STANCE_VALUES: Tuple[str, ...] = ("Favor", "Against", "Neutral",
                                  "Irrelevant")



# Data structures


@dataclass
class ChainEdge:
    
    head: str
    relation: str
    tail: str
    status: str = "graph"        # "graph" | "hypothesized"
    reason: str = ""             # one-sentence justification (hypothesized)


@dataclass
class Chain:
    
    stance_hypothesis: str
    chain_type: str = "no_chain"
    edges: List[ChainEdge] = field(default_factory=list)
    entities_used: List[str] = field(default_factory=list)
    premise: str = ""            # key factual premise the chain asserts
    stance_logic: str = ""       # how the premise supports S_p


@dataclass
class Evidence:
    
    proposition: str
    source_tier: str
    source_ref: str = ""
    direction: str = "uncertain"


@dataclass
class Verdict:
    
    verdict: str = "unverifiable"    # "verified" | "rejected" | "unverifiable"
    evidence: List[Evidence] = field(default_factory=list)
    justification: str = ""


@dataclass
class ChainResult:
    
    chain: Chain
    verdict: Verdict
    located: List[Evidence] = field(default_factory=list)


@dataclass
class Outcome:
    
    kind: str
    label: Optional[str]
    text: str = ""
    target: str = ""
    results: List[ChainResult] = field(default_factory=list)
    chain: Optional[Chain] = None
    evidence_summary: Optional[str] = None
    flip_note: Optional[str] = None


@dataclass
class Sample:
    
    text: str                    # serialized [DATA]...[EVIDENCE]
    label: str
    sample_type: str
    participate_in_training: bool



# Evidence provider interfaces


class RAGEvidenceProvider(Protocol):
    

    def retrieve(self, query: str, top_k: int = 3) -> List[Evidence]: ...


class InferredEdgeCache(Protocol):
    

    def add_corroboration(self, edge: ChainEdge,
                          instance_key: Optional[str] = None) -> None: ...

    def is_admitted(self, head: str, relation: str,
                    tail: str) -> bool: ...


class KGEvidenceProvider:
    

    def __init__(self, kg):
        self.kg = kg

    def query_edge(self, head: str, relation: str,
                   tail: str) -> List[Evidence]:
        
        exact: List[Evidence] = []
        same_pair: List[Evidence] = []
        for h, r, t in self.kg.triples:
            if h == head and t == tail:
                if r == relation or relation in r or r in relation:
                    exact.append(Evidence(
                        proposition=f"<{h}, {r}, {t}>",
                        source_tier="KG", source_ref="KG edge",
                        direction="support"))
                else:
                    same_pair.append(Evidence(
                        proposition=f"<{h}, {r}, {t}>",
                        source_tier="KG", source_ref="KG edge",
                        direction="uncertain"))
        return exact or same_pair



# Prompt templates


STAGE1_TEMPLATE = """You are an expert in stance detection working with a knowledge graph of (head entity, relation, tail entity) triples. For the given text and target, build ONE logical chain that connects the entities mentioned in the text to the target under the stance hypothesis [Stance]. Build the chain WITHOUT judging whether the hypothesis is actually correct: a counterfactual chain is just as valid an output.

[Text]: {text}
[Target]: {target}
[Stance hypothesis]: {stance}
[Knowledge subgraph] (head | relation | tail), the neighborhood around the text entities and the target:
{subgraph}

Rules:
1. Ground the chain on the subgraph whenever possible: cite existing edges or short paths (chain_type "direct_hit" or "indirect_path").
2. If the graph has no connecting path but common knowledge suggests a plausible link, propose at most TWO hypothetical edges (chain_type "hypothetical"). Each hypothetical edge must carry: a head entity, a natural-language relation predicate WITHOUT any positive/negative polarity marking, a tail entity, and a one-sentence reason why the edge is proposed.
3. If no connection can be established at all, output chain_type "no_chain" with empty edges.
4. State the key factual premise the chain asserts (premise) and one sentence of stance logic showing how the premise supports the hypothesis (stance_logic). Do not compute any polarity scores.

Output ONLY a JSON object in the following format:
{{
  "chain_type": "direct_hit | indirect_path | hypothetical | no_chain",
  "entities_used": ["entity1", "entity2"],
  "edges": [
    {{"head": "entity1", "relation": "natural-language predicate", "tail": "entity2", "status": "graph | hypothesized", "reason": "one sentence, only for hypothesized edges"}}
  ],
  "premise": "the key factual premise the chain asserts",
  "stance_logic": "one sentence explaining how the premise supports the stance hypothesis"
}}"""


STAGE2_TEMPLATE = """You are an evidence auditor for stance detection. Below is a logical chain generated for a stance hypothesis. Verify the chain's premise against the located evidence and issue a verdict.

[Text]: {text}
[Target]: {target}
[Stance hypothesis]: {stance}
[Chain]: {chain_text}
[Located evidence] (found by deterministic retrieval; each item carries a source tier):
{evidence_text}

Eligibility rule: a chain can be verified ONLY if at least one located piece of evidence from the knowledge graph (hard) or the retrieval corpus (semi-hard) supports its premise. Your internal knowledge (soft evidence) can NEVER settle a verdict by itself — a chain supported only by your internal knowledge must be output as unverifiable. A chain whose premise is contradicted by the evidence is rejected.

Output ONLY a JSON object in the following format:
{{
  "verdict": "verified | rejected | unverifiable",
  "evidence": [
    {{"proposition": "concrete claim", "source_tier": "KG | RAG | LLM", "source_ref": "edge triple or passage reference", "direction": "support | oppose | uncertain"}}
  ],
  "justification": "one or two sentences"
}}"""



# Parsing helpers


def _parse_json(text: str) -> Optional[dict]:
    
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
    return None


def _parse_chain(data: Optional[dict], stance: str,
                 raw: str) -> Chain:
    
    if data is None:
        return Chain(stance_hypothesis=stance, chain_type="no_chain",
                     premise=raw[:500])
    edges: List[ChainEdge] = []
    for e in data.get("edges", [])[:4]:
        if not isinstance(e, dict):
            continue
        head = str(e.get("head", "")).strip()
        relation = str(e.get("relation", "")).strip()
        tail = str(e.get("tail", "")).strip()
        if not head or not tail:
            continue
        status = e.get("status", "graph")
        if status not in ("graph", "hypothesized"):
            status = "graph"
        edges.append(ChainEdge(head=head, relation=relation, tail=tail,
                               status=status,
                               reason=str(e.get("reason", "")).strip()))
    chain_type = str(data.get("chain_type", "no_chain")).strip()
    if chain_type not in ("direct_hit", "indirect_path", "hypothetical",
                          "no_chain"):
        chain_type = ("hypothetical" if edges else "no_chain")
    entities = [str(x).strip() for x in data.get("entities_used", [])]
    return Chain(
        stance_hypothesis=stance,
        chain_type=chain_type,
        edges=edges,
        entities_used=[x for x in entities if x],
        premise=str(data.get("premise", "")).strip(),
        stance_logic=str(data.get("stance_logic", "")).strip(),
    )


def _parse_verdict(data: Optional[dict],
                   raw: str) -> Verdict:
    
    if data is None:
        m = re.search(r"(verified|rejected|unverifiable)",
                      raw, re.IGNORECASE)
        verdict = (m.group(1).lower() if m else "unverifiable")
        return Verdict(verdict=verdict, justification=raw[:500])
    verdict = str(data.get("verdict", "unverifiable")).strip().lower()
    if verdict not in ("verified", "rejected", "unverifiable"):
        verdict = "unverifiable"
    evidence: List[Evidence] = []
    for e in data.get("evidence", []):
        if not isinstance(e, dict):
            continue
        tier = str(e.get("source_tier", "LLM")).strip().upper()
        if tier not in ("KG", "RAG", "LLM"):
            tier = "LLM"
        direction = str(e.get("direction", "uncertain")).strip().lower()
        if direction not in ("support", "oppose", "uncertain"):
            direction = "uncertain"
        evidence.append(Evidence(
            proposition=str(e.get("proposition", "")).strip(),
            source_tier=tier,
            source_ref=str(e.get("source_ref", "")).strip(),
            direction=direction,
        ))
    return Verdict(verdict=verdict, evidence=evidence,
                   justification=str(data.get("justification", "")).strip())



# Reflective CoT Engine


class ReflectiveCoT:
    

    def __init__(self,
                 llm_client: Callable[[str], str],
                 kg=None,
                 rag_provider: Optional[RAGEvidenceProvider] = None,
                 edge_cache: Optional[InferredEdgeCache] = None,
                 model: str = "deepseek-chat",
                 temperature: float = 0.3,
                 max_tokens: int = 1024,
                 cache_dir: Optional[str] = None,
                 subgraph_hops: int = 3,
                 subgraph_max_triples: int = 300):
        self.llm = llm_client
        self.kg = kg
        self.rag_provider = rag_provider
        self.edge_cache = edge_cache
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.subgraph_hops = subgraph_hops
        self.subgraph_max_triples = subgraph_max_triples
        self.kg_provider = KGEvidenceProvider(kg) if kg is not None else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    
    
    # and the target, serialized for the Stage-1 prompt
    

    def build_subgraph_context(self, text: str,
                               target: str) -> str:
        
        if self.kg is None:
            return ""
        from kg.injection import EntityReorganizer
        extractor = EntityReorganizer(self.kg, llm_client=None)
        seeds = set(extractor.extract_key_entities(text))
        if target in self.kg.entity2idx:
            seeds.add(target)
        sub = self.kg.extract_subgraph(sorted(seeds),
                                       k_hop=self.subgraph_hops,
                                       max_entities=500)
        lines = [f"{h} | {r} | {t}"
                 for h, r, t in sub.triples[:self.subgraph_max_triples]]
        return "\n".join(lines) if lines else "(no triples around the "
        "given entities)"

    
    # Stage 1: graph-grounded logical chain generation
    

    def _generate_chain(self, text: str, target: str, stance: str,
                        subgraph_context: str) -> Chain:
        prompt = STAGE1_TEMPLATE.format(
            text=text, target=target, stance=stance,
            subgraph=subgraph_context or "(no subgraph provided)",
        )
        response = self._call_llm(prompt)
        return _parse_chain(_parse_json(response), stance, response)

    
    # Stage 2: evidence verification under the eligibility rule
    

    def _locate_evidence(self, chain: Chain, text: str,
                         target: str) -> List[Evidence]:
        
        located: List[Evidence] = []
        if self.kg_provider is not None:
            for edge in chain.edges:
                located.extend(self.kg_provider.query_edge(
                    edge.head, edge.relation, edge.tail))
        if self.rag_provider is not None:
            queries = [q for q in [chain.premise] if q]
            queries += [f"{e.head} {e.relation} {e.tail}"
                        for e in chain.edges
                        if e.status == "hypothesized"]
            for q in queries:
                located.extend(self.rag_provider.retrieve(q))
        if self.edge_cache is not None:
            for edge in chain.edges:
                if edge.status != "hypothesized":
                    continue
                if self.edge_cache.is_admitted(edge.head, edge.relation,
                                               edge.tail):
                    located.append(Evidence(
                        proposition=f"<{edge.head}, {edge.relation}, "
                        f"{edge.tail}> (independently corroborated)",
                        source_tier="KG",
                        source_ref="inferred-edge cache",
                        direction="support"))
                elif self.edge_cache.confidence(
                        edge.head, edge.relation, edge.tail) > 0.0:
                    # below the admission threshold: a single
                    # corroboration serves only as temporary evidence
                    # for the current instance and is soft-tier, so it
                    # can never settle a verdict by itself
                    located.append(Evidence(
                        proposition=f"<{edge.head}, {edge.relation}, "
                        f"{edge.tail}> (single corroboration, "
                        f"temporary evidence)",
                        source_tier="LLM",
                        source_ref="inferred-edge cache",
                        direction="support"))
        seen = set()
        deduped: List[Evidence] = []
        for ev in located:
            key = (ev.proposition, ev.source_ref)
            if key not in seen:
                seen.add(key)
                deduped.append(ev)
        return deduped

    @staticmethod
    def _chain_to_text(chain: Chain) -> str:
        if chain.chain_type == "no_chain" or not chain.edges:
            return "no chain (the chain generation stage could not "
            "establish any connection)"
        parts = []
        for e in chain.edges:
            s = f"{e.head} --{e.relation}--> {e.tail}"
            if e.status == "hypothesized":
                s += f" [HYPOTHESIZED: {e.reason}]"
            parts.append(s)
        parts.append(f"Premise: {chain.premise}")
        parts.append(f"Stance logic: {chain.stance_logic}")
        return "; ".join(parts)

    @staticmethod
    def _evidence_to_text(evidence: List[Evidence]) -> str:
        if not evidence:
            return "(none located)"
        lines = []
        for i, ev in enumerate(evidence, 1):
            ref = f" [{ev.source_ref}]" if ev.source_ref else ""
            lines.append(f"{i}. [{ev.source_tier}/{ev.direction}] "
                         f"{ev.proposition}{ref}")
        return "\n".join(lines)

    def _verify(self, text: str, target: str,
                chain: Chain) -> ChainResult:
        located = self._locate_evidence(chain, text, target)
        prompt = STAGE2_TEMPLATE.format(
            text=text, target=target, stance=chain.stance_hypothesis,
            chain_text=self._chain_to_text(chain),
            evidence_text=self._evidence_to_text(located),
        )
        response = self._call_llm(prompt)
        verdict = _parse_verdict(_parse_json(response), response)

        
        # knowledge can never settle a verdict by itself. A verified
        
        # that does not oppose the premise; KG edge matches count as
        
        # judges their direction in the verdict output).
        if verdict.verdict == "verified":
            locatable = [e for e in located
                         if e.direction in ("support", "uncertain")
                         and e.source_tier != "LLM"]
            if not locatable:
                verdict.verdict = "unverifiable"
                verdict.justification += (" [enforced: no located KG/RAG "
                                          "evidence supports the premise]")

        if verdict.verdict == "verified" and self.edge_cache is not None:
            instance_key = hashlib.md5(
                f"{text}|||{target}".encode("utf-8")).hexdigest()
            for edge in chain.edges:
                if edge.status == "hypothesized":
                    self.edge_cache.add_corroboration(
                        edge, instance_key=instance_key)
        return ChainResult(chain=chain, verdict=verdict, located=located)

    
    # Full pipeline for one <text, target> pair
    

    def process(self, text: str, target: str,
                stance_values: Optional[List[str]] = None,
                subgraph_context: Optional[str] = None
                ) -> List[ChainResult]:
        
        if stance_values is None:
            stance_values = list(STANCE_VALUES)
        if subgraph_context is None:
            subgraph_context = self.build_subgraph_context(text, target)
        results: List[ChainResult] = []
        for s_p in stance_values:
            chain = self._generate_chain(text, target, s_p,
                                         subgraph_context)
            results.append(self._verify(text, target, chain))
        return results

    
    
    

    @staticmethod
    def resolve(results: List[ChainResult]) -> Optional[str]:
        
        verified = [r for r in results
                    if r.verdict.verdict == "verified"]
        if len(verified) == 1:
            return verified[0].chain.stance_hypothesis
        return None

    def run_instance(self, text: str, target: str,
                     stance_values: Optional[List[str]] = None,
                     subgraph_context: Optional[str] = None,
                     rescue_fn: Optional[Callable] = None
                     ) -> Outcome:
        
        results = self.process(text, target, stance_values,
                               subgraph_context)
        label = self.resolve(results)
        if label is not None:
            return Outcome(kind="verified", label=label, text=text,
                           target=target, results=results)
        if rescue_fn is not None:
            rescued = rescue_fn(self, text, target, results)
            if rescued is not None:
                return rescued
        return Outcome(kind="unverifiable", label=None, text=text,
                       target=target, results=results)

    
    # Downstream sample serialization (paper Sec. V-D)
    

    @staticmethod
    def serialize(text: str, target: str, chain: Chain,
                  evidence_summary: str) -> str:
        
        chain_text = ReflectiveCoT._chain_to_text(chain)
        return (f"[DATA] {text} [SEP] {target} [CHAIN] {chain_text} "
                f"[SEP] [EVIDENCE] {evidence_summary}")

    @staticmethod
    def _evidence_summary(result: ChainResult) -> str:
        locatable = [e for e in result.located
                     if e.source_tier != "LLM"]
        if locatable:
            return ReflectiveCoT._evidence_to_text(locatable)
        return (f"verdict: {result.verdict.verdict}; "
                f"{result.verdict.justification}")

    def generate_training_samples(self, outcome: Outcome
                                  ) -> List[Sample]:
        
        samples: List[Sample] = []
        if outcome.kind == "verified":
            for r in outcome.results:
                if r.verdict.verdict == "verified":
                    samples.append(Sample(
                        text=self.serialize(outcome.text, outcome.target,
                                            r.chain,
                                            self._evidence_summary(r)),
                        label=r.chain.stance_hypothesis,
                        sample_type="main",
                        participate_in_training=True))
        if outcome.kind == "heuristic":
            if outcome.chain is not None:
                serialized = self.serialize(
                    outcome.text, outcome.target, outcome.chain,
                    outcome.evidence_summary or "")
                samples.append(Sample(
                    text=serialized, label=outcome.label or "",
                    sample_type="heuristic",
                    participate_in_training=False))
        # rejected chains of every outcome (verified, heuristic, or
        # unverifiable) yield counterfactual samples labeled with
        # their own hypothesis S_p (paper Sec. V-C/V-D)
        for r in outcome.results:
            if r.verdict.verdict == "rejected":
                samples.append(Sample(
                    text=self.serialize(outcome.text, outcome.target,
                                        r.chain,
                                        self._evidence_summary(r)),
                    label=r.chain.stance_hypothesis,
                    sample_type="counterfactual",
                    participate_in_training=True))
            # unverifiable chains: excluded from training
        return samples

    
    # LLM call with MD5 response cache (paper Sec. V-C)
    

    def _call_llm(self, prompt: str) -> str:
        cache_key = hashlib.md5(prompt.encode("utf-8")).hexdigest()
        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.json"
            if cache_file.exists():
                return json.loads(
                    cache_file.read_text(encoding="utf-8"))["response"]
        response = self.llm(prompt)
        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.json"
            cache_file.write_text(
                json.dumps({"response": response}, ensure_ascii=False),
                encoding="utf-8")
        return response
