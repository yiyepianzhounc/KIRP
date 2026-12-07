

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

DOMAINS: tuple = ("society", "politics", "diplomacy", "economy")


# assigned at corpus-construction time on the data side.
TOPIC_TO_DOMAIN: Dict[str, str] = {
    "SD": "society",
    "RUW": "diplomacy",
    "USP": "politics",
    "IAT": "economy",
}


@dataclass
class Passage:
    
    text: str
    doc_id: str
    domain: str
    chunk_id: int
    parent_text: str = ""


def _split_paragraphs(text: str) -> List[str]:
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    return paragraphs or ([text.strip()] if text.strip() else [])


def _small_chunks(paragraphs: List[str], small_size: int
                  ) -> List[str]:
    
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for p in paragraphs:
        if current and current_len + len(p) > small_size:
            chunks.append("\n".join(current))
            current, current_len = [], 0
        current.append(p)
        current_len += len(p)
    if current:
        chunks.append("\n".join(current))
    return chunks


class NewsCorpus:
    

    def __init__(self, passages: Optional[List[Passage]] = None):
        self.passages: List[Passage] = passages or []

    @classmethod
    def from_documents(cls, documents: List[Dict],
                       small_size: int = 200,
                       parent_window: int = 1) -> "NewsCorpus":
        
        corpus = cls()
        for doc in documents:
            doc_id = str(doc.get("id", ""))
            domain = str(doc.get("domain", "")).strip().lower()
            if domain not in DOMAINS:
                domain = ""
            chunks = _small_chunks(
                _split_paragraphs(str(doc.get("text", ""))), small_size)
            for i, chunk in enumerate(chunks):
                lo = max(0, i - parent_window)
                hi = min(len(chunks), i + parent_window + 1)
                parent = "\n".join(chunks[lo:hi])
                corpus.passages.append(Passage(
                    text=chunk, doc_id=doc_id, domain=domain,
                    chunk_id=i, parent_text=parent))
        return corpus

    def by_domain(self, domain: str) -> List[Passage]:
        return [p for p in self.passages if p.domain == domain]

    def __len__(self) -> int:
        return len(self.passages)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([p.__dict__ for p in self.passages], f,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "NewsCorpus":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls([Passage(**d) for d in data])
