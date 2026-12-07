

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class KGConfig:
    
    # Wikipedia dump / API
    wiki_lang: str = "ja"
    # k-hop neighborhood for subgraph extraction
    k_hop: int = 2
    # GAT encoder
    gat_hidden_dim: int = 256
    gat_out_dim: int = 128
    gat_heads: int = 4
    gat_dropout: float = 0.2
    # DistMult decoder
    distmult_embed_dim: int = 128
    # EdgeLoss negative sampling ratio
    neg_sample_ratio: float = 1.0
    # maximum entities per subgraph
    max_subgraph_entities: int = 500
    # Entity reorganization augmentation (paper Sec. V-B and the
    # component ablation variants M\Reorg / M\Reorg-RAND)
    use_entity_reorganization: bool = True
    reorg_strategy: str = "equivalent"   # "equivalent" | "random"

@dataclass
class CoTConfig:
    
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    # hypothetical stance values S_p
    stance_values: tuple = ("Favor", "Against", "Neutral", "Irrelevant")
    # graph preparation for Stage-1 chain grounding
    subgraph_hops: int = 3
    subgraph_max_triples: int = 300

@dataclass
class RAGConfig:
    
    # path to the chunked news corpus JSON (NewsCorpus.save)
    corpus_path: str = ""
    # optional domain preference applied in reranking
    domain: str = ""
    top_k: int = 3
    rerank_top_n: int = 20
    # Sentence-BERT model name for the dense retrieval branch
    # (paper Sec. IV: sparse + dense matching); "" = sparse-only
    dense_model: str = "paraphrase-multilingual-MiniLM-L12-v2"

@dataclass
class RescueConfig:
    
    enabled: bool = True
    k_hop: int = 4
    max_entities: int = 5
    max_candidates_per_entity: int = 5
    max_attempts: int = 8

@dataclass
class EncoderConfig:
    
    model_name: str = "cl-tohoku/bert-base-japanese-v2"
    max_seq_length: int = 256
    hidden_dropout_prob: float = 0.1
    # [CLS] token pooled output dim
    output_dim: int = 768

@dataclass
class ContrastiveConfig:
    
    temperature: float = 0.07
    proj_dim: int = 128

@dataclass
class PrototypeConfig:
    
    n_way: int = 2               # 2-way per layer
    k_shot: int = 5              # support samples per class
    n_query: int = 15            # query samples per class
    distance_metric: str = "euclidean"  # euclidean | cosine

@dataclass
class TrainConfig:
    
    
    seeds: tuple = (42, 43, 44)
    # Must be >= num_classes * (k_shot + n_query) so that every
    
    # episodic prototype network (ClassBalancedBatchSampler).
    batch_size: int = 256
    learning_rate: float = 2e-5
    bert_lr: float = 2e-5
    kg_lr: float = 1e-4
    proto_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_epochs: int = 50
    early_stop_patience: int = 5
    grad_clip: float = 1.0
    # Mixed precision
    use_amp: bool = True
    # GPU
    device: str = "cuda"

@dataclass
class KIRPConfig:
    
    kg: KGConfig = field(default_factory=KGConfig)
    cot: CoTConfig = field(default_factory=CoTConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    rescue: RescueConfig = field(default_factory=RescueConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    contrastive: ContrastiveConfig = field(default_factory=ContrastiveConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # Paths
    data_dir: str = "./data"
    kg_cache_dir: str = "./cache/kg"
    cot_cache_dir: str = "./cache/cot"
    checkpoint_dir: str = "./checkpoints"
    # inferred-edge cache (independent layer, never the KG body)
    edge_cache_path: str = "./cache/edge_cache.json"
    # Stance label mapping: {F:0, A:1, N:2, I:3}
    num_classes: int = 4
    label2id: dict = field(default_factory=lambda: {
        "Favor": 0, "Against": 1, "Neutral": 2, "Irrelevant": 3
    })
    id2label: dict = field(default_factory=lambda: {
        0: "Favor", 1: "Against", 2: "Neutral", 3: "Irrelevant"
    })
