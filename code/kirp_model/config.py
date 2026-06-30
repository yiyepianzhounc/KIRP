"""
KIRP: Zero-shot Stance Detection Configuration
Reference: "Zero-shot Tweet-Level Stance Detection Enhanced by
External Knowledge and Reflective Chain-of-Thought Reasoning"
"""

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class KGConfig:
    """Knowledge Graph construction & injection config."""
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

@dataclass
class CoTConfig:
    """Reflective Chain-of-Thought prompting config."""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    # hypothetical stance values S_p
    stance_values: tuple = ("Favor", "Against", "Neutral", "Irrelevant")
    # number of explanations per stage-1
    num_explanations: int = 3

@dataclass
class EncoderConfig:
    """BERT encoder config."""
    model_name: str = "cl-tohoku/bert-base-japanese-v2"
    max_seq_length: int = 256
    hidden_dropout_prob: float = 0.1
    # [CLS] token pooled output dim
    output_dim: int = 768

@dataclass
class ContrastiveConfig:
    """Stance-aware contrastive learning config."""
    temperature: float = 0.07
    proj_dim: int = 128

@dataclass
class PrototypeConfig:
    """Iterative Prototype Network config."""
    n_way: int = 2               # 2-way per layer
    k_shot: int = 5              # support samples per class
    n_query: int = 15            # query samples per class
    episodes_per_epoch: int = 100
    distance_metric: str = "euclidean"  # euclidean | cosine

@dataclass
class TrainConfig:
    """Training hyperparameters."""
    batch_size: int = 32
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
    """Master config aggregating all sub-configs."""
    kg: KGConfig = field(default_factory=KGConfig)
    cot: CoTConfig = field(default_factory=CoTConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    contrastive: ContrastiveConfig = field(default_factory=ContrastiveConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # Paths
    data_dir: str = "./data"
    kg_cache_dir: str = "./cache/kg"
    cot_cache_dir: str = "./cache/cot"
    checkpoint_dir: str = "./checkpoints"
    # Stance label mapping: {F:0, A:1, N:2, I:3}
    num_classes: int = 4
    label2id: dict = field(default_factory=lambda: {
        "Favor": 0, "Against": 1, "Neutral": 2, "Irrelevant": 3
    })
    id2label: dict = field(default_factory=lambda: {
        0: "Favor", 1: "Against", 2: "Neutral", 3: "Irrelevant"
    })
