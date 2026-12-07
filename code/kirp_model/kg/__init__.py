from .construction import (
    KnowledgeGraph, build_kg_from_wikipedia,
    JAPANESE_ALIAS_MAP, normalize_japanese_entities,
    extract_entities_mecab, default_pair_featurizer,
    extract_relations_dnn, fuse_kgs, build_jnn,
    link_entities_by_surface_form, compute_link_quality,
)
from .injection import (
    GATLayer, GATEncoder, DistMultDecoder, EdgeLoss,
    GraphAutoencoder, EntityReorganizer, RelationClassifier,
    sample_negative_triples,
)
