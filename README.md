# KIRP: Knowledge-Injected Reflective Prompting for Zero-Shot Stance Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)

This repository accompanies the paper **"Zero-shot Tweet-Level Stance Detection Enhanced by External Knowledge and Reflective Chain-of-Thought Reasoning"**. It contains the full implementation of the KIRP framework, detailed dataset documentation, and case studies.

---

> ⚠️ **Data Availability Notice**  
> The KIRP-D dataset and the accompanying knowledge graph cover politically sensitive topics (including international conflicts, elections, and trade disputes). After careful consideration of social and ethical implications, the raw data and the knowledge graph are currently undergoing anonymization and will be publicly released once the process is complete. We recognize the potential risks of misuse, re-identification, or misinterpretation of stance-labeled political content.  
>  
> However, this repository provides **complete documentation** of the dataset structure, annotation methodology, and statistics to ensure the reproducibility of our experimental design. Researchers interested in the dataset for non-commercial academic purposes may contact the corresponding author.  
>  
> The model code in `code/kirp_model/` is fully open-source and can be used with any stance detection dataset following the data format described below.

---

## KIRP Framework Overview

KIRP addresses three core challenges in zero-shot tweet-level stance detection:

| Challenge | KIRP Solution | Module |
|---|---|---|
| Context sparsity in short tweets | External knowledge graph injection | `kg/` |
| Implicit target identification | Entity reorganization + Reflective CoT | `kg/` + `cot/` |
| "Neutral" vs. "Irrelevant" distinction | Stance contrastive learning + iterative prototype network | `contrastive/` + `prototype/` |

### Model Architecture

<p align="center">
  <img src="assets/modelnewnew.png" alt="KIRP Model Architecture" width="100%">
</p>

> [Click here to view the full-resolution PDF](assets/modelnewnew.pdf)

The KIRP framework consists of three core components. **(1) External Knowledge Injection & Entity Reorganization** (left): a knowledge graph $G$ is constructed from Wikipedia and news sources. For each input, a 2-hop subgraph $G'$ is extracted and encoded by a 2-layer, 4-head GAT. Equivalent entities sharing relations with common neighbors are substituted to generate augmented $\langle\text{text}, \text{target}\rangle$ pairs. **(2) Reflective Chain-of-Thought Reasoning** (center): a three-stage prompting chain grounds a logical chain on the knowledge graph for each of the four hypothetical stances, verifies each chain premise against locatable evidence (KG hard / RAG semi-hard / LLM soft, never alone), and rescues unresolved instances through entity substitution — honestly outputting ``unverifiable'' when no hypothesis is supported, yielding rich `[DATA] text [SEP] target [CHAIN] ... [SEP] [EVIDENCE] ...` representations. **(3) Stance Contrastive Learning & Prototype Network** (right): BERT encodes the concatenated outputs, KG features are fused via a linear projection, and a stance-aware contrastive loss pulls same-stance samples together. Finally, three 2-way K-shot prototypical networks classify samples iteratively: FAN/I (relevant vs. irrelevant), FA/N (polarised vs. neutral), and F/A (favor vs. against).

### Key Design Decisions

**External Knowledge Injection (§5.2)**. Entities from each tweet are linked to a knowledge graph $G$: the Japanese news KG **JNN** serves KIRP-D, and the English Wikipedia graph serves WT-WT, with no cross-lingual entity alignment. A 2-layer, 4-head GAT encoder produces entity representations $h_x \in \mathbb{R}^{N \times 128}$. A DistMult decoder scores triples via $s(v_p, r, v_q) = \sigma(h_v^\top W_r h_q)$, trained with binary cross-entropy over positive and corrupted negative triples. Equivalent entities (sharing the same relation with a common neighbor) are substituted to generate augmented training pairs.

**Knowledge Graph Construction (§4)**. The two language-side graphs are built separately. The Japanese **JNN** pipeline (in `kg/construction.py`): (1) crawl 1,800 news reports covering 23 topics from nine major Japanese news media (NHK, Asahi, Mainichi, Yomiuri, Nikkei, Sankei, Nikkan Kogyo, Tokyo Shimbun, Kyodo); (2) recognize named entities with MeCab (`extract_entities_mecab`, a dictionary-based Japanese morphological analyzer) and extract relations between entity pairs with a DNN whose softmax head maps contextual features to relation categories (`RelationClassifier` in `kg/injection.py`, `extract_relations_dnn`); (3) fuse the triples with Japanese WordNet and Japanese DBpedia through knowledge merging and consistency checks (`fuse_kgs`), deliberately without entity alignment. The English-side graph is built from English Wikipedia articles (`build_kg_from_wikipedia`). Text-side entities are recognized by MeCab for Japanese and extracted by the LLM for English, matched to KG entities by surface form (`link_entities_by_surface_form`); Japanese entities are normalized by merging aliases, abbreviations, orthographic variants, and katakana transliterations (`normalize_japanese_entities`). Link quality is measured by entity coverage and entity hit rate (`compute_link_quality`).

**Reflective Chain-of-Thought (§5.3)**. The three-stage prompting chain (in `cot/prompting.py`, `cot/rescue.py`, `rag/`) runs for all four hypothetical stances ($S_p \in \{\text{Favor}, \text{Against}, \text{Neutral}, \text{Irrelevant}\}$): **Stage 1 — chain generation** builds one graph-grounded logical chain per hypothesis (existing graph edges or explicitly marked `[HYPOTHESIZED]` edges), without judging whether $S_p$ is correct; **Stage 2 — evidence verification** checks each chain premise against locatable evidence under the eligibility rule — KG edges (hard) and retrieved news passages (semi-hard) can settle a verdict, the LLM's internal knowledge (soft) can never settle one by itself, serving instead primarily to connect graph relations — and issues a 3-state verdict (verified / rejected / unverifiable); **Stage 3 — entity-substitution rescue** substitutes text entities with related entities (equivalent or opposing/competing, within four hops) and re-runs Stages 1–2, deriving the stance of the original text through the flip heuristic (opposing relations flip, equivalent relations preserve). The unique verified chain determines the label $S_L$; otherwise the rescue attempts a heuristic label; instances that remain unresolved are output as ``unverifiable'' and counted as errors. Verified chains yield main training samples labeled $S_L$; rejected chains yield counterfactual samples labeled with their own hypothesis $S_p$; heuristic and unverifiable instances do not participate in training. Verified hypothetical edges are stored in an independent cache layer (never the KG body), admitted only after at least three independent corroborations.

**Stance Contrastive Learning (§5.4)**. BERT encodes the augmented sample as `[DATA] text [SEP] target [CHAIN] chain triples and predicates [SEP] [EVIDENCE] evidence summary`, and the `[CLS]` representation is fused with mean-pooled KG features via a linear projection. A projection head $g: \mathbb{R}^{768} \to \mathbb{R}^{128}$ maps the fused features to an L2-normalized space where a stance-aware supervised contrastive loss (InfoNCE, $\tau = 0.07$) pulls same-stance samples together and pushes different-stance samples apart.

**Iterative Prototype Network (§5.5)**. Three 2-way, K-shot ($K=5$) prototypical networks implement four-class classification via a cascade:
1. **FAN/I**: Classifies whether the text is topic-related. Irrelevant samples exit immediately.
2. **FA/N**: Classifies whether the remaining text expresses stance polarity. Neutral samples exit.
3. **F/A**: Classifies the remaining polarised text as Favor or Against.

Each layer uses squared Euclidean distance to prototypes computed as class-conditional means of support set features. The total training objective is $L = 0.1 L_{G'} + L_s + L_{\text{proto}}$.

---

## Repository Structure

```
KIRP_repo/
├── README.md                  # This file
├── DATASET.md                 # Dataset description & statistics (data NOT publicly released)
├── CASE_STUDY.md              # Full CoT prompt chain case studies
├── PERTURBATION_STUDY.md      # Archived perturbation experiment (removed from the paper per R3#3)
├── LICENSE                    # MIT License
├── .gitignore
├── code/
│   └── kirp_model/            # KIRP framework implementation
│       ├── config.py          # Hyperparameter configuration
│       ├── model.py           # Main KIRP model (integration of all modules)
│       ├── train.py           # Training pipeline (KG pre-training + joint training)
│       ├── splits.py          # Target-level nested leave-one-out splits
│       ├── inference.py       # Zero-shot inference interface
│       ├── requirements.txt   # Python dependencies
│       ├── kg/                # Knowledge Graph construction & injection
│       │   ├── construction.py   # KG building, subgraph extraction, entity equivalence
│       │   └── injection.py      # GAT encoder, DistMult decoder, EdgeLoss, entity reorganization
│       ├── cot/               # Reflective Chain-of-Thought prompting
│       │   └── prompting.py      # 3-stage CoT engine with prompt templates
│       ├── encoder/           # BERT encoder wrapper
│       │   └── bert_encoder.py
│       ├── contrastive/       # Stance-aware contrastive learning
│       │   └── stance_cl.py      # Supervised InfoNCE loss + projection head
│       └── prototype/         # Iterative prototype network
│           └── network.py        # 3-layer 2-way prototype network + episodic sampling
└── data/
    └── README.md              # Data format specification (placeholder)
```

---

## Evaluation Protocol

KIRP follows a **target-level nested leave-one-out protocol** (paper Sec. 5.1):

- Each target (topic for KIRP-D, company for WT-WT) serves once as the
  **zero-shot test target**, whose data are fully excluded from training
  and validation.
- Within the remaining targets, one is held out as the **validation
  target** and the other two form the **training set** — training,
  validation, and test targets are mutually disjoint.
- The prototypical network's **support set** is built exclusively from
  the training targets (K=5 examples per class); no evaluation instance
  is ever used as support.
- All models are evaluated with the **final four-class macro F1**;
  per-target F1 and their average are reported as mean±std over
  multiple random seeds (`cfg.train.seeds`).

`python train.py` runs the full protocol via `splits.nested_loto_folds`
and `run_nested_loto`: it loads `data/full.json` (or merges
`train/val/test.json`), trains one model per inner configuration, selects
the best validation configuration per seed, and reports per-target macro
F1.

---

## KIRP-D Dataset

### Data Availability

**The KIRP-D dataset is not publicly released** due to ethical considerations. The dataset contains politically sensitive content spanning international conflicts, electoral politics, and trade disputes. Releasing stance-labeled data on these topics could pose risks including:

- Misuse for political propaganda or disinformation campaigns
- Re-identification of individuals through quoted tweet content
- Misinterpretation of stance annotations as endorsements of particular viewpoints

Researchers interested in the dataset for **non-commercial academic purposes** may contact the corresponding author (Haizhou Wang, whzh.nc@scu.edu.cn) to discuss data access under a research agreement.

### Dataset Description

Despite the data not being publicly released, we provide full documentation of its structure, construction methodology, and statistics to enable reproducibility of the experimental design.

**Basic Information**:
- **Language**: Japanese
- **Source**: X (formerly Twitter)
- **Total Annotations**: 43,909 (four-class, all manually annotated from naturally collected tweets)
- **Topics**: Sewage Discharge, Russia-Ukraine War, US Presidential Election, Impose Additional Tariffs
- **Domains**: Social, Political, Diplomatic, Economic
- **Annotation**: Three-party manual annotation, Fleiss' $\kappa \ge 0.9$

**Data Format** (for reference):

```json
{
  "text": "Original Japanese tweet text",
  "target": "Stance target (e.g., 'sewage discharge', 'Trump')",
  "label": 0,
  "topic": "SD",
  "domain": "Social"
}
```

**Label Mapping**: `0` = Favor, `1` = Against, `2` = Neutral, `3` = Irrelevant

**Topic Codes**: `SD` = Sewage Discharge, `RUW` = Russia-Ukraine War, `USP` = US Presidential Election, `IAT` = Impose Additional Tariffs

For complete documentation including class distributions, collection keywords, annotation guidelines, and the validity analysis of Irrelevant-class annotation, see [DATASET.md](DATASET.md).

### Using the Code with Your Own Dataset

The KIRP model code in `code/kirp_model/` is **dataset-agnostic**. To train with your own stance detection data:

1. Prepare your data in the JSON format described above
2. Build or load a knowledge graph relevant to your domain using `kg/construction.py`
3. Configure paths and hyperparameters in `config.py`
4. Train with `python train.py`
5. Run zero-shot inference with `python inference.py`

### Entity Reorganization Ablations (paper Table 6)

The component ablations M\Reorg and M\Reorg-RAND are controlled by two
config switches in `config.py` (`kg` section):

- `use_entity_reorganization=False` removes the entity reorganization
  augmentation entirely (M\Reorg), while KG injection (GAE/DistMult
  graph features) is kept;
- `reorg_strategy="random"` replaces the equivalent-entity substitution
  with random noun substitution sampled from the KG entity set at the
  same frequency (M\Reorg-RAND); the default is `"equivalent"`.

Both switches are honored by `model.augment_via_entity_reorganization`
and `kg.EntityReorganizer.reorganize`. The offline augmentation
pipeline (`augment.py`) expands every instance with the reorganized
variants before running the reflective chain (paper Sec. 5.2: "These
augmented pairs are then passed to the reflective CoT module"); pass
`--no-reorg` to disable and `--reorg-strategy random` for the RAND
variant. To export substitution samples for the human/LLM quality
evaluation (paper Table 7), run:

```bash
python export_reorg_samples.py --data ../data/val.json --kg ../data/kg.pkl --n 100 --out reorg_samples.jsonl
```

### LLM Prompting Baselines (paper Table 4)

The four prompting modes — direct, standard CoT, ToC
(weinzierl2024tree, CoE + C-CoCV), and RCoT — are implemented in
`cot/baselines.py`. Run one mode over a labeled dataset with:

```bash
# credentials via environment variables (nothing hardcoded)
export LLM_API_KEY=...          # or LLM_BASE_URL=... for other providers
python cot/baselines.py --mode toc --model gpt-4o \
    --data ../data/val.json --out toc_preds.jsonl \
    --n 5 --temperature 0.7 --cache-dir .cache
```

The runner samples `--n` runs per instance, reports the macro F1 as
mean±std, and writes per-instance predictions to a JSONL file. The
dense branch of the hybrid retriever (paper Sec. IV: sparse + dense
matching) uses Sentence-BERT
(`paraphrase-multilingual-MiniLM-L12-v2` by default, override with
`--dense-model`; pass an empty string to disable); the RAG-capable
scripts (`augment.py`, `cot/baselines.py`, `experiments/stats_cot.py`)
all accept this flag. LLM
responses are cached by prompt MD5 (`--cache-dir`); note that the
cache is automatically disabled when `--n > 1` so that the sampled
runs stay stochastic (with the cache enabled they would collapse to
one identical response and std would be 0). The RCoT mode returns the
hypothesis of the unique chain verified by Stage 2; when zero or
multiple chains are verified, the Stage-3 entity-substitution rescue
is attempted, and instances that remain unresolved are output as
``unverifiable`` and counted as errors.

### Experiment Scripts (`experiments/`)

Analysis and evaluation scripts for the paper's experiments live in
`experiments/` (run from `code/kirp_model/`):

| Script | Purpose |
|---|---|
| `experiments/stats_cot.py` | CoT reasoning statistics (paper Sec. 6.6, Table 9: verdict accuracy and accepted-label accuracy) |
| `experiments/export_reorg_samples.py` | Export entity-reorganization substitution samples for the human/LLM quality evaluation |
| `experiments/explicitness.py` | Target-explicitness annotation (paper Sec. 6.2: rule matching → LLM re-check → human inspection) |
| `experiments/stratified_eval.py` | Stratified macro F1 (Explicit / Implicit / Natural Irrelevant) and the four-class confusion matrix with N→I / I→N rates |
| `experiments/confusion_heatmap.py` | Confusion-matrix heatmap figures (paper Fig. on Neutral--Irrelevant confusion) |
| `experiments/significance.py` | Paired t-test report for key comparisons (paper Sec. 6.1, p < 0.01) |
| `experiments/link_quality.py` | Entity-linking coverage / hit-rate report (paper Sec. IV) |

For the 19 third-party model baselines of Table III (implementation
sources and the adaptation protocol), see `BASELINES.md`. The English
knowledge graph for WT-WT is built with
`python kg/construction.py --articles wiki_articles.json --out kg_en.pkl`
(paper Sec. IV, English side).

Example pipeline for the stratified evaluation:

```bash
# 1. run a baseline over the test set (n sampled runs)
python cot/baselines.py --mode rcot --model gpt-4o --data ../data/test.json \
    --out rcot_preds.jsonl --n 5 --temperature 0.7 --cache-dir .cache

# 2. annotate target explicitness
python experiments/explicitness.py --data ../data/test.json \
    --out explicitness.jsonl --use-llm --cache-dir .cache

# 3. stratified F1 + confusion matrix
python experiments/stratified_eval.py --data ../data/test.json \
    --preds rcot_preds.jsonl --explicitness explicitness.jsonl
```

---

## Installation & Quick Start

```bash
# Clone and install
cd code/kirp_model
pip install -r requirements.txt
```

```python
from model import KIRP
from kg import KnowledgeGraph
from config import KIRPConfig

# Build your own knowledge graph
kg = KnowledgeGraph()
kg.add_triple("golf course", "instance_of", "sports facility")
kg.add_triple("football field", "instance_of", "sports facility")
# ... add domain-relevant triples

# Initialize model with your LLM API client
cfg = KIRPConfig()
model = KIRP(cfg, kg, llm_client=your_llm_client)

# Train
# python train.py

# Zero-shot inference with few-shot support examples
from inference import KIRPInference
infer = KIRPInference("checkpoints/best.pt", "data/kg.pkl")
result = infer.predict_single(
    "The government's environmental policies are insufficient.",
    "environmental protection",
    support_examples=[
        ("Nuclear energy is harmful.", "nuclear policy", 1),
        ("Free trade benefits all nations.", "trade policy", 0),
        ("The meeting is scheduled for tomorrow.", "trade policy", 3),
        ("Both arguments have merit.", "nuclear policy", 2),
    ]
)
print(result)  # e.g., "Against"
```

---

## Documentation

| Document | Content |
|---|---|
| [DATASET.md](DATASET.md) | Full dataset description, statistics, annotation methodology, validity analysis |
| [CASE_STUDY.md](CASE_STUDY.md) | Complete 3-stage Reflective CoT prompt chains with analysis |
| `code/kirp_model/` | Source code with per-module documentation |

---


