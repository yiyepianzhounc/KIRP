# KIRP: Knowledge-Injected Reflective Prompting for Zero-Shot Stance Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)

This repository accompanies the paper **"Zero-shot Tweet-Level Stance Detection Enhanced by External Knowledge and Reflective Chain-of-Thought Reasoning"**. It contains the full implementation of the KIRP framework, detailed dataset documentation, and case studies.

---

> ⚠️ **Data Availability Notice**  
> The KIRP-D dataset and the accompanying knowledge graph cover politically sensitive topics (including international conflicts, elections, and trade disputes). After careful consideration of social and ethical implications, we have decided **not to publicly release the raw data or the knowledge graph** at this time. We recognize the potential risks of misuse, re-identification, or misinterpretation of stance-labeled political content.  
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
  <img src="assets/modelnew.png" alt="KIRP Model Architecture" width="100%">
</p>

> [Click here to view the full-resolution PDF](assets/modelnew.pdf)

The KIRP framework consists of three core components. **(1) External Knowledge Injection & Entity Reorganization** (left): a knowledge graph $G$ is constructed from Wikipedia and news sources. For each input, a 2-hop subgraph $G'$ is extracted and encoded by a 2-layer, 4-head GAT. Equivalent entities sharing relations with common neighbors are substituted to generate augmented $\langle\text{text}, \text{target}\rangle$ pairs. **(2) Reflective Chain-of-Thought Reasoning** (center): each augmented pair undergoes a 3-stage LLM prompting process — criteria generation ($T_{cri}$), reflection ($T_{ref}$), and correction ($T_{cor}$) — for all four hypothetical stances, yielding rich `[original data | criteria | stance]` representations. **(3) Stance Contrastive Learning & Prototype Network** (right): BERT encodes the concatenated outputs, KG features are fused via a linear projection, and a stance-aware contrastive loss pulls same-stance samples together. Finally, three 2-way K-shot prototypical networks classify samples iteratively: FAN/I (relevant vs. irrelevant), FA/N (polarised vs. neutral), and F/A (favor vs. against).

### Key Design Decisions

**External Knowledge Injection (§4.2)**. Entities from each tweet are linked to a Wikipedia-derived knowledge graph. A 2-layer, 4-head GAT encoder produces entity representations $h_x \in \mathbb{R}^{N \times 128}$. A DistMult decoder scores triples via $s(v_p, r, v_q) = \sigma(h_v^\top W_r h_q)$, trained with binary cross-entropy over positive and corrupted negative triples. Equivalent entities (sharing the same relation with a common neighbor) are substituted to generate augmented training pairs.

**Reflective Chain-of-Thought (§4.3)**. Extending the counterfactual ToC method, KIRP adds a third stage: after generating criteria and reflecting on their validity, the LLM replaces key entities to make the hypothetical stance coherent. Running this 3-stage process for all four hypothetical stances ($S_p \in \{\text{Favor}, \text{Against}, \text{Neutral}, \text{Irrelevant}\}$) yields 4 augmented training instances per original input. The LLM-generated label $S_L$ is determined by the reflection outcome: $S_L = S_p$ if Stage 2 judges $S_p$ reasonable; otherwise inferred from the correction.

**Stance Contrastive Learning (§4.4)**. BERT encodes the augmented text as `[DATA] text [SEP] target [CRITERIA] T_{cri}`, and the `[CLS]` representation is fused with mean-pooled KG features via a linear projection. A projection head $g: \mathbb{R}^{768} \to \mathbb{R}^{128}$ maps the fused features to an L2-normalized space where a stance-aware supervised contrastive loss (InfoNCE, $\tau = 0.07$) pulls same-stance samples together and pushes different-stance samples apart.

**Iterative Prototype Network (§4.5)**. Three 2-way, K-shot ($K=5$) prototypical networks implement four-class classification via a cascade:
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
├── LICENSE                    # MIT License
├── .gitignore
├── code/
│   └── kirp_model/            # KIRP framework implementation
│       ├── config.py          # Hyperparameter configuration
│       ├── model.py           # Main KIRP model (integration of all modules)
│       ├── train.py           # Training pipeline (KG pre-training + joint training)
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
- **Total Annotations**: 43,909 (three-class) + Irrelevant labels via recombination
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

For complete documentation including class distributions, collection keywords, annotation guidelines, and the validity analysis of Irrelevant label generation, see [DATASET.md](DATASET.md).

### Using the Code with Your Own Dataset

The KIRP model code in `code/kirp_model/` is **dataset-agnostic**. To train with your own stance detection data:

1. Prepare your data in the JSON format described above
2. Build or load a knowledge graph relevant to your domain using `kg/construction.py`
3. Configure paths and hyperparameters in `config.py`
4. Train with `python train.py`
5. Run zero-shot inference with `python inference.py`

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


