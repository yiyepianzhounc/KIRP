# KIRP-D Dataset Documentation

> **Data Availability**: The KIRP-D dataset and accompanying knowledge graph are **not publicly released** due to ethical considerations regarding politically sensitive content. This document provides the complete dataset description, statistics, and methodology for reproducibility. Researchers may contact the corresponding author for academic access inquiries.

## 1. Motivation

Stance detection is a mature NLP task with over a decade of dataset development. However, existing benchmarks exhibit three notable limitations:

1. **Language Imbalance**: Resources are heavily skewed toward English and Chinese, while Japanese remains largely underrepresented.
2. **Limited Annotation Granularity**: With the exception of WT-WT (2020), most datasets adopt a three-class scheme (Favor, Against, Neutral), overlooking the practically important "Irrelevant" category.
3. **Narrow Topic Diversity**: Many benchmarks concentrate on a limited set of domains, restricting cross-domain generalizability.

KIRP-D addresses all three gaps: it is the first Japanese stance detection dataset, uses four-class annotation, and covers four diverse domains.

## 2. Comparison with Existing Datasets

| Dataset | Year | Content | Language / Size | Classification |
|---|---|---|---|---|
| SemEval-2016 T6 | 2016 | Specific topics | English / ~4,800 | Three-class |
| Multi-target | 2017 | U.S. election | English / 4,455 | Three-class |
| WT-WT | 2020 | Financial domain | English / 51,284 tweets | Four-class |
| VAST | 2020 | *New York Times* debates | English / 18,515 comments | Three-class |
| P-Stance | 2021 | U.S. election | English / 21,574 tweets | Three-class |
| CoVaxNet | 2023 | COVID-19 vaccines | English / 1.8M tweets | Unlabeled |
| ISD | 2023 | U.S. election | English / 6,027 annotations | Three-class |
| ProCons | 2023 | Weibo content | Chinese / 32,667 posts | Three-class |
| C-Stance | 2023 | Weibo content | Chinese / 48,126 annotations | Three-class |
| MMVAX-Stance | 2023 | COVID-19 vaccines | English / 11,300 annotations | Three-class |
| MT-CSD | 2024 | Reddit discussions | English / 15,876 annotations | Three-class |
| **KIRP-D (ours)** | **2026** | **X Tweets** | **Japanese / 43,909 annotations** | **Four-class** |

## 3. Data Sources and Collection

Data were collected from X (formerly Twitter), targeting events that triggered intense public discussion. Tweets were crawled across four domains — social, political, diplomatic, and economic — covering the following topics and keywords:

### Topics and Collection Keywords

**Sewage Discharge (Social)**
- Keywords: Fukushima, Nuclear Power Plant, Radiation, Marine Ecology, Food Safety, Emissions, Nuclear Wastewater, International Response, Environmental Pollution

**Russia-Ukraine War (Diplomatic)**
- Keywords: Russia, Ukraine, Kiev, Putin, NATO, military action, Zelensky, refugees, aggression

**United States Presidential Election (Political)**
- Keywords: Trump, Biden, Harris, Democratic, Republican, Swing States, Musk

**Impose Additional Tariffs (Economic)**
- Keywords: Tariff Hikes, Trade Barriers, Import Duties, Trade Protectionism, Free Trade, Bilateral Trade, Multilateral Negotiation, Trade Imbalance, Industrial Chain, Supply Chain, Trade War

This multi-domain design ensures that the collected dataset encompasses a wide range of stance targets, linguistic styles, and user perspectives.

## 4. Dataset Statistics

| Topic | Favor (n) | Favor (%) | Against (n) | Against (%) | Neutral (n) | Neutral (%) | Total (n) | Total (%) |
|---|---|---|---|---|---|---|---|---|
| Sewage Discharge | 4,256 | 40.6 | 3,121 | 29.8 | 3,103 | 29.6 | **10,480** | **100** |
| Russia-Ukraine War | 4,188 | 36.6 | 4,147 | 36.2 | 3,111 | 27.2 | **11,446** | **100** |
| US Presidential Election | 4,237 | 33.9 | 4,134 | 33.1 | 4,121 | 33.0 | **12,492** | **100** |
| Impose Add. Tariffs | 3,247 | 34.2 | 3,102 | 32.7 | 3,142 | 33.1 | **9,491** | **100** |
| **Overall** | **15,928** | **36.2** | **14,504** | **33.0** | **13,477** | **30.7** | **43,909** | **100** |

*Note: The "Irrelevant" labels are generated through target-data recombination (see §5) and are not included in this table. The three-class annotations (F/A/N) total 43,909. After adding Irrelevant labels, the total dataset size is larger.*

## 5. Annotation Methodology

We manually labeled data into three primary categories: **Favor**, **Against**, and **Neutral**. **Irrelevant** labels were subsequently generated through target-data recombination, following the four-category scheme proposed by Conforti et al. (2020).

### Annotation Guidelines

- For each topic $T_I$, annotations must ensure that $K_I \ge 0.9$ and the final dataset $K_D \ge 0.9$ (Fleiss' Kappa).
- Data whose content is too simplistic to determine stance polarity or topic relevance are discarded.
- If a data instance criticizes or endorses both sides of the target stance, it is labeled as **Neutral**.
- If a data instance clearly expresses stance polarity but is unrelated to the target (e.g., Text: *"Imposing additional tariffs is a necessary measure to address trade imbalance, protect domestic industries and employment, and serve national interests,"* Target: *"Support Ukraine's victory"*), it is assigned the **Irrelevant (I)** label. Its associated domain and topic information remain unchanged, and such instances are excluded from Fleiss' Kappa calculations.

### Three-Party Annotation Process

We employed a three-party annotation process:
1. Two independent annotators label each instance
2. A third annotator resolves disagreements
3. Fleiss' Kappa is computed on the initial two annotations to measure agreement

## 6. Validity of Irrelevant Label Generation

To verify that the target-data recombination method produces irrelevant samples consistent with real-world distributions, we conducted three analyses:

**Annotator Judgment**: Three annotators independently judged 200 recombined instances against 200 naturally collected irrelevant tweets. The average agreement rate was 91.3% (Fleiss' $\kappa=0.87$).

**Distributional Comparison**: We compared TF-IDF and POS-tag distributions between the two sets, obtaining a cosine similarity of 0.86 and JS-divergence of 0.11, indicating high distributional overlap.

**Classifier Test**: A BERT-based binary classifier could not distinguish recombined from natural irrelevant samples above chance (54.2% accuracy).

These results confirm that the generation method does not introduce artificial biases and serves as a valid proxy for real irrelevant stance data.

## 7. Data Format

Each data instance follows this JSON structure:

```json
{
  "text": "The original Japanese tweet text",
  "target": "The stance target (e.g., 'sewage discharge')",
  "label": 0,
  "topic": "SD",
  "domain": "Social"
}
```

**Label Mapping**:
- `0` = Favor (support)
- `1` = Against (oppose)
- `2` = Neutral
- `3` = Irrelevant

**Topic Mapping**:
- `SD` = Sewage Discharge
- `RUW` = Russia-Ukraine War
- `USP` = United States Presidential Election
- `IAT` = Impose Additional Tariffs

## 8. Usage

```python
import json

# Load dataset
with open("data/kirp_train.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)

# Each item: {"text": str, "target": str, "label": int, "topic": str}
for item in train_data[:5]:
    print(f"Text: {item['text'][:60]}...")
    print(f"Target: {item['target']}  |  Label: {item['label']}  |  Topic: {item['topic']}")
```

## 9. License & Citation

This dataset is released under the MIT License. If you use KIRP-D in your research, please cite the accompanying paper.
