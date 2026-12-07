# KIRP-D Dataset Documentation

> **Data Availability**: The KIRP-D dataset and accompanying knowledge graph contain a large amount of political and diplomatic commentary and are currently undergoing anonymization; they will be publicly released once the process is complete. This document provides the complete dataset description, statistics, and methodology for reproducibility. Researchers may contact the corresponding author for academic access inquiries.

## 1. Motivation

Stance detection is a mature NLP task with over a decade of dataset development. However, existing benchmarks exhibit three notable limitations:

1. **Language Imbalance**: Resources are heavily skewed toward English and Chinese, while Japanese remains largely underrepresented.
2. **Limited Annotation Granularity**: With the exception of WT-WT (2020), most datasets adopt a three-class scheme (Favor, Against, Neutral), overlooking the practically important "Irrelevant" category.
3. **Narrow Topic Diversity**: Many benchmarks concentrate on a limited set of domains, restricting cross-domain generalizability.

KIRP-D addresses all three gaps: it is the first four-class, multi-topic Japanese tweet dataset for stance detection and covers four diverse domains.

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

| Topic | Favor (n) | Favor (%) | Against (n) | Against (%) | Neutral (n) | Neutral (%) | Irrelevant (n) | Irrelevant (%) | Total (n) |
|---|---|---|---|---|---|---|---|---|---|
| Sewage Discharge | 2,795 | 25.4 | 2,803 | 25.4 | 2,874 | 26.1 | 2,543 | 23.1 | **11,015** |
| Russia-Ukraine War | 2,468 | 22.7 | 2,876 | 26.5 | 2,913 | 26.8 | 2,593 | 23.9 | **10,850** |
| US Presidential Election | 3,127 | 27.2 | 2,986 | 26.0 | 2,809 | 24.5 | 2,554 | 22.3 | **11,476** |
| Impose Add. Tariffs | 2,776 | 26.3 | 3,015 | 28.5 | 2,543 | 24.1 | 2,234 | 21.1 | **10,568** |
| **Overall** | **11,166** | **25.4** | **11,680** | **26.6** | **11,139** | **25.4** | **9,924** | **22.6** | **43,909** |

*Note: All four classes, including Irrelevant, are manually annotated from naturally collected tweets. The 43,909 annotations are the four-class total.*

## 5. Annotation Methodology

Following the four-category scheme proposed by Conforti et al. (2020), we manually labeled every instance into one of four classes: **Favor**, **Against**, **Neutral**, and **Irrelevant**.

### Annotation Guidelines

- For each topic, annotations must ensure that the per-topic Fleiss' Kappa $K_I \ge 0.9$ and the final dataset Fleiss' Kappa $K_D \ge 0.9$; the overall three-party annotation achieves Fleiss' $\kappa \ge 0.9$.
- Data whose content is too simplistic to determine stance polarity or topic relevance are discarded.
- If a data instance criticizes or endorses both sides of the target stance, it is labeled as **Neutral**.
- If a data instance clearly expresses stance polarity but is unrelated to the target (e.g., Text: *"Imposing additional tariffs is a necessary measure to address trade imbalance, protect domestic industries and employment, and serve national interests,"* Target: *"Support Ukraine's victory"*), it is assigned the **Irrelevant (I)** label. Its associated domain and topic information remain unchanged.

### Three-Party Annotation Process

We employed a three-party annotation process:
1. Two independent annotators label each instance
2. A third annotator resolves disagreements
3. Fleiss' Kappa is computed on the initial two annotations to measure agreement

## 6. Irrelevant-Class Annotation Agreement

Annotator agreement analysis on the Irrelevant class yields a 91.3% agreement rate with Fleiss' $\kappa=0.87$, indicating that annotators can reliably distinguish the Irrelevant class in naturally collected tweets.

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
