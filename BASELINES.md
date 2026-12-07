# Baseline Reproducibility Notes (paper Table 3 / Sec. 6.1)

This document describes how the 19 model baselines of Table III were
evaluated, so the main results can be reproduced independently of this
repository (the baselines are third-party models; only the KIRP
framework and the LLM prompting baselines ship with this repo).

## Evaluation protocol (paper Sec. 5.1 / 6.1)

All baselines follow the target-level nested leave-one-out protocol:

- **Outer loop**: each of the four targets (KIRP-D: SD, RUW, USP, IAT;
  WT-WT: CA, CE, AC, AH) serves once as the zero-shot test target.
- **Inner loop**: of the remaining three targets, one is held out as
  the validation target and the other two form the training set,
  yielding three training configurations per test target.
- **Fine-tuned baselines** are trained on the two training targets of
  each configuration with three random seeds (42, 43, 44) and report
  the four-class macro F1 as mean±standard deviation.
- **Zero-shot baselines** (marked with `*` in Table 3) are applied
  to the held-out test target without any training on our targets.
- Augmented samples stay in the split of their source instance.

## Baseline implementations

| Group | Model | Paper | Implementation used |
|---|---|---|---|
| BiLSTM | BiCond | Augenstein et al. (2016) | Author-released implementation; use the bidirectional conditional LSTM encoder of the paper |
| BiLSTM | CrossNet | Xu et al. (2018) | Official implementation (cross-target stance network) |
| BiLSTM | TAN | Du et al. (2017) | Official implementation (target-specific attention network) |
| BiLSTM | SKET | Zhang et al. (2020) | Author-released implementation |
| BERT | BERTweet | Nguyen et al. (2020) | https://github.com/VinAIResearch/BERTweet (`vinai/bertweet-base`), fine-tuned with a softmax head |
| BERT | TGA-Net / TGA-Net-ft | Allaway & McKeown (2020) | Official implementation (https://github.com/emilyallaway/zero-shot-stance) |
| BERT | RoBERTa-Enriched | — | RoBERTa-base fine-tuned on stance corpora, then on the two training targets (softmax head) |
| BERT | ANEK | Chunling et al. (2023) | Author-released implementation |
| EK | MT-DNN | Liu et al. (2019) | Official implementation (https://github.com/namisan/mt-dnn) |
| EK | CKE-Net | Liu et al. (2021) | Author-released implementation (collaborative knowledge-enhanced network) |
| EK | VTN | Wei et al. (2019) | Official implementation (variational target network) |
| CL | JointCL | Liang et al. (2022) | Official implementation (joint contrastive learning) |
| CL | STCC | Liu et al. (2022) | Author-released implementation (target contrastive clustering) |
| CL | DTCL | Liu et al. (2022) | Author-released implementation (deep target-aware contrastive learning) |
| CL | PT-HCL | Liang et al. (2022) | Official implementation (prompt-based target-aware hierarchical contrastive learning) |
| CL | MTFF | Zhao et al. (2024) | Author-released implementation |
| LLM-supervised | DS-ESD | Ding et al. (2024) | Official implementation (distantly supervised stance detection) |
| LLM-supervised | KASD-GPT | — | Lightweight encoder trained on ChatGPT-generated supervision signals (knowledge-augmented stance detection) |

> Fill in the exact repository tags/commits and hyperparameters
> (learning rate, batch size, epochs, early stopping) used for each
> baseline here. We trained each fine-tuned baseline per configuration
> (two training targets) with seeds 42/43/44 and selected the model on
> the validation target with macro F1.

## LLM prompting baselines (Table 4)

Implemented in this repository (`code/kirp_model/cot/baselines.py`):

- Four modes: `direct`, `cot`, `toc` (Tree-of-Counterfactual prompting,
  Weinzierl et al. 2024: 4 counterfactual explanation queries + 1
  combined counterfactual verification query), `rcot` (the RCoT chain
  with the Stage-3 rescue; unresolved instances are output as
  ``unverifiable`` and counted as errors).
- Five backbones: GPT-3.5, DeepSeek-V4, GPT-4o,
  Qwen2.5-72B-Instruct, Gemini-1.5-Pro.
- Reported as macro F1 mean±std over n=5 sampled runs at temperature
  0.7. Note: `--cache-dir` is automatically disabled when `--n > 1`
  so the sampled runs stay stochastic.

## Statistical significance (paper Sec. 6.1)

Key comparisons between KIRP and the strongest baseline are tested
with a paired t-test at p < 0.01:

```bash
python experiments/significance.py --a kirp_f1.json \
    --b baseline_f1.json --name-a KIRP --name-b <baseline>
```

Each JSON file is a flat list of per-run macro-F1 values (runs paired
by position).
