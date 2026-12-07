# Dataset Perturbation Attack Robustness Experiment (Archived)

**Status**: removed from the paper body. Reviewer 3 (comment #3) judged
the perturbation experiment to provide limited actionable insight —
``stance detection is inherently a semantic classification problem;
the performance-degradation curves under 10%–50% poisoning offer
little information on why KIRP works or how it handles semantic
ambiguity'' — and suggested spending the space on error decomposition
and language analysis instead. Following that suggestion, the section
was removed from the paper; its analytical role is now carried by:

- **Sec. 6.2** *Stratified Evaluation and Neutral–Irrelevant
  Analysis* (target-explicitness stratification and N↔I confusion
  matrices) — the quantitative error decomposition;
- **the Case Study section** (emoji-carried stance, entity-link
  breakage, contradictory statements, double negation, and
  decision-process criticism) — the language-phenomenon analysis.

The experiment, its results, and its conclusions are retained here as
part of the project's work record. All numbers below are from the
original submission and have **not** been re-run under the revised
nested leave-one-out protocol or the redesigned RCoT chain.

---

## Experiment Description

To verify the rationality of the dataset annotation and the robustness
of the proposed model against perturbations, poisoning operations were
conducted on 10%, 30%, and 50% of the data sequentially across the two
datasets: WT-WT and KIRP. The poisoning operations included generating
adversarial samples through synonym substitution while keeping labels
unchanged, and modifying labels while keeping content unchanged. Five
better-performing methods from the five categories of baseline models
were selected to compare with KIRP.

## Results (F1-score)

| Model | WT-WT 10% | WT-WT 30% | WT-WT 50% | KIRP 10% | KIRP 30% | KIRP 50% |
|---|---|---|---|---|---|---|
| SKET     | 40.7 | 31.5 | 27.7 | 39.4 | 30.6 | 21.8 |
| BERTweet | 68.7 | 65.3 | 45.9 | 69.3 | 63.7 | 47.5 |
| VTN      | 60.8 | 55.3 | 41.7 | 59.7 | 47.2 | 40.6 |
| JointCL  | 70.7 | 61.3 | 46.8 | 71.2 | 59.3 | 41.6 |
| DS-V4-RCoT | 73.7 | 72.8 | 73.2 | 77.8 | 76.4 | 76.4 |
| KIRP     | 77.4 | 73.6 | 67.8 | 76.2 | 71.9 | 65.7 |

The corresponding degradation figure is `nep1.pdf` in the paper's
figure set.

## Conclusions (from the removed section)

It can be observed that data-driven models are susceptible to
perturbations from adversarial samples, while models based on large
language model reflective prompting chains are less affected, since
their evidence-grounded verdicts do not depend on the fitted
training-data distributions. The KIRP dataset exhibits the strongest
adversarial perturbation against various models, indicating that the
KIRP data annotation is highly reasonable. The KIRP model is
relatively less affected by adversarial samples, attributable to the
enhancement provided by the RCoT prompting chain. However, due to the
contrastive learning module, adversarial samples still interfere with
KIRP's accuracy to some extent, making it slightly less robust than
pure LLM reasoning chains.

This phenomenon stems from architectural differences: DS-V4-RCoT
performs stance inference purely through the reflective prompting
chain, which grounds every verdict on external evidence from the
knowledge graph and the retrieval corpus rather than on training data
distributions. In contrast, KIRP's stance-aware contrastive learning
explicitly optimizes the representation space by pulling same-label
samples closer, which depends on correct sample-label
correspondences. When adversarial perturbations introduce mismatched
text-label pairs, the contrastive objective may learn distorted
feature boundaries.
