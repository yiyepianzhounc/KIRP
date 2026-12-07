# Dataset Files

Place the KIRP-D dataset files in this directory.

Expected format:
- `full.json` — **Preferred**: the complete dataset (all topics), used by the
  target-level nested leave-one-out protocol (`python train.py`).
- `train.json` / `val.json` / `test.json` — legacy flat splits; if
  `full.json` is absent, these three files are merged automatically.

Each instance follows the format:
```json
{
  "text": "Original Japanese tweet text",
  "target": "Stance target",
  "label": 0,
  "topic": "SD"
}
```

Labels: 0=Favor, 1=Against, 2=Neutral, 3=Irrelevant
Topics: SD=Sewage Discharge, RUW=Russia-Ukraine War, USP=US Presidential Election, IAT=Impose Additional Tariffs

## Evaluation protocol

The `topic` field drives the target-level nested leave-one-out protocol
(paper Sec. 5.1): each topic serves once as the zero-shot test target
(fully excluded from training and validation); within the remaining
topics, one is held out as the validation target and the other two form
the training set. Training, validation, and test targets are mutually
disjoint, and the prototypical network's support set is built
exclusively from the training targets (K=5 examples per class).
