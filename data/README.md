# Dataset Files

Place the KIRP-D dataset files in this directory.

Expected format:
- `train.json` — Training split (JSON array of instances)
- `val.json` — Validation split
- `test.json` — Test split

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
Topics: SD=Rwage Discharge, RUW=Russia-Ukraine War, USP=US Presidential Election, IAT=Impose Additional Tariffs
