# -*- coding: utf-8 -*-


import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))


def macro_f1(preds, labels, num_classes=4):
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for p, y in zip(preds, labels) if p == c and y == c)
        fp = sum(1 for p, y in zip(preds, labels) if p == c and y != c)
        fn = sum(1 for p, y in zip(preds, labels) if p != c and y == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / num_classes


def majority_vote(run_preds):
    return max(set(run_preds), key=run_preds.count)


def main():
    parser = argparse.ArgumentParser(
        description="Stratified evaluation and confusion analysis "
                    "(paper Sec. VI-B).")
    parser.add_argument("--data", required=True)
    parser.add_argument("--preds", required=True)
    parser.add_argument("--explicitness", required=True)
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        dataset = json.load(f)
    with open(args.preds, encoding="utf-8") as f:
        preds = [json.loads(line) for line in f]
    with open(args.explicitness, encoding="utf-8") as f:
        expl = [json.loads(line) for line in f]

    key = lambda d: (d["text"], d["target"])
    pred_map = {key(p): p["predictions"] for p in preds}
    expl_map = {key(e): e["explicitness"] for e in expl}
    assert len(dataset) == len(pred_map) == len(expl_map), (
        "dataset, predictions, and explicitness files must align")

    groups = {"Explicit": [], "Implicit": [],
              "Natural Irrelevant": []}
    for i, d in enumerate(dataset):
        runs = pred_map[key(d)]
        labels = [d["label"]] * len(runs)
        if d["label"] == 3:
            groups["Natural Irrelevant"].append((runs, labels))
        elif expl_map[key(d)] == "explicit":
            groups["Explicit"].append((runs, labels))
        else:
            groups["Implicit"].append((runs, labels))

    n_runs = len(pred_map[key(dataset[0])])
    print("\n=== Stratified macro F1 (mean+-std over runs) ===")
    print(f"{'Group':<18}{'n':>6}{'macro F1':>14}")
    for group, items in groups.items():
        if not items:
            print(f"{group:<18}{0:>6}{'---':>14}")
            continue
        run_f1s = []
        for run in range(n_runs):
            run_preds = [p[run] for p, _ in items]
            run_labels = [l[0] for _, l in items]
            run_f1s.append(macro_f1(run_preds, run_labels))
        mean = sum(run_f1s) / len(run_f1s)
        std = (sum((f - mean) ** 2 for f in run_f1s)
               / max(len(run_f1s) - 1, 1)) ** 0.5
        print(f"{group:<18}{len(items):>6}{mean:>10.2f} +- {std:.2f}")

    # confusion matrix from majority-vote predictions
    LABELS = ["Favor", "Against", "Neutral", "Irrelevant"]
    matrix = [[0] * 4 for _ in range(4)]
    for d in dataset:
        y = d["label"]
        p = majority_vote(pred_map[key(d)])
        matrix[y][p] += 1

    print("\n=== Confusion matrix (rows=true, cols=predicted) ===")
    print(f"{'':>12}" + "".join(f"{l:>12}" for l in LABELS))
    for i, row in enumerate(matrix):
        print(f"{LABELS[i]:>12}" + "".join(f"{v:>12}" for v in row))

    n_total = sum(sum(r) for r in matrix)
    n_to_i = matrix[2][3] / max(sum(matrix[2]), 1)
    i_to_n = matrix[3][2] / max(sum(matrix[3]), 1)
    print(f"\nN -> I confusion rate: {100 * n_to_i:.2f}%")
    print(f"I -> N confusion rate: {100 * i_to_n:.2f}%")
    print(f"(total instances: {n_total})")


if __name__ == "__main__":
    main()
