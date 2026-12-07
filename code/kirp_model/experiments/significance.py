

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import significance_report  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Paired t-test report (paper Sec. VI, p < 0.01).")
    parser.add_argument("--a", required=True,
                        help="JSON file: per-run macro-F1 of method A")
    parser.add_argument("--b", required=True,
                        help="JSON file: per-run macro-F1 of method B")
    parser.add_argument("--name-a", default="A")
    parser.add_argument("--name-b", default="B")
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()

    with open(args.a, encoding="utf-8") as f:
        scores_a = json.load(f)
    with open(args.b, encoding="utf-8") as f:
        scores_b = json.load(f)
    if len(scores_a) != len(scores_b):
        parser.error("score lists must have the same length "
                     "(runs paired by position)")
    print(significance_report(args.name_a, scores_a,
                              args.name_b, scores_b,
                              alpha=args.alpha))


if __name__ == "__main__":
    main()
