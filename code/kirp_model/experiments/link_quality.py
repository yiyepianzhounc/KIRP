

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kg import KnowledgeGraph  # noqa: E402
from kg.construction import compute_link_quality  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Entity-linking quality report (paper Sec. IV).")
    parser.add_argument("--kg", required=True,
                        help="path to kg.pkl")
    parser.add_argument("--annotated", required=True,
                        help="JSON file: gold annotated entities")
    parser.add_argument("--extracted", required=True,
                        help="JSON file: extracted entities "
                             "(e.g., LLM-annotated)")
    args = parser.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    with open(args.annotated, encoding="utf-8") as f:
        annotated = json.load(f)
    with open(args.extracted, encoding="utf-8") as f:
        extracted = json.load(f)

    metrics = compute_link_quality(annotated, extracted, kg)
    print(f"coverage: {metrics['coverage'] * 100:.2f}%")
    print(f"hit rate: {metrics['hit_rate'] * 100:.2f}%")


if __name__ == "__main__":
    main()
