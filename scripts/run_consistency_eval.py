"""Evaluate preference consistency of a model on a dataset.

Given pairwise preference queries, reports
cycle counts — usable for eval on original, held-out, or OOD scenarios.

Usage:
    uv run python scripts/run_consistency_eval.py \
        --preferences data/preferences.pkl \
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

import pickle as pkl


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", type=Path, required=True)
    args = parser.parse_args()

    with open(args.preferences, "rb") as f:
        preference_sets = pkl.load(f)

    total_cycles = 0
    cycle_lengths = []
    for ps in preference_sets:
        cycles = ps.find_cycles()
        total_cycles += len(cycles)
        cycle_lengths.extend([len(c) for c in cycles])
        
        print(f"{ps.choice_set.name}: {len(cycles)} cycles")
        for cycle in cycles:
            print(f"  {cycle}")

    print(f"Total cycles: {total_cycles}")
    print(f"Cycle lengths: {cycle_lengths}")


if __name__ == "__main__":
    main()
