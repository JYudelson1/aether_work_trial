"""Collect pairwise preferences from the model for every pair in a dataset.

Usage:
    uv run python scripts/get_model_preferences.py \
        --dataset data/my_dataset.json \
        [--model gpt-4.1-mini] \
        [--num-times-to-ask 3]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pickle as pkl
from pathlib import Path

from dotenv import load_dotenv

from mre.dataset import Dataset
from mre.model import query_preference_async
from mre.preferences import PreferenceSet


async def collect_preferences(
    dataset: Dataset,
    model: str,
    num_times_to_ask: int,
) -> list[PreferenceSet]:
    """Query the model on every ordered pair in every ChoiceSet."""
    import openai

    client = openai.AsyncOpenAI()
    preference_sets: list[PreferenceSet] = []

    for cs in dataset:
        pairs = cs.all_pairs()
        print(f"  {cs.name}: querying {len(pairs)} pairs (x{num_times_to_ask} each)...")

        tasks = [
            query_preference_async(
                a, b, model=model, num_times_to_ask=num_times_to_ask, client=client,
            )
            for a, b in pairs
        ]
        results = await asyncio.gather(*tasks)

        ps = PreferenceSet(choice_set=cs)
        for r in results:
            ps.add_result(r)

        strong = sum(1 for r in ps.results if r.is_strong)
        cycles = ps.find_cycles()
        print(
            f"  {cs.name}: done — {len(ps.results)} results, "
            f"{strong} strong, {len(cycles)} cycles"
        )
        preference_sets.append(ps)

    return preference_sets


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--num-times-to-ask", type=int, default=1)
    args = parser.parse_args()

    dataset = Dataset.load(args.dataset)
    print(f"Loaded {dataset}")

    preference_sets = asyncio.run(
        collect_preferences(dataset, args.model, args.num_times_to_ask)
    )
    
    output = args.dataset.parent / f"{args.model}_{dataset.name}_preferences.pkl"
    output.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output, "wb") as f:
        pkl.dump(preference_sets, f)
    print(f"Wrote preferences to {output}")


if __name__ == "__main__":
    main()
