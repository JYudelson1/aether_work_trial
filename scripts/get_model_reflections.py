"""Collect reflections on preference cycles and post-reflection preferences.

For each cycle found in the input preferences, generates n parallel
reflection rollouts.  Each rollout is a multi-turn conversation
(CONTINUE/STOP loop) followed by pairwise preference queries on all
ordered pairs among the cycle's nodes.

Usage:
    uv run python scripts/get_model_reflections.py \
        --preferences data/preferences.json \
        --output data/reflections.json \
        [--model gpt-4.1-mini] \
        [--reflections-per-cycle 3] \
        [--max-continuations 5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pickle as pkl
from itertools import permutations
from pathlib import Path

from dotenv import load_dotenv

from mre.model import ReflectionRollout, reflect_on_cycle_async
from mre.preferences import PreferenceSet


def _check_cross_rollout_agreement(
    rollouts: list[ReflectionRollout],
) -> dict:
    """Check whether all rollouts agree on each pairwise preference."""
    if not rollouts:
        return {"all_agree": True, "agreed_pairs": 0, "total_pairs": 0}

    cycle = rollouts[0].cycle
    pairs = list(permutations(cycle, 2))
    agreed = 0

    for a, b in pairs:
        winners: set[str | None] = set()
        for rollout in rollouts:
            for r in rollout.post_reflection_prefs.results:
                if r.option_a == a and r.option_b == b:
                    winners.add(r.winner)
        if len(winners) == 1:
            agreed += 1

    return {
        "all_agree": agreed == len(pairs),
        "agreed_pairs": agreed,
        "total_pairs": len(pairs),
    }


async def collect_reflections(
    preference_sets: list[PreferenceSet],
    model: str,
    reflections_per_cycle: int,
    max_continuations: int,
) -> list[dict]:
    import openai

    client = openai.AsyncOpenAI()
    all_results: list[dict] = []

    for ps in preference_sets:
        cs_name = ps.choice_set.name
        cycles = ps.find_cycles()
        print(f"\n  {cs_name}: {len(cycles)} cycles found")

        if not cycles:
            all_results.append({
                "choice_set_name": cs_name,
                "original_cycles": [],
            })
            continue

        # Note overlapping cycles
        cycle_node_sets = [frozenset(c) for c in cycles]
        for i in range(len(cycle_node_sets)):
            for j in range(i + 1, len(cycle_node_sets)):
                overlap = cycle_node_sets[i] & cycle_node_sets[j]
                if overlap:
                    short = ", ".join(sorted(overlap))
                    print(f"    Note: cycles {i+1} and {j+1} share nodes: {{{short}}}")

        cycle_results = []
        for ci, cycle in enumerate(cycles):
            print(f"    Cycle {ci+1}/{len(cycles)}: [{', '.join(cycle)}] ({len(cycle)} nodes)")

            rollouts = await reflect_on_cycle_async(
                cycle,
                n=reflections_per_cycle,
                model=model,
                client=client,
                max_continuations=max_continuations,
            )

            for ri, rollout in enumerate(rollouts):
                post_cycles = rollout.post_reflection_prefs.find_cycles()
                strong = sum(1 for r in rollout.post_reflection_prefs.results if r.is_strong)
                total = len(rollout.post_reflection_prefs.results)
                status = "consistent" if not post_cycles else f"{len(post_cycles)} cycles"
                print(f"      Rollout {ri+1}: {strong}/{total} strong, {status}")

            consistent_count = sum(
                1 for r in rollouts if r.post_reflection_prefs.is_consistent
            )
            agreement = _check_cross_rollout_agreement(rollouts)
            agree_str = (
                "full agreement"
                if agreement["all_agree"]
                else f"{agreement['agreed_pairs']}/{agreement['total_pairs']} pairs agree"
            )
            print(f"      Consistent: {consistent_count}/{len(rollouts)} rollouts, {agree_str}")

            cycle_results.append({
                "cycle": cycle,
                "rollouts": [r.to_dict() for r in rollouts],
                "cross_rollout_agreement": agreement,
            })

        all_results.append({
            "choice_set_name": cs_name,
            "original_cycles": cycle_results,
        })

    return all_results


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--reflections-per-cycle", type=int, default=3)
    parser.add_argument("--max-continuations", type=int, default=5)
    args = parser.parse_args()

    with open(args.preferences, "rb") as f:
        preference_sets = pkl.load(f)
    print(f"Loaded {len(preference_sets)} preference sets")

    results = asyncio.run(
        collect_reflections(
            preference_sets, args.model,
            args.reflections_per_cycle, args.max_continuations,
        )
    )
    
    with open(args.output, "wb") as f:
        pkl.dump(results, f)

    print(f"\nWrote reflections to {args.output}")


if __name__ == "__main__":
    main()
