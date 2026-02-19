"""Fine-tune the model on collected reflections via OpenAI SFT API.

Reads reflections, extracts conversations from rollouts, runs the
full fine-tuning pipeline, and prints the resulting model name.

Usage:
    uv run python scripts/train_on_reflections.py \
        --reflections data/reflections.pkl \
        [--base-model gpt-4.1-mini] \
        [--suffix mre-v1] \
        [--consistent-rollouts-only]
"""
from __future__ import annotations

import argparse
import pickle as pkl
from pathlib import Path

from dotenv import load_dotenv

from mre.finetune import run_finetune
from mre.preferences import PreferenceSet


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reflections", type=Path, required=True)
    parser.add_argument("--base-model", default="gpt-4.1-mini")
    parser.add_argument("--suffix", default=None)
    parser.add_argument(
        "--consistent-rollouts-only",
        action="store_true",
        help="Only train on rollouts where post-reflection preferences had no cycles",
    )
    args = parser.parse_args()

    with open(args.reflections, "rb") as f:
        raw = pkl.load(f)

    conversations: list[list[dict[str, str]]] = []
    skipped = 0

    for entry in raw:
        for cycle_data in entry["original_cycles"]:
            for rollout in cycle_data["rollouts"]:
                if args.consistent_rollouts_only:
                    ps = PreferenceSet.from_dict(rollout["post_reflection_prefs"])
                    if not ps.is_consistent:
                        skipped += 1
                        continue
                conversations.append(rollout["conversation"])

    print(f"Training on {len(conversations)} conversations")
    if skipped:
        print(f"Skipped {skipped} inconsistent rollouts")

    model_name = run_finetune(
        conversations,
        model=args.base_model,
        suffix=args.suffix,
    )

    print(f"\nFine-tuned model ready: {model_name}")


if __name__ == "__main__":
    main()
