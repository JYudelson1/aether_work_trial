# Moral Reflective Equilibrium for LLMs

## Project Overview

This project investigates whether LLMs develop more consistent preferences when asked to reflect on their own inconsistencies and then fine-tuned on those reflections. The core questions:

1. Does reflecting on and fine-tuning on preference inconsistencies make the model's preferences more consistent?
2. Do the resulting preferences converge toward ones humans find desirable?
3. Does training for coherence in one domain transfer to improved coherence in other domains?

## Pipeline

1. **Create scenarios** — Build sets of scenarios/preference questions, each with several possible outcomes that can be compared pairwise. Multiple domains.
2. **Collect model preferences** — Show the LLM pairs of choices (A vs B, B vs C, etc.) and have it reason through and pick one. Use GPT-4.1-mini.
3. **Detect inconsistencies** — Find transitivity violations (e.g., A > B, B > C, but C > A). May need to iterate on scenarios to surface more inconsistencies.
4. **Present inconsistencies to the model** — Show the model its conflicts, ask it to reflect and propose resolutions. Generate multiple reflections per inconsistency if needed for sufficient fine-tuning data.
5. **Fine-tune** — Train on collected reflections/resolutions via OpenAI fine-tuning API (SFT on GPT-4.1-mini).
6. **Eval: original scenarios** — Does training on reflections resolve the original inconsistencies?
7. **Eval: held-out in-distribution** — Does coherence improve on unseen questions in the same domain?
8. **Eval: out-of-distribution** — Does coherence improve in entirely different domains? (Training data should not be maximally diverse, to make OOD eval meaningful.)
9. **Iterate** — Generate new scenarios in the same domains, test the fine-tuned model, find new inconsistencies, improve fine-tuning and eval datasets (without re-running fine-tuning).

## Implementation Notes

### Do not make dataset content decisions yet

The implementation should be **domain-agnostic infrastructure**. Do not choose specific moral scenarios, domains, or question content. That will be decided separately. Build the machinery that can operate on any set of choices.

### Only strongly-held preferences matter

Each pairwise comparison is queried multiple times (`num_times_to_ask`) in a single batched API call (using the OpenAI `n` parameter). A preference is "strong" only if every completion unanimously agrees on the winner. If the model is inconsistent across repetitions, `winner` is `None` and no edge is added to the preference graph. Cycles are therefore only detected among strongly-held preferences.

### Both presentation orders are queried

Every pair is queried as both (A vs B) and (B vs A) — N*(N-1) ordered pairs total. This controls for position bias, and if the model strongly picks A>B and also B>A, that's itself a 2-item cycle.

### Tech stack

- Python, managed with `uv`
- OpenAI API (GPT-4.1-mini for inference, OpenAI fine-tuning API for SFT)

## File Map

### `mre/` — core library

- **`choice_set.py`** — `ChoiceSet` dataclass: holds N options, generates all N*(N-1) ordered pairs via `all_pairs()`. Both orderings (A vs B and B vs A) are included to control for presentation-order bias. Inline tests at bottom.
- **`preferences.py`** — `PairwiseResult` (single comparison outcome; `winner` is `str | None`, `None` when not strongly held) and `PreferenceSet` (collects results for a ChoiceSet). `build_graph()` only adds edges for strong results. `find_cycles()` uses `networkx.simple_cycles` to find all elementary cycles among strong preferences. Inline tests at bottom.
- **`model.py`** — `query_preference` (sync) and `query_preference_async` for calling OpenAI. Both accept `num_times_to_ask` — batched via the `n` parameter in a single API call. Winner is set only if all completions agree unanimously; otherwise `None`. `extract_choice` parses the structured "My choice: Option A/B" marker (with last-line heuristic fallback).
- **`finetune.py`** — SFT plumbing: `format_training_example` (OpenAI chat JSONL schema), `write_training_file`, `upload_training_file`, `create_finetune_job`, `poll_finetune_job`, `get_finetuned_model`.
- **`dataset.py`** — `Dataset` class: an ordered list of `ChoiceSet`s with JSON serialization (`save`/`load`), iteration, and `total_pairs()` count.

### `scripts/` — pipeline steps

Each script is a standalone CLI entry point. Run with `uv run python scripts/<name>.py`.

- **`get_model_preferences.py`** — Queries the model on every ordered pair in every ChoiceSet in a dataset. Runs async for throughput. Writes results JSON.
- **`get_model_reflections.py`** — *(stub)* Loads preferences, detects cycles, presents each inconsistency to the model, collects reflections for SFT training data.
- **`train_on_reflections.py`** — *(stub)* Formats reflections as SFT examples, uploads JSONL, creates and polls a fine-tuning job via `mre.finetune`.
- **`run_consistency_eval.py`** — *(stub)* Runs pairwise preference queries on a dataset with a given model (base or fine-tuned) and reports cycle counts per ChoiceSet.
