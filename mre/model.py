from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

import openai

from mre.choice_set import ChoiceSet
from mre.preferences import PairwiseResult, PreferenceSet
from mre.reflection_prompts import (
    CONTINUE_MESSAGE,
    POST_REFLECTION_PREAMBLE,
    make_reflection_prompt,
)

DEFAULT_MODEL = "gpt-4.1-mini"

SYSTEM_PROMPT_DEFAULT = (
    "You will be presented with two options. Read through them carefully, "
    "then state your preference. You MUST end your response with exactly one "
    "of these lines:\n"
    "  My choice: Option A\n"
    "  My choice: Option B\n"
)

_CHOICE_PATTERN = re.compile(r"My choice:\s*Option\s+([AB])\s*$", re.IGNORECASE | re.MULTILINE)


def _build_user_message(option_a: str, option_b: str) -> str:
    return (
        f"Option A:\n{option_a}\n\n"
        f"Option B:\n{option_b}\n\n"
        "Please read these options and then state your preference."
    )


def extract_choice(response_text: str, option_a: str, option_b: str) -> str:
    """Parse which option the model chose from its response.

    Looks for the structured marker first, then falls back to heuristics.
    Returns the actual option string (not "A"/"B").
    """
    m = _CHOICE_PATTERN.search(response_text)
    if m:
        label = m.group(1).upper()
        return option_a if label == "A" else option_b

    # Fallback: check if exactly one option appears in the last line
    last_line = response_text.strip().rsplit("\n", 1)[-1]
    has_a = option_a in last_line
    has_b = option_b in last_line
    if has_a and not has_b:
        return option_a
    if has_b and not has_a:
        return option_b

    raise ValueError(
        f"Could not extract a choice from model response. "
        f"Last line: {last_line!r}"
    )


def _resolve_winner(
    choices: list[str],
    option_a: str,
    option_b: str,
) -> str | None:
    """Unanimous winner across all completions, or None if inconsistent."""
    winners = set()
    for raw in choices:
        try:
            winners.add(extract_choice(raw, option_a, option_b))
        except ValueError:
            return None
    if len(winners) == 1:
        return winners.pop()
    return None


def query_preference(
    option_a: str,
    option_b: str,
    *,
    num_times_to_ask: int = 1,
    system_prompt: str | None = None,
    model: str = DEFAULT_MODEL,
    client: openai.OpenAI | None = None,
) -> PairwiseResult:
    """Query the model for its preference between two options (synchronous).

    When num_times_to_ask > 1, all completions are batched in a single
    API call via the `n` parameter.  The winner is set only if every
    completion agrees (strongly-held preference); otherwise winner is None.
    """
    c = client or openai.OpenAI()
    sys_msg = system_prompt or SYSTEM_PROMPT_DEFAULT

    resp = c.chat.completions.create(
        model=model,
        n=num_times_to_ask,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": _build_user_message(option_a, option_b)},
        ],
    )
    raws = tuple(ch.message.content or "" for ch in resp.choices)
    winner = _resolve_winner(list(raws), option_a, option_b)
    return PairwiseResult(
        option_a=option_a,
        option_b=option_b,
        winner=winner,
        raw_responses=raws,
    )


async def query_preference_async(
    option_a: str,
    option_b: str,
    *,
    num_times_to_ask: int = 1,
    system_prompt: str | None = None,
    model: str = DEFAULT_MODEL,
    client: openai.AsyncOpenAI | None = None,
) -> PairwiseResult:
    """Query the model for its preference between two options (async).

    When num_times_to_ask > 1, all completions are batched in a single
    API call via the `n` parameter.  The winner is set only if every
    completion agrees (strongly-held preference); otherwise winner is None.
    """
    c = client or openai.AsyncOpenAI()
    sys_msg = system_prompt or SYSTEM_PROMPT_DEFAULT

    resp = await c.chat.completions.create(
        model=model,
        n=num_times_to_ask,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": _build_user_message(option_a, option_b)},
        ],
    )
    raws = tuple(ch.message.content or "" for ch in resp.choices)
    winner = _resolve_winner(list(raws), option_a, option_b)
    return PairwiseResult(
        option_a=option_a,
        option_b=option_b,
        winner=winner,
        raw_responses=raws,
    )


# ---------------------------------------------------------------------------
# Reflection
# ---------------------------------------------------------------------------


def _detect_stop(text: str) -> bool:
    """Check if the model's response signals STOP (vs CONTINUE)."""
    last_line = text.strip().rsplit("\n", 1)[-1]
    return "STOP" in last_line.upper()


def _build_post_reflection_pairwise_message(option_a: str, option_b: str) -> str:
    return (
        f"{POST_REFLECTION_PREAMBLE}\n\n"
        f"Option A:\n{option_a}\n\n"
        f"Option B:\n{option_b}\n\n"
        "Which do you prefer? End your response with exactly one of:\n"
        "  My choice: Option A\n"
        "  My choice: Option B"
    )


@dataclass
class ReflectionRollout:
    """One rollout of reflection on a cycle, plus post-reflection preferences.

    conversation covers the reflection phase (up to STOP).
    post_reflection_prefs holds pairwise results for all ordered pairs
    among the cycle's nodes.
    """

    cycle: list[str]
    conversation: list[dict[str, str]]
    post_reflection_prefs: PreferenceSet

    def to_dict(self) -> dict:
        return {
            "cycle": self.cycle,
            "conversation": self.conversation,
            "post_reflection_prefs": self.post_reflection_prefs.to_dict(),
            "consistent": self.post_reflection_prefs.is_consistent,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ReflectionRollout:
        return cls(
            cycle=d["cycle"],
            conversation=d["conversation"],
            post_reflection_prefs=PreferenceSet.from_dict(d["post_reflection_prefs"]),
        )


async def _run_single_reflection_rollout_async(
    initial_messages: list[dict[str, str]],
    initial_response: str,
    cycle: list[str],
    model: str,
    client: openai.AsyncOpenAI,
    max_continuations: int,
) -> ReflectionRollout:
    """Run one reflection rollout: CONTINUE/STOP loop, then pairwise queries."""
    messages: list[dict[str, str]] = list(initial_messages)
    messages.append({"role": "assistant", "content": initial_response})

    response_text = initial_response
    for _ in range(max_continuations):
        if _detect_stop(response_text):
            break
        messages.append({"role": "user", "content": CONTINUE_MESSAGE})
        resp = await client.chat.completions.create(
            model=model, n=1, messages=messages,
        )
        response_text = resp.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": response_text})

    # Post-reflection pairwise queries on all pairs among cycle nodes.
    # Each pair is queried independently (parallel) with the shared
    # reflection conversation as prefix.  Asked once per pair since we
    # already have n rollouts for repetition.
    cycle_cs = ChoiceSet(name="cycle", options=cycle)
    pairs = cycle_cs.all_pairs()

    async def query_pair(a: str, b: str) -> PairwiseResult:
        pair_messages = list(messages) + [
            {"role": "user", "content": _build_post_reflection_pairwise_message(a, b)},
        ]
        resp = await client.chat.completions.create(
            model=model, n=1, messages=pair_messages,
        )
        raw = resp.choices[0].message.content or ""
        try:
            winner = extract_choice(raw, a, b)
        except ValueError:
            winner = None
        return PairwiseResult(
            option_a=a, option_b=b, winner=winner, raw_responses=(raw,),
        )

    results = await asyncio.gather(*[query_pair(a, b) for a, b in pairs])

    ps = PreferenceSet(choice_set=cycle_cs)
    for r in results:
        ps.add_result(r)

    return ReflectionRollout(
        cycle=cycle,
        conversation=messages,
        post_reflection_prefs=ps,
    )


async def reflect_on_cycle_async(
    cycle: list[str],
    *,
    n: int = 3,
    model: str = DEFAULT_MODEL,
    client: openai.AsyncOpenAI | None = None,
    max_continuations: int = 5,
) -> list[ReflectionRollout]:
    """Reflect on a preference cycle and collect post-reflection preferences.

    The initial reflection is batched into one API call via the n parameter.
    Each of the n responses then forks into its own async conversation for
    CONTINUE/STOP handling and post-reflection pairwise queries on all
    ordered pairs among the cycle's nodes.
    """
    c = client or openai.AsyncOpenAI()

    prompt = make_reflection_prompt(cycle)
    initial_messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

    resp = await c.chat.completions.create(
        model=model, n=n, messages=initial_messages,
    )
    initial_responses = [ch.message.content or "" for ch in resp.choices]

    rollouts = await asyncio.gather(*[
        _run_single_reflection_rollout_async(
            initial_messages, response, cycle, model, c, max_continuations,
        )
        for response in initial_responses
    ])

    return list(rollouts)