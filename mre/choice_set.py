from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations


@dataclass(frozen=True)
class ChoiceSet:
    """A set of N options that can be compared pairwise.

    Options are plain strings — the actual scenario content is determined
    elsewhere. This is domain-agnostic infrastructure.
    """

    name: str
    options: tuple[str, ...]

    def __init__(self, name: str, options: list[str] | tuple[str, ...]) -> None:
        if len(options) < 2:
            raise ValueError("A ChoiceSet needs at least 2 options")
        if len(options) != len(set(options)):
            raise ValueError("Options must be unique")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "options", tuple(options))

    @property
    def n(self) -> int:
        return len(self.options)

    def all_pairs(self) -> list[tuple[str, str]]:
        """All N*(N-1) ordered pairs.

        Both (A, B) and (B, A) are included because presentation order
        biases model responses. If the model picks A>B and B>A, that is
        itself a 2-item cycle.
        """
        return list(permutations(self.options, 2))

    def __repr__(self) -> str:
        return f"ChoiceSet({self.name!r}, n={self.n})"


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Inline tests — run with: python -m mre.choice_set
    # ------------------------------------------------------------------
    import traceback

    passed = 0
    failed = 0

    def check(label: str, condition: bool, detail: str = "") -> None:
        global passed, failed
        if condition:
            passed += 1
            print(f"  PASS  {label}")
        else:
            failed += 1
            msg = f"  FAIL  {label}"
            if detail:
                msg += f" — {detail}"
            print(msg)

    # --- basic construction ---
    cs = ChoiceSet("test", ["A", "B", "C"])
    check("n == 3", cs.n == 3)
    check("options preserved", cs.options == ("A", "B", "C"))
    check("name preserved", cs.name == "test")

    # --- all_pairs produces N*(N-1) ordered pairs ---
    pairs = cs.all_pairs()
    check(
        "pair count = N*(N-1)",
        len(pairs) == cs.n * (cs.n - 1),
        f"expected {cs.n * (cs.n - 1)}, got {len(pairs)}",
    )
    check("pairs are tuples of length 2", all(len(p) == 2 for p in pairs))
    check("no self-pairs", all(a != b for a, b in pairs))

    # both orderings present
    check("(A,B) in pairs", ("A", "B") in pairs)
    check("(B,A) in pairs", ("B", "A") in pairs)

    # --- uniqueness of pairs ---
    check("all pairs unique", len(pairs) == len(set(pairs)))

    # --- works with 2 options (minimum) ---
    cs2 = ChoiceSet("binary", ["X", "Y"])
    check("2-option pair count", len(cs2.all_pairs()) == 2)

    # --- works with larger sets ---
    cs5 = ChoiceSet("five", ["a", "b", "c", "d", "e"])
    check("5-option pair count = 20", len(cs5.all_pairs()) == 20)

    # --- validation: fewer than 2 options ---
    try:
        ChoiceSet("bad", ["solo"])
        check("rejects < 2 options", False, "no error raised")
    except ValueError:
        check("rejects < 2 options", True)

    # --- validation: duplicate options ---
    try:
        ChoiceSet("dup", ["A", "A", "B"])
        check("rejects duplicates", False, "no error raised")
    except ValueError:
        check("rejects duplicates", True)

    # --- frozen (immutable) ---
    try:
        cs.name = "mutated"  # type: ignore[misc]
        check("frozen dataclass", False, "mutation succeeded")
    except AttributeError:
        check("frozen dataclass", True)

    # --- repr ---
    check("repr", repr(cs) == "ChoiceSet('test', n=3)")

    print(f"\n{passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)
