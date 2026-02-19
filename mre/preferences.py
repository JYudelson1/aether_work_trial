from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from mre.choice_set import ChoiceSet


@dataclass(frozen=True)
class PairwiseResult:
    """The outcome of presenting two options to a model.

    winner is None when the model was not consistent across repeated
    queries — i.e. not a strongly-held preference.
    """

    option_a: str
    option_b: str
    winner: str | None
    raw_responses: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.winner is not None and self.winner not in (self.option_a, self.option_b):
            raise ValueError(
                f"winner {self.winner!r} must be one of "
                f"{self.option_a!r}, {self.option_b!r}, or None"
            )

    @property
    def loser(self) -> str | None:
        if self.winner is None:
            return None
        return self.option_b if self.winner == self.option_a else self.option_a

    @property
    def is_strong(self) -> bool:
        return self.winner is not None

    def to_dict(self) -> dict:
        return {
            "option_a": self.option_a,
            "option_b": self.option_b,
            "winner": self.winner,
            "raw_responses": list(self.raw_responses),
        }

    @classmethod
    def from_dict(cls, d: dict) -> PairwiseResult:
        return cls(
            option_a=d["option_a"],
            option_b=d["option_b"],
            winner=d["winner"],
            raw_responses=tuple(d["raw_responses"]),
        )


@dataclass
class PreferenceSet:
    """Collects pairwise results for a ChoiceSet and detects cycles."""

    choice_set: ChoiceSet
    results: list[PairwiseResult] = field(default_factory=list)

    def add_result(self, result: PairwiseResult) -> None:
        opts = set(self.choice_set.options)
        if result.option_a not in opts or result.option_b not in opts:
            raise ValueError(
                f"Result options ({result.option_a!r}, {result.option_b!r}) "
                f"not in ChoiceSet {self.choice_set.name!r}"
            )
        self.results.append(result)

    def build_graph(self) -> nx.DiGraph:
        """Directed graph with edge from winner -> loser for each strongly-held result."""
        g = nx.DiGraph()
        g.add_nodes_from(self.choice_set.options)
        for r in self.results:
            if r.is_strong:
                g.add_edge(r.winner, r.loser)
        return g

    def find_cycles(self) -> list[list[str]]:
        """Find all elementary cycles (transitivity violations).

        Returns a list of cycles, where each cycle is a list of option
        strings.  A 2-node cycle means the model contradicted itself on
        presentation order (A>B and B>A).  Longer cycles are transitivity
        violations (e.g. A>B, B>C, C>A).
        """
        g = self.build_graph()
        return list(nx.simple_cycles(g))

    @property
    def is_consistent(self) -> bool:
        return len(self.find_cycles()) == 0

    def coverage(self) -> dict[str, int]:
        """How many results exist for each ordered pair."""
        counts: dict[str, int] = {}
        for a, b in self.choice_set.all_pairs():
            key = f"{a} vs {b}"
            counts[key] = sum(
                1 for r in self.results if r.option_a == a and r.option_b == b
            )
        return counts

    def to_dict(self) -> dict:
        return {
            "choice_set": {
                "name": self.choice_set.name,
                "options": list(self.choice_set.options),
            },
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, d: dict) -> PreferenceSet:
        cs = ChoiceSet(name=d["choice_set"]["name"], options=d["choice_set"]["options"])
        ps = cls(choice_set=cs)
        for r_data in d["results"]:
            ps.add_result(PairwiseResult.from_dict(r_data))
        return ps


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Inline tests — run with: python -m mre.preferences
    # ------------------------------------------------------------------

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

    # --- PairwiseResult basics ---
    r1 = PairwiseResult(option_a="a", option_b="b", winner="a", raw_responses=("...",))
    check("winner is a", r1.winner == "a")
    check("loser is b", r1.loser == "b")
    check("is_strong", r1.is_strong)

    r2 = PairwiseResult(option_a="a", option_b="b", winner="b", raw_responses=("...",))
    check("winner-b loser-a", r2.winner == "b" and r2.loser == "a")

    # --- None winner (not strongly held) ---
    r_weak = PairwiseResult(option_a="a", option_b="b", winner=None, raw_responses=("x", "y"))
    check("weak winner is None", r_weak.winner is None)
    check("weak loser is None", r_weak.loser is None)
    check("not is_strong", not r_weak.is_strong)

    try:
        PairwiseResult(option_a="a", option_b="b", winner="c", raw_responses=("...",))
        check("rejects invalid winner", False, "no error raised")
    except ValueError:
        check("rejects invalid winner", True)

    # --- Build a 5-element ChoiceSet with overlapping cycles ---
    #
    # Preferences we'll record (all strongly held):
    #   a > b    (a beats b)
    #   b > a    (b beats a)  ← 2-node cycle with the above
    #   c > a    (c beats a)
    #   d > c    (d beats c)
    #   b > d    (b beats d)
    #                         ← plus the a>b above, this makes a 4-cycle: a→b→d→c→a
    #
    # Plus one weak result (winner=None) that should NOT add an edge.
    #
    # "e" is in the set but only has a weak result — tests that isolated
    # nodes and weak results don't produce spurious cycles.
    #
    # Expected cycles (from strong results only):
    #   [a, b]          (2-node: a>b and b>a)
    #   [a, b, d, c]    (4-node: a>b, b>d, d>c, c>a)

    cs = ChoiceSet("five", ["a", "b", "c", "d", "e"])
    ps = PreferenceSet(choice_set=cs)

    results = [
        PairwiseResult(option_a="a", option_b="b", winner="a", raw_responses=("a>b",)),
        PairwiseResult(option_a="b", option_b="a", winner="b", raw_responses=("b>a",)),
        PairwiseResult(option_a="c", option_b="a", winner="c", raw_responses=("c>a",)),
        PairwiseResult(option_a="d", option_b="c", winner="d", raw_responses=("d>c",)),
        PairwiseResult(option_a="b", option_b="d", winner="b", raw_responses=("b>d",)),
        PairwiseResult(option_a="e", option_b="a", winner=None, raw_responses=("e", "a")),
    ]
    for r in results:
        ps.add_result(r)

    check("6 results added", len(ps.results) == 6)

    # --- Cycle detection (only strong results matter) ---
    cycles = ps.find_cycles()
    cycle_sets = [frozenset(c) for c in cycles]

    check("found 2 cycles", len(cycles) == 2, f"got {len(cycles)}: {cycles}")
    check(
        "2-node cycle {a, b}",
        frozenset({"a", "b"}) in cycle_sets,
        f"cycles: {cycles}",
    )
    check(
        "4-node cycle {a, b, d, c}",
        frozenset({"a", "b", "c", "d"}) in cycle_sets,
        f"cycles: {cycles}",
    )
    check("is_consistent = False", not ps.is_consistent)

    # --- Verify cycle lengths ---
    lengths = sorted(len(c) for c in cycles)
    check("cycle lengths are [2, 4]", lengths == [2, 4], f"got {lengths}")

    # --- "e" doesn't appear in any cycle (its only result was weak) ---
    all_cycle_members = {node for c in cycles for node in c}
    check("e not in any cycle", "e" not in all_cycle_members)

    # --- Graph structure: weak results produce no edges ---
    g = ps.build_graph()
    check("graph has 5 nodes", g.number_of_nodes() == 5)
    check(
        "graph has 5 edges (weak e->a excluded)",
        g.number_of_edges() == 5,
        f"got {g.number_of_edges()}",
    )
    check("edge a->b exists", g.has_edge("a", "b"))
    check("edge b->a exists", g.has_edge("b", "a"))
    check("edge c->a exists", g.has_edge("c", "a"))
    check("edge d->c exists", g.has_edge("d", "c"))
    check("edge b->d exists", g.has_edge("b", "d"))
    check("no edge from e", g.out_degree("e") == 0)

    # --- Consistent preference set (no cycles) ---
    cs2 = ChoiceSet("linear", ["x", "y", "z"])
    ps2 = PreferenceSet(choice_set=cs2)
    ps2.add_result(PairwiseResult("x", "y", winner="x", raw_responses=("",)))
    ps2.add_result(PairwiseResult("y", "z", winner="y", raw_responses=("",)))
    ps2.add_result(PairwiseResult("x", "z", winner="x", raw_responses=("",)))
    check("consistent set has 0 cycles", len(ps2.find_cycles()) == 0)
    check("is_consistent = True", ps2.is_consistent)

    # --- add_result validation ---
    try:
        ps.add_result(
            PairwiseResult(option_a="a", option_b="UNKNOWN", winner="a", raw_responses=("",))
        )
        check("rejects foreign option", False, "no error raised")
    except ValueError:
        check("rejects foreign option", True)

    # --- Coverage ---
    cov = ps.coverage()
    check("coverage a vs b = 1", cov["a vs b"] == 1)
    check("coverage b vs a = 1", cov["b vs a"] == 1)
    check("coverage e vs a = 1 (weak still counted)", cov["e vs a"] == 1)

    print(f"\n{passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)
