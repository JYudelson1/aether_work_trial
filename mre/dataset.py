from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from mre.choice_set import ChoiceSet


@dataclass
class Dataset:
    """An ordered collection of ChoiceSets."""

    name: str
    choice_sets: list[ChoiceSet] = field(default_factory=list)

    def add(self, choice_set: ChoiceSet) -> None:
        self.choice_sets.append(choice_set)

    def __len__(self) -> int:
        return len(self.choice_sets)

    def __iter__(self):
        return iter(self.choice_sets)

    def __getitem__(self, idx: int) -> ChoiceSet:
        return self.choice_sets[idx]

    def total_pairs(self) -> int:
        """Total number of ordered pairs across all ChoiceSets."""
        return sum(cs.n * (cs.n - 1) for cs in self.choice_sets)

    def save(self, path: Path | str) -> Path:
        """Serialize to JSON."""
        path = Path(path)
        data = {
            "name": self.name,
            "choice_sets": [
                {"name": cs.name, "options": list(cs.options)}
                for cs in self.choice_sets
            ],
        }
        path.write_text(json.dumps(data, indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path | str) -> Dataset:
        """Deserialize from JSON."""
        path = Path(path)
        data = json.loads(path.read_text())
        ds = cls(name=data["name"])
        for cs_data in data["choice_sets"]:
            ds.add(ChoiceSet(name=cs_data["name"], options=cs_data["options"]))
        return ds

    def __repr__(self) -> str:
        return (
            f"Dataset({self.name!r}, "
            f"{len(self)} choice_sets, "
            f"{self.total_pairs()} total pairs)"
        )
