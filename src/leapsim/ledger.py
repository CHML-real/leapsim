"""Two-store knowledge ledger: conjectures vs verified knowledge.

Append-only event log; every admission carries provenance and the model
update it caused, so it can be retracted and rolled back.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Entry:
    key: int
    answer: int
    round: int
    source: str
    evidence: dict[str, Any]
    truth: float                 # hidden from agents; used only for metrics
    update: np.ndarray | None = None
    status: str = "conjecture"   # conjecture | verified | retracted


@dataclass
class Ledger:
    entries: dict[int, Entry] = field(default_factory=dict)
    log: list[tuple[str, int, int]] = field(default_factory=list)  # (event, key, round)
    _next: int = 0

    def propose(self, answer: int, rnd: int, source: str, truth: float,
                **evidence: Any) -> Entry:
        e = Entry(self._next, int(answer), rnd, source, evidence, float(truth))
        self.entries[e.key] = e
        self.log.append(("propose", e.key, rnd))
        self._next += 1
        return e

    def admit(self, key: int, rnd: int, update: np.ndarray | None = None) -> None:
        e = self.entries[key]
        e.status, e.update = "verified", update
        self.log.append(("admit", key, rnd))

    def retract(self, key: int, rnd: int) -> np.ndarray | None:
        e = self.entries[key]
        e.status = "retracted"
        self.log.append(("retract", key, rnd))
        return e.update

    def verified(self) -> list[Entry]:
        return [e for e in self.entries.values() if e.status == "verified"]

    def conjectures(self) -> list[Entry]:
        return [e for e in self.entries.values() if e.status == "conjecture"]

    def precision(self) -> float:
        v = self.verified()
        return float(np.mean([e.truth for e in v])) if v else float("nan")

    def rollback(self, to_round: int) -> list[np.ndarray]:
        """Undo every admission made after `to_round`; return their updates."""
        undo = []
        for e in self.entries.values():
            if e.status == "verified" and e.round > to_round:
                u = self.retract(e.key, to_round)
                if u is not None:
                    undo.append(u)
        return undo
