"""Campaign-level portfolio safety filter for certified safe supervision.

Compare windowed medians of normalised losses. A challenger must improve
on the leader by at least the margin, with at most floor(1/margin) switches.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, List, Mapping, Optional
import statistics


def _median(values: List[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def _squash(values: List[float]) -> float:
    """Median loss mapped into [0, 1) by x/(1+x), strictly increasing in x.

    Strict monotonicity keeps the ordering between configurations even when both
    losses exceed one (a clipped ratio would collapse them onto 1.0 and make the
    comparison vacuous), while keeping the loss bounded.
    """
    med = _median(values)
    if med is None:
        return 1.0
    med = max(0.0, med)
    return med / (1.0 + med)


class SafetyFilter:
    def __init__(self,
                 margin: float = 0.1,
                 window: int = 5,
                 fallback: str = "NSGA3",
                 trip_threshold: float = 10.0) -> None:
        if not 0.0 < margin <= 1.0:
            raise ValueError("margin must be in (0, 1]")
        self.margin = float(margin)
        self.window = max(1, int(window))
        self.fallback = str(fallback)
        self.trip_threshold = float(trip_threshold)
        self._hist: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=self.window))
        self.leader: str = self.fallback
        self._leader_established = False
        self._leader_loss: float = 1.0  # median at the last switch; non-increasing
        self.switches = 0
        self.history: List[str] = []

    def observe(self, losses: Mapping[str, float]) -> str:
        """Record one run's losses and return the retained leader."""
        for name, loss in losses.items():
            if loss is None or loss != loss:  # NaN guard
                continue
            self._hist[name].append(float(loss))

        candidates = [name for name in self._hist if self._hist[name]]
        if not candidates:
            return self.leader

        if not self._leader_established:
            # Establish only once every configuration has a full window: a single
            # lucky run must not pin an unrepeatable leader loss.
            if any(len(self._hist[name]) < self.window for name in candidates):
                return self.leader
            medians = {name: _squash(self._hist[name]) for name in candidates}
            best = min(medians, key=lambda name: medians[name])
            ties = [name for name in medians if medians[name] == medians[best]]
            self.leader = self.fallback if self.fallback in ties else best
            self._leader_loss = medians[self.leader]
            self._leader_established = True
            self.history.append(self.leader)
            return self.leader

        # Enforce the switch budget even when windowed medians fluctuate.
        medians = {name: _squash(self._hist[name]) for name in candidates}
        best_cand = min(candidates, key=lambda name: medians[name])
        if (best_cand != self.leader
                and medians[best_cand] + self.margin <= medians.get(self.leader, 1.0)
                and self.switches < int(1.0 / self.margin)):
            self._leader_loss = medians[best_cand]
            self._switch(best_cand)
        return self.leader

        # Margin rule over windowed medians of the clipped losses.
        medians = {
            name: (_median([min(1.0, x) for x in self._hist[name]]) or 1.0)
            for name in candidates
        }
        best_cand = min(candidates, key=lambda name: medians[name])
        leader_med = medians.get(self.leader)
        if leader_med is None or (medians[best_cand] + self.margin <= leader_med):
            if best_cand != self.leader:
                self._switch(best_cand)
        return self.leader

    def _switch(self, challenger: str) -> None:
        self.leader = challenger
        self.history.append(challenger)
        self.switches += 1

    @property
    def spare_capacity(self) -> float:
        """Remaining switching budget measured in units of the margin."""
        return max(0.0, (1.0 / self.margin) - self.switches)
