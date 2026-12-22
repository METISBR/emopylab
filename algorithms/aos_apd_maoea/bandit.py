"""Contextual Multi-Armed Bandit for AOS-APD-MaOEA operator selection.

Inspired by FRRMAB (Li et al., IEEE TEVC 2014) and extended to
many-objective optimization with LLM-observable state.

The bandit maintains an Upper Confidence Bound (UCB1) over the four
variation operator arms:
    - ``llm_sbx`` (Simulated Binary Crossover)
    - ``llm_de`` (Differential Evolution)
    - ``llm_perturb`` (Polynomial Mutation)
    - ``acor_mixture`` (Classical Continuous ACO kernel)

Reward Signal
-------------
At generation t, after environmental selection retains survivors,
the reward for the operator applied is the normalized improvement in
hypervolume:

    R_t = min(1, max(0, (HV_t - HV_{t-1}) / (HV_{t-1} + eps)))

Arms with zero past selections in the sliding window are given priority
(standard UCB warm-up).
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np


class UCB1OperatorBandit:
    """Sliding-window UCB1 over variation operators or APD profiles."""

    def __init__(self,
                 arm_names: Tuple[str, ...] = ("llm_sbx", "llm_de", "llm_perturb", "acor_mixture"),
                 c: float = 0.5,
                 window_size: int = 20,
                 decay: float = 0.95,
                 gate_ratio: float = 0.8):
        self.arm_names = list(arm_names)
        self.n_arms = len(self.arm_names)
        self.c = float(c)  # exploration constant
        self.window_size = max(1, int(window_size))
        self.decay = float(decay)
        gate_ratio = float(gate_ratio)
        if not (0.0 < gate_ratio <= 1.0):
            raise ValueError("gate_ratio must be in (0, 1]")
        self.gate_ratio = gate_ratio

        self.window: Deque[Tuple[str, float]] = deque(maxlen=self.window_size)
        self.total_pulls = 0
        self._arm_pulls: Dict[str, int] = {arm: 0 for arm in self.arm_names}
        # Lifetime decay-weighted reward statistics, used to score an arm that has
        # left the window without granting it a free exploration bonus.
        self._arm_decay_sum: Dict[str, float] = {arm: 0.0 for arm in self.arm_names}
        self._arm_weight_sum: Dict[str, float] = {arm: 0.0 for arm in self.arm_names}
        self.last_arm: Optional[str] = None

    @property
    def arms(self) -> List[str]:
        """Alias for ``arm_names``."""
        return self.arm_names

    def mean_lifetime(self, arm: str) -> float:
        """Decay-weighted mean reward over the arm's whole life (0.0 if unpulled)."""
        weight = self._arm_weight_sum.get(arm, 0.0)
        if weight <= 0.0:
            return 0.0
        return self._arm_decay_sum.get(arm, 0.0) / weight

    def _window_stats(self) -> Tuple[int, Dict[str, int], Dict[str, float]]:
        """Compute windowed pull counts and decay-weighted mean rewards."""
        win_counts: Dict[str, int] = {arm: 0 for arm in self.arm_names}
        weighted_sums: Dict[str, float] = {arm: 0.0 for arm in self.arm_names}
        weight_totals: Dict[str, float] = {arm: 0.0 for arm in self.arm_names}

        win_total = len(self.window)
        for idx, (arm, reward) in enumerate(self.window):
            if arm not in win_counts:
                continue
            age = win_total - 1 - idx
            weight = self.decay ** age
            win_counts[arm] += 1
            weighted_sums[arm] += weight * reward
            weight_totals[arm] += weight

        means: Dict[str, float] = {}
        for arm in self.arm_names:
            wt = weight_totals[arm]
            means[arm] = (weighted_sums[arm] / wt) if wt > 0.0 else 0.0

        return win_total, win_counts, means

    def ucb_scores(self, *, require_all_pulled: bool = True) -> Optional[Dict[str, float]]:
        """UCB1 scores of the arms observed in the run, scored over the sliding window.

        Returns ``None`` when the window is empty, or when ``require_all_pulled`` is true and some
        arm has not completed its one-time initial warm-up pull yet.
        """
        win_total, win_counts, means = self._window_stats()
        if not win_total or (require_all_pulled and any(self._arm_pulls.get(arm, 0) == 0 for arm in self.arm_names)):
            return None
        return self._scores(win_total, win_counts, means)

    def _scores(self, win_total: int, win_counts: Dict[str, int],
                means: Dict[str, float]) -> Dict[str, float]:
        log_total = math.log(max(1, win_total))
        scores: Dict[str, float] = {}
        for arm in self.arm_names:
            if win_counts[arm] > 0:
                bonus = self.c * math.sqrt(2.0 * log_total / win_counts[arm])
                scores[arm] = means[arm] + bonus
            elif self._arm_pulls.get(arm, 0) > 0 and win_total > 0:
                # Aged out of the window: score with the lifetime UCB form
                # (Prop. 5). The bonus is non-increasing in the pull count, so
                # leaving the window never *raises* an arm's score, and no arm
                # can win on staleness alone.
                n_life = max(1, self._arm_pulls.get(arm, 0))
                scores[arm] = self.mean_lifetime(arm) + self.c * math.sqrt(2.0 * log_total / n_life)
        return scores

    def is_competitive(self,
                       arm: Optional[str],
                       ratio: float = 0.8,
                       *,
                       allow_unpulled: bool = False) -> bool:
        """Whether ``arm`` clears the ``ratio * best UCB`` gate of the sliding window.

        ``allow_unpulled`` is for arms whose credit is sparse by construction (the APD profiles are
        credited only when the angle-penalized selection actually runs): an arm absent from the
        window is then allowed instead of being blocked.
        """
        if arm is None or arm not in self.arm_names:
            return False
        scores = self.ucb_scores(require_all_pulled=not allow_unpulled)
        if scores is None or arm not in scores:
            return bool(allow_unpulled)
        return scores[arm] >= float(ratio) * max(scores.values())

    def select(self, rng: np.random.Generator,
               llm_preference: Optional[str] = None) -> str:
        """Select the next operator.

        Selection hierarchy:
          1. One-time initial warm-up for arms never pulled yet.
          2. If the LLM expressed a strong preference and its chosen arm
             is competitive (UCB score >= 80% of the leader), accept it.
          3. Otherwise, pick the argmax of the UCB1 scores.
        """
        # 1. One-time initial warm-up (eliminates cyclic re-warmup when an arm ages out)
        for arm in self.arm_names:
            if self._arm_pulls.get(arm, 0) == 0:
                self.last_arm = arm
                return arm

        scores = self.ucb_scores(require_all_pulled=False) or {}
        if not scores:
            chosen = str(rng.choice(self.arm_names))
            self.last_arm = chosen
            return chosen

        # Compare the preference and break argmax ties using the same score snapshot.
        best_score = max(scores.values())
        if llm_preference is not None and llm_preference in scores:
            if scores[llm_preference] >= self.gate_ratio * best_score:
                self.last_arm = llm_preference
                return llm_preference
        best_arms = [arm for arm, s in scores.items() if math.isclose(s, best_score)]
        chosen = str(rng.choice(best_arms))
        self.last_arm = chosen
        return chosen

    def update(self, arm: str, reward: float) -> None:
        """Record the observed reward for the given arm in the sliding window.

        The credit signal is bounded by construction (``eq:reward``); a value outside ``[0, 1]``
        or a non-finite value is a bug and raises instead of being masked.
        """
        if arm not in self.arm_names:
            return
        value = float(reward)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"reward for {arm!r} must be a finite value in [0, 1]")
        self.window.append((arm, value))
        self._arm_decay_sum[arm] = self._arm_decay_sum.get(arm, 0.0) * self.decay + value
        self._arm_weight_sum[arm] = self._arm_weight_sum.get(arm, 0.0) * self.decay + 1.0
        self._arm_pulls[arm] = self._arm_pulls.get(arm, 0) + 1
        self.total_pulls += 1

    def get_state(self) -> Dict[str, Any]:
        """Return a structured summary for the LLM prompt."""
        win_total, win_counts, means = self._window_stats()
        observed = self._scores(win_total, win_counts, means)
        # Unpulled arms use the telemetry sentinel, never the decision score.
        scores = {arm: round(observed.get(arm, 999.0), 4) for arm in self.arm_names}
        rounded_means = {arm: round(mean, 4) for arm, mean in means.items()}

        return {
            "total_pulls": self.total_pulls,
            "window_pulls": win_total,
            "lifetime_pulls": dict(self._arm_pulls),
            "counts": win_counts,
            "recent_mean_rewards": rounded_means,
            "ucb_scores": scores,
            "last_arm": self.last_arm,
        }

    # -- regime mechanisms (H2): the portfolio is a decision variable ---------
    def disable(self, arm: str) -> bool:
        """Remove ``arm`` from the selectable portfolio, keeping its history.

        The lifetime counters, decay sums and weight sums are keyed by arm name and are
        left untouched, so a later ``enable`` resumes with the evidence the arm earned
        before leaving the portfolio.  Returns ``False`` when the arm is unknown or
        already disabled, or when disabling would leave the portfolio empty.
        """
        arm = str(arm)
        if arm not in self.arm_names or len(self.arm_names) <= 1:
            return False
        self.arm_names = [a for a in self.arm_names if a != arm]
        self.n_arms = len(self.arm_names)
        return True

    def enable(self, arm: str) -> bool:
        """Return ``arm`` to the selectable portfolio, preserving lifetime pulls."""
        arm = str(arm)
        if arm in self.arm_names or arm not in self._arm_pulls:
            return False
        self.arm_names = sorted([*self.arm_names, arm])
        self.n_arms = len(self.arm_names)
        return True

    def is_enabled(self, arm: str) -> bool:
        """Whether ``arm`` is currently selectable."""
        return str(arm) in self.arm_names
