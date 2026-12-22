"""Competitive swarm optimizer, Cheng & Jin (IEEE Cybernetics 45, 191–204)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import adds, decs

ALGORITHM_FLAGS = {"CSO": {"single", "real", "integer", "large", "constrained"}}


class CSO(SingleObjective):
    def __init__(self, pop_size=100, phi=0.1, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.phi = float(phi)

    def step(self):
        n = self.available(self.N // 2)
        # Leave one randomly selected particle untouched for odd populations.
        a, b = self.rng.permutation(self.N)[:2 * n].reshape(2, n)
        scores = fitness(self.pop)
        swap = scores[a] < scores[b]
        loser, winner = np.where(swap, b, a), np.where(swap, a, b)
        x = decs(self.pop)
        old_v = adds(self.pop[loser], "V", np.zeros((n, self.D)))
        inertia, peer, social = self.rng.random((3, n, self.D))
        velocity = inertia * old_v + peer * (x[winner] - x[loser])
        velocity += self.phi * social * (x.mean(axis=0) - x[loser])
        self.pop[loser] = self.evaluate(x[loser] + velocity, V=velocity)
