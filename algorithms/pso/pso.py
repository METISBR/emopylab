"""Particle swarm optimization, Eberhart & Kennedy (MHS 1995, 39–43)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness

ALGORITHM_FLAGS = {"PSO": {"single", "real", "integer", "large", "constrained"}}


class PSO(SingleObjective):
    def __init__(self, pop_size=100, W=0.4, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.inertia = float(W)

    def start(self):
        self.personal = self.pop.copy(deep=False)

    def step(self):
        n = self.available(self.N)
        scores = fitness(self.personal)
        best = self.personal[[np.argmin(scores)]]
        trial = self.pso(self.pop[:n], self.personal[:n], best, self.inertia)
        improve = fitness(trial) < scores[:n]
        self.personal[:n][improve] = trial[improve]
        self.pop[:n] = trial
