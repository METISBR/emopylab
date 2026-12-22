"""Deterministic grids and inverse shape maps for benchmark reference fronts."""

from __future__ import annotations

import math

import numpy as np

from operators.utility_functions.UniformPoint import UniformPoint


def unit_grid(n, d):
    """Cover a regular grid, bounding memory when even the corners exceed n."""
    n = max(2, int(n))
    count = max(2, math.ceil(n ** (1 / d)))
    if count**d > max(65536, 4*n):
        # Use an evenly spaced subset of grid indices in high dimensions.
        from scipy.stats import qmc

        size = (n-1).bit_length()
        grid = qmc.Sobol(d, scramble=False).random_base2(size)[:n]
        return np.floor(grid * count) / (count - 1)
    return UniformPoint(n, d, "grid")[0]


def inverse_angles(directions, kind):
    """Recover shape parameters from positive simplex or sphere coordinates."""
    x = np.empty((len(directions), directions.shape[1]-1))
    scale = 1 / np.maximum(directions[:, 0], 1e-15)
    for j in range(1, directions.shape[1]):
        ratio = scale * directions[:, j]
        if kind == "linear":
            x[:, -j] = 1 / (1 + ratio)
            scale *= x[:, -j]
        elif kind == "spherical":
            angle = np.arctan(ratio)
            x[:, -j] = 2*angle/np.pi
            scale *= np.cos(angle)
        else:
            c = (ratio**2 - ratio + np.sqrt(2*ratio)) / (1 + ratio**2)
            x[:, -j] = np.arccos(np.clip(c, 0, 1))*2 / np.pi
            scale *= 1 - c
    return x
