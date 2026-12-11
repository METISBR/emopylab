"""``emopylab`` namespace of the EmoPyLab distribution.

The framework's code lives in the top-level packages ``core``, ``algorithms``, ``operators``, ``problems``,
``metrics`` and ``util``. This package gives the distribution an importable name of its own, so that the headless
command line is reachable as ``python -m emopylab.cli`` (or ``python -m emopylab``) in addition to the ``emopylab``
console script.
"""

from version import __version__

__all__ = ["__version__"]
