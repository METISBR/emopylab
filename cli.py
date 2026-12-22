"""Headless command line when the checkout directory itself is imported as the ``emopylab`` package.

Running ``python -m emopylab.cli`` from the directory that contains the checkout resolves ``emopylab`` to the
checkout and ``emopylab.cli`` to this file; from inside the checkout, or after ``pip install``, the same command
resolves to ``emopylab/cli.py``. Both delegate to :mod:`core.cli`.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
