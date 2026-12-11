"""``python -m emopylab.cli``: the EmoPyLab headless command line (implemented in :mod:`core.cli`)."""

from core.cli import (  # noqa: F401  (re-exported public API)
    execute_benchmark,
    execute_campaign,
    list_catalog,
    main,
    parse_args,
)

if __name__ == "__main__":
    raise SystemExit(main())
