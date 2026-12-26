"""Allow ``python -m diagnostic_biomarker_validation``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
