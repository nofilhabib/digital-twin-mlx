"""Entrypoint for `python -m digital_twin`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
