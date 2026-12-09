"""Alias so ``python -m eval.reid_bench --domain person`` (the documented command) works;
see ``eval.runners.reid_bench``."""

from __future__ import annotations

from eval.runners.reid_bench import main

if __name__ == "__main__":
    raise SystemExit(main())
