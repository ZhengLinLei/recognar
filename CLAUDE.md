# Recognar — rules for agents

Recognar is a persistent-identity layer on top of YOLO for robots. Read
`docs/ARCHITECTURE.md` before changing anything. `planning/PLAN.md` (Spanish) holds the
stages and work packages (WP) used to coordinate agents.

## Language
- Code, comments, docstrings, docs, commit messages, config comments: **English**.
- Only `planning/` may be written in Spanish.

## Ownership
- Each work package owns specific folders (see the table in `docs/ARCHITECTURE.md`).
  Do not edit files outside the folders your brief assigns you.
- `src/recognar/core/types.py` and `src/recognar/core/interfaces.py` are **frozen contracts**.
  Only the integrator changes them. If you need a change, stop and describe the proposed
  change and why in your report instead of editing.
- You may *add* fields to your own section of `core/config.py` only if your brief allows it;
  never rename or remove existing fields.
- Test against mocks/fakes of other modules, never against another WP's unfinished code.

## Code style
- Python 3.11+, `src/` layout, type hints everywhere, `mypy --strict` clean.
- Use the shared types (`Frame`, `Detection`, `Embedding`, ...). Do not invent parallel ones.
- Units: metres, seconds (robot clock), BGR images, `[x1, y1, x2, y2]` pixel boxes,
  L2-normalised `float32` embeddings, `T_world_cam` 4x4 poses.
- Heavy dependencies (torch, ultralytics, onnxruntime, faiss) go in an optional extra in
  `pyproject.toml` and are imported lazily inside the module that needs them, so
  `import recognar` stays light.
- Model weights, datasets and databases never go into git (see `.gitignore`).

## Tests
- Unit tests mirror `src/` under `tests/unit/`. Mark slow/model tests
  `@pytest.mark.integration` and GPU tests `@pytest.mark.gpu`.
- `make check` (ruff + mypy + unit tests) must pass before you report done.

## Setup
```bash
make install   # creates .venv and installs -e ".[dev]"
make check
```

## Privacy
Face and body embeddings are biometric data. Default to storing embeddings only (no
images), support deletion per identity, and never send data off the device.
