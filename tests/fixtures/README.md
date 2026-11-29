Small media fixtures (short videos, synthetic pose logs) live here. Owner: WP-G.
Keep committed files under 2 MB; larger media is downloaded and git-ignored.

Downloaded (not in git), used by `pytest -m integration`:

- `vtest.avi` — OpenCV sample video of pedestrians (768x576, 10 fps):
  `curl -fsSL -o tests/fixtures/vtest.avi https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi`
- `weights/yolo11n.pt` (repo root):
  `curl -fsSL -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt`

Synthetic evaluation fixtures (multi-session MOT scenarios, identity embeddings, rendered
frames) are generated at test time by `eval/synthetic.py`; nothing is committed for them.
See `docs/modules/evaluation.md`.
