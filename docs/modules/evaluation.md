# Evaluation harness (WP-G)

`eval/` measures whether Recognar does its job, *same physical object, same gid, across
time*, and catches regressions. Every benchmark uses the core interfaces (`Embedder`,
`Detector`, `IdentityResolver`, `LandmarkMap`), so it runs with today's `TrackIdResolver`
and with the E3 resolver without changes.

`eval` is a top-level package run with `python -m eval.<module>` from the repo root. There
is no stdlib module called `eval`. A bare `import eval` would hide the `eval()` builtin in
the importing module, so import submodules instead (`from eval.metrics import reid`). Tests
under `tests/unit/eval/` add the repo root to `sys.path` in their `conftest.py`.

Dependencies: numpy plus Recognar's core. `pip install -e '.[eval]'` adds SciPy (fast
Hungarian; a pure-numpy fallback is used without it) and OpenCV (image datasets).

## Layout

| Path | Content |
|---|---|
| `eval/metrics/reid.py` | CMC, mAP, FAR/FRR, TAR@FAR, EER, DIR@FAR, threshold selection |
| `eval/metrics/tracking.py` | MOT I/O, CLEAR MOT, IDF1/IDP/IDR, HOTA, long-term identity |
| `eval/metrics/landmarks.py` | revisit consistency and wrong merges for static landmarks |
| `eval/metrics/assignment.py` | Hungarian (SciPy or numpy fallback) and IoU |
| `eval/synthetic.py` | synthetic embeddings, multi-session MOT scenarios, `ScriptedTracker`, frames |
| `eval/datasets/` | loaders (folder, Market-1501, LFW pairs, MOTChallenge) and `download.py` |
| `eval/runners/` | `reid_bench`, `tracking_bench`, `landmark_bench` |
| `eval/report.py` | JSON and Markdown reports in `eval/reports/` (git-ignored) |
| `eval/pet/` | pet-specific evaluation (WP-D) |

## Metrics

### Re-ID (`eval.metrics.reid`)
Scores are cosine similarities of L2-normalised embeddings.

- **CMC Rank-k**: fraction of queries whose first correct gallery match ranks `<= k`.
- **mAP**: mean over queries of `AP = mean(precision at each correct hit)`.
- **Market-1501 protocol**: when camera ids are given, gallery items with the same
  identity *and* camera as the query are ignored. Label `-1` (junk) is always ignored.
  Queries with no remaining match are skipped and counted.
- **Verification (1:1)**: `FAR(t) = P(impostor >= t)`, `FRR(t) = P(genuine < t)`,
  `TAR@FAR`, EER.
- **Open-set identification (1:N)**: each identity's score is its best gallery sample, as
  in `Gallery.query`. `DIR(t)` is the share of mated probes whose rank-1 identity is
  correct and scores `>= t`. `FAR(t)` (FPIR) is the share of non-mated probes whose top
  score is `>= t`.
- **`select_resolver_thresholds`** returns the suggested resolver thresholds:
  - `accept_threshold`: the smallest score with `FAR <= target_far`.
  - `reject_threshold`: the largest score with `FRR <= target_frr`, capped at
    `accept_threshold`.
  - Both are clipped to `[0, 1]` (`ResolverConfig` stores them as probabilities). Feed it
    the top-1 gallery scores of mated and non-mated tracks.

### Tracking (`eval.metrics.tracking`, MOTChallenge format)
- **CLEAR MOT**: per-frame matching at `IoU >= 0.5`. A correspondence from the previous
  frame is kept while it is still valid; the rest are assigned by Hungarian.
  - `MOTA = 1 - (FN + FP + IDSW) / num_gt`.
  - `MOTP` is the mean IoU of the matches.
  - `IDSW`: a GT matched to a different prediction than the last time it was matched.
  - `Frag`: tracked, then untracked, then tracked again.
  - `MT` / `ML`: tracked in at least 80% / under 20% of the GT's frames.
- **IDF1 / IDP / IDR** (Ristani 2016): a global one-to-one assignment of GT ids to predicted
  ids that maximises the frames where their boxes overlap.
- **HOTA / DetA / AssA / LocA**: the TrackEval algorithm, averaged over
  `alpha = 0.05..0.95`.
- MOT17/20 distractor classes are dropped rather than handled as in the official
  evaluation, so the FP counts here are slightly pessimistic.

### Long-term identity (Recognar-specific)
`long_term_identity(sessions, gap_s)`:
1. GT is matched to predictions in each frame, as in CLEAR MOT.
2. Each GT identity's presence is split into **visits**. A new visit starts after more than
   `gap_s` seconds of absence, or in a new session (program run, day). A visit's gid is the
   most common predicted id over its matched frames.
3. Every visit after the first is a **re-entry**. A re-entry is *evaluable* when it and the
   last earlier visit that has a gid both have one.
   - `reid_after_absence_rate = same gid / evaluable`.
   - The rate is also reported within sessions and across sessions.
4. **`false_merge_rate`**: the share of gids that were the visit gid of two or more GT
   identities. Also reported: `num_merged_gt_pairs` and `mean_gids_per_gt` (fragmentation).

A resolver that gives everyone the same gid would get a perfect re-ID rate, but the
false-merge rate catches it. Always report both. E3's target is re-ID after absence of at
least 95% with false merges close to 0 (and FAR of at most 1% on the re-ID benchmark).

### Static landmarks (`eval.metrics.landmarks`)
Each observation is assigned to a GT landmark, by id or by nearest position within
`max_assoc_dist_m`. Observations are grouped into visits by `pass_id`, or by `gap_s`.

- `revisit_consistency`: the share of later visits whose majority gid equals the first
  visit's. WP-B's target is at least 0.98.
- `observation_consistency`: the share of observations that carry their landmark's
  majority gid.
- `wrong_merge_rate`: the share of gids that cover two or more GT landmarks.
- `merges_beyond_distance`: merged GT pairs more than `merge_distance_m` apart. WP-B's
  target is 0 at 2R.
- `mean_gids_per_landmark`: fragmentation.

## Benchmarks

Every runner writes `eval/reports/<benchmark>_<UTC>.json` and `.md` with the timestamp, git
commit (and dirty flag), Python version, the run config and the metrics. `--out-dir`
writes them elsewhere.

```bash
# Long-term identity: Pipeline over several sessions, a restart between sessions
python -m eval.runners.tracking_bench --synthetic                     # offline, ~1 s
python -m eval.runners.tracking_bench --synthetic --resolver my.mod:make_resolver
python -m eval.runners.tracking_bench --mot-dir eval/datasets/mot17/MOT17/train \
    --seqs MOT17-02-FRCNN MOT17-04-FRCNN --detector gt   # or --detector yolo

# Embedder re-ID: closed set, open set and suggested thresholds
python -m eval.runners.reid_bench --synthetic
python -m eval.reid_bench --domain person --embedder my.mod:make_body_embedder  # Market-1501
python -m eval.runners.reid_bench --dataset lfw --root eval/datasets/lfw --embedder ...
python -m eval.runners.reid_bench --dataset folder --root path/to/root --cls dog --embedder ...

# Static landmarks: the built-in nearest-neighbour map, or any LandmarkMap factory
python -m eval.runners.landmark_bench [--map my.mod:make_map --radius 1.5]

# Datasets: print the terms; download only with --yes (never in CI)
python -m eval.datasets.download --list
```

### `tracking_bench` details
- **Sessions.** Each session gets a fresh `Pipeline` and `EventEmitter`. It also gets a
  fresh resolver from `--resolver module:callable`, which is called with the
  `RecognarConfig`. Only what the resolver persists survives between sessions (its gallery
  on disk, or a closure), as on a real robot restart. `--no-restart` reuses one resolver
  and calls `reset()` between sessions.
- **Predictions.** Events become MOT rows: one box per `new_identity` / `updated` /
  `reappeared` event. Gids are mapped to integers shared by all sessions.
- **Synthetic scenario** (`eval.synthetic.make_scenario`):
  - Identities make several visits per session, at least `min_absence_s` apart, and have
    short occlusions.
  - Sessions are a day apart on the robot clock.
  - `ScriptedTracker` replays the GT as a tracker would: occluded boxes are missed, and a
    track unseen for more than `max_age_frames` returns with a new `track_id`.
  - By default tracker ids are unique across sessions. `--restart-track-ids` restarts them
    at 1 in every session, like a freshly started ByteTrack.
  - Frames paint each identity in its own colour, so an appearance embedder has a signal.
- **Real MOT sequences.** Each sequence is one session with disjoint GT ids (different
  people), so only re-entries within a sequence are measured.

### `reid_bench` details
- **Inputs.** Each image is one `Frame` with one full-image `Detection` of class `--cls`.
  Images for which the embedder returns `None` are counted in `num_failed`.
- **Open set.** Half of the gallery identities are kept as *known*. Probes of the other half
  are non-mated, which gives DIR@FAR and the thresholds suggested for the resolver.

## Baseline (E1 `TrackIdResolver`, synthetic multi-session)

`python -m eval.runners.tracking_bench --synthetic` uses the default scenario: 6
identities, 3 sessions of 300 frames at 10 fps, 2 visits per session, occlusions and seed 0.
Long-term numbers:

| tracker ids | evaluable re-entries | re-ID after absence | within / cross session | false-merge rate | gids per GT | IDF1 | MOTA | HOTA |
|---|---|---|---|---|---|---|---|---|
| unique across sessions (default) | 20 | **0.000** | 0.000 / 0.000 | 0.000 | 4.33 | 0.223 | 0.899 | 0.441 |
| restart at 1 each session | 20 | **0.000** | 0.000 / 0.000 | **0.800** | 3.83 | 0.332 | 0.899 | 0.422 |

The passthrough never re-identifies anyone after an absence. When tracker ids restart, the
`trk-cam0-<n>` gids are reused for different people on different days: 80% of gids are
false merges. MOTA is high because the boxes are right; only the identities are lost. E3
must beat this baseline.

## Datasets

Nothing is downloaded in CI. `eval/datasets/download.py` holds the registry; extracted data
goes to the git-ignored `eval/datasets/<name>/`.

| Dataset | URL | Size | Licence / terms | Registration |
|---|---|---|---|---|
| Market-1501 | https://zheng-lab-anu.github.io/Project/project_reid.html | ~145 MB | no explicit licence; cite; treat as research-only | no (Google Drive / Baidu; plain-HTTP mirror) |
| LFW | http://vis-www.cs.umass.edu/lfw/ (figshare mirror used by scikit-learn) | ~173 MB | no explicit licence; research; biometric | no |
| MOT17 | https://motchallenge.net/data/MOT17/ | 5.5 GB (labels 9.7 MB) | CC BY-NC-SA 3.0 (non-commercial) | no |
| MOT20 | https://motchallenge.net/data/MOT20/ | ~5 GB | CC BY-NC-SA 3.0 (non-commercial) | no |
| DogFaceNet | https://zenodo.org/records/12578449 | ~3.9 GB | unverified, check the record | no (manual) |
| PetFace | https://dahlian00.github.io/PetFacePage/ | large | non-commercial research only | yes (application) |

DukeMTMC-reID was withdrawn by its authors; do not use it. MSMT17 and CUHK03 need a signed
agreement. Every dataset above is research-only or non-commercial, so the numbers are
internal and must not ship in a product.
