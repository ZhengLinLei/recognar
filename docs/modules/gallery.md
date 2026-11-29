# Gallery (WP-A): persistent dynamic identities

`recognar.gallery` stores dynamic identities (persons, pets, objects) and their
appearance prototypes on local disk. `recognar.privacy` adds encryption at rest and
retention. Only embeddings are stored, never images.

## Components

| File | Purpose |
|---|---|
| `gallery/sqlite_gallery.py` | `SqliteGallery`, the production implementation of the `Gallery` protocol |
| `gallery/index.py` | `VectorIndex`, an in-memory brute-force cosine index with one per embedding model |
| `gallery/schema.py` | SQLite schema, `schema_migrations` table and `migrate()` |
| `gallery/enrollment.py` | `enroll()` / `add_enrollment_samples()` for named identities |
| `privacy/crypto.py` | AES-GCM `VectorCipher`, key from env var, `generate_key()` |
| `privacy/retention.py` | `stale_identities()`, `purge_stale()`, `apply_retention()` |

## Usage

```python
from recognar.core.config import GalleryConfig
from recognar.core.types import Domain
from recognar.gallery import SqliteGallery, enroll

with SqliteGallery(GalleryConfig(path="data/recognar.db")) as gallery:
    jack = enroll(gallery, face_embeddings_of_jack, Domain.PERSON, "Jack")
    gid = gallery.create_identity(Domain.PERSON, timestamp=t)
    gallery.add(gid, embedding, timestamp=t)         # policy decides whether it is kept
    matches = gallery.query(embedding, k=5, domain=Domain.PERSON)
    gallery.merge(keep_gid, drop_gid)
    gallery.delete(gid)                               # right to erasure
```

The constructor accepts `core.config.GalleryConfig` directly, so no extra settings
class is needed. `path=` overrides the config path, and `":memory:"` gives a
non-persistent store. Extra (non-protocol) API: `add_sample()` (returns an `AddOutcome`),
`set_metadata()`, the `metadata=` keyword of `create_identity()`, `prototypes()`,
`index_size()`, `index_contains()`, `models()` and `close()`. It can also be used as a
context manager.

## Storage

SQLite (stdlib `sqlite3`) in WAL mode with `foreign_keys` and `secure_delete` on.
Tables: `identities` (gid, domain, created_at, last_seen, label, enrolled, metadata JSON),
`prototypes` (id, gid, model, modality, dim, quality, timestamp, vector BLOB
little-endian float32, nonce), `meta` (encryption mode, key check value) and
`schema_migrations`. Schema changes are appended to `MIGRATIONS`. Each migration runs in
its own transaction. A database with a newer schema than the code is refused.

On open, all prototypes are loaded (decrypted if needed) into the in-memory index. On
each write, SQLite is committed first and then the index is updated.

## Query

`query()` only compares prototypes whose `model` equals `embedding.model`. Each model has
its own index, so models are never mixed. A dimension mismatch raises `ValueError`. The
score of an identity is the cosine similarity of its best prototype, and results come
highest first. The returned `GalleryMatch.modality` is the query's modality. Search is
exact. It scores one float32 matrix-vector product, partially sorts the top
`k * max_prototypes_per_identity` rows, then groups them by identity. If that gives
fewer than k identities, it falls back to a full sort. Models with at least 32,768 rows
are scored in parallel chunks on a small thread pool. NumPy and BLAS release the GIL
during this work.

## Prototype policy (`add`)

The policy works per (gid, model), with `cap = max_prototypes_per_identity`.

1. `quality < min_quality`: the sample is rejected (`REJECTED_QUALITY`).
2. Fewer than `cap` prototypes: the sample is stored (`ADDED`).
3. Full: let `v` be the most redundant prototype, meaning the one with the highest
   similarity to its nearest sibling (ties go to lowest quality, then oldest). Let
   `r_new` be the new sample's similarity to its nearest prototype `nn`.
   - If `r_new < redundancy(v)`, the sample is more novel than `v` and replaces it
     (`REPLACED`).
   - Otherwise the sample is a near-duplicate of `nn`. It replaces `nn` if its quality is
     higher (`REPLACED`). If not, it is dropped (`DISCARDED`).

`last_seen` advances to the sample's timestamp even when the sample is not kept.

## Merge and delete

`merge(keep, drop)` moves every prototype to `keep`. It keeps the earliest `created_at`
and the latest `last_seen`. The label is keep's, or drop's if keep has none. `enrolled`
is set if either identity was enrolled. Metadata is drop's overlaid with keep's. Each
model is then pruned back to `cap` by repeatedly removing the most redundant prototype.
Merging identities of different domains raises `ValueError`.

`delete(gid)` removes the identity row, all of its prototype rows and all of its index
entries, then runs `wal_checkpoint(TRUNCATE)`. Because `secure_delete` is on, the vector
bytes, the gid and the label no longer appear in the database files. A unit test checks
this on the raw bytes. Freed index rows are zeroed.

## Privacy

- **Encryption at rest**: set `encrypt: true`. The key is read from env var `key_env`
  (default `RECOGNAR_KEY`) as base64 of 16, 24 or 32 bytes. Generate one with
  `python -c "from recognar.privacy.crypto import generate_key; print(generate_key())"`.
  Each vector is encrypted with AES-GCM using a random nonce, with the model name as
  associated data. This needs `pip install 'recognar[gallery]'` (`cryptography`, imported
  lazily). The encryption mode is fixed when the database is created. Opening it with the
  other mode, a wrong key or a missing key raises `EncryptionError`. Identity metadata
  (labels, timestamps) is **not** encrypted, and in memory the vectors are held in
  plaintext.
- **Retention**: `apply_retention(gallery, config, now)` deletes non-enrolled identities
  whose `last_seen < now - retention_days`. `now` must be on the same clock as the
  gallery timestamps. It works with any `Gallery`, and the caller decides when to run it.
- `store_images: true` is refused, because images are never stored.

## Thread safety

Use one `SqliteGallery` per database file per process. Every public method holds an
internal `RLock`, so an instance can be shared between threads: writes are serialised and
queries are serialised with writes. Multi-process access to one file is unsupported,
because each process's in-memory index would go stale.

## Performance

Benchmark: `.venv/bin/python tests/unit/gallery/bench_gallery_index.py`, run on an
Apple M2 with NumPy using the Accelerate BLAS. Setup: 100k random 512-d prototypes.

| Measurement | p50 | p95 |
|---|---|---|
| `VectorIndex.search` top-5 | 4.6–4.8 ms | 6–6.5 ms |
| `SqliteGallery.query` top-5 | ~5.4 ms | higher, noisy |
| Re-open (index rebuild from SQLite) | 1.2–1.4 s | — |

The p50 of `SqliteGallery.query` misses the 5 ms target by about 0.4 ms, and the p95
values are above 5 ms. The limit is memory bandwidth: each query scans 200 MB of float32
data, and the matrix-vector product alone takes about 4.1 ms. More threads do not help.
Ways to go clearly below 5 ms:

- an approximate index (FAISS IVF/HNSW behind the `gallery` extra);
- float16 or int8 storage with a SIMD kernel (NumPy's float16 matmul is slow);
- fewer prototypes: realistic galleries hold far fewer than 100k per model.

## Limitations

- Brute-force search is linear in the number of prototypes per model.
- Opening the database loads every vector into RAM: 100k × 512 float32 is about 200 MB.
- Merge prunes in a second transaction after the merge commits. It is consistent, but
  not atomic with the merge.
