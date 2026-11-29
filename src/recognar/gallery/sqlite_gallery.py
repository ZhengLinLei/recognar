"""SQLite-backed persistent gallery of dynamic identities (persons, pets, objects).

Storage: one SQLite file (``GalleryConfig.path``) holding identities and their
appearance prototypes (embedding vectors only, never images). Vectors may be encrypted
at rest with AES-GCM (``GalleryConfig.encrypt``). An in-memory per-model index
(:mod:`recognar.gallery.index`) is rebuilt from the file on open and kept in sync on
every write, so queries never touch the disk.

Concurrency: one ``SqliteGallery`` instance per database file and process. All public
methods take an internal re-entrant lock, so the instance may be shared between threads
(one writer at a time; queries are serialised with writes). Opening the same file from
several processes is not supported: each process' in-memory index would go stale.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import TracebackType

import numpy as np
import numpy.typing as npt

from recognar.core.config import GalleryConfig
from recognar.core.ids import new_gid
from recognar.core.types import Domain, Embedding, GalleryMatch, IdentityRecord, Modality
from recognar.gallery.index import VectorIndex
from recognar.gallery.schema import migrate
from recognar.privacy.crypto import EncryptionError, VectorCipher

_KEY_CHECK_PLAINTEXT = b"recognar-gallery-key-check-v1"
_ENC_NONE = "none"
_ENC_AESGCM = "aes-256-gcm"


class AddOutcome(StrEnum):
    """What :meth:`SqliteGallery.add_sample` did with a sample."""

    REJECTED_QUALITY = "rejected_quality"
    """Quality below ``min_quality``: not stored."""

    ADDED = "added"
    """Stored as a new prototype (the identity had room for it)."""

    REPLACED = "replaced"
    """Stored, replacing an existing prototype (see the diversity policy)."""

    DISCARDED = "discarded"
    """Identity full and the sample would not improve its prototype set."""


@dataclass(frozen=True, slots=True)
class PrototypeInfo:
    """Metadata of a stored prototype (the vector is available via ``vector``)."""

    id: int
    gid: str
    model: str
    modality: Modality
    quality: float
    timestamp: float
    vector: npt.NDArray[np.float32]


def _vec_bytes(vec: npt.NDArray[np.float32]) -> bytes:
    return np.ascontiguousarray(vec, dtype="<f4").tobytes()


class SqliteGallery:
    """Production implementation of the ``Gallery`` protocol.

    Prototype policy (per identity and embedding model, see ``docs/modules/gallery.md``):

    1. Samples with ``quality < min_quality`` are rejected.
    2. While fewer than ``max_prototypes_per_identity`` prototypes exist, the sample is
       stored.
    3. When full, let ``v`` be the most *redundant* prototype (highest similarity to its
       nearest other prototype; ties: lowest quality, then oldest) and ``r_new`` the new
       sample's similarity to its nearest prototype ``nn``.
       * ``r_new < redundancy(v)``: the new sample is more novel than ``v`` -> replace ``v``.
       * otherwise the sample is a near-duplicate of ``nn``; it replaces ``nn`` only if its
         quality is higher, else it is discarded.
    """

    def __init__(self, config: GalleryConfig | None = None, *, path: Path | str | None = None):
        cfg = config or GalleryConfig()
        if path is not None:
            cfg = cfg.model_copy(update={"path": Path(path)})
        if cfg.store_images:
            raise ValueError("store_images is not supported: the gallery stores embeddings only")
        self._config = cfg
        self._lock = threading.RLock()
        self._cipher: VectorCipher | None = (
            VectorCipher.from_env(cfg.key_env) if cfg.encrypt else None
        )
        in_memory = str(cfg.path) == ":memory:"
        if not in_memory:
            Path(cfg.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(cfg.path), isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        # Overwrite freed pages with zeros, so erased vectors do not linger in the file.
        self._conn.execute("PRAGMA secure_delete = ON")
        if not in_memory:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._closed = False
        try:
            migrate(self._conn)
            self._init_encryption()
            self._index = VectorIndex(per_gid_hint=cfg.max_prototypes_per_identity)
            self._load_index()
        except BaseException:
            self._conn.close()
            raise

    # --- lifecycle -------------------------------------------------------------------

    @property
    def config(self) -> GalleryConfig:
        return self._config

    @property
    def path(self) -> Path:
        return Path(self._config.path)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._checkpoint()
            self._conn.close()
            self._index.clear()
            self._closed = True

    def __enter__(self) -> SqliteGallery:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("gallery is closed")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _checkpoint(self) -> None:
        """Flush the WAL into the main file and truncate it (used after erasure)."""
        if str(self._config.path) != ":memory:":
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # --- encryption ------------------------------------------------------------------

    def _meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def _init_encryption(self) -> None:
        mode = self._meta("encryption")
        wanted = _ENC_AESGCM if self._cipher is not None else _ENC_NONE
        if mode is None:
            with self._tx() as conn:
                n = conn.execute("SELECT COUNT(*) FROM prototypes").fetchone()[0]
                if n:
                    raise RuntimeError("gallery has prototypes but no encryption marker")
                conn.execute("INSERT INTO meta VALUES ('encryption', ?)", (wanted,))
                if self._cipher is not None:
                    nonce, ct = self._cipher.encrypt(_KEY_CHECK_PLAINTEXT)
                    conn.execute("INSERT INTO meta VALUES ('key_check', ?)", ((nonce + ct).hex(),))
            return
        if mode != wanted:
            raise EncryptionError(
                f"gallery at {self._config.path} was created with encryption={mode!r} "
                f"but is being opened with encryption={wanted!r}"
            )
        if self._cipher is not None:
            blob = bytes.fromhex(self._meta("key_check") or "")
            if self._cipher.decrypt(blob[:12], blob[12:]) != _KEY_CHECK_PLAINTEXT:
                raise EncryptionError("wrong encryption key for this gallery")

    def _seal(self, vec: npt.NDArray[np.float32], model: str) -> tuple[bytes, bytes | None]:
        raw = _vec_bytes(vec)
        if self._cipher is None:
            return raw, None
        nonce, ct = self._cipher.encrypt(raw, model.encode("utf-8"))
        return ct, nonce

    def _open(self, blob: bytes, nonce: bytes | None, model: str) -> npt.NDArray[np.float32]:
        if nonce is not None:
            if self._cipher is None:  # pragma: no cover - guarded by _init_encryption
                raise EncryptionError("encrypted prototype but no key")
            blob = self._cipher.decrypt(nonce, blob, model.encode("utf-8"))
        return np.frombuffer(blob, dtype="<f4").astype(np.float32)

    # --- index -----------------------------------------------------------------------

    def _load_index(self) -> None:
        rows = self._conn.execute(
            "SELECT p.id, p.gid, i.domain, p.model, p.vector, p.nonce"
            " FROM prototypes p JOIN identities i ON i.gid = p.gid ORDER BY p.id"
        )
        for proto_id, gid, domain, model, blob, nonce in rows:
            self._index.add(
                model, int(proto_id), gid, Domain(domain), self._open(blob, nonce, model)
            )

    # --- records ---------------------------------------------------------------------

    def _record(self, row: tuple[object, ...]) -> IdentityRecord:
        gid, domain, created_at, last_seen, label, enrolled, metadata, nproto = row
        return IdentityRecord(
            gid=str(gid),
            domain=Domain(str(domain)),
            created_at=float(created_at),  # type: ignore[arg-type]
            last_seen=float(last_seen),  # type: ignore[arg-type]
            label=None if label is None else str(label),
            enrolled=bool(enrolled),
            num_prototypes=int(nproto),  # type: ignore[call-overload]
            metadata=dict(json.loads(str(metadata))),
        )

    _SELECT_RECORD = (
        "SELECT i.gid, i.domain, i.created_at, i.last_seen, i.label, i.enrolled, i.metadata,"
        " (SELECT COUNT(*) FROM prototypes p WHERE p.gid = i.gid) FROM identities i"
    )

    def _require(self, gid: str) -> IdentityRecord:
        rec = self.get(gid)
        if rec is None:
            raise KeyError(f"unknown identity {gid!r}")
        return rec

    # --- Gallery protocol ------------------------------------------------------------

    def create_identity(
        self,
        domain: Domain,
        timestamp: float,
        label: str | None = None,
        enrolled: bool = False,
        metadata: Mapping[str, str] | None = None,
    ) -> str:
        """Create a new identity and return its gid (``recognar.core.ids.new_gid``)."""
        gid = new_gid(domain)
        with self._lock, self._tx() as conn:
            conn.execute(
                "INSERT INTO identities(gid, domain, created_at, last_seen, label, enrolled,"
                " metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    gid,
                    domain.value,
                    float(timestamp),
                    float(timestamp),
                    label,
                    int(enrolled),
                    json.dumps(dict(metadata or {}), sort_keys=True),
                ),
            )
        return gid

    def add(self, gid: str, embedding: Embedding, timestamp: float) -> None:
        """Add an appearance sample; see the class docstring for the prototype policy.

        ``last_seen`` advances to ``timestamp`` even if the sample is not kept.
        """
        self.add_sample(gid, embedding, timestamp)

    def add_sample(self, gid: str, embedding: Embedding, timestamp: float) -> AddOutcome:
        """Like :meth:`add` but reports what happened to the sample."""
        with self._lock:
            rec = self._require(gid)
            model = embedding.model
            dim = self._index.dim(model)
            if dim is not None and dim != embedding.vector.shape[0]:
                raise ValueError(f"model {model!r} has dim {dim}, got {embedding.vector.shape[0]}")
            vec = np.asarray(embedding.vector, dtype=np.float32)
            outcome: AddOutcome
            victim: int | None = None
            if embedding.quality < self._config.min_quality:
                outcome = AddOutcome.REJECTED_QUALITY
            else:
                outcome, victim = self._decide(gid, model, vec, embedding.quality)
            with self._tx() as conn:
                conn.execute(
                    "UPDATE identities SET last_seen = MAX(last_seen, ?) WHERE gid = ?",
                    (float(timestamp), gid),
                )
                new_id: int | None = None
                if outcome in (AddOutcome.ADDED, AddOutcome.REPLACED):
                    if victim is not None:
                        conn.execute("DELETE FROM prototypes WHERE id = ?", (victim,))
                    blob, nonce = self._seal(vec, model)
                    cur = conn.execute(
                        "INSERT INTO prototypes(gid, model, modality, dim, quality, timestamp,"
                        " vector, nonce) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            gid,
                            model,
                            embedding.modality.value,
                            int(vec.shape[0]),
                            float(embedding.quality),
                            float(timestamp),
                            blob,
                            nonce,
                        ),
                    )
                    new_id = int(cur.lastrowid or 0)
            # Mirror the committed change in the index.
            if victim is not None:
                self._index.remove(model, victim)
            if new_id is not None:
                self._index.add(model, new_id, gid, rec.domain, vec)
            return outcome

    def _proto_quality(self, ids: builtins.list[int]) -> dict[int, tuple[float, float]]:
        marks = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"SELECT id, quality, timestamp FROM prototypes WHERE id IN ({marks})", ids
        ).fetchall()
        return {int(i): (float(q), float(t)) for i, q, t in rows}

    def _redundancy(
        self, model: str, ids: builtins.list[int]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
        """Stacked vectors of ``ids`` and each one's similarity to its nearest sibling."""
        mat = np.stack([self._index.vector(model, i) for i in ids])
        sims = (mat @ mat.T).astype(np.float64)
        np.fill_diagonal(sims, -np.inf)
        return mat, sims.max(axis=1) if len(ids) > 1 else np.full(len(ids), -np.inf)

    def _most_redundant(self, model: str, ids: builtins.list[int]) -> tuple[int, float]:
        _, red = self._redundancy(model, ids)
        meta = self._proto_quality(ids)
        # Highest redundancy first; ties -> lowest quality, then oldest.
        best = max(
            range(len(ids)),
            key=lambda j: (round(float(red[j]), 6), -meta[ids[j]][0], -meta[ids[j]][1]),
        )
        return ids[best], float(red[best])

    def _decide(
        self, gid: str, model: str, vec: npt.NDArray[np.float32], quality: float
    ) -> tuple[AddOutcome, int | None]:
        ids = self._index.protos_of(gid, model)
        if len(ids) < self._config.max_prototypes_per_identity:
            return AddOutcome.ADDED, None
        victim, victim_red = self._most_redundant(model, ids)
        mat = np.stack([self._index.vector(model, i) for i in ids])
        sims = mat @ vec
        nn = int(np.argmax(sims))
        r_new = float(sims[nn])
        if r_new < victim_red:
            return AddOutcome.REPLACED, victim
        nn_id = ids[nn]
        if quality > self._proto_quality([nn_id])[nn_id][0]:
            return AddOutcome.REPLACED, nn_id
        return AddOutcome.DISCARDED, None

    def query(
        self,
        embedding: Embedding,
        k: int = 5,
        domain: Domain | None = None,
    ) -> builtins.list[GalleryMatch]:
        """Top-k identities by best-prototype cosine similarity, highest first.

        Only prototypes of ``embedding.model`` are compared; the returned ``modality`` is
        the query's.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("gallery is closed")
            hits = self._index.search(
                embedding.model, np.asarray(embedding.vector, dtype=np.float32), k, domain
            )
        return [GalleryMatch(h.gid, h.score, embedding.modality) for h in hits]

    def get(self, gid: str) -> IdentityRecord | None:
        with self._lock:
            row = self._conn.execute(self._SELECT_RECORD + " WHERE i.gid = ?", (gid,)).fetchone()
        return None if row is None else self._record(row)

    def list(self, domain: Domain | None = None) -> builtins.list[IdentityRecord]:
        with self._lock:
            if domain is None:
                rows = self._conn.execute(self._SELECT_RECORD + " ORDER BY i.created_at, i.gid")
            else:
                rows = self._conn.execute(
                    self._SELECT_RECORD + " WHERE i.domain = ? ORDER BY i.created_at, i.gid",
                    (domain.value,),
                )
            return [self._record(r) for r in rows.fetchall()]

    def update(
        self,
        gid: str,
        *,
        label: str | None = None,
        enrolled: bool | None = None,
        last_seen: float | None = None,
    ) -> None:
        """Set the given fields; ``None`` leaves a field unchanged.

        ``last_seen`` is set as given (it may move backwards, e.g. to correct a clock).
        """
        sets: builtins.list[str] = []
        args: builtins.list[object] = []
        if label is not None:
            sets.append("label = ?")
            args.append(label)
        if enrolled is not None:
            sets.append("enrolled = ?")
            args.append(int(enrolled))
        if last_seen is not None:
            sets.append("last_seen = ?")
            args.append(float(last_seen))
        with self._lock:
            self._require(gid)
            if not sets:
                return
            with self._tx() as conn:
                conn.execute(f"UPDATE identities SET {', '.join(sets)} WHERE gid = ?", (*args, gid))

    def set_metadata(self, gid: str, metadata: Mapping[str, str]) -> None:
        """Replace the identity's free-form string metadata."""
        with self._lock:
            self._require(gid)
            with self._tx() as conn:
                conn.execute(
                    "UPDATE identities SET metadata = ? WHERE gid = ?",
                    (json.dumps(dict(metadata), sort_keys=True), gid),
                )

    def merge(self, keep_gid: str, drop_gid: str) -> None:
        """Fold ``drop_gid`` into ``keep_gid``.

        Prototypes move to ``keep_gid`` (then each model is pruned back to
        ``max_prototypes_per_identity`` by removing the most redundant ones);
        ``created_at`` = earliest, ``last_seen`` = latest, ``label`` = keep's or else
        drop's, ``enrolled`` = either, metadata = drop's overlaid with keep's.
        """
        if keep_gid == drop_gid:
            raise ValueError("cannot merge an identity into itself")
        with self._lock:
            keep = self._require(keep_gid)
            drop = self._require(drop_gid)
            if keep.domain is not drop.domain:
                raise ValueError(
                    f"cannot merge {drop.domain.value} identity into {keep.domain.value} identity"
                )
            moved = self._conn.execute(
                "SELECT id, model FROM prototypes WHERE gid = ?", (drop_gid,)
            ).fetchall()
            with self._tx() as conn:
                conn.execute(
                    "UPDATE identities SET created_at = ?, last_seen = ?, label = ?,"
                    " enrolled = ?, metadata = ? WHERE gid = ?",
                    (
                        min(keep.created_at, drop.created_at),
                        max(keep.last_seen, drop.last_seen),
                        keep.label if keep.label is not None else drop.label,
                        int(keep.enrolled or drop.enrolled),
                        json.dumps({**drop.metadata, **keep.metadata}, sort_keys=True),
                        keep_gid,
                    ),
                )
                conn.execute("UPDATE prototypes SET gid = ? WHERE gid = ?", (keep_gid, drop_gid))
                conn.execute("DELETE FROM identities WHERE gid = ?", (drop_gid,))
            for proto_id, model in moved:
                self._index.reassign(model, int(proto_id), keep_gid, keep.domain)
            self._index.forget_gid(drop_gid)
            for model in {m for _, m in moved}:
                self._prune(keep_gid, model)
            self._checkpoint()

    def _prune(self, gid: str, model: str) -> None:
        cap = self._config.max_prototypes_per_identity
        ids = self._index.protos_of(gid, model)
        victims: builtins.list[int] = []
        while len(ids) > cap:
            victim, _ = self._most_redundant(model, ids)
            ids.remove(victim)
            victims.append(victim)
        if not victims:
            return
        with self._tx() as conn:
            conn.executemany("DELETE FROM prototypes WHERE id = ?", [(v,) for v in victims])
        for v in victims:
            self._index.remove(model, v)

    def delete(self, gid: str) -> None:
        """Erase the identity, all its prototypes and their index entries.

        Uses ``secure_delete`` and truncates the WAL so the vectors' bytes do not remain
        in the database files. Unknown gids are ignored.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, model FROM prototypes WHERE gid = ?", (gid,)
            ).fetchall()
            with self._tx() as conn:
                conn.execute("DELETE FROM prototypes WHERE gid = ?", (gid,))
                conn.execute("DELETE FROM identities WHERE gid = ?", (gid,))
            for proto_id, model in rows:
                self._index.remove(model, int(proto_id))
            self._index.forget_gid(gid)
            self._checkpoint()

    # --- introspection ---------------------------------------------------------------

    def prototypes(self, gid: str, model: str | None = None) -> builtins.list[PrototypeInfo]:
        """Stored prototypes of ``gid`` (decrypted), optionally for one model."""
        sql = (
            "SELECT id, gid, model, modality, quality, timestamp, vector, nonce"
            " FROM prototypes WHERE gid = ?"
        )
        args: tuple[str, ...] = (gid,)
        if model is not None:
            sql += " AND model = ?"
            args = (gid, model)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id", args).fetchall()
            return [
                PrototypeInfo(
                    id=int(i),
                    gid=str(g),
                    model=str(m),
                    modality=Modality(str(mod)),
                    quality=float(q),
                    timestamp=float(t),
                    vector=self._open(blob, nonce, str(m)),
                )
                for i, g, m, mod, q, t, blob, nonce in rows
            ]

    def index_size(self, model: str | None = None) -> int:
        """Number of vectors held in the in-memory index."""
        with self._lock:
            return self._index.size(model)

    def index_contains(self, gid: str) -> bool:
        with self._lock:
            return self._index.contains_gid(gid)

    def models(self) -> builtins.list[str]:
        with self._lock:
            return self._index.models()
