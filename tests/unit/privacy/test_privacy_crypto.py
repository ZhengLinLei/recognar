from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cryptography")

from recognar.core.config import GalleryConfig
from recognar.core.types import Domain, Embedding, Modality
from recognar.gallery import SqliteGallery
from recognar.privacy.crypto import (
    EncryptionError,
    VectorCipher,
    decode_key,
    generate_key,
    key_from_env,
)

ENV = "RECOGNAR_TEST_KEY"


def _emb(seed: int) -> Embedding:
    return Embedding.from_raw(np.random.default_rng(seed).standard_normal(16), "m@1", Modality.FACE)


def test_key_encoding_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    key = generate_key()
    assert len(decode_key(key)) == 32
    std = base64.b64encode(b"k" * 16).decode()
    assert decode_key(std) == b"k" * 16
    with pytest.raises(EncryptionError):
        decode_key("not base64 !!")
    with pytest.raises(EncryptionError, match="bytes"):
        decode_key(base64.b64encode(b"short").decode())
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(EncryptionError, match="not set"):
        key_from_env(ENV)
    monkeypatch.setenv(ENV, key)
    assert key_from_env(ENV) == decode_key(key)


def test_cipher_roundtrip_and_tamper() -> None:
    c = VectorCipher(decode_key(generate_key()))
    nonce, ct = c.encrypt(b"hello", b"m@1")
    assert c.decrypt(nonce, ct, b"m@1") == b"hello"
    with pytest.raises(EncryptionError):
        c.decrypt(nonce, ct, b"other@1")
    with pytest.raises(EncryptionError):
        VectorCipher(decode_key(generate_key())).decrypt(nonce, ct, b"m@1")
    with pytest.raises(EncryptionError):
        VectorCipher(b"x" * 5)


def _cfg(tmp_path: Path, encrypt: bool = True) -> GalleryConfig:
    return GalleryConfig(path=tmp_path / "enc.db", encrypt=encrypt, key_env=ENV)


def test_encrypted_gallery_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, generate_key())
    emb = _emb(1)
    with SqliteGallery(_cfg(tmp_path)) as g:
        gid = g.create_identity(Domain.PERSON, 0.0)
        g.add(gid, emb, 0.0)
        assert g.query(emb)[0].gid == gid
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("enc.db"))
    assert emb.vector.astype("<f4").tobytes() not in raw
    with SqliteGallery(_cfg(tmp_path)) as g:
        (m,) = g.query(emb)
        assert m.gid == gid and m.score == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(g.prototypes(gid)[0].vector, emb.vector)


def test_encrypted_gallery_wrong_or_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, generate_key())
    with SqliteGallery(_cfg(tmp_path)) as g:
        g.add(g.create_identity(Domain.PERSON, 0.0), _emb(1), 0.0)
    monkeypatch.setenv(ENV, generate_key())
    with pytest.raises(EncryptionError):
        SqliteGallery(_cfg(tmp_path))
    monkeypatch.delenv(ENV)
    with pytest.raises(EncryptionError, match="not set"):
        SqliteGallery(_cfg(tmp_path))
    with pytest.raises(EncryptionError, match="encryption"):
        SqliteGallery(_cfg(tmp_path, encrypt=False))


def test_plain_gallery_cannot_be_opened_encrypted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    SqliteGallery(_cfg(tmp_path, encrypt=False)).close()
    monkeypatch.setenv(ENV, generate_key())
    with pytest.raises(EncryptionError, match="encryption"):
        SqliteGallery(_cfg(tmp_path))
