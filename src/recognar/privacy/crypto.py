"""Encryption at rest for embedding vectors (AES-256-GCM).

The key never lives in the config file or the database: it is read from an environment
variable (``GalleryConfig.key_env``, default ``RECOGNAR_KEY``) holding a base64-encoded
16, 24 or 32 byte key. Generate one with::

    python -c "from recognar.privacy.crypto import generate_key; print(generate_key())"

``cryptography`` is an optional dependency (``pip install 'recognar[gallery]'``) and is
imported lazily so ``import recognar`` stays light.
"""

from __future__ import annotations

import base64
import binascii
import os
import secrets
from typing import Any

NONCE_SIZE = 12
"""AES-GCM nonce length in bytes (96 bits, the recommended size)."""

_VALID_KEY_SIZES = (16, 24, 32)


class EncryptionError(RuntimeError):
    """Raised for missing / invalid keys or data that fails authentication."""


def generate_key() -> str:
    """A fresh random 256-bit key, base64 (urlsafe) encoded, for the key env var."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def decode_key(text: str) -> bytes:
    """Decode a base64 (standard or urlsafe) key and check its length."""
    raw = text.strip()
    padded = raw + "=" * (-len(raw) % 4)
    try:
        if "-" in padded or "_" in padded:
            key = base64.urlsafe_b64decode(padded)
        else:
            key = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise EncryptionError("encryption key is not valid base64") from exc
    if len(key) not in _VALID_KEY_SIZES:
        raise EncryptionError(f"encryption key must decode to 16, 24 or 32 bytes, got {len(key)}")
    return key


def key_from_env(var: str) -> bytes:
    """Read and decode the key held by environment variable ``var``."""
    value = os.environ.get(var)
    if not value:
        raise EncryptionError(f"encryption is enabled but environment variable {var!r} is not set")
    return decode_key(value)


class VectorCipher:
    """Authenticated encryption of small byte strings (embedding vectors).

    Each call to :meth:`encrypt` uses a fresh random nonce; ``aad`` (associated data) is
    authenticated but not encrypted, so a ciphertext cannot be moved to another context
    (e.g. another embedding model) without detection.
    """

    def __init__(self, key: bytes) -> None:
        if len(key) not in _VALID_KEY_SIZES:
            raise EncryptionError("AES key must be 16, 24 or 32 bytes")
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise EncryptionError(
                "encryption needs the 'cryptography' package: pip install 'recognar[gallery]'"
            ) from exc
        self._aead: Any = AESGCM(key)

    @classmethod
    def from_env(cls, var: str) -> VectorCipher:
        return cls(key_from_env(var))

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> tuple[bytes, bytes]:
        """Return ``(nonce, ciphertext)``; the ciphertext includes the 16-byte GCM tag."""
        nonce = os.urandom(NONCE_SIZE)
        ciphertext: bytes = self._aead.encrypt(nonce, plaintext, aad)
        return nonce, ciphertext

    def decrypt(self, nonce: bytes, ciphertext: bytes, aad: bytes = b"") -> bytes:
        from cryptography.exceptions import InvalidTag  # noqa: PLC0415

        try:
            plaintext: bytes = self._aead.decrypt(nonce, ciphertext, aad)
        except InvalidTag as exc:
            raise EncryptionError("decryption failed: wrong key or tampered data") from exc
        return plaintext
