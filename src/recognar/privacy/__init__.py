"""Encryption at rest and retention. Owner: WP-A.

``recognar.privacy.crypto`` needs the optional ``cryptography`` package (extra
``gallery``) only when a cipher is actually constructed.
"""

from recognar.privacy.retention import apply_retention, purge_stale, stale_identities

__all__ = ["apply_retention", "purge_stale", "stale_identities"]
