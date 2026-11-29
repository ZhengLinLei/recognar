"""Persistent identity gallery and vector index. Owner: WP-A."""

from recognar.gallery.enrollment import add_enrollment_samples, enroll
from recognar.gallery.index import VectorIndex
from recognar.gallery.sqlite_gallery import AddOutcome, PrototypeInfo, SqliteGallery

__all__ = [
    "AddOutcome",
    "PrototypeInfo",
    "SqliteGallery",
    "VectorIndex",
    "add_enrollment_samples",
    "enroll",
]
