"""Dados de treino. Os datasets (que usam PyTorch) só carregam quando pedidos."""
from . import licenses  # noqa: F401
from .genres import GENRE_ID, GENRES, LABELS, genre_id  # noqa: F401
from .manifest import VIDEO_EXT, build_manifest, merge_manifests  # noqa: F401

_LAZY = {"SyntheticBroadcastDataset", "VideoClipDataset", "collate", "synth_clip"}


def __getattr__(name):
    if name in _LAZY:
        from . import dataset
        return getattr(dataset, name)
    raise AttributeError(f"module 'visionengine.data' has no attribute {name!r}")


__all__ = ["GENRES", "GENRE_ID", "LABELS", "VIDEO_EXT", "build_manifest", "genre_id", "merge_manifests", "licenses", *sorted(_LAZY)]
