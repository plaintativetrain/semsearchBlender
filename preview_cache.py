"""Preview thumbnail cache for the search-result panel.

Bridges the on-disk PNGs that workers wrote to `_semindex/previews/<hash>.png`
into Blender's native preview cache (`bpy.utils.previews`), which gives us
back integer `icon_id`s that the panel layout can render via
`layout.template_icon(icon_value=icon_id, ...)` or
`row.label(icon_value=icon_id)`.

A single module-level `ImagePreviewCollection` is created at register time
and torn down at unregister — failing to do so is a documented cause of
addon-reload crashes.

Loaded thumbnails are keyed by their content hash. The cache trims itself
to `MAX_ENTRIES` to avoid unbounded growth as the user runs many searches.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Optional

import bpy

try:
    from . import storage
except ImportError:
    import storage  # type: ignore

MAX_ENTRIES = 256

_pcoll = None  # type: ignore
_load_order: "OrderedDict[str, int]" = OrderedDict()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def register() -> None:
    global _pcoll
    if _pcoll is None:
        _pcoll = bpy.utils.previews.new()


def unregister() -> None:
    global _pcoll
    if _pcoll is not None:
        try:
            bpy.utils.previews.remove(_pcoll)
        except Exception:
            pass
        _pcoll = None
    _load_order.clear()


def clear() -> None:
    """Drop every loaded thumbnail. The next `get_icon_id` call repopulates."""
    global _pcoll
    if _pcoll is not None:
        try:
            _pcoll.clear()
        except Exception:
            pass
    _load_order.clear()


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def _png_path(library_root: str, preview_hash: str) -> str:
    return os.path.join(storage.previews_dir(library_root), f"{preview_hash}.png")


def get_icon_id(library_root: str, preview_hash: str) -> int:
    """Resolve a `(library_root, preview_hash)` pair to a `bpy.utils.previews`
    icon_id, loading the PNG on the first call. Returns 0 if the PNG isn't
    on disk or loading fails — callers should fall back to a placeholder
    icon name in that case."""
    if not (preview_hash and library_root) or _pcoll is None:
        return 0

    # `bpy.utils.previews` keys are arbitrary; use a unique key per
    # (library_root, hash) pair so that different libraries with collidingly-
    # named PNGs don't trample each other.
    key = f"{library_root}::{preview_hash}"

    existing = _pcoll.get(key)
    if existing is not None:
        # Bump LRU and return.
        _load_order.move_to_end(key)
        return existing.icon_id

    path = _png_path(library_root, preview_hash)
    if not os.path.isfile(path):
        return 0

    try:
        entry = _pcoll.load(key, path, "IMAGE")
    except (KeyError, RuntimeError) as exc:
        print(f"[semsearch] preview load failed for {path}: {exc}")
        return 0

    _load_order[key] = entry.icon_id
    _trim_to_capacity()
    return entry.icon_id


def _trim_to_capacity() -> None:
    """LRU-trim the preview cache to `MAX_ENTRIES`. `bpy.utils.previews` does
    not expose individual remove(); the closest stable API is full clear, so
    we only invoke it on overflow (rare) rather than on every search."""
    if len(_load_order) <= MAX_ENTRIES:
        return
    if _pcoll is None:
        return
    # Full reset; the next render of any visible result will lazy-reload.
    try:
        _pcoll.clear()
    except Exception:
        pass
    _load_order.clear()
