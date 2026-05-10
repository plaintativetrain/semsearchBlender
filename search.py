"""Phase 2 search runtime.

Embeds the user's query with the same all-MiniLM-L6-v2 model used during
indexing, then runs cosine similarity against each library's vector matrix
(`vectors @ query`, since vectors are L2-normalized at indexing time).
Results are merged across libraries, top-K filtered, threshold filtered,
and SQLite-enriched for display.

Keystroke debounce: every change to `wm.semsearch.query` calls
`schedule_query`, which (re)registers a `bpy.app.timers` callback to fire
the actual search 200 ms later. Subsequent keystrokes within that window
cancel the pending timer and start a new one — so on a fast typist we run
exactly one inference per pause, not one per character.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import bpy
import numpy as np

from . import models, storage

DEBOUNCE_SECONDS = 0.2
DEFAULT_LIMIT = 20
SCORE_THRESHOLD = 0.20  # cosine; tune later. Values < this are dropped.


# ---------------------------------------------------------------------------
# Index loading (cached per-library)
# ---------------------------------------------------------------------------


@dataclass
class LoadedIndex:
    name: str
    root: str
    vectors: np.ndarray  # [N, EMBED_DIM] float32, L2-normalized
    embedding_model: str


_index_cache: List[LoadedIndex] = []
_index_cache_mtimes: dict = {}  # path -> mtime, for invalidation


def _library_root_paths() -> List[Tuple[str, str]]:
    out = []
    for lib in bpy.context.preferences.filepaths.asset_libraries:
        root = bpy.path.abspath(lib.path) if lib.path else ""
        if root and os.path.isdir(root):
            out.append((lib.name, root))
    return out


def _maybe_reload_indices() -> List[LoadedIndex]:
    """Refresh the in-memory cache if any sidecar's vectors.npy mtime changed."""
    global _index_cache
    fresh: List[LoadedIndex] = []
    new_mtimes: dict = {}
    for name, root in _library_root_paths():
        vp = storage.vectors_path(root)
        if not (os.path.isfile(vp) and os.path.isfile(storage.assets_path(root))):
            continue
        mt = os.path.getmtime(vp)
        new_mtimes[vp] = mt
        manifest = storage.read_manifest(root)
        embedding_model = manifest.embedding_model if manifest else ""
        # Reuse from cache if mtime unchanged.
        cached = next(
            (li for li in _index_cache if li.root == root and _index_cache_mtimes.get(vp) == mt),
            None,
        )
        if cached is not None:
            fresh.append(cached)
            continue
        try:
            vecs = np.load(vp, mmap_mode=None)
        except (OSError, ValueError):
            continue
        if vecs.dtype != np.float32:
            vecs = vecs.astype(np.float32, copy=False)
        fresh.append(LoadedIndex(name=name, root=root, vectors=vecs, embedding_model=embedding_model))
    _index_cache_mtimes.clear()
    _index_cache_mtimes.update(new_mtimes)
    _index_cache = fresh
    return fresh


def loaded_indices() -> List[LoadedIndex]:
    return _maybe_reload_indices()


def has_phase2_indices() -> bool:
    indices = _maybe_reload_indices()
    return any(_is_compatible_model(li.embedding_model) for li in indices)


def _is_compatible_model(embedding_model: str) -> bool:
    """Vectors are comparable to the current query embedder iff the manifest
    was produced by the same text encoder. Captioning (suffix `+vit-gpt2…`)
    affects the doc, not the encoder, so both forms are accepted."""
    return embedding_model.startswith(models.MODEL_ID)


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


def run_query(query: str, *, limit: int = DEFAULT_LIMIT) -> List[dict]:
    q = (query or "").strip()
    if not q:
        return []

    indices = _maybe_reload_indices()
    if not indices:
        return []

    try:
        from . import worker_embed

        qvec = worker_embed.embed_query(q)
    except (models.OnnxRuntimeMissing, models.ModelMissing):
        # Surface zero results; the panel-side banner explains the situation.
        return []
    except Exception as exc:
        print(f"[semsearch] query embedding failed: {exc}")
        return []

    qvec = qvec.astype(np.float32, copy=False)

    # Score every library independently, keeping (library_index, row, score).
    scored: List[Tuple[int, int, float]] = []
    for li_idx, li in enumerate(indices):
        if li.vectors.shape[0] == 0:
            continue
        if not _is_compatible_model(li.embedding_model):
            # Vectors were produced by the Phase-1 stub embedder (or by an
            # embedder we don't speak); skip rather than return nonsense
            # scores. Captioning suffixes are accepted — see
            # `_is_compatible_model`.
            continue
        scores = li.vectors @ qvec  # [N]
        # Top-K within library, then merge globally.
        k = min(limit, scores.shape[0])
        if k <= 0:
            continue
        if k < scores.shape[0]:
            top_idx = np.argpartition(-scores, k - 1)[:k]
        else:
            top_idx = np.arange(scores.shape[0])
        for row in top_idx.tolist():
            scored.append((li_idx, int(row), float(scores[row])))

    if not scored:
        return []

    scored.sort(key=lambda x: x[2], reverse=True)
    scored = [t for t in scored if t[2] >= SCORE_THRESHOLD][:limit]
    if not scored:
        return []

    # Group rows by library so we can do one SQL query per library.
    by_lib: dict = {}
    for li_idx, row, score in scored:
        # Vector row index `i` corresponds to SQLite rowid `i + 1` in our
        # insert-order convention (storage.py).
        by_lib.setdefault(li_idx, []).append((row + 1, score))

    rows_out: List[dict] = []
    for li_idx, pairs in by_lib.items():
        li = indices[li_idx]
        rowids = [p[0] for p in pairs]
        score_by_rowid = {p[0]: p[1] for p in pairs}
        try:
            conn = storage.open_assets_db(li.root, read_only=True)
        except Exception:
            continue
        try:
            qmarks = ",".join("?" for _ in rowids)
            cur = conn.execute(
                f"""
                SELECT rowid, library_name, blend_path, asset_type, name,
                       description, tags, catalog_path, preview_hash
                FROM assets
                WHERE rowid IN ({qmarks})
                """,
                rowids,
            )
            for r in cur:
                rows_out.append(
                    {
                        "score": float(score_by_rowid.get(r["rowid"], 0.0)),
                        "library_name": r["library_name"] or li.name,
                        "library_root": li.root,
                        "blend_path": r["blend_path"] or "",
                        "asset_type": r["asset_type"] or "",
                        "name": r["name"] or "",
                        "description": r["description"] or "",
                        "tags": r["tags"] or "",
                        "catalog_path": r["catalog_path"] or "",
                        "preview_hash": r["preview_hash"] or "",
                    }
                )
        finally:
            conn.close()

    rows_out.sort(key=lambda d: d["score"], reverse=True)
    return rows_out[:limit]


# ---------------------------------------------------------------------------
# Debounce machinery
# ---------------------------------------------------------------------------


_pending_fn: Optional[Callable] = None
_results_writer: Optional[Callable[[List[dict]], None]] = None


def set_results_writer(writer: Callable[[List[dict]], None]) -> None:
    """Wire the property-side mutation callback. The panel-facing layer
    (`properties.py`) installs a function that copies search hits into the
    `wm.semsearch.results` collection and triggers a redraw."""
    global _results_writer
    _results_writer = writer


def cancel_pending() -> None:
    global _pending_fn
    if _pending_fn is None:
        return
    try:
        if bpy.app.timers.is_registered(_pending_fn):
            bpy.app.timers.unregister(_pending_fn)
    except (ValueError, RuntimeError):
        pass
    _pending_fn = None


def schedule_query(query: str) -> None:
    """Public entry from the property update callback. Cancels any pending
    timer and registers a fresh one to fire after `DEBOUNCE_SECONDS`."""
    cancel_pending()

    # Snapshot the wm reference so we read the freshest query at fire time
    # (the user may keep typing between schedule and fire).
    def _fire():
        global _pending_fn
        _pending_fn = None
        wm = bpy.context.window_manager
        if wm is None or not hasattr(wm, "semsearch"):
            return None
        latest = wm.semsearch.query
        results = run_query(latest)
        if _results_writer is not None:
            try:
                _results_writer(results)
            except Exception as exc:
                print(f"[semsearch] results writer failed: {exc}")
        # Force a redraw of any visible Asset Browser sidebars.
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type == "FILE_BROWSER":
                    area.tag_redraw()
        return None

    global _pending_fn
    _pending_fn = _fire
    bpy.app.timers.register(_fire, first_interval=DEBOUNCE_SECONDS)
