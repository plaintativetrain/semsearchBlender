"""SQLite + numpy sidecar storage for the semantic index.

One sidecar per asset library, rooted at `<library_root>/_semindex/`:

    manifest.json        per-file mtimes + index version + library metadata
    assets.sqlite        one row per indexed asset, rowid auto-assigned in insert order
    vectors.npy          float32 [N, EMBED_DIM], row i corresponds to sqlite rowid (i + 1)
    previews/<hash>.png  preview thumbnails, content-hashed
    shards/              transient per-worker output (deleted after merge)
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

EMBED_DIM = 384
INDEX_VERSION = 1
SIDECAR_DIRNAME = "_semindex"
SHARDS_DIRNAME = "shards"
PREVIEWS_DIRNAME = "previews"
MANIFEST_FILENAME = "manifest.json"
ASSETS_FILENAME = "assets.sqlite"
VECTORS_FILENAME = "vectors.npy"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS assets (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    library_name TEXT,
    blend_path TEXT,
    asset_type TEXT,
    name TEXT,
    description TEXT,
    tags TEXT,
    catalog_path TEXT,
    preview_hash TEXT,
    synthetic_doc TEXT
);
"""

CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_blend_path ON assets(blend_path);"

INSERT_SQL = """
INSERT INTO assets (
    library_name, blend_path, asset_type, name,
    description, tags, catalog_path, preview_hash, synthetic_doc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def sidecar_dir(library_root: str) -> str:
    return os.path.join(library_root, SIDECAR_DIRNAME)


def shards_dir(library_root: str) -> str:
    return os.path.join(sidecar_dir(library_root), SHARDS_DIRNAME)


def previews_dir(library_root: str) -> str:
    return os.path.join(sidecar_dir(library_root), PREVIEWS_DIRNAME)


def manifest_path(library_root: str) -> str:
    return os.path.join(sidecar_dir(library_root), MANIFEST_FILENAME)


def assets_path(library_root: str) -> str:
    return os.path.join(sidecar_dir(library_root), ASSETS_FILENAME)


def vectors_path(library_root: str) -> str:
    return os.path.join(sidecar_dir(library_root), VECTORS_FILENAME)


def ensure_sidecar(library_root: str) -> None:
    os.makedirs(sidecar_dir(library_root), exist_ok=True)
    os.makedirs(shards_dir(library_root), exist_ok=True)
    os.makedirs(previews_dir(library_root), exist_ok=True)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass
class Manifest:
    library_name: str
    library_root: str
    index_version: int
    embedding_model: str
    file_mtimes: Dict[str, float]
    updated_at: float

    def to_json(self) -> dict:
        return {
            "library_name": self.library_name,
            "library_root": self.library_root,
            "index_version": self.index_version,
            "embedding_model": self.embedding_model,
            "file_mtimes": self.file_mtimes,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Manifest":
        return cls(
            library_name=data.get("library_name", ""),
            library_root=data.get("library_root", ""),
            index_version=int(data.get("index_version", 0)),
            embedding_model=data.get("embedding_model", ""),
            file_mtimes={str(k): float(v) for k, v in (data.get("file_mtimes") or {}).items()},
            updated_at=float(data.get("updated_at", 0.0)),
        )


def read_manifest(library_root: str) -> Optional[Manifest]:
    path = manifest_path(library_root)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return Manifest.from_json(json.load(fh))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def write_manifest(library_root: str, manifest: Manifest) -> None:
    ensure_sidecar(library_root)
    path = manifest_path(library_root)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest.to_json(), fh, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Canonical SQLite + vectors
# ---------------------------------------------------------------------------


def open_assets_db(library_root: str, *, read_only: bool = False) -> sqlite3.Connection:
    ensure_sidecar(library_root)
    path = assets_path(library_root)
    if read_only and os.path.isfile(path):
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)
        conn.executescript(CREATE_TABLE_SQL + CREATE_INDEX_SQL)
        conn.commit()
    conn.row_factory = sqlite3.Row
    return conn


def load_vectors(library_root: str) -> np.ndarray:
    path = vectors_path(library_root)
    if not os.path.isfile(path):
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    try:
        return np.load(path, mmap_mode=None)
    except (OSError, ValueError):
        return np.zeros((0, EMBED_DIM), dtype=np.float32)


def write_vectors(library_root: str, vectors: np.ndarray) -> None:
    ensure_sidecar(library_root)
    path = vectors_path(library_root)
    tmp = path + ".tmp"
    np.save(tmp, vectors.astype(np.float32, copy=False))
    # np.save tacks on .npy if the path lacks it, which it does here
    if not os.path.isfile(tmp) and os.path.isfile(tmp + ".npy"):
        tmp = tmp + ".npy"
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Shard write (used by workers)
# ---------------------------------------------------------------------------


@dataclass
class ShardWriter:
    library_root: str
    worker_id: int
    _conn: Optional[sqlite3.Connection] = None
    _vectors: Optional[List[np.ndarray]] = None
    _tmp_sqlite_path: Optional[str] = None

    def __post_init__(self) -> None:
        ensure_sidecar(self.library_root)
        self._tmp_sqlite_path = os.path.join(
            shards_dir(self.library_root), f"shard_{self.worker_id}.tmp.sqlite"
        )
        if os.path.isfile(self._tmp_sqlite_path):
            os.remove(self._tmp_sqlite_path)
        self._conn = sqlite3.connect(self._tmp_sqlite_path)
        self._conn.executescript(CREATE_TABLE_SQL + CREATE_INDEX_SQL)
        self._conn.commit()
        self._vectors = []

    def add(self, row: dict, vector: np.ndarray) -> None:
        assert self._conn is not None and self._vectors is not None
        self._conn.execute(
            INSERT_SQL,
            (
                row.get("library_name", ""),
                row.get("blend_path", ""),
                row.get("asset_type", ""),
                row.get("name", ""),
                row.get("description", ""),
                row.get("tags", ""),
                row.get("catalog_path", ""),
                row.get("preview_hash", ""),
                row.get("synthetic_doc", ""),
            ),
        )
        v = vector.astype(np.float32, copy=False)
        if v.shape != (EMBED_DIM,):
            raise ValueError(f"shard vector shape mismatch: {v.shape}")
        self._vectors.append(v)

    def finalize(self) -> Tuple[str, str]:
        """Atomically promote the shard files. Returns (sqlite_path, npy_path)."""
        assert self._conn is not None and self._vectors is not None
        self._conn.commit()
        self._conn.close()
        self._conn = None

        final_sqlite = os.path.join(
            shards_dir(self.library_root), f"shard_{self.worker_id}.sqlite"
        )
        final_npy = os.path.join(
            shards_dir(self.library_root), f"shard_{self.worker_id}.npy"
        )

        if self._vectors:
            arr = np.stack(self._vectors, axis=0)
        else:
            arr = np.zeros((0, EMBED_DIM), dtype=np.float32)
        tmp_npy = final_npy + ".tmp"
        np.save(tmp_npy, arr)
        if not os.path.isfile(tmp_npy) and os.path.isfile(tmp_npy + ".npy"):
            tmp_npy = tmp_npy + ".npy"
        os.replace(tmp_npy, final_npy)
        os.replace(self._tmp_sqlite_path, final_sqlite)
        return final_sqlite, final_npy

    def discard(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
        if self._tmp_sqlite_path and os.path.isfile(self._tmp_sqlite_path):
            try:
                os.remove(self._tmp_sqlite_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Status (worker -> foreground IPC)
# ---------------------------------------------------------------------------


def status_path(library_root: str, worker_id: int) -> str:
    return os.path.join(shards_dir(library_root), f"shard_{worker_id}.status.json")


def write_status(
    library_root: str,
    worker_id: int,
    *,
    pid: int,
    state: str,
    files_total: int,
    files_done: int,
    current_file: str = "",
    error_message: Optional[str] = None,
    started_at: Optional[float] = None,
) -> None:
    payload = {
        "worker_id": worker_id,
        "pid": pid,
        "state": state,
        "files_total": files_total,
        "files_done": files_done,
        "current_file": current_file,
        "error_message": error_message,
        "started_at": started_at if started_at is not None else time.time(),
        "updated_at": time.time(),
    }
    ensure_sidecar(library_root)
    final = status_path(library_root, worker_id)
    tmp = final + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, final)


def read_status(library_root: str, worker_id: int) -> Optional[dict]:
    path = status_path(library_root, worker_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Merge (foreground after workers exit)
# ---------------------------------------------------------------------------


def validate_shard(shard_sqlite: str, shard_npy: str) -> Tuple[bool, int]:
    """Return (is_valid, row_count). A shard is valid iff sqlite row count == npy first dim."""
    if not (os.path.isfile(shard_sqlite) and os.path.isfile(shard_npy)):
        return False, 0
    try:
        conn = sqlite3.connect(f"file:{shard_sqlite}?mode=ro", uri=True)
        try:
            sql_count = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        finally:
            conn.close()
        npy_data = np.load(shard_npy, mmap_mode="r")
        if npy_data.ndim != 2 or npy_data.shape[1] != EMBED_DIM:
            return False, 0
        return sql_count == npy_data.shape[0], int(sql_count)
    except (sqlite3.Error, OSError, ValueError):
        return False, 0


def delete_blend_rows(conn: sqlite3.Connection, blend_paths: List[str]) -> List[int]:
    """Delete all rows whose blend_path is in the given list. Returns deleted rowids."""
    if not blend_paths:
        return []
    qmarks = ",".join("?" for _ in blend_paths)
    cursor = conn.execute(f"SELECT rowid FROM assets WHERE blend_path IN ({qmarks})", blend_paths)
    rowids = [row[0] for row in cursor.fetchall()]
    if rowids:
        conn.execute(f"DELETE FROM assets WHERE blend_path IN ({qmarks})", blend_paths)
    return rowids


def merge_shards(
    library_root: str,
    shard_sqlite_paths: List[str],
    shard_npy_paths: List[str],
    *,
    deleted_blend_paths: Optional[List[str]] = None,
) -> Tuple[int, int]:
    """Merge per-worker shards into the canonical sqlite + npy.

    Returns (rows_added, rows_deleted).
    """
    deleted_blend_paths = deleted_blend_paths or []

    canon_conn = open_assets_db(library_root, read_only=False)
    try:
        existing_vectors = load_vectors(library_root)

        # 1) Drop any rows whose source file was deleted on disk.
        deleted_rowids = delete_blend_rows(canon_conn, deleted_blend_paths)

        # 2) Drop rows for any blend_path covered by the new shards (so reindex replaces in place).
        replaced_blend_paths = _shard_blend_paths(shard_sqlite_paths)
        if replaced_blend_paths:
            deleted_rowids.extend(delete_blend_rows(canon_conn, list(replaced_blend_paths)))

        # 3) Filter the canonical vector matrix down to surviving rowids, in their current order.
        deleted_rowids_set = set(deleted_rowids)
        surviving_rowids = [
            r[0]
            for r in canon_conn.execute("SELECT rowid FROM assets ORDER BY rowid").fetchall()
        ]
        if existing_vectors.shape[0] != len(surviving_rowids) + len(deleted_rowids_set):
            # Something is out of sync; rebuild the surviving slice by index, dropping deleted ones.
            keep_indices = [
                i
                for i, rowid in enumerate(_legacy_rowid_sequence(existing_vectors.shape[0]))
                if rowid not in deleted_rowids_set
            ]
            surviving_vectors = existing_vectors[keep_indices] if keep_indices else np.zeros(
                (0, EMBED_DIM), dtype=np.float32
            )
        else:
            surviving_vectors = existing_vectors  # already aligned

        # 4) Append shard rows, preserving (sqlite rowid order) ↔ (npy row order) within each shard.
        appended_vectors: List[np.ndarray] = [surviving_vectors]
        rows_added = 0

        for shard_sqlite, shard_npy in zip(shard_sqlite_paths, shard_npy_paths):
            ok, count = validate_shard(shard_sqlite, shard_npy)
            if not ok or count == 0:
                continue
            shard_conn = sqlite3.connect(f"file:{shard_sqlite}?mode=ro", uri=True)
            shard_conn.row_factory = sqlite3.Row
            try:
                shard_rows = shard_conn.execute(
                    """
                    SELECT library_name, blend_path, asset_type, name,
                           description, tags, catalog_path, preview_hash, synthetic_doc
                    FROM assets ORDER BY rowid
                    """
                ).fetchall()
            finally:
                shard_conn.close()

            shard_vectors = np.load(shard_npy)
            for i, row in enumerate(shard_rows):
                canon_conn.execute(INSERT_SQL, tuple(row))
            appended_vectors.append(shard_vectors)
            rows_added += len(shard_rows)

        canon_conn.commit()
        merged_vectors = np.concatenate(appended_vectors, axis=0) if appended_vectors else np.zeros(
            (0, EMBED_DIM), dtype=np.float32
        )
        write_vectors(library_root, merged_vectors)
        return rows_added, len(deleted_rowids_set)
    finally:
        canon_conn.close()


def _shard_blend_paths(shard_sqlite_paths: List[str]) -> set:
    paths: set = set()
    for shard in shard_sqlite_paths:
        if not os.path.isfile(shard):
            continue
        try:
            conn = sqlite3.connect(f"file:{shard}?mode=ro", uri=True)
            try:
                for (bp,) in conn.execute("SELECT DISTINCT blend_path FROM assets"):
                    if bp:
                        paths.add(bp)
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return paths


def _legacy_rowid_sequence(n: int) -> List[int]:
    return list(range(1, n + 1))


def cleanup_shards(library_root: str) -> None:
    sd = shards_dir(library_root)
    if not os.path.isdir(sd):
        return
    for fname in os.listdir(sd):
        if fname.startswith("shard_"):
            try:
                os.remove(os.path.join(sd, fname))
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Shard quarantine (Phase 4 — postmortem on failed merges)
# ---------------------------------------------------------------------------


QUARANTINE_DIRNAME = "quarantine"
QUARANTINE_KEEP_LAST = 5


def quarantine_dir(library_root: str) -> str:
    return os.path.join(shards_dir(library_root), QUARANTINE_DIRNAME)


def quarantine_failed_shard(library_root: str, worker_id: int) -> Optional[str]:
    """Move a failing shard's sqlite + npy + status JSON into a timestamped
    quarantine subfolder so the user (or future me) can autopsy what went
    wrong. Returns the quarantine path, or None if there was nothing to
    quarantine.

    Diagnostic logs (`worker_<id>.diag.log`) are NOT moved — they're written
    in append mode and may still be in use by other tooling. The tail of
    the diag log is already embedded in `run_summary.json` anyway.
    """
    sd = shards_dir(library_root)
    candidates = [
        f"shard_{worker_id}.sqlite",
        f"shard_{worker_id}.npy",
        f"shard_{worker_id}.tmp.sqlite",
        f"shard_{worker_id}.status.json",
    ]
    sources = [
        os.path.join(sd, name) for name in candidates if os.path.isfile(os.path.join(sd, name))
    ]
    if not sources:
        return None

    qroot = quarantine_dir(library_root)
    ts = time.strftime("%Y%m%d_%H%M%S")
    qpath = os.path.join(qroot, f"{ts}_worker_{worker_id}")
    try:
        os.makedirs(qpath, exist_ok=True)
    except OSError:
        return None

    for src in sources:
        try:
            shutil.move(src, os.path.join(qpath, os.path.basename(src)))
        except OSError:
            # If shutil.move fails (cross-device, locked, etc.) try copy + unlink.
            try:
                shutil.copy2(src, os.path.join(qpath, os.path.basename(src)))
                os.remove(src)
            except OSError:
                pass

    _prune_quarantine(library_root)
    return qpath


def _prune_quarantine(library_root: str) -> None:
    """Keep only the most recent `QUARANTINE_KEEP_LAST` quarantine entries
    so a recurring crash can't fill the user's disk."""
    qroot = quarantine_dir(library_root)
    if not os.path.isdir(qroot):
        return
    try:
        entries = sorted(
            (e for e in os.listdir(qroot) if os.path.isdir(os.path.join(qroot, e))),
            reverse=True,
        )
    except OSError:
        return
    for stale in entries[QUARANTINE_KEEP_LAST:]:
        try:
            shutil.rmtree(os.path.join(qroot, stale), ignore_errors=True)
        except OSError:
            pass
