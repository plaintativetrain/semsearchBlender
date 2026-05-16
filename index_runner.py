"""Foreground orchestration: plan workload, spawn workers, poll status, merge.

Lives in the main Blender UI process. Never loads any asset data — that
happens in worker subprocesses spawned via `subprocess.Popen`. The runner
exposes a state machine driven by a `bpy.app.timers` tick so that the UI
remains responsive.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy

from . import catalogs, models, preferences, storage


def library_health() -> List[dict]:
    """Per-library status, used by the panel to render banners.

    For each library currently in `Preferences → Filepaths → Asset Libraries`,
    returns a dict with `status` ∈ {"ok", "unindexed", "moved"} and a
    human-readable `message`. Libraries that are listed but whose path no
    longer exists on disk are reported as `"missing"`.

    `"moved"` triggers when the manifest at the current root carries a
    different `library_root` field — i.e. the user moved the library on
    disk and updated the path in Preferences. The index data itself is
    still valid (it travelled with the folder), so this is a soft warning;
    the next successful run rewrites the recorded root.
    """
    out: List[dict] = []
    for lib in bpy.context.preferences.filepaths.asset_libraries:
        raw_path = lib.path or ""
        root = bpy.path.abspath(raw_path) if raw_path else ""
        if not root:
            continue
        if not os.path.isdir(root):
            out.append(
                {
                    "name": lib.name,
                    "root": root,
                    "status": "missing",
                    "message": f"'{lib.name}' path is not a directory.",
                }
            )
            continue
        manifest = storage.read_manifest(root)
        if manifest is None:
            out.append(
                {
                    "name": lib.name,
                    "root": root,
                    "status": "unindexed",
                    "message": f"'{lib.name}' is not indexed yet.",
                }
            )
            continue
        if manifest.library_root and os.path.normpath(
            manifest.library_root
        ) != os.path.normpath(root):
            out.append(
                {
                    "name": lib.name,
                    "root": root,
                    "status": "moved",
                    "previous_root": manifest.library_root,
                    "message": (
                        f"'{lib.name}' was moved from "
                        f"{manifest.library_root}; click Re-Index to refresh."
                    ),
                }
            )
            continue
        out.append(
            {"name": lib.name, "root": root, "status": "ok", "message": ""}
        )
    return out


def _current_model_id() -> str:
    """Embedding-model id stamped into manifests. Toggling captioning
    changes the resulting synthetic doc — and therefore the resulting
    vector — so we encode the flag in the id, which forces an automatic
    re-index when the user toggles the preference."""
    if preferences.is_captioning_enabled():
        return f"{models.MODEL_ID}+{models.VISION_MODEL_ID}"
    return models.MODEL_ID

ADDON_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = ADDON_DIR / "worker_main.py"

DEFAULT_WORKERS = 4
TICK_INTERVAL = 0.5  # seconds
STALE_STATUS_THRESHOLD = 60.0  # seconds without `updated_at` movement → assume hung
TERMINATE_GRACE = 5.0  # seconds between SIGTERM and SIGKILL


# ---------------------------------------------------------------------------
# Workload planning
# ---------------------------------------------------------------------------


@dataclass
class LibraryPlan:
    name: str
    root: str
    catalog_map: Dict[str, str]
    needs_processing: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)


def _walk_blend_files(library_root: str) -> List[str]:
    if not library_root or not os.path.isdir(library_root):
        return []
    result: List[str] = []
    sidecar_marker = os.sep + storage.SIDECAR_DIRNAME + os.sep
    for root, dirs, files in os.walk(library_root):
        # Skip our own sidecar tree to avoid indexing nested `.blend` artifacts.
        dirs[:] = [d for d in dirs if d != storage.SIDECAR_DIRNAME]
        for filename in files:
            if filename.endswith(".blend"):
                full = os.path.join(root, filename)
                if sidecar_marker in full:
                    continue
                result.append(full)
    return result


def plan_libraries() -> List[LibraryPlan]:
    plans: List[LibraryPlan] = []
    for lib in bpy.context.preferences.filepaths.asset_libraries:
        root = bpy.path.abspath(lib.path) if lib.path else ""
        if not root or not os.path.isdir(root):
            continue
        manifest = storage.read_manifest(root)
        prior_mtimes = manifest.file_mtimes if manifest else {}

        # If the manifest was produced by a different embedding model
        # (e.g. Phase 1 stub vectors, or captioning toggled on/off since
        # the last build), every file must be re-embedded — old vectors are
        # not comparable to query vectors from the current model.
        # We force re-processing by clearing the prior-mtime baseline.
        model_changed = bool(manifest) and manifest.embedding_model != _current_model_id()
        if model_changed:
            prior_mtimes = {}

        on_disk = _walk_blend_files(root)
        on_disk_set = set(on_disk)

        needs: List[str] = []
        unchanged: List[str] = []
        for blend in on_disk:
            try:
                mt = os.path.getmtime(blend)
            except OSError:
                continue
            prior = prior_mtimes.get(blend)
            if prior is None or abs(prior - mt) > 0.001:
                needs.append(blend)
            else:
                unchanged.append(blend)

        deleted = [path for path in prior_mtimes.keys() if path not in on_disk_set]
        # If the embedding model changed, blow away every existing row so
        # rowid alignment with the new vector matrix stays clean.
        if model_changed and manifest is not None:
            deleted = list({*deleted, *manifest.file_mtimes.keys()})

        plans.append(
            LibraryPlan(
                name=lib.name,
                root=root,
                catalog_map=catalogs.load_catalogs(root),
                needs_processing=needs,
                unchanged=unchanged,
                deleted=deleted,
            )
        )
    return plans


# ---------------------------------------------------------------------------
# Worker pool
# ---------------------------------------------------------------------------


@dataclass
class WorkerHandle:
    worker_id: int
    library_root: str
    library_name: str
    process: subprocess.Popen
    batch_path: str
    files_total: int
    files_done: int = 0
    state: str = "running"
    last_status_time: float = field(default_factory=time.time)


@dataclass
class IndexRun:
    plans: List[LibraryPlan]
    workers: List[WorkerHandle] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    cancelled: bool = False
    finished: bool = False
    summary: str = ""


_active_run: Optional[IndexRun] = None
_tick_registered: bool = False
_on_complete = None  # set by start()


def is_running() -> bool:
    return _active_run is not None and not _active_run.finished


def total_progress() -> Tuple[int, int]:
    """Return (files_done, files_total) summed across active workers."""
    if _active_run is None:
        return (0, 0)
    done = sum(w.files_done for w in _active_run.workers)
    total = sum(w.files_total for w in _active_run.workers)
    return done, total


def _max_worker_count() -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(DEFAULT_WORKERS, cpu // 2 if cpu >= 2 else 1))


def _split_batches(blend_paths: List[str], n: int) -> List[List[str]]:
    if not blend_paths:
        return []
    n = max(1, min(n, len(blend_paths)))
    batches: List[List[str]] = [[] for _ in range(n)]
    for i, path in enumerate(blend_paths):
        batches[i % n].append(path)
    return batches


def _spawn_workers_for_library(plan: LibraryPlan, run: IndexRun, worker_id_start: int) -> int:
    if not plan.needs_processing:
        return worker_id_start

    storage.ensure_sidecar(plan.root)
    storage.cleanup_shards(plan.root)

    batches = _split_batches(plan.needs_processing, _max_worker_count())
    next_id = worker_id_start
    for batch in batches:
        if not batch:
            continue
        worker_id = next_id
        next_id += 1

        manifest_data = {
            "worker_id": worker_id,
            "library_root": plan.root,
            "library_name": plan.name,
            "catalog_map": plan.catalog_map,
            "previews_dir": storage.previews_dir(plan.root),
            "blend_paths": batch,
            "enable_captioning": preferences.is_captioning_enabled(),
        }
        batch_fd, batch_path = tempfile.mkstemp(
            prefix=f"semsearch_batch_{worker_id}_", suffix=".json"
        )
        with os.fdopen(batch_fd, "w", encoding="utf-8") as fh:
            json.dump(manifest_data, fh)

        log_path = os.path.join(storage.shards_dir(plan.root), f"worker_{worker_id}.log")
        # buffering=1 + the worker's own line-buffered stdout means partial
        # output survives a hard crash. Without this we've seen workers die
        # silently with truly empty log files.
        log_fh = open(log_path, "w", encoding="utf-8", buffering=1)

        cmd = [
            sys.argv[0] if sys.argv and sys.argv[0] else bpy.app.binary_path,
            "--background",
            "--factory-startup",
            "--python",
            str(WORKER_SCRIPT),
            "--",
            batch_path,
        ]
        # `bpy.app.binary_path` is the canonical Blender executable in 4.2+.
        if cmd[0] != bpy.app.binary_path and bpy.app.binary_path:
            cmd[0] = bpy.app.binary_path

        # Snapshot the exact spawn we asked for, so the user can attach this
        # along with the diagnostic log when a worker silently disappears.
        spawn_record_path = os.path.join(
            storage.shards_dir(plan.root), f"worker_{worker_id}.spawn.json"
        )
        try:
            with open(spawn_record_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "worker_id": worker_id,
                        "library_root": plan.root,
                        "library_name": plan.name,
                        "blend_paths": batch,
                        "enable_captioning": preferences.is_captioning_enabled(),
                        "cmd": cmd,
                        "binary_path": bpy.app.binary_path,
                        "spawn_at": time.time(),
                    },
                    fh,
                    indent=2,
                )
        except OSError:
            pass

        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )
        run.workers.append(
            WorkerHandle(
                worker_id=worker_id,
                library_root=plan.root,
                library_name=plan.name,
                process=proc,
                batch_path=batch_path,
                files_total=len(batch),
            )
        )
    return next_id


# ---------------------------------------------------------------------------
# Tick: poll status files, detect completion, merge on done
# ---------------------------------------------------------------------------


def _read_worker_status(handle: WorkerHandle) -> None:
    payload = storage.read_status(handle.library_root, handle.worker_id)
    if not payload:
        return
    handle.files_done = int(payload.get("files_done", handle.files_done))
    handle.files_total = int(payload.get("files_total", handle.files_total))
    handle.state = payload.get("state", handle.state)
    updated_at = payload.get("updated_at")
    if isinstance(updated_at, (int, float)):
        handle.last_status_time = float(updated_at)


def _all_workers_exited(run: IndexRun) -> bool:
    return all(w.process.poll() is not None for w in run.workers)


def _terminate_run(run: IndexRun) -> None:
    for w in run.workers:
        if w.process.poll() is None:
            try:
                w.process.terminate()
            except OSError:
                pass
    grace_until = time.time() + TERMINATE_GRACE
    while time.time() < grace_until:
        if all(w.process.poll() is not None for w in run.workers):
            break
        time.sleep(0.1)
    for w in run.workers:
        if w.process.poll() is None:
            try:
                w.process.kill()
            except OSError:
                pass


def _cleanup_batches(run: IndexRun) -> None:
    for w in run.workers:
        try:
            if os.path.isfile(w.batch_path):
                os.remove(w.batch_path)
        except OSError:
            pass


def _redraw_all() -> None:
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "FILE_BROWSER":
                area.tag_redraw()


def _push_progress_to_state() -> None:
    wm = bpy.context.window_manager
    if wm is None or not hasattr(wm, "semsearch"):
        return
    done, total = total_progress()
    state = wm.semsearch
    state.progress_current = done
    state.progress_total = total


def _merge_and_finalize(run: IndexRun) -> str:
    """Merge each library's shards into the canonical sidecar files. Returns a summary string."""
    summary_parts: List[str] = []
    plans_by_root = {p.root: p for p in run.plans}

    workers_by_root: Dict[str, List[WorkerHandle]] = {}
    for w in run.workers:
        workers_by_root.setdefault(w.library_root, []).append(w)

    for root, plan in plans_by_root.items():
        workers = workers_by_root.get(root, [])
        sqlite_paths: List[str] = []
        npy_paths: List[str] = []
        successful_blend_paths: List[str] = []
        failed_worker_ids: List[int] = []

        for w in workers:
            if w.process.returncode != 0 or w.state == "error":
                failed_worker_ids.append(w.worker_id)
                # Quarantine whatever partial shard the worker did manage
                # to write so we have something to autopsy.
                try:
                    storage.quarantine_failed_shard(root, w.worker_id)
                except Exception:
                    pass
                continue
            sp = os.path.join(storage.shards_dir(root), f"shard_{w.worker_id}.sqlite")
            np_ = os.path.join(storage.shards_dir(root), f"shard_{w.worker_id}.npy")
            ok, _count = storage.validate_shard(sp, np_)
            if ok:
                sqlite_paths.append(sp)
                npy_paths.append(np_)
            else:
                failed_worker_ids.append(w.worker_id)
                try:
                    storage.quarantine_failed_shard(root, w.worker_id)
                except Exception:
                    pass

        expected_worker_count = len([w for w in workers if w.files_total > 0])
        all_failed = expected_worker_count > 0 and not sqlite_paths

        # If every worker failed, refuse to overwrite the old index. We've
        # been bitten by "captioning toggled on, all workers crashed
        # silently, merge then deleted every prior row because plan.deleted
        # = all-prior-paths when model_changed." Preserve old data and tell
        # the user which file to send back.
        if all_failed:
            shard_dir = storage.shards_dir(root)
            summary_parts.append(
                f"{plan.name}: ALL {expected_worker_count} workers failed — "
                f"old index preserved. See {shard_dir}/run_summary.json"
            )
            # Don't touch manifest/sqlite/npy; keep them as-is. But do clean
            # up the transient shard files so the next run starts fresh.
            storage.cleanup_shards(root)
            continue

        # We considered only blend files that successful workers covered for mtime updates.
        successful_blend_paths = _shard_blend_paths_from_workers(workers, root)

        rows_added, rows_deleted = storage.merge_shards(
            root,
            sqlite_paths,
            npy_paths,
            deleted_blend_paths=plan.deleted,
        )

        # Update manifest with mtimes for everything currently on disk.
        new_mtimes: Dict[str, float] = {}
        prior = storage.read_manifest(root)
        if prior:
            for path, mt in prior.file_mtimes.items():
                if path not in plan.deleted:
                    new_mtimes[path] = mt
        for blend_path in successful_blend_paths + plan.unchanged:
            try:
                new_mtimes[blend_path] = os.path.getmtime(blend_path)
            except OSError:
                continue

        manifest = storage.Manifest(
            library_name=plan.name,
            library_root=root,
            index_version=storage.INDEX_VERSION,
            embedding_model=_current_model_id(),
            file_mtimes=new_mtimes,
            updated_at=time.time(),
        )
        storage.write_manifest(root, manifest)
        storage.cleanup_shards(root)

        suffix = ""
        if failed_worker_ids:
            suffix = f" (workers {failed_worker_ids} failed; check diag logs)"
        summary_parts.append(
            f"{plan.name}: +{rows_added} -{rows_deleted}{suffix}"
        )

    return "; ".join(summary_parts) if summary_parts else "no changes"


def _write_run_summary(run: IndexRun) -> None:
    """Drop a `<library_root>/_semindex/shards/run_summary.json` recording
    each worker's outcome: PID, exit code, last-known state, log file size,
    diag-log file size, last 20 lines of the diag log. Designed so the user
    can attach this single artifact when something silently fails."""
    by_root: Dict[str, List[WorkerHandle]] = {}
    for w in run.workers:
        by_root.setdefault(w.library_root, []).append(w)

    for root, workers in by_root.items():
        entries = []
        for w in workers:
            log_path = os.path.join(storage.shards_dir(root), f"worker_{w.worker_id}.log")
            diag_path = os.path.join(storage.shards_dir(root), f"worker_{w.worker_id}.diag.log")
            shard_sql = os.path.join(storage.shards_dir(root), f"shard_{w.worker_id}.sqlite")
            shard_npy = os.path.join(storage.shards_dir(root), f"shard_{w.worker_id}.npy")
            tail = ""
            if os.path.isfile(diag_path):
                try:
                    with open(diag_path, "r", encoding="utf-8", errors="replace") as fh:
                        lines = fh.readlines()
                    tail = "".join(lines[-20:])
                except OSError:
                    pass
            entries.append(
                {
                    "worker_id": w.worker_id,
                    "pid": w.process.pid,
                    "exit_code": w.process.returncode,
                    "state": w.state,
                    "files_done": w.files_done,
                    "files_total": w.files_total,
                    "log_size": (os.path.getsize(log_path) if os.path.isfile(log_path) else 0),
                    "diag_size": (os.path.getsize(diag_path) if os.path.isfile(diag_path) else 0),
                    "shard_sqlite_present": os.path.isfile(shard_sql),
                    "shard_npy_present": os.path.isfile(shard_npy),
                    "diag_log_tail": tail,
                }
            )
        out_path = os.path.join(storage.shards_dir(root), "run_summary.json")
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "library_root": root,
                        "started_at": run.started_at,
                        "finished_at": time.time(),
                        "workers": entries,
                    },
                    fh,
                    indent=2,
                )
        except OSError:
            pass


def _shard_blend_paths_from_workers(workers: List[WorkerHandle], library_root: str) -> List[str]:
    paths: List[str] = []
    seen: set = set()
    for w in workers:
        if w.process.returncode != 0 or w.state == "error":
            continue
        sp = os.path.join(storage.shards_dir(library_root), f"shard_{w.worker_id}.sqlite")
        if not os.path.isfile(sp):
            continue
        try:
            import sqlite3

            conn = sqlite3.connect(f"file:{sp}?mode=ro", uri=True)
            try:
                for (bp,) in conn.execute("SELECT DISTINCT blend_path FROM assets"):
                    if bp and bp not in seen:
                        seen.add(bp)
                        paths.append(bp)
            finally:
                conn.close()
        except Exception:
            continue
    return paths


def _tick() -> Optional[float]:
    global _active_run, _tick_registered
    run = _active_run
    if run is None:
        _tick_registered = False
        return None

    # Read fresh status from each worker
    for w in run.workers:
        _read_worker_status(w)

    # Cancel handling
    if run.cancelled:
        _terminate_run(run)
        _cleanup_batches(run)
        for plan in run.plans:
            storage.cleanup_shards(plan.root)
        run.finished = True
        run.summary = "cancelled"
        _active_run = None
        _tick_registered = False
        if _on_complete is not None:
            try:
                _on_complete(run)
            except Exception:
                pass
        _redraw_all()
        return None

    # Stale-worker detection
    now = time.time()
    for w in run.workers:
        if w.process.poll() is None and w.state == "running":
            if now - w.last_status_time > STALE_STATUS_THRESHOLD:
                try:
                    w.process.terminate()
                except OSError:
                    pass

    if _all_workers_exited(run):
        # Final status read
        for w in run.workers:
            _read_worker_status(w)

        # Record exit codes + log/diag-log sizes for each worker so the user
        # has a single artifact to send back when a worker silently dies.
        try:
            _write_run_summary(run)
        except Exception:
            pass

        try:
            run.summary = _merge_and_finalize(run)
        except Exception as exc:
            run.summary = f"merge failed: {exc}"
        _cleanup_batches(run)
        run.finished = True
        _active_run = None
        _tick_registered = False
        if _on_complete is not None:
            try:
                _on_complete(run)
            except Exception:
                pass
        _redraw_all()
        return None

    _push_progress_to_state()
    _redraw_all()
    return TICK_INTERVAL


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def start(on_complete=None) -> Optional[IndexRun]:
    """Plan + spawn. Returns the active IndexRun, or None if there is no work."""
    global _active_run, _tick_registered, _on_complete
    if _active_run is not None and not _active_run.finished:
        return _active_run

    plans = plan_libraries()
    has_work = any(p.needs_processing or p.deleted for p in plans)

    run = IndexRun(plans=plans)
    _on_complete = on_complete

    if not has_work:
        # Still update manifests for libraries that are merely up-to-date
        # so the manifest exists on first run with empty libraries.
        for plan in plans:
            new_mtimes: Dict[str, float] = {}
            for blend_path in plan.unchanged:
                try:
                    new_mtimes[blend_path] = os.path.getmtime(blend_path)
                except OSError:
                    continue
            storage.write_manifest(
                plan.root,
                storage.Manifest(
                    library_name=plan.name,
                    library_root=plan.root,
                    index_version=storage.INDEX_VERSION,
                    embedding_model=_current_model_id(),
                    file_mtimes=new_mtimes,
                    updated_at=time.time(),
                ),
            )
        run.finished = True
        run.summary = "no changes"
        if _on_complete is not None:
            try:
                _on_complete(run)
            except Exception:
                pass
        return run

    next_id = 0
    for plan in plans:
        next_id = _spawn_workers_for_library(plan, run, next_id)

    if not run.workers:
        run.finished = True
        run.summary = "no changes"
        if _on_complete is not None:
            try:
                _on_complete(run)
            except Exception:
                pass
        return run

    _active_run = run
    if not _tick_registered:
        bpy.app.timers.register(_tick, first_interval=TICK_INTERVAL)
        _tick_registered = True
    return run


def cancel() -> None:
    if _active_run is not None and not _active_run.finished:
        _active_run.cancelled = True


# ---------------------------------------------------------------------------
# Search side: load the index, run substring queries (Phase 1)
# ---------------------------------------------------------------------------


def search_substring(query: str, limit: int = 20) -> List[dict]:
    q = (query or "").strip().lower()
    if not q:
        return []
    out: List[dict] = []
    for lib in bpy.context.preferences.filepaths.asset_libraries:
        root = bpy.path.abspath(lib.path) if lib.path else ""
        if not root or not os.path.isfile(storage.assets_path(root)):
            continue
        try:
            conn = storage.open_assets_db(root, read_only=True)
        except Exception:
            continue
        try:
            cursor = conn.execute(
                """
                SELECT library_name, blend_path, asset_type, name,
                       description, tags, catalog_path, preview_hash
                FROM assets
                WHERE LOWER(name) LIKE ?
                LIMIT ?
                """,
                (f"%{q}%", limit),
            )
            for row in cursor:
                out.append(
                    {
                        "library_name": row["library_name"],
                        "blend_path": row["blend_path"],
                        "asset_type": row["asset_type"],
                        "name": row["name"],
                        "description": row["description"] or "",
                        "tags": row["tags"] or "",
                        "catalog_path": row["catalog_path"] or "",
                        "preview_hash": row["preview_hash"] or "",
                    }
                )
        finally:
            conn.close()
        if len(out) >= limit:
            break
    return out[:limit]
