"""Worker entry point.

Invoked as:

    blender --background --factory-startup --python worker_main.py -- <batch_manifest.json>

The batch manifest is JSON of shape:

    {
        "worker_id": 0,
        "library_root": "/path/to/lib_root",
        "library_name": "Foo",
        "catalog_map": {"<uuid>": "Cat/Path", ...},
        "previews_dir": "/path/to/lib_root/_semindex/previews",
        "blend_paths": ["/path/to/foo.blend", "/path/to/bar.blend", ...]
    }

For Phase 1 each batch is single-library, single-worker. Foreground may
spawn multiple workers in parallel, each pointed at a different batch file.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

# Force unbuffered stdout/stderr so the per-worker log file actually shows
# our stage markers even if the process is killed mid-run (OOM, signal,
# segfault). Without this, Blender's C-level stdio uses block buffering
# when writing to a regular file, and a hard crash loses everything.
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, OSError):
    pass


# ---------------------------------------------------------------------------
# Crash-resilient diagnostic logger
# ---------------------------------------------------------------------------
#
# Writes to <library_root>/_semindex/shards/worker_<id>.diag.log via a
# dedicated file handle that we open with `buffering=1` (line buffering)
# AND fsync after every line. We keep the handle alive for the lifetime of
# the worker so even a SIGKILL (OOM) leaves us with the very last line that
# made it to disk — which is the single most useful clue for diagnosing
# "the worker silently disappeared" failures.

_DIAG_HANDLE = None


def _log(msg: str) -> None:
    """Append a timestamped line to BOTH stdout (visible in the captured
    log file) AND the dedicated diagnostic file. Best-effort: a failure
    here must never bring down the worker."""
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    if _DIAG_HANDLE is not None:
        try:
            _DIAG_HANDLE.write(line + "\n")
            _DIAG_HANDLE.flush()
            os.fsync(_DIAG_HANDLE.fileno())
        except (OSError, ValueError):
            pass


def _open_diag_log(library_root: str, worker_id: int) -> None:
    global _DIAG_HANDLE
    try:
        diag_dir = os.path.join(library_root, "_semindex", "shards")
        os.makedirs(diag_dir, exist_ok=True)
        path = os.path.join(diag_dir, f"worker_{worker_id}.diag.log")
        # Line-buffered text mode; we also fsync per line in `_log`.
        _DIAG_HANDLE = open(path, "w", encoding="utf-8", buffering=1)
        _DIAG_HANDLE.write(
            f"# semsearch worker diagnostic log, pid={os.getpid()}, "
            f"started_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        _DIAG_HANDLE.flush()
        os.fsync(_DIAG_HANDLE.fileno())
    except (OSError, ValueError) as exc:
        # If we can't even open the diag file, fall through and rely on
        # plain stdout. Don't bring the worker down for it.
        print(f"[boot] failed to open diag log: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Boot diagnostics — runs BEFORE heavy imports, so we can see whether the
# spawn even reached this script at all.
# ---------------------------------------------------------------------------

print(f"[boot] worker_main.py entered, pid={os.getpid()}, argv={sys.argv}", flush=True)

# This script runs as __main__ under Blender's --python flag, OUTSIDE any
# package. Make the sibling modules importable as top-level names.
ADDON_DIR = Path(__file__).resolve().parent
if str(ADDON_DIR) not in sys.path:
    sys.path.insert(0, str(ADDON_DIR))

print(f"[boot] addon dir: {ADDON_DIR}", flush=True)
print(f"[boot] sys.path[0:3]: {sys.path[0:3]}", flush=True)

try:
    import bpy  # noqa: E402

    print(f"[boot] bpy imported, blender={bpy.app.version_string}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[boot] FATAL: import bpy failed: {exc}", flush=True)
    raise

try:
    import storage  # noqa: E402
    import worker_caption  # noqa: E402
    import worker_doc  # noqa: E402
    import worker_embed  # noqa: E402
    import worker_extract  # noqa: E402

    print("[boot] sibling modules imported", flush=True)
except Exception as exc:  # noqa: BLE001
    # If imports fail, we won't be able to reach the structured logger
    # below; print loudly to stdout and re-raise.
    print(f"[boot] FATAL: sibling import failed: {exc}", flush=True)
    traceback.print_exc()
    raise


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> dict:
    if "--" not in sys.argv:
        raise SystemExit("worker_main: missing '--' separator with batch manifest path")
    user_args = sys.argv[sys.argv.index("--") + 1 :]
    if not user_args:
        raise SystemExit("worker_main: no batch manifest path supplied")
    manifest_path = user_args[0]
    with open(manifest_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Per-asset load / extract / unload cycle
# ---------------------------------------------------------------------------


_DATA_COLLECTIONS = (
    "objects",
    "materials",
    "worlds",
    "node_groups",
    "collections",
    "actions",
    "brushes",
    "meshes",
)


def _enumerate_marked_assets(blend_path: str):
    """Yield (collection_name, asset_name) for every asset-marked data-block in
    the given .blend file. Cheap — does not load asset payloads, only names."""
    try:
        with bpy.data.libraries.load(blend_path, link=False, assets_only=True) as (
            data_from,
            _data_to,
        ):
            for coll_name in _DATA_COLLECTIONS:
                names = getattr(data_from, coll_name, None) or []
                for name in names:
                    yield coll_name, name
    except Exception as exc:
        print(f"[worker] enumerate failed for {blend_path}: {exc}", flush=True)


def _load_one_asset(blend_path: str, coll_name: str, asset_name: str):
    """Load exactly one asset into bpy.data and return the data-block, or None."""
    try:
        with bpy.data.libraries.load(blend_path, link=False, assets_only=True) as (
            data_from,
            data_to,
        ):
            available = getattr(data_from, coll_name, None) or []
            if asset_name not in available:
                return None
            setattr(data_to, coll_name, [asset_name])
        coll = getattr(bpy.data, coll_name, None)
        if coll is None:
            return None
        return coll.get(asset_name)
    except Exception as exc:
        print(f"[worker] load {coll_name}/{asset_name} from {blend_path} failed: {exc}", flush=True)
        return None


def _remove_asset(coll_name: str, db) -> None:
    coll = getattr(bpy.data, coll_name, None)
    if coll is None or db is None:
        return
    try:
        coll.remove(db, do_unlink=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------


CAPTION_DOC_LENGTH_THRESHOLD = 300  # PRD §12 mitigation b


def _process_blend(
    blend_path: str,
    *,
    library_name: str,
    library_root: str,
    catalog_map: dict,
    previews_dir: str,
    shard_writer: storage.ShardWriter,
    enable_captioning: bool = False,
    heartbeat=None,
) -> int:
    """Index every marked asset in `blend_path`. Returns the number of assets indexed.

    `heartbeat`, if provided, is a no-arg callable invoked after every
    asset. It refreshes the worker's status file so the foreground's
    stale-worker detector (60 s threshold) doesn't SIGTERM us during the
    long captioning loop, where the per-blend-file status write isn't
    nearly frequent enough.
    """
    count = 0
    asset_list = list(_enumerate_marked_assets(blend_path))
    _log(f"blend: enumerate {os.path.basename(blend_path)}: {len(asset_list)} marked assets")

    for asset_idx, (coll_name, asset_name) in enumerate(asset_list):
        db = _load_one_asset(blend_path, coll_name, asset_name)
        if db is None:
            continue
        try:
            extracted = worker_extract.extract_asset(
                db,
                {
                    "library_name": library_name,
                    "library_root": library_root,
                    "blend_path": blend_path,
                    "catalog_map": catalog_map,
                    "previews_dir": previews_dir,
                },
            )

            preview_hash = extracted.get("preview_hash", "")
            preview_pixels = extracted.pop("_preview_pixels", b"")
            preview_width = extracted.pop("_preview_width", 0)
            preview_height = extracted.pop("_preview_height", 0)

            if enable_captioning and preview_hash and preview_pixels:
                # Skip captioning when the synthetic doc already has plenty
                # of signal — saves indexing time on assets that are well
                # documented already (PRD §12 mitigation b).
                doc_preview = worker_doc.build_document(extracted)
                if len(doc_preview) < CAPTION_DOC_LENGTH_THRESHOLD:
                    _log(
                        f"caption[{asset_idx}/{len(asset_list)}] start "
                        f"name={asset_name!r} pixels={len(preview_pixels)}B "
                        f"size={preview_width}x{preview_height}"
                    )
                    cap_started = time.time()
                    extracted["visual_caption"] = worker_caption.caption_preview(
                        preview_pixels, preview_width, preview_height
                    )
                    _log(
                        f"caption[{asset_idx}/{len(asset_list)}] done "
                        f"name={asset_name!r} elapsed={time.time() - cap_started:.2f}s "
                        f"caption={extracted['visual_caption']!r}"
                    )
                else:
                    _log(
                        f"caption[{asset_idx}/{len(asset_list)}] skipped "
                        f"name={asset_name!r} (doc already {len(doc_preview)} chars)"
                    )

            doc = worker_doc.build_document(extracted)
            vector = worker_embed.embed_document(doc)

            row = {
                "library_name": library_name,
                "blend_path": blend_path,
                "asset_type": extracted["asset_type"],
                "name": extracted["name"],
                "description": extracted["description"],
                "tags": ", ".join(extracted.get("tags") or []),
                "catalog_path": extracted.get("catalog_path", ""),
                "preview_hash": preview_hash,
                "synthetic_doc": doc,
            }
            shard_writer.add(row, vector)
            count += 1
        except Exception:
            _log(f"asset[{asset_idx}] EXCEPTION while processing {asset_name!r}")
            traceback.print_exc()
        finally:
            _remove_asset(coll_name, db)
            if heartbeat is not None:
                try:
                    heartbeat()
                except Exception:
                    pass
    return count


def _log_environment(library_root: str, enable_captioning: bool) -> None:
    """One-shot dump of every piece of state that has been the cause of a
    previous worker mystery: where models live, whether onnxruntime imports,
    file sizes on disk, etc. If the next failure mode is an OOM kill or a
    silent segfault, this block lets us read the state of the world that
    led up to it."""
    try:
        import models as _models  # type: ignore

        _log(
            f"env: text_model={_models.model_path()} "
            f"present={_models.is_model_present()}"
        )
        _log(
            f"env: vision_dir={_models.vision_models_dir()} "
            f"present={_models.is_vision_model_present()} "
            f"captioning_on={enable_captioning}"
        )
        if enable_captioning:
            for path_label, path in (
                ("vit_encoder", _models.vision_encoder_path()),
                ("vit_decoder", _models.vision_decoder_path()),
                ("vit_tokenizer", _models.vision_tokenizer_path()),
            ):
                exists = os.path.isfile(path)
                size = os.path.getsize(path) if exists else 0
                _log(f"env: {path_label} exists={exists} size={size}B path={path}")
    except Exception as exc:  # noqa: BLE001
        _log(f"env: model state probe failed: {exc}")

    try:
        import onnxruntime as _ort  # type: ignore

        _log(f"env: onnxruntime ok, version={_ort.__version__}")
    except ImportError as exc:
        _log(f"env: onnxruntime IMPORT FAILED: {exc}")
    except Exception as exc:  # noqa: BLE001
        _log(f"env: onnxruntime probe failed: {exc}")

    try:
        import numpy as _np  # type: ignore

        _log(f"env: numpy ok, version={_np.__version__}")
    except Exception as exc:  # noqa: BLE001
        _log(f"env: numpy probe failed: {exc}")


def _eager_load_vision_models() -> bool:
    """Force-load encoder + decoder + tokenizer up front when captioning is
    on, so any model-load failure surfaces in the diagnostic log AT START
    rather than inside the per-asset loop where it can be confused with a
    per-asset issue."""
    try:
        import models as _models  # type: ignore

        _log("vit: loading encoder…")
        _models.get_vision_encoder_session()
        _log("vit: loading decoder…")
        _models.get_vision_decoder_session()
        _log("vit: loading tokenizer…")
        _models.get_vision_tokenizer()
        _log("vit: all three loaded")
        return True
    except Exception as exc:  # noqa: BLE001
        _log(f"vit: eager-load FAILED: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return False


def run() -> int:
    manifest = _parse_args()
    worker_id = int(manifest.get("worker_id", 0))
    library_root = manifest["library_root"]

    _open_diag_log(library_root, worker_id)
    _log(f"run: parsed manifest, worker_id={worker_id} library_root={library_root}")

    library_name = manifest.get("library_name", "")
    catalog_map = manifest.get("catalog_map", {}) or {}
    previews_dir = manifest.get("previews_dir") or storage.previews_dir(library_root)
    blend_paths = list(manifest.get("blend_paths", []))
    enable_captioning = bool(manifest.get("enable_captioning", False))

    _log(f"run: blend_paths_count={len(blend_paths)} captioning={enable_captioning}")
    _log_environment(library_root, enable_captioning)

    storage.ensure_sidecar(library_root)

    started_at = time.time()
    pid = os.getpid()
    files_total = len(blend_paths)
    files_done = 0

    storage.write_status(
        library_root,
        worker_id,
        pid=pid,
        state="running",
        files_total=files_total,
        files_done=files_done,
        current_file="",
        started_at=started_at,
    )

    if enable_captioning:
        if not _eager_load_vision_models():
            _log("run: aborting because vision-model eager load failed")
            storage.write_status(
                library_root,
                worker_id,
                pid=pid,
                state="error",
                files_total=files_total,
                files_done=files_done,
                current_file="",
                error_message="vision model load failed (see diag log)",
                started_at=started_at,
            )
            return 1

    shard_writer = storage.ShardWriter(library_root=library_root, worker_id=worker_id)
    _log("run: shard writer opened")

    # Per-asset heartbeat: refreshes the worker's status file inside the
    # tight per-asset loop so the foreground's stale-worker detector
    # (`STALE_STATUS_THRESHOLD = 60s` in `index_runner._tick`) keeps seeing
    # us as alive. Without this, captioning workers got SIGTERM'd at the
    # 60-second mark because `_process_blend` only wrote status once per
    # blend file, and a single .blend with ~50 assets at ~1.5 s/asset
    # easily exceeds 60 s.
    current_blend_for_heartbeat = ""

    def _heartbeat() -> None:
        storage.write_status(
            library_root,
            worker_id,
            pid=pid,
            state="running",
            files_total=files_total,
            files_done=files_done,
            current_file=current_blend_for_heartbeat,
            started_at=started_at,
        )

    try:
        for blend_path in blend_paths:
            current_blend_for_heartbeat = blend_path
            _log(f"run: starting blend {blend_path}")
            storage.write_status(
                library_root,
                worker_id,
                pid=pid,
                state="running",
                files_total=files_total,
                files_done=files_done,
                current_file=blend_path,
                started_at=started_at,
            )
            try:
                count = _process_blend(
                    blend_path,
                    library_name=library_name,
                    library_root=library_root,
                    catalog_map=catalog_map,
                    previews_dir=previews_dir,
                    shard_writer=shard_writer,
                    enable_captioning=enable_captioning,
                    heartbeat=_heartbeat,
                )
                _log(f"run: finished blend {blend_path}: {count} assets indexed")
            except Exception:
                _log(f"run: EXCEPTION while processing blend {blend_path}")
                traceback.print_exc()
            files_done += 1
            storage.write_status(
                library_root,
                worker_id,
                pid=pid,
                state="running",
                files_total=files_total,
                files_done=files_done,
                current_file=blend_path,
                started_at=started_at,
            )

        _log("run: finalizing shard writer")
        shard_writer.finalize()
        storage.write_status(
            library_root,
            worker_id,
            pid=pid,
            state="finished",
            files_total=files_total,
            files_done=files_done,
            current_file="",
            started_at=started_at,
        )
        _log("run: state=finished, exiting cleanly")
        return 0
    except Exception as exc:
        _log(f"run: TOP-LEVEL EXCEPTION: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        shard_writer.discard()
        storage.write_status(
            library_root,
            worker_id,
            pid=pid,
            state="error",
            files_total=files_total,
            files_done=files_done,
            current_file="",
            error_message=str(exc),
            started_at=started_at,
        )
        return 1


if __name__ == "__main__":
    # Outermost guard. If anything below `run()` blows up before it can
    # write a status file (e.g. argparse failed, manifest unreadable),
    # we still leave a record on disk for the user to send back.
    rc = 1
    try:
        rc = run()
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        try:
            print(f"[boot] FATAL outside run(): {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            if _DIAG_HANDLE is not None:
                _DIAG_HANDLE.write(
                    f"[boot] FATAL outside run(): {type(exc).__name__}: {exc}\n"
                )
                traceback.print_exc(file=_DIAG_HANDLE)
                _DIAG_HANDLE.flush()
                os.fsync(_DIAG_HANDLE.fileno())
        except Exception:
            pass
    finally:
        if _DIAG_HANDLE is not None:
            try:
                _DIAG_HANDLE.write(f"[exit] returning rc={rc}\n")
                _DIAG_HANDLE.flush()
                _DIAG_HANDLE.close()
            except Exception:
                pass
    sys.exit(rc)
