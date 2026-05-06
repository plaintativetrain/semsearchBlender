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

# This script runs as __main__ under Blender's --python flag, OUTSIDE any
# package. Make the sibling modules importable as top-level names.
ADDON_DIR = Path(__file__).resolve().parent
if str(ADDON_DIR) not in sys.path:
    sys.path.insert(0, str(ADDON_DIR))

import bpy  # noqa: E402

import storage  # noqa: E402
import worker_caption  # noqa: E402
import worker_doc  # noqa: E402
import worker_embed  # noqa: E402
import worker_extract  # noqa: E402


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


def _process_blend(
    blend_path: str,
    *,
    library_name: str,
    library_root: str,
    catalog_map: dict,
    previews_dir: str,
    shard_writer: storage.ShardWriter,
) -> int:
    """Index every marked asset in `blend_path`. Returns the number of assets indexed."""
    count = 0
    for coll_name, asset_name in list(_enumerate_marked_assets(blend_path)):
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
            if preview_hash:
                # Optional vision caption (Phase 1 = no-op stub)
                extracted["visual_caption"] = worker_caption.caption_preview(b"", 0, 0)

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
            traceback.print_exc()
        finally:
            _remove_asset(coll_name, db)
    return count


def run() -> int:
    manifest = _parse_args()
    worker_id = int(manifest.get("worker_id", 0))
    library_root = manifest["library_root"]
    library_name = manifest.get("library_name", "")
    catalog_map = manifest.get("catalog_map", {}) or {}
    previews_dir = manifest.get("previews_dir") or storage.previews_dir(library_root)
    blend_paths = list(manifest.get("blend_paths", []))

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

    shard_writer = storage.ShardWriter(library_root=library_root, worker_id=worker_id)

    try:
        for blend_path in blend_paths:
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
                _process_blend(
                    blend_path,
                    library_name=library_name,
                    library_root=library_root,
                    catalog_map=catalog_map,
                    previews_dir=previews_dir,
                    shard_writer=shard_writer,
                )
            except Exception:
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
        return 0
    except Exception as exc:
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
    sys.exit(run())
