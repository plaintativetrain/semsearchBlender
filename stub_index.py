"""In-memory stub index used to validate the Section 5 user experience.

Replaced wholesale by the real indexing pipeline (workers + sidecar storage)
in a later pass. Scans every configured asset library for `.blend` files,
peeks at each file's data-block names without loading payloads, and serves
case-insensitive substring search over the collected names.
"""

from __future__ import annotations

import os
from typing import Iterator

import bpy

_INDEX: list[dict] = []

_ASSET_COLLECTIONS = (
    ("objects", "Object"),
    ("materials", "Material"),
    ("worlds", "World"),
    ("node_groups", "NodeGroup"),
    ("collections", "Collection"),
    ("actions", "Action"),
    ("brushes", "Brush"),
)


def _iter_blend_files(library_path: str) -> Iterator[str]:
    if not library_path or not os.path.isdir(library_path):
        return
    for root, _dirs, files in os.walk(library_path):
        for filename in files:
            if filename.endswith(".blend"):
                yield os.path.join(root, filename)


def _peek_assets(blend_path: str, library_name: str) -> list[dict]:
    found: list[dict] = []
    try:
        with bpy.data.libraries.load(blend_path, assets_only=True, link=True) as (data_from, _data_to):
            for attr, type_label in _ASSET_COLLECTIONS:
                names = getattr(data_from, attr, None) or []
                for name in names:
                    found.append(
                        {
                            "name": name,
                            "library_name": library_name,
                            "blend_path": blend_path,
                            "asset_type": type_label,
                            "description": "",
                            "tags": "",
                            "catalog_path": "",
                        }
                    )
    except Exception as exc:
        print(f"[semsearch] skip {blend_path}: {exc}")
    return found


def scan_libraries() -> Iterator[tuple[int, int]]:
    _INDEX.clear()
    libraries = list(bpy.context.preferences.filepaths.asset_libraries)
    blend_jobs: list[tuple[str, str]] = []
    for library in libraries:
        for blend_path in _iter_blend_files(library.path):
            blend_jobs.append((library.name, blend_path))

    total = len(blend_jobs)
    yield (0, total)
    for i, (library_name, blend_path) in enumerate(blend_jobs, start=1):
        _INDEX.extend(_peek_assets(blend_path, library_name))
        yield (i, total)


def search(query: str, limit: int = 20) -> list[dict]:
    q = (query or "").strip().lower()
    if not q:
        return []
    matches = [entry for entry in _INDEX if q in entry["name"].lower()]
    return matches[:limit]


def is_built() -> bool:
    return len(_INDEX) > 0


def clear() -> None:
    _INDEX.clear()
