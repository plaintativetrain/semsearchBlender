#!/usr/bin/env python3
"""Inspect the contents of a semsearch sidecar index.

Reads `_semindex/manifest.json`, `_semindex/assets.sqlite`, and
`_semindex/vectors.npy` from a given library root and prints what's there.
Pure inspection — never modifies the index. Doesn't require Blender or
onnxruntime; just numpy.

Usage:
    python3 tools/inspect_index.py <library_root>                 # summary
    python3 tools/inspect_index.py <library_root> --name <glob>   # filter
    python3 tools/inspect_index.py <library_root> --full          # full vectors
    python3 tools/inspect_index.py <library_root> --neighbors <name>
                                                                  # nearest 10
    python3 tools/inspect_index.py <library_root> --doc <name>    # synthetic doc

Examples:
    # Quick look at everything in a library
    python3 tools/inspect_index.py ~/Documents/Blender/Assets

    # Show 5 nearest neighbors to "rock_03" by cosine similarity
    python3 tools/inspect_index.py ~/Documents/Blender/Assets --neighbors rock_03

    # Print the full 384-dim vector for one asset
    python3 tools/inspect_index.py ~/Documents/Blender/Assets --name pottery_001 --full
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sqlite3
import sys
from typing import List, Optional, Tuple

import numpy as np

SIDECAR = "_semindex"
MANIFEST = "manifest.json"
ASSETS_DB = "assets.sqlite"
VECTORS = "vectors.npy"


def _paths(root: str) -> Tuple[str, str, str]:
    return (
        os.path.join(root, SIDECAR, MANIFEST),
        os.path.join(root, SIDECAR, ASSETS_DB),
        os.path.join(root, SIDECAR, VECTORS),
    )


def _load(root: str) -> Tuple[dict, sqlite3.Connection, np.ndarray]:
    mp, dp, vp = _paths(root)
    if not os.path.isfile(mp):
        sys.exit(f"no manifest at {mp} — has the index been built?")
    if not os.path.isfile(dp):
        sys.exit(f"no sqlite at {dp}")
    if not os.path.isfile(vp):
        sys.exit(f"no vectors at {vp}")

    with open(mp, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    conn = sqlite3.connect(f"file:{dp}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    vectors = np.load(vp)
    return manifest, conn, vectors


def _fetch_rows(conn: sqlite3.Connection, where_sql: str = "", params: tuple = ()) -> List[sqlite3.Row]:
    sql = (
        "SELECT rowid, name, library_name, asset_type, blend_path, "
        "description, tags, catalog_path, preview_hash, synthetic_doc FROM assets"
    )
    if where_sql:
        sql += " WHERE " + where_sql
    sql += " ORDER BY rowid"
    return list(conn.execute(sql, params))


def _vec_summary(v: np.ndarray) -> str:
    return (
        f"norm={np.linalg.norm(v):.4f} "
        f"min={v.min():+.3f} max={v.max():+.3f} "
        f"mean={v.mean():+.4f} std={v.std():.4f}"
    )


def _vec_preview(v: np.ndarray, n: int = 8) -> str:
    return "[" + ", ".join(f"{x:+.3f}" for x in v[:n]) + ", …]"


def cmd_summary(manifest: dict, conn: sqlite3.Connection, vectors: np.ndarray) -> None:
    rows = _fetch_rows(conn)

    print(f"library     : {manifest.get('library_name', '?')}")
    print(f"library root: {manifest.get('library_root', '?')}")
    print(f"model       : {manifest.get('embedding_model', '?')}")
    print(f"updated_at  : {manifest.get('updated_at', '?')}")
    print(f"index ver   : {manifest.get('index_version', '?')}")
    print(f"file mtimes : {len(manifest.get('file_mtimes', {}))} blend files")
    print()
    print(f"sqlite rows : {len(rows)}")
    print(f"vectors     : shape={vectors.shape} dtype={vectors.dtype}")

    if len(rows) != vectors.shape[0]:
        print(f"  WARN: row count != vector rows; index may be misaligned")

    if vectors.shape[0] > 0:
        norms = np.linalg.norm(vectors, axis=1)
        print(f"vector norms: min={norms.min():.4f} max={norms.max():.4f} mean={norms.mean():.4f}")
        # All-zero rows = preview/embedding failed for that asset.
        zero_count = int((norms < 1e-6).sum())
        if zero_count:
            print(f"  WARN: {zero_count} all-zero vector(s) — embedding may have failed")

    print()
    print("first 10 assets:")
    print(f"  {'rowid':>5}  {'type':<10}  {'name':<32}  preview?  vector preview")
    for r in rows[:10]:
        rid = r["rowid"]
        v = vectors[rid - 1] if rid - 1 < vectors.shape[0] else None
        preview_marker = "✓" if r["preview_hash"] else "·"
        vp = _vec_preview(v) if v is not None else "-"
        print(f"  {rid:>5}  {r['asset_type']:<10}  {r['name']:<32}  {preview_marker:<8}  {vp}")


def cmd_show(
    manifest: dict,
    conn: sqlite3.Connection,
    vectors: np.ndarray,
    pattern: str,
    full: bool,
    show_doc: bool,
) -> None:
    rows = _fetch_rows(conn)
    matches = [r for r in rows if fnmatch.fnmatch(r["name"].lower(), pattern.lower())]
    if not matches:
        print(f"no asset name matched pattern: {pattern!r}")
        return
    print(f"matched {len(matches)} asset(s):\n")
    for r in matches:
        rid = r["rowid"]
        v = vectors[rid - 1] if rid - 1 < vectors.shape[0] else None
        print(f"--- rowid={rid}  {r['name']}  ({r['asset_type']}) ---")
        print(f"  library     : {r['library_name']}")
        print(f"  blend       : {r['blend_path']}")
        print(f"  description : {r['description'] or '(empty)'}")
        print(f"  tags        : {r['tags'] or '(empty)'}")
        print(f"  catalog     : {r['catalog_path'] or '(empty)'}")
        print(f"  preview hash: {r['preview_hash'] or '(none)'}")
        if v is not None:
            print(f"  vector      : {_vec_summary(v)}")
            if full:
                np.set_printoptions(precision=4, suppress=True, linewidth=120)
                print("  vector (full 384-d):")
                print(repr(v))
            else:
                print(f"                {_vec_preview(v, n=12)}")
        if show_doc:
            doc = r["synthetic_doc"] or "(empty)"
            print(f"  synthetic doc:")
            for line in doc.splitlines() or [doc]:
                print(f"    {line}")
        print()


def cmd_neighbors(
    manifest: dict,
    conn: sqlite3.Connection,
    vectors: np.ndarray,
    name: str,
    k: int = 10,
) -> None:
    rows = _fetch_rows(conn)
    target = next(
        (r for r in rows if r["name"].lower() == name.lower()),
        None,
    )
    if target is None:
        # Fall back to fnmatch
        candidates = [r for r in rows if fnmatch.fnmatch(r["name"].lower(), name.lower())]
        if not candidates:
            print(f"no asset matches {name!r}")
            return
        target = candidates[0]
        print(f"(using closest name match: {target['name']!r})\n")

    rid = target["rowid"]
    if rid - 1 >= vectors.shape[0]:
        print(f"vector for rowid {rid} is out of range")
        return

    qv = vectors[rid - 1]
    if np.linalg.norm(qv) < 1e-6:
        print(f"target vector is all zero — embedding probably failed")
        return

    # Cosine similarity (vectors are L2-normalized at indexing time, so this
    # is exactly the dot product).
    scores = vectors @ qv

    # Top-K excluding the target itself.
    top_idx = np.argsort(-scores)
    print(f"target: {target['name']} (rowid={rid}, type={target['asset_type']})\n")
    print(f"  {'score':>7}  {'rowid':>5}  {'type':<10}  name")
    shown = 0
    for i in top_idx:
        if i == rid - 1:
            continue
        nrow = next((r for r in rows if r["rowid"] == int(i) + 1), None)
        if nrow is None:
            continue
        print(
            f"  {scores[i]:>+7.4f}  {nrow['rowid']:>5}  "
            f"{nrow['asset_type']:<10}  {nrow['name']}"
        )
        shown += 1
        if shown >= k:
            break


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("library_root", help="absolute path to the asset library root")
    p.add_argument("--name", help="filter / show details for assets matching this glob")
    p.add_argument("--full", action="store_true", help="print full 384-d vectors (with --name)")
    p.add_argument("--doc", action="store_true", help="also print the synthetic doc (with --name)")
    p.add_argument(
        "--neighbors",
        metavar="NAME",
        help="print the top-k cosine neighbors of NAME",
    )
    p.add_argument("-k", type=int, default=10, help="how many neighbors to show (default 10)")
    args = p.parse_args()

    root = os.path.abspath(os.path.expanduser(args.library_root))
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    manifest, conn, vectors = _load(root)
    try:
        if args.neighbors:
            cmd_neighbors(manifest, conn, vectors, args.neighbors, k=args.k)
        elif args.name:
            cmd_show(manifest, conn, vectors, args.name, full=args.full, show_doc=args.doc)
        else:
            cmd_summary(manifest, conn, vectors)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
