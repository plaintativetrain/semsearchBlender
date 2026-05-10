"""Per-asset metadata + structural-fingerprint extraction.

This module runs ONLY inside worker subprocesses. It must not import any
foreground-only state. The function `extract_asset(db, ctx)` accepts a
loaded data-block and a context dict (catalog map, library info) and returns
a flat dict ready for `worker_doc.build_document()`.

Type-dependent fields are populated only when the corresponding data exists.
Errors during extraction are swallowed to keep one bad asset from killing
the worker — we'd rather index a thinner row than skip the file.
"""

from __future__ import annotations

import os
from typing import Iterable, List, Optional

import bpy
import numpy as np

try:
    from . import png_writer
except ImportError:
    import png_writer


# ---------------------------------------------------------------------------
# Asset-type dispatch
# ---------------------------------------------------------------------------


_TYPE_LABELS = {
    "Object": "Object",
    "Material": "Material",
    "World": "World",
    "Collection": "Collection",
    "NodeTree": "NodeGroup",
    "Action": "Action",
    "Brush": "Brush",
    "Mesh": "Mesh",
}


def asset_type_label(db) -> str:
    cls = type(db).__name__
    return _TYPE_LABELS.get(cls, cls)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe(getter, default=None):
    try:
        return getter()
    except Exception:
        return default


def _tags(db) -> List[str]:
    if not getattr(db, "asset_data", None):
        return []
    out: List[str] = []
    try:
        for tag in db.asset_data.tags:
            name = getattr(tag, "name", "")
            if name:
                out.append(name)
    except Exception:
        pass
    return out


def _description(db) -> str:
    ad = getattr(db, "asset_data", None)
    return getattr(ad, "description", "") or "" if ad else ""


def _catalog_path(db, catalog_map) -> str:
    ad = getattr(db, "asset_data", None)
    if not ad:
        return ""
    uuid_str = getattr(ad, "catalog_id", "") or ""
    if not uuid_str:
        return ""
    return catalog_map.get(uuid_str, "") or ""


def _path_tokens(blend_path: str, library_root: str) -> List[str]:
    try:
        rel = os.path.relpath(blend_path, library_root)
    except ValueError:
        return []
    parts = rel.split(os.sep)[:-1]  # drop the .blend filename
    return [p for p in parts if p and p not in (".", "..")]


# ---------------------------------------------------------------------------
# Type-specific extraction
# ---------------------------------------------------------------------------


def _modifier_types(obj) -> List[str]:
    try:
        return [m.type for m in obj.modifiers]
    except Exception:
        return []


def _mesh_stats(obj) -> str:
    if getattr(obj, "type", None) != "MESH":
        return ""
    data = getattr(obj, "data", None)
    if data is None:
        return ""
    try:
        verts = len(data.vertices)
        polys = len(data.polygons)
        slots = len(getattr(obj, "material_slots", []) or [])
        return f"{verts} verts, {polys} polys, {slots} material slots"
    except Exception:
        return ""


def _node_types(node_tree) -> List[str]:
    if node_tree is None:
        return []
    try:
        return [n.bl_idname for n in node_tree.nodes]
    except Exception:
        return []


def _texture_filenames(node_tree) -> List[str]:
    if node_tree is None:
        return []
    out: List[str] = []
    try:
        for node in node_tree.nodes:
            if isinstance(node, bpy.types.ShaderNodeTexImage):
                img = getattr(node, "image", None)
                if img and getattr(img, "filepath", ""):
                    out.append(os.path.basename(img.filepath))
    except Exception:
        pass
    return out


def _socket_names(node_group) -> List[str]:
    iface = getattr(node_group, "interface", None)
    if iface is None:
        return []
    try:
        return [item.name for item in iface.items_tree if getattr(item, "name", "")]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Preview capture
# ---------------------------------------------------------------------------


def _read_preview_pixels_uint8(preview, width: int, height: int, name: str):
    """Read RGBA preview pixels as a length-`w*h*4` `bytes` of uint8 channel
    values, top-to-bottom row order, or return None if extraction fails.

    Blender stores preview pixels with origin at the bottom-left (OpenGL
    convention), but PNG rows are top-to-bottom. We reshape and flip rows
    along axis 0 before flattening so the saved PNG renders right-side up.
    Tries the channel-flat float view first (`image_pixels_float`), then
    falls back to the packed-int view (`image_pixels` — one int per pixel)
    and reinterprets it as uint8 bytes.
    """
    n_pixels = width * height
    n_channels = n_pixels * 4

    def _flip_rows_to_top_down(flat_uint8: np.ndarray) -> bytes:
        return np.flipud(flat_uint8.reshape(height, width, 4)).tobytes()

    # Path A — image_pixels_float: explicit channel-flat float layout.
    try:
        flat_floats = preview.image_pixels_float
        if len(flat_floats) == n_channels:
            buf = np.empty(n_channels, dtype=np.float32)
            try:
                flat_floats.foreach_get(buf)
            except (TypeError, AttributeError):
                # foreach_get may not exist on this property in older 4.x;
                # fall through to the slow path.
                buf = np.fromiter((float(v) for v in flat_floats), dtype=np.float32, count=n_channels)
            arr = np.clip(buf, 0.0, 1.0)
            arr = (arr * 255.0 + 0.5).astype(np.uint8)
            return _flip_rows_to_top_down(arr)
    except Exception as exc:
        print(f"[worker] image_pixels_float failed for {name}: {exc}", flush=True)

    # Path B — image_pixels: packed int32 per pixel; reinterpret as uint8 RGBA.
    try:
        packed = preview.image_pixels
        if len(packed) == n_pixels:
            arr = np.empty(n_pixels, dtype=np.int32)
            try:
                packed.foreach_get(arr)
            except (TypeError, AttributeError):
                for i, v in enumerate(packed):
                    arr[i] = v
            return _flip_rows_to_top_down(arr.view(np.uint8))
        if len(packed) == n_channels:
            # Some Blender versions expose a uint8 channel-flat int array here.
            arr = np.empty(n_channels, dtype=np.int32)
            try:
                packed.foreach_get(arr)
            except (TypeError, AttributeError):
                for i, v in enumerate(packed):
                    arr[i] = v
            return _flip_rows_to_top_down((arr & 0xFF).astype(np.uint8))
    except Exception as exc:
        print(f"[worker] image_pixels packed read failed for {name}: {exc}", flush=True)

    print(
        f"[worker] no usable preview pixel layout for {name}: "
        f"size={width}x{height} float_len={getattr(preview.image_pixels_float, '__len__', lambda: '?')() if hasattr(preview, 'image_pixels_float') else '?'} "
        f"int_len={getattr(preview.image_pixels, '__len__', lambda: '?')() if hasattr(preview, 'image_pixels') else '?'}",
        flush=True,
    )
    return None


def _capture_preview(db, previews_dir: str):
    """Best-effort preview capture. Returns a tuple
    `(digest, pixels_top_down_rgba, width, height)` — `digest` is the content
    hash matching `previews/<hash>.png`, or `""` on failure; the other
    fields are populated whenever the digest is non-empty so downstream
    captioning can reuse the in-memory pixel buffer without re-reading
    the PNG from disk.

    For marked assets the preview is baked into the .blend, but loading the
    asset via `bpy.data.libraries.load(..., assets_only=True)` does NOT pull
    the preview pixels into memory by default — they live in a deferred-load
    preview pool. `id.preview_ensure()` forces them in. We only fall back to
    `asset_generate_preview()` (which needs GPU and typically fails in
    --background) when the asset literally has no baked preview.
    """
    name = getattr(db, "name", "?")

    # `preview_ensure()` returns the ImagePreview directly, creating one if
    # the ID supports previews and ensuring its pixel data is loaded.
    preview = None
    try:
        preview = db.preview_ensure()
    except Exception as exc:
        print(f"[worker] preview_ensure failed for {name}: {exc}", flush=True)

    if preview is None:
        preview = getattr(db, "preview", None)
    if preview is None:
        print(f"[worker] no preview available for {name} (type {type(db).__name__})", flush=True)
        return "", b"", 0, 0

    size = tuple(preview.image_size) if hasattr(preview, "image_size") else (0, 0)
    if tuple(size) == (0, 0):
        # Try the synchronous re-generate path. Will silently no-op without GPU.
        try:
            db.asset_generate_preview()
        except Exception as exc:
            print(f"[worker] asset_generate_preview failed for {name}: {exc}", flush=True)
        size = tuple(preview.image_size) if hasattr(preview, "image_size") else (0, 0)

    if tuple(size) == (0, 0):
        print(f"[worker] preview size still (0,0) for {name}; skipping", flush=True)
        return "", b"", 0, 0

    width, height = int(size[0]), int(size[1])

    # `image_pixels` returns one packed 32-bit RGBA int per pixel (length
    # `w*h`), not a flat uint8 array. The sibling `image_pixels_float` is
    # the channel-flat representation (length `w*h*4`, floats in [0.0, 1.0])
    # and is what we want for PNG writing.
    pixels = _read_preview_pixels_uint8(preview, width, height, name)
    if pixels is None:
        return "", b"", 0, 0

    try:
        digest = png_writer.content_hash(pixels)
        out_path = os.path.join(previews_dir, f"{digest}.png")
        if not os.path.isfile(out_path):
            data = png_writer.encode_rgba_png(pixels, width, height)
            tmp = out_path + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, out_path)
        return digest, pixels, width, height
    except Exception as exc:
        print(f"[worker] PNG write failed for {name}: {exc}", flush=True)
        return "", b"", 0, 0


# ---------------------------------------------------------------------------
# Top-level extractor
# ---------------------------------------------------------------------------


def extract_asset(db, ctx: dict) -> dict:
    """Pull every PRD §7.1 field that applies to this data-block.

    `ctx` keys:
        library_name (str), library_root (str), blend_path (str),
        catalog_map (dict[str, str]), previews_dir (str)
    """
    library_name = ctx.get("library_name", "")
    library_root = ctx.get("library_root", "")
    blend_path = ctx.get("blend_path", "")
    catalog_map = ctx.get("catalog_map", {}) or {}
    previews_dir = ctx.get("previews_dir", "")

    name = getattr(db, "name", "") or ""
    type_label = asset_type_label(db)
    blend_filename = os.path.splitext(os.path.basename(blend_path))[0] if blend_path else ""

    description = _description(db)
    tags = _tags(db)
    catalog_path = _catalog_path(db, catalog_map)
    path_tokens = _path_tokens(blend_path, library_root) if library_root else []

    modifiers: List[str] = []
    mesh_stats = ""
    node_types: List[str] = []
    texture_filenames: List[str] = []
    socket_names: List[str] = []

    if isinstance(db, bpy.types.Object):
        modifiers = _modifier_types(db)
        mesh_stats = _mesh_stats(db)
    elif isinstance(db, bpy.types.Material):
        node_types = _node_types(getattr(db, "node_tree", None))
        texture_filenames = _texture_filenames(getattr(db, "node_tree", None))
    elif isinstance(db, bpy.types.World):
        node_types = _node_types(getattr(db, "node_tree", None))
        texture_filenames = _texture_filenames(getattr(db, "node_tree", None))
    elif isinstance(db, bpy.types.NodeTree):
        node_types = _node_types(db)
        texture_filenames = _texture_filenames(db)
        socket_names = _socket_names(db)

    if previews_dir:
        preview_hash, preview_pixels, preview_width, preview_height = _capture_preview(
            db, previews_dir
        )
    else:
        preview_hash, preview_pixels, preview_width, preview_height = "", b"", 0, 0

    return {
        "name": name,
        "asset_type": type_label,
        "library_name": library_name,
        "blend_path": blend_path,
        "blend_filename": blend_filename,
        "path_tokens": path_tokens,
        "description": description,
        "tags": tags,
        "catalog_path": catalog_path,
        "modifiers": modifiers,
        "mesh_stats": mesh_stats,
        "node_types": node_types,
        "texture_filenames": texture_filenames,
        "socket_names": socket_names,
        "preview_hash": preview_hash,
        # Raw pixels carried through ONLY in-memory inside the worker; never
        # serialized to SQLite. `worker_main` consumes these for captioning
        # then drops them before writing the row.
        "_preview_pixels": preview_pixels,
        "_preview_width": preview_width,
        "_preview_height": preview_height,
        "visual_caption": "",  # populated by worker_main when captioning is on
    }
