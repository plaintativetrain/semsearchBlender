# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

**Semsearch** is a Blender 4.2+ addon (extension format) that adds natural-language semantic search over the user's local Asset Browser libraries. It lives in the Asset Browser's N-panel sidebar and enables queries like "low-poly stone wall" against libraries where assets have no authored metadata.

The PRD is in [`semantic_asset_search_PRD.md`](semantic_asset_search_PRD.md) — read it for full product context before making architectural decisions.

## Installing and Testing

Blender addons cannot be run as standalone Python scripts. Development cycle:

```bash
# Install as extension (Blender 4.2+)
blender --command extension install-file /path/to/semsearch.zip

# Or symlink the repo folder directly into Blender's extensions path:
# macOS: ~/Library/Application Support/Blender/4.x/extensions/user_default/semsearch/
# Linux: ~/.config/blender/4.x/extensions/user_default/semsearch/

# Build extension zip for distribution
blender --command extension build

# Run a worker script headlessly (for indexing subprocess testing)
blender --background --factory-startup --python worker.py -- batch_manifest.json
```

Reload the addon without restarting Blender: **Edit → Preferences → Add-ons → Semsearch → Reload**.

The `blender_manifest.toml` is the extension manifest (Blender 4.2+ format). `__init__.py` is the addon entry point; `register()` and `unregister()` must register/unregister all `bpy` classes.

## Architecture

The system has two distinct execution contexts that must never be conflated:

### Foreground addon (interactive Blender session)
- Panel: `bl_space_type = 'FILE_BROWSER'`, `bl_region_type = 'TOOL_PROPS'`, poll-guarded to Asset Browser mode only
- Operators for **Build Index** and **Re-Index** use modal execution (`invoke()` returns `{'RUNNING_MODAL'}`) with `bpy.app.timers` polling worker status every 500ms — never block the main thread
- Query embedding runs on keystroke with 200ms debounce; cosine similarity via vectorized numpy against the in-memory `vectors.npy`
- Preview thumbnails loaded via `bpy.utils.previews`; previous results' cache entries must be unregistered to bound memory
- Search results stored in a `bpy.props.CollectionProperty` on a scene `PropertyGroup`
- **Reveal action** only sets `space_data.params.asset_library_ref` and `space_data.params.filter_search` — the addon never appends, links, or copies assets

### Background indexing workers (headless Blender subprocesses)
- Spawned as `blender --background --factory-startup --python worker.py -- <batch_manifest.json>`
- Process one `.blend` file at a time; within each file, load one asset at a time (load → extract → remove → next) to bound memory
- Write status updates atomically (temp file + rename) for the foreground poll to read
- Write per-worker SQLite shards and numpy shards; foreground merges on completion
- Vision captioning model loaded **only** in workers, never in the foreground session

### Sidecar storage (`_semindex/` at each library root)
| File | Purpose |
|------|---------|
| `manifest.json` | Per-file mtimes + index version; used for incremental re-index |
| `assets.sqlite` | One row per asset: name, type, description, tags, catalog, structural fields, synthetic doc, generated caption |
| `vectors.npy` | float32 embedding matrix, row indices aligned with sqlite rowids |
| `previews/<hash>.png` | Thumbnails keyed by content hash |

During indexing, workers write to `shard_<id>.sqlite` / `shard_<id>.npy`; foreground merges into canonical files and deletes shards.

## Key bpy Patterns

- **Asset library enumeration:** `bpy.context.preferences.filepaths.asset_libraries`
- **List assets without loading data:** `bpy.data.libraries.load(path, assets_only=True)` then iterate `bpy.data.<collection>` checking `asset_data is not None`
- **Catalog resolution:** parse `blender_assets.cats.txt` at the library root; map `catalog_id` UUID to path string
- **Preview access:** `db.preview.image_pixels` (flat RGBA int tuple); convert to PNG via `PIL` or struct-pack + `zlib`
- **Worker process pool:** `subprocess.Popen` list; poll with `proc.poll()` inside a `bpy.app.timers` callback

## Dependencies

Bundled as Python wheels in the extension:
- `onnxruntime` (CPU build) — inference for both text and vision models
- Text embedding model: `all-MiniLM-L6-v2` or `BGE-small-en` (~80MB, 384-dim, ONNX)
- Vision captioning model: CLIP/Florence-class (~150MB, ONNX) — worker-only

Available in Blender's Python without bundling: `numpy`, `sqlite3`, `subprocess`, `pathlib`, `json`, `hashlib`.

**Do not use** PyTorch, TensorFlow, or HuggingFace `transformers` (too heavy). **Do not use** external vector databases (FAISS, LanceDB) — flat numpy cosine similarity is sufficient and faster at ≤100K assets.

## Permissions Required in Manifest

```toml
[permissions]
files = "Read asset library blend files and write sidecar index data"
```
