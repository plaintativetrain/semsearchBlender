# Plan: Implementing the Rest of the Semantic Search Addon

## Context

Section 5 (User Experience) has been built and merged in the prior turn — there is a working panel in the Asset Browser sidebar with two-state behavior, a stub substring-match index, and a working **Reveal in Asset Browser** action that has been validated against Blender 4.2's actual API (`asset_library_reference`).

This plan covers everything else from [`semantic_asset_search_PRD.md`](semantic_asset_search_PRD.md) — sections 6 through 11 — namely the real indexing pipeline, sidecar storage, embedding models, search runtime, and the dependency-bundling story.

The work is large, and the PRD has several specific factual errors and load-bearing risks that must be corrected before implementation. I researched the Blender 4.2 Python API and the extension-bundling story for `onnxruntime` to identify them. The corrections are listed below; the plan that follows incorporates them.

## PRD Corrections and Risks Identified by Research

These are non-negotiable changes to what the PRD says — implementation must follow the corrected version:

1. **§5.4 Reveal action API name.** PRD says `space_data.params.asset_library_ref`. Actual 4.2 attribute is **`asset_library_reference`** (renamed in 4.0). Already fixed in [`operators.py`](operators.py) with a fallback for safety.

2. **§7.1 Tags extraction.** PRD treats `db.asset_data.tags` as a list of strings. Actual: it's a collection of `AssetTag` objects; iterate `[t.name for t in db.asset_data.tags]`.

3. **§7.1 Preview pixels.** PRD says `db.preview.image_pixels` is always present. Actual: previews must exist on the asset (`db.preview is not None`) AND `db.preview.image_size != [0, 0]`. If missing, call `db.asset_generate_preview()` to populate. `image_pixels` is uint8 RGBA flat array of length `width*height*4`. Worth noting: `asset_generate_preview()` in `--background` mode may fail without a GPU context on some platforms; need to test and fall back to skipping preview if generation fails.

4. **§7.1 Catalog file format.** First non-blank, non-`#` line is `VERSION 1` and must be skipped. Subsequent lines: `{UUID}:{catalog/path/with/slashes}:{simple_name}`.

5. **§8 Timer callback context.** PRD §8 step 7 says "ticks every 500ms via `bpy.app.timers`". Confirmed correct, with caveat: timer callbacks have a restricted operator context — cannot freely `bpy.ops.*` from inside one. Plan will keep timer callbacks limited to reading status files, mutating `WindowManager.semsearch` properties, and calling `area.tag_redraw()` only.

6. **§10 Bundle size risk.** PRD targets ~250MB. There is **no documented upper limit** on extensions.blender.org; community reports place reviewer pushback in the 300MB+ range as undocumented risk. Combined with the 4× cost of bundling cross-platform `onnxruntime` wheels in one zip, the **lazy-download model strategy is the recommended primary path**. The published extension zip ships only `onnxruntime` wheels (~50MB across all platforms with `--split-platforms`) plus addon code. Models download on first run, gated by `bpy.app.online_access`, into the user's extension data directory.

7. **§10 Platform wheels.** Use `blender --command extension build --split-platforms` to produce per-platform zips. Without this, every user downloads every platform's `onnxruntime` binary (manifest then declares `platforms = ["windows-x64", "macos-arm64", "macos-x64", "linux-x64"]`).

8. **§6.2 Worker memory.** PRD says workers load assets "one at a time (load → extract → remove → next)". Critical detail not in PRD: the cleanest pattern is `bpy.data.libraries.load(path, link=False, assets_only=True)` to enumerate names, then a separate per-asset `load()` with `data_to.<collection> = [name]` to bring just that one asset in, then `bpy.data.<collection>.remove(db, do_unlink=True)` after extraction. A single non-incremental load of the whole `.blend` is the failure mode the PRD warns against; the load-one-asset cycle is what avoids it.

9. **§9 Cosine similarity.** PRD says "cosine similarity against stored vectors". Cheapest implementation is L2-normalize all vectors at indexing time, then cosine = single matmul (`vectors @ query`). Plan will normalize at write time, never at query time.

10. **PRD does not specify the worker → foreground IPC protocol.** Filling that gap below.

## Architecture Overview (Corrected)

```
┌─ Foreground addon (Blender UI session) ──────────────────────┐
│  panel.py            two-state UI (built)                     │
│  operators.py        Build / ReIndex / Reveal (built)         │
│  properties.py       WindowManager.semsearch state (built)    │
│  search.py           NEW — text-model load, query embed, k-NN │
│  index_runner.py     NEW — spawn workers, poll status, merge  │
│  preview_cache.py    NEW — bpy.utils.previews lifecycle       │
│  storage.py          NEW — read assets.sqlite + vectors.npy   │
│  catalogs.py         NEW — parse blender_assets.cats.txt      │
│  models.py           NEW — lazy-download + load ONNX models   │
└────────────────────────────────────────────────────────────────┘
                          │ subprocess.Popen
                          ▼
┌─ Worker (blender --background --factory-startup --python) ───┐
│  worker_main.py      NEW — entry, batch loop, status writer   │
│  worker_extract.py   NEW — per-asset metadata + fingerprints  │
│  worker_caption.py   NEW — vision model inference (Phase 3)   │
│  worker_embed.py     NEW — text model inference               │
│  worker_doc.py       NEW — synthetic document assembly        │
└────────────────────────────────────────────────────────────────┘
                          │ writes to
                          ▼
┌─ Sidecar (one per asset library, at library root) ───────────┐
│  _semindex/manifest.json      file mtimes + version           │
│  _semindex/assets.sqlite      one row per asset               │
│  _semindex/vectors.npy        L2-normalized float32 matrix    │
│  _semindex/previews/<hash>.png   thumbnail cache              │
│  _semindex/shards/             transient, deleted after merge │
└────────────────────────────────────────────────────────────────┘
```

The foreground/worker split is mandatory: the vision captioning model alone is ~150MB and must never load in the user's interactive session. Workers are spawned per-batch, do their work, exit, OS reclaims memory.

## Phasing

The work is too large for a single PR. Four phases in dependency order. Each phase ends with a runnable, testable addon.

---

## Phase 1 — Indexing Pipeline Without ML

**Goal:** Build all the subprocess + sidecar plumbing with placeholder vectors. Validates the hardest architectural pieces (worker IPC, shard merging, incremental re-index) before introducing ONNX dependencies.

### Files to create

#### Worker side
- [`worker_main.py`](worker_main.py) — Entry point invoked as `blender --background --factory-startup --python worker_main.py -- <batch_manifest.json>`. Reads `sys.argv[sys.argv.index('--')+1:]` for args. Loads its batch manifest (list of `(library_name, library_root, blend_path)` tuples). For each blend file:
  1. Two-pass load using `bpy.data.libraries.load(path, link=False, assets_only=True)` — outer `with` to enumerate names per type
  2. Inner per-asset `load()` cycle: `data_to.<collection> = [asset_name]` → extract → `bpy.data.<collection>.remove(db, do_unlink=True)`
  3. Calls `worker_extract.extract_asset(db, ctx)` and `worker_doc.build_document(extracted)`
  4. In Phase 1, embedding is a deterministic stub: `np.random.RandomState(hash(synthetic_doc) & 0xFFFFFFFF).randn(384).astype(np.float32)` — gives stable vectors for testing without onnxruntime
  5. Writes one row to `shards/shard_<worker_id>.tmp.sqlite`, one vector to in-memory list (flushed to `shards/shard_<worker_id>.npy` at end)
  6. After each blend file: writes status JSON atomically (write to `shard_<id>.status.tmp` then rename to `shard_<id>.status.json`)
  - Atomic-rename pattern used everywhere a file is read by the foreground while the worker is alive
  - On clean exit: renames `shard_<id>.tmp.sqlite` → `shard_<id>.sqlite`, writes final `shard_<id>.npy`, status `state: "finished"`
  - On exception: writes status `state: "error"` with `error_message` field, exits 1

- [`worker_extract.py`](worker_extract.py) — Pure extraction of PRD §7.1 fields. Tags: `[t.name for t in db.asset_data.tags] if db.asset_data else []`. Catalog: `db.asset_data.catalog_id` (UUID string), resolved against the per-library catalog map passed in batch manifest. Type-dependent fields handled by `isinstance(db, bpy.types.Object/Material/...)` dispatch:
  - Object: `[m.type for m in db.modifiers]`, `len(db.data.vertices)`, `len(db.data.polygons)`, `len(db.material_slots)` (gated on `db.type == 'MESH'`)
  - Material / World / NodeGroup: `[n.bl_idname for n in db.node_tree.nodes]`, `[n.image.filepath for n in db.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage) and n.image]`
  - GeometryNodeGroup: `[item.name for item in db.interface.items_tree]`
  - Preview: `_capture_preview(db)` — checks `db.preview is not None` and `tuple(db.preview.image_size) != (0, 0)`; if zero, calls `db.asset_generate_preview()` and re-checks (best-effort; skip preview if still zero, log to status). Writes PNG via `struct`+`zlib` (no PIL dep).

- [`worker_doc.py`](worker_doc.py) — Synthetic document assembly per PRD §7.2. Drops empty fields. Caps total length at ~512 tokens (rough char estimate ~2000 chars) to fit in the embedding model's context window. Returns a single string.

- [`worker_caption.py`](worker_caption.py) — **Stub in Phase 1**, no-op returning empty string. Real implementation in Phase 3.

- [`worker_embed.py`](worker_embed.py) — **Stub in Phase 1**, deterministic-from-doc-hash. Real implementation in Phase 2.

#### Foreground side
- [`index_runner.py`](index_runner.py) — Replaces `stub_index.scan_libraries()`:
  1. **Plan workload.** For each library in `bpy.context.preferences.filepaths.asset_libraries`: read its `_semindex/manifest.json` if present; walk for `.blend` files; diff against manifest mtimes to build `(needs_processing, unchanged, deleted)` lists.
  2. **Parse catalogs.** Call `catalogs.load_catalogs(library_root)` to build `{uuid → "/cat/path"}` map per library. Pass into worker batch manifests.
  3. **Split into batches.** Round-robin assign `(library_name, library_root, blend_path)` triples across N batches. Default N=4, but exposed in addon preferences. **Cap N at `os.cpu_count() // 2`** — workers each peak ~2GB and we don't want to OOM the user.
  4. **Spawn workers.** `subprocess.Popen([sys.argv[0], "--background", "--factory-startup", "--python", str(WORKER_PATH), "--", str(batch_path)])` — `sys.argv[0]` is the running Blender binary. `WORKER_PATH = pathlib.Path(__file__).parent / "worker_main.py"`. stdin/stdout/stderr → DEVNULL or to a per-worker log file under `_semindex/shards/worker_<id>.log` for debugging.
  5. **Poll loop** — `bpy.app.timers.register(_tick, first_interval=0.5)`. Each tick reads each worker's `shard_<id>.status.json` (atomic-rename safe), sums `files_done`, updates `wm.semsearch.progress_*`, calls `area.tag_redraw()`. Detects all workers exited (`proc.poll() is not None` for all).
  6. **Merge.** When all workers done:
     - Validate each shard SQLite opens and row count matches NPY first dim — if not, treat that shard as failed and skip its files (they'll be re-tried next index run because their mtimes won't be in the new manifest)
     - For each successful shard: copy rows into canonical `assets.sqlite` (preserving order), append vectors to canonical `vectors.npy`. Carefully maintain rowid ↔ vector-row alignment: SQLite rowids are auto-assigned in insert order; numpy rows appended in the same insert order; new vector row index = (old vector row count) + (in-shard row index).
     - Update `manifest.json` with new mtimes + index version + library root path (for path-mutation detection in §12)
     - For files in the `deleted` list: delete their rows from `assets.sqlite` (use `DELETE WHERE blend_path = ?`) and rebuild `vectors.npy` filtering to surviving rowids. (Slow path, but `deleted` is rare; a per-row-tombstone scheme is over-engineering for v1.)
     - Delete shard files
  7. **Cancel.** Foreground sets `wm.semsearch.cancel_requested = True`. Tick-callback notices, calls `proc.terminate()` on each worker, waits up to 5s, then `proc.kill()`. Workers that haven't flushed their shard are simply discarded.

- [`storage.py`](storage.py) — Read-side helpers. SQLite schema (single table `assets`):
  ```
  CREATE TABLE assets (
      rowid INTEGER PRIMARY KEY,
      library_name TEXT,
      blend_path TEXT,
      asset_type TEXT,
      name TEXT,
      description TEXT,
      tags TEXT,            -- comma-joined
      catalog_path TEXT,
      preview_hash TEXT,    -- references previews/<hash>.png
      synthetic_doc TEXT
  );
  CREATE INDEX idx_blend_path ON assets(blend_path);  -- for delete-by-path during incremental re-index
  ```
  - `load_index(library_root) -> (sqlite_conn, vectors_ndarray)` mmaps the .npy and opens a read-only SQLite connection. Foreground keeps these open for the addon's lifetime.
  - **Multi-library** indices are loaded into a list of `(lib_name, conn, vectors)` triples; queries iterate all and merge results.

- [`catalogs.py`](catalogs.py) — `load_catalogs(library_root) -> {uuid_str: "category/path"}`. Parses `blender_assets.cats.txt` per the format-corrected note above. Skips `VERSION` line + comments + blanks. Returns `{}` if file missing.

#### Replacing the stub
- [`stub_index.py`](stub_index.py) **deleted**. `properties.py`'s query `update=` callback rewires to `search.run_query()` (Phase 1 returns substring matches over the new SQLite-backed index, just to keep the panel functional).

### Phase 1 verification

1. Configure 1–2 small asset libraries in Preferences.
2. Click **Build Search Index** — confirm the panel shows progress, workers spawn (check Activity Monitor / `ps`), `_semindex/` folder appears, populated with `manifest.json`, `assets.sqlite`, `vectors.npy` (random vectors for now), and at least some `previews/<hash>.png` files.
3. Open `assets.sqlite` with the `sqlite3` CLI; confirm rows have correctly-extracted names, types, descriptions, tags, catalog paths.
4. Click Re-Index without changing anything; confirm it completes in <5 seconds (manifest mtime check only) and no new shards appear.
5. Touch one `.blend` file; click Re-Index; confirm only that file's worker work runs.
6. Search field returns rows by substring; **Reveal in Asset Browser** still works against real index data.
7. Cancel during a long index — confirm workers terminate within 5 seconds and the addon returns to State A.

---

## Phase 2 — Text Embedding (real semantic search)

**Goal:** Real embedding model, real cosine similarity, real preview thumbnails in the result cards, 200ms keystroke debounce.

### Files to create
- [`models.py`](models.py) — Model lifecycle. Two responsibilities:
  1. **Lazy download.** On first **Build Index**, if model file isn't present at `extension_dir / "models" / "text_embedding.onnx"` (or wherever), pop a confirmation dialog ("Download text embedding model? ~80MB") with `bpy.app.online_access` gate. Download via `urllib.request` to `bpy.utils.user_resource('SCRIPTS', path='extensions/user_default/semsearch/models')` — the user-writable resource path that survives reinstall. SHA-256 verify against a hash hard-coded in the module.
  2. **Load.** Module-level `_text_session: ort.InferenceSession | None`. `get_text_session()` lazy-initializes. Workers call `get_text_session()` once per worker process. Foreground calls it at addon enable time (delays addon startup ~1–2s; matches PRD target).

- [`search.py`](search.py) — Replaces stub search.
  - `embed_query(text: str) -> np.ndarray` — runs the text model on the query, returns L2-normalized 384-dim vector.
  - `run_query(query: str, limit: int = 20) -> list[dict]`:
    1. Embed query
    2. For each loaded library `(name, conn, vectors)`: compute `scores = vectors @ query` (single matmul, `vectors` is already row-normalized at indexing time)
    3. Concatenate scores across libraries with library-membership tags
    4. `np.argpartition` for top-K, then sort just those K
    5. Threshold-filter at `score < 0.15` (PRD §9 says "threshold-filtered to remove obviously irrelevant matches" — value will need tuning during evaluation)
    6. SQLite SELECT for the matched rowids per library, return enriched dicts
  - `_query_timer` — debounce. Property `update=` callback registers a `bpy.app.timers.register(_fire_query, first_interval=0.2)`, replacing any in-flight one. `_fire_query` reads `wm.semsearch.query` (latest value), calls `run_query`, mutates `wm.semsearch.results`, returns `None` to stop the timer.

- [`preview_cache.py`](preview_cache.py) — `bpy.utils.previews` lifecycle, replacing the placeholder icon currently used.
  - Module-level `_pcoll = bpy.utils.previews.new()` (in `register()`).
  - `set_results(result_items: list[dict])` — clears `_pcoll`, then for each result loads its `previews/<hash>.png`: `_pcoll.load(str(rowid), str(png_path), 'IMAGE')`. Returns mapping `{rowid: icon_id}` for the panel to use.
  - `unregister()` calls `bpy.utils.previews.remove(_pcoll)` — must not be skipped or addon reload crashes.
  - Panel updates: `header.label(text="", icon_value=icon_id)` for the small thumbnail; `body.template_icon(icon_value=icon_id, scale=4)` for the expanded preview.

### Manifest update
Modify [`blender_manifest.toml`](blender_manifest.toml):
- Add `wheels = ["./wheels/onnxruntime-1.x-cp311-cp311-macosx_11_0_arm64.whl", ...]` listing every platform's wheel
- Add `platforms = ["windows-x64", "macos-arm64", "macos-x64", "linux-x64"]`
- Add `[permissions].network = "Download embedding model on first index build"`
- Build with `blender --command extension build --split-platforms`

### Phase 2 verification
1. First-run: enable the addon; confirm <2s startup time (loading the text model lazily on first query, not on enable, may be the better choice — measure both).
2. Click **Build Index**; confirm download dialog appears once, model downloads, and indexing then proceeds with real embeddings (vectors no longer random).
3. Type a query that wouldn't match any asset name as a substring (e.g. "rusty metal" against a library with assets named `Material.012`); confirm semantically related materials surface in top-K.
4. Confirm result-card thumbnails display the actual asset preview, not the placeholder icon.
5. Confirm 200ms debounce: typing rapidly does not produce one search per keystroke (instrument with a print, or watch CPU).
6. Measure end-to-end keystroke→render latency on the largest test library; target <300ms p95 (PRD §11).

---

## Phase 3 — Vision Captioning (optional, behind preference)

**Goal:** Generate a natural-language caption from each asset's preview thumbnail and append it to the synthetic document.

### Implementation
- [`worker_caption.py`](worker_caption.py) gets a real implementation: load the vision model in worker init (~150MB extra per worker — confirm <2GB peak); for each asset's preview pixels, run inference, get a short caption string. Add to synthetic doc.
- [`models.py`](models.py) extended to lazy-download the vision model when captioning is enabled.
- Addon preferences: `enable_vision_captioning: BoolProperty(default=False)` — UX-defaulted off because of indexing-time risk per PRD §12. Power users opt in.
- Skip captioning when synthetic doc already exceeds 300 chars (PRD §12 mitigation b).

### Phase 3 verification
1. With captioning off, indexing time is unchanged from Phase 2.
2. With captioning on: indexing time grows to <2× Phase 2's per-1000-files target. If captioning adds >5× overhead, pull the feature back behind a "preview" warning or downgrade to a smaller vision model.
3. Search quality: build a small held-out query benchmark (PRD §12 risk #1) — 20 queries with known intended matches across 3–4 representative libraries. Captioning should improve top-3 hit rate by a measurable margin or it's not worth the indexing cost.

---

## Phase 4 — Robustness

**Goal:** Things that aren't features but make the addon production-grade.

- **Library path mutation detection.** `manifest.json` records library root path. On addon enable, compare against current Preferences. If a library root has moved (or been removed), display a banner in the panel: "Library 'Foo' has moved; click to re-index."
- **Worker crash recovery.** Foreground tick callback already detects worker non-zero exit; surface "1 worker failed; X files were not indexed — re-run to retry" message in the panel.
- **Atomic shard validation.** On merge, verify each shard's SQLite row count == NPY first-dim before merging. Quarantine bad shards under `_semindex/shards/quarantine/<timestamp>/` for postmortem.
- **Sidebar narrow-width layout.** PRD §12 risk #6. Test panel rendering at 200px width; switch from horizontal to fully-vertical card layout if `region.width < 250`.
- **Documentation in panel.** First-time tooltip explaining the difference between native search and semantic search (PRD §12 risk #7).

---

## Critical Files (Cross-Phase Index)

- Already built: [`__init__.py`](__init__.py), [`properties.py`](properties.py), [`operators.py`](operators.py), [`panel.py`](panel.py), [`stub_index.py`](stub_index.py)
- Phase 1 new: [`worker_main.py`](worker_main.py), [`worker_extract.py`](worker_extract.py), [`worker_doc.py`](worker_doc.py), [`worker_caption.py`](worker_caption.py), [`worker_embed.py`](worker_embed.py), [`index_runner.py`](index_runner.py), [`storage.py`](storage.py), [`catalogs.py`](catalogs.py)
- Phase 2 new: [`models.py`](models.py), [`search.py`](search.py), [`preview_cache.py`](preview_cache.py); [`stub_index.py`](stub_index.py) deleted
- Manifest: [`blender_manifest.toml`](blender_manifest.toml) updated in Phase 2

## Worker → Foreground IPC Protocol (Spec)

Filling a PRD gap. Each worker writes to `_semindex/shards/shard_<id>.status.json` after each `.blend` it processes. Atomic write pattern: write to `shard_<id>.status.tmp` (same dir, same fs) → `os.replace(tmp, final)` (POSIX-rename atomic on the same filesystem; `os.replace` works on Windows too).

```json
{
  "worker_id": 0,
  "pid": 12345,
  "state": "running",            // running | finished | error
  "files_total": 312,
  "files_done": 47,
  "current_file": "/lib/foo/bar.blend",
  "error_message": null,
  "started_at": 1730800000.0,
  "updated_at": 1730800127.5
}
```

Foreground reads each file with a try/except — atomic-rename guarantees the read either gets the previous version or the new one, never a partial. Stale-status detection: if `time() - updated_at > 60` AND `state == "running"`, treat the worker as hung and `proc.terminate()`.

## Verification Across Phases

End-to-end manual tests are described per phase. In addition, an automated harness runnable with `blender --background --python tests/run_tests.py`:
- `test_catalog_parse.py` — synthetic `blender_assets.cats.txt` round-trips correctly
- `test_doc_assembly.py` — synthetic-doc construction drops empty fields, caps length
- `test_storage.py` — SQLite + npy write/read preserves rowid ↔ vector alignment
- `test_extract_smoke.py` — opens a fixture `.blend` with one marked Object asset, asserts extracted fields

The four phases ship in order; do not start Phase 2 until Phase 1's verification passes, etc.
