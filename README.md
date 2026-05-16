# SemSearch

Semantic search for the Blender 4.2+ Asset Browser. Type a natural-language
query such as `low-poly stone wall` or `rusty metal` and the add-on returns
assets whose names, descriptions, tags, structural fingerprints, and (optionally)
visual captions match the query by meaning, not by substring.

The add-on indexes every marked asset across all of your configured asset
libraries, stores embeddings in a per-library sidecar, and searches them with
a flat cosine-similarity scan. All inference runs locally on CPU. Nothing is
sent to a remote service.

## Status

Phases 1 through 4 of the build plan are complete:

- Indexing pipeline with subprocess workers, sidecar storage, incremental
  re-index by file mtime, atomic shard merge, and quarantine of failed shards.
- Real text embeddings via a quantised all-MiniLM-L6-v2 ONNX model.
- Optional vision captioning via a quantised ViT-GPT2 ONNX model, appended
  to each asset's synthetic document so the embedder gets an extra signal.
- UI polish: failure-recovery banner with retry, library-health banner for
  moved or unindexed libraries, narrow-sidebar responsive layout, onboarding
  hint, and live progress reporting.

## Requirements

- Blender 4.2 LTS or newer.
- macOS (arm64 or x64), Linux x64, or Windows x64. Wheels for `onnxruntime`
  on each platform are bundled in the extension zip, so no manual `pip install`
  is required.
- Network access on first use to download the embedding model (about 25 MB)
  and, if vision captioning is enabled, the captioning model (about 90 MB).
  Both files are cached under Blender's user data directory and survive
  reinstall.

## Install (end user)

1. Download a release zip from the GitHub Releases page (or build one yourself,
   see below).
2. In Blender, open `Edit > Preferences > Get Extensions > Install from Disk`,
   then pick the zip.
3. Make sure `Online Access` is enabled in `Preferences > System` so the
   add-on can fetch its models on first run.
4. Open any Asset Browser. The `Semantic Search` panel appears in the
   sidebar (press `N` if the sidebar is hidden).

## Install (developer)

Clone or symlink the repo into Blender's extension directory:

- macOS: `~/Library/Application Support/Blender/4.x/extensions/user_default/semsearch/`
- Linux: `~/.config/blender/4.x/extensions/user_default/semsearch/`
- Windows: `%APPDATA%\Blender Foundation\Blender\4.x\extensions\user_default\semsearch\`

Then either restart Blender or hit `Reload Scripts` (`F3` then type it). After
edits, the same `Reload Scripts` step picks up changes without restarting.

The bundled `onnxruntime` wheels are downloaded on demand by
`tools/fetch_wheels.py`. Run it once if the `wheels/` directory is empty:

```
python3 tools/fetch_wheels.py
```

This populates `wheels/` with one wheel per supported platform and rewrites
the marker block in `blender_manifest.toml`.

## Usage

1. Open the Asset Browser, switch its mode to `Asset Library`, and pick one
   of your configured libraries.
2. In the `Semantic Search` panel, click `Build Search Index`. The first
   build downloads the embedding model, then walks every `.blend` in every
   library you have configured. Progress is reported in the panel.
3. Once the build finishes, type a query in the search field. Results appear
   ranked by cosine similarity. Each card shows the asset name, library,
   source `.blend`, and score. Expand a card to see the preview thumbnail,
   description, tags, and a `Reveal in Asset Browser` button that points
   Blender at the asset.
4. Click `Re-Index` to refresh after editing or adding `.blend` files. Only
   changed files are reprocessed (mtime-diffed against the sidecar manifest).

## Preferences

`Edit > Preferences > Add-ons > SemSearch` exposes:

- **Vision Captioning**: off by default. When enabled, every asset's preview
  is run through a small image captioner during indexing and the caption is
  added to the embedded document. Improves recall for assets that have no
  authored description or tags, at the cost of roughly doubling indexing
  time and a 90 MB one-time model download.
- **Model status**: a status line for each model file and a button to
  re-download if the file is missing or corrupt.

Toggling Vision Captioning changes the model ID stamped in the manifest,
which forces a full re-index on the next build (vectors produced with and
without captioning are not directly comparable).

## How it works (brief)

```
+ Foreground (Blender UI) ----------------------------+
| panel.py      Asset Browser sidebar                 |
| operators.py  Build, Re-Index, Reveal, Toggle Card  |
| properties.py WindowManager.semsearch state         |
| search.py     query embedding, cosine, debounce     |
| index_runner  spawn workers, poll, merge, banner    |
| storage.py    sqlite + npy + shard quarantine       |
| preview_cache bpy.utils.previews lifecycle          |
+-----------------------------------------------------+
                       |
                       v
+ Workers (blender --background --factory-startup) ---+
| worker_main     batch loop, heartbeat status writes |
| worker_extract  per-asset metadata + preview pixels |
| worker_doc      synthetic document assembly         |
| worker_caption  vision model inference (optional)   |
| worker_embed    text model inference                |
+-----------------------------------------------------+
                       |
                       v
+ Sidecar (per library, at the library root) ---------+
| _semindex/manifest.json    mtimes, model id, paths  |
| _semindex/assets.sqlite    one row per asset        |
| _semindex/vectors.npy      float32, L2-normalised   |
| _semindex/previews/*.png   content-hashed thumbs    |
+-----------------------------------------------------+
```

Workers process one `.blend` at a time and one asset at a time within each
file, removing each data block after extraction. Vision and text models are
loaded only in worker processes. The foreground addon never loads them, so
opening the panel does not pay model load cost.

There is also a CLI inspector at `tools/inspect_index.py` for sanity-checking
an index without launching Blender. Run with `--help` for details.

## Building the extension zip

The published artifact is a single zip per supported platform, produced by
Blender's own extension build tool. From the repo root:

```
blender --command extension build
```

That writes a fat zip containing wheels for every platform listed in the
manifest. For smaller, platform-specific zips, use:

```
blender --command extension build --split-platforms
```

This emits one zip per platform (`*-macos-arm64.zip`, `*-windows-x64.zip`,
and so on), each containing only that platform's `onnxruntime` wheel. The
split form is the recommended distribution shape.

Before building, regenerate wheels if you have bumped the `onnxruntime`
version:

```
python3 tools/fetch_wheels.py
```

The `[build]` block in `blender_manifest.toml` excludes development files
(repo plan, PRD, `tools/`, `__pycache__/`, sidecar caches) from the produced
zip.

## Distribution

Three options, not mutually exclusive:

1. **GitHub Releases**: tag a version, attach the per-platform zips to a
   release. Users download and install via `Get Extensions > Install from
   Disk`. Lowest-friction for an unaffiliated repo.
2. **extensions.blender.org**: the official Blender extension platform. Free
   submission, but reviewers do check the code, license, and bundle size.
   The manifest already declares `SPDX:GPL-3.0-or-later` and a tagline,
   tags, permissions, and platforms. Submission instructions are at
   `https://docs.blender.org/manual/en/latest/advanced/extensions/getting_started.html`.
3. **Self-hosted**: place the zip behind any HTTP server. Users install via
   `Install from Disk` as above; there is no auto-update.

## License

GNU General Public License version 3 or later. See `LICENSE` for the full
text. The license choice is required by Blender's extension platform, which
mandates GPL-compatible licenses for add-ons that link against Blender's
Python API.

The bundled `onnxruntime` wheels are MIT-licensed and ship under their own
terms. The two ONNX models are downloaded on first run from the Xenova
mirror on Hugging Face and are not redistributed by this project.
