import os
import threading

import bpy
from bpy.props import IntProperty
from bpy.types import Operator

from . import index_runner, models, preferences, storage


def _is_asset_browser(context) -> bool:
    space = getattr(context, "space_data", None)
    if not space or space.type != "FILE_BROWSER":
        return False
    return getattr(space, "browse_mode", None) == "ASSETS"


def _redraw_panels(context):
    if context.area:
        context.area.tag_redraw()


def _redraw_all_browsers():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "FILE_BROWSER":
                area.tag_redraw()


def _any_index_present() -> bool:
    for lib in bpy.context.preferences.filepaths.asset_libraries:
        root = bpy.path.abspath(lib.path) if lib.path else ""
        if root and os.path.isfile(storage.assets_path(root)):
            return True
    return False


def _on_run_complete(run):
    """Module-level callback. Called from the index_runner timer with no
    operator context — restricted to mutating WindowManager state and tagging
    redraws."""
    wm = bpy.context.window_manager
    if wm is None:
        return
    state = wm.semsearch
    state.is_indexing = False
    state.index_built = _any_index_present()
    summary = run.summary or ""
    state.last_run_summary = summary
    # Detect partial / total worker failure from the merge summary (see
    # `index_runner._merge_and_finalize`). The panel uses this to surface
    # a Retry affordance.
    lower = summary.lower()
    state.last_run_had_failures = (
        "failed" in lower or "all" in lower and "workers" in lower
    )


# ---------------------------------------------------------------------------
# Build / Re-Index
# ---------------------------------------------------------------------------


class SEMSEARCH_OT_build_index(Operator):
    bl_idname = "semsearch.build_index"
    bl_label = "Build Search Index"
    bl_description = "Scan all configured asset libraries and build the search index"

    def invoke(self, context, event):
        state = context.window_manager.semsearch

        # Phase 2 prerequisite: the embedding model must be on disk before
        # workers can run. If it isn't, ask the user to download it first.
        if not models.is_model_present():
            self.report(
                {"ERROR"},
                "Embedding model not downloaded. Click 'Download Search Model' first.",
            )
            return {"CANCELLED"}

        # Phase 3 prerequisite: when vision captioning is toggled on, workers
        # also need the vision model files on disk before they spawn.
        captioning_on = preferences.is_captioning_enabled()
        if captioning_on and not models.is_vision_model_present():
            self.report(
                {"ERROR"},
                "Vision captioning is enabled but the captioning model is not "
                "downloaded. Click 'Download Vision Model' in the Add-on "
                "preferences (or disable captioning).",
            )
            return {"CANCELLED"}

        # Sanity-check: also need onnxruntime importable in the foreground
        # (workers will fail the same way; better to fail fast).
        try:
            models.get_text_session()
        except models.OnnxRuntimeMissing as exc:
            self.report({"ERROR"}, str(exc).splitlines()[0])
            return {"CANCELLED"}
        except models.ModelMissing as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Could not load embedding model: {exc}")
            return {"CANCELLED"}

        if state.is_indexing:
            return {"CANCELLED"}

        state.results.clear()
        state.is_indexing = True
        state.index_built = False
        state.progress_current = 0
        state.progress_total = 0
        state.last_run_summary = ""
        state.last_run_had_failures = False

        run = index_runner.start(on_complete=_on_run_complete)
        if run is None:
            state.is_indexing = False
            self.report({"WARNING"}, "Indexing already in progress")
            return {"CANCELLED"}

        if run.finished:
            # Nothing to do — manifests already up to date.
            state.is_indexing = False
            state.index_built = _any_index_present()
            state.last_run_summary = run.summary or "no changes"

        _redraw_panels(context)
        return {"FINISHED"}


class SEMSEARCH_OT_cancel_index(Operator):
    bl_idname = "semsearch.cancel_index"
    bl_label = "Cancel"
    bl_description = "Cancel the running index build"

    def execute(self, context):
        index_runner.cancel()
        _redraw_panels(context)
        return {"FINISHED"}


class SEMSEARCH_OT_reindex(Operator):
    bl_idname = "semsearch.reindex"
    bl_label = "Re-Index"
    bl_description = "Rescan changed files and update the search index"

    def invoke(self, context, event):
        state = context.window_manager.semsearch
        state.query = ""
        state.results.clear()
        return bpy.ops.semsearch.build_index("INVOKE_DEFAULT")


class SEMSEARCH_OT_progress_tick(Operator):
    """No-op — kept as an internal handle if the panel needs to invoke a
    redraw via an operator path. The real progress polling lives in
    index_runner._tick (a bpy.app.timers callback)."""

    bl_idname = "semsearch.progress_tick"
    bl_label = "Progress Tick"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        done, total = index_runner.total_progress()
        state = context.window_manager.semsearch
        state.progress_current = done
        state.progress_total = total
        _redraw_panels(context)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Model download (shared driver used by both text + vision download ops)
# ---------------------------------------------------------------------------


# Per-job download state. Each running op has its own slot keyed by op id;
# this avoids the embedding-model and vision-model downloads stomping on
# each other's progress dicts if they ever fire simultaneously.
_DL_JOBS: dict = {}


def _new_job():
    return {
        "thread": None,
        "done": False,
        "error": "",
        "cancelled": False,
        "progress": {
            "file_index": 0,
            "file_count": 0,
            "file_name": "",
            "bytes_done": 0,
            "bytes_total": 0,
        },
    }


def _dl_run(job: dict, fn):
    """Background-thread entry point. `fn` is a callable accepting a
    `progress_cb` keyword arg — i.e. `models.download_all` or
    `models.download_vision_all`."""
    progress = job["progress"]

    def progress_cb(p):
        progress.update(
            {
                "file_index": p.file_index,
                "file_count": p.file_count,
                "file_name": p.file_name,
                "bytes_done": p.bytes_done,
                "bytes_total": p.bytes_total,
            }
        )
        return job["cancelled"]

    try:
        fn(progress_cb=progress_cb)
    except models.DownloadCancelled:
        job["error"] = "cancelled"
    except Exception as exc:  # noqa: BLE001
        job["error"] = str(exc)
    finally:
        job["done"] = True


class _DownloadOpBase(Operator):
    """Shared modal-download skeleton. Subclasses set:
        bl_idname / bl_label / bl_description
        approx_mb (int)         — size shown in the progress label
        already_present (callable() -> bool)
        download_fn (callable(*, progress_cb=...) -> None)
        on_success (callable() -> None)  — e.g. reset_session()
        summary_prefix (str)    — text shown next to the percent
    """

    _timer = None

    def _job_key(self) -> str:
        return self.bl_idname

    def invoke(self, context, event):
        if not bpy.app.online_access:
            self.report(
                {"ERROR"},
                "Internet access is disabled in Blender preferences. "
                "Enable 'Online Access' in System preferences first.",
            )
            return {"CANCELLED"}

        if self.already_present():
            self.report({"INFO"}, "Already downloaded.")
            return {"FINISHED"}

        existing = _DL_JOBS.get(self._job_key())
        if existing and existing["thread"] and existing["thread"].is_alive():
            self.report({"INFO"}, "Download already in progress.")
            return {"CANCELLED"}

        job = _new_job()
        _DL_JOBS[self._job_key()] = job

        state = context.window_manager.semsearch
        state.last_run_summary = f"{self.summary_prefix}…"

        job["thread"] = threading.Thread(
            target=_dl_run,
            args=(job, self.download_fn),
            daemon=True,
        )
        job["thread"].start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        job = _DL_JOBS.get(self._job_key())
        if job is None:
            return {"CANCELLED"}

        if event.type == "ESC":
            job["cancelled"] = True

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        state = context.window_manager.semsearch
        prog = job["progress"]
        if prog["bytes_total"] > 0:
            pct = 100.0 * prog["bytes_done"] / prog["bytes_total"]
            state.last_run_summary = (
                f"{self.summary_prefix} {prog['file_name']} "
                f"({prog['file_index'] + 1}/{max(1, prog['file_count'])}): "
                f"{pct:.0f}%"
            )
        else:
            state.last_run_summary = f"{self.summary_prefix}…"
        _redraw_all_browsers()

        if job["done"]:
            wm = context.window_manager
            if self._timer is not None:
                wm.event_timer_remove(self._timer)
                self._timer = None

            if job["error"]:
                state.last_run_summary = f"Download failed: {job['error']}"
                self.report({"ERROR"}, f"Download failed: {job['error']}")
                _redraw_all_browsers()
                return {"CANCELLED"}

            try:
                self.on_success()
            except Exception:
                pass
            state.last_run_summary = "Download complete."
            _redraw_all_browsers()
            return {"FINISHED"}

        return {"RUNNING_MODAL"}


class SEMSEARCH_OT_download_model(_DownloadOpBase):
    bl_idname = "semsearch.download_model"
    bl_label = "Download Search Model"
    bl_description = (
        "Download the text-embedding model used for semantic search "
        f"(~{models.APPROX_TOTAL_MB} MB, one-time)"
    )

    summary_prefix = "Downloading text model"

    def already_present(self):
        return models.is_model_present()

    def download_fn(self, *, progress_cb=None):
        models.download_all(progress_cb=progress_cb)

    def on_success(self):
        models.reset_session()


class SEMSEARCH_OT_download_vision_model(_DownloadOpBase):
    bl_idname = "semsearch.download_vision_model"
    bl_label = "Download Vision Model"
    bl_description = (
        "Download the vision-captioning model used to enrich indexed assets "
        f"with auto-generated captions (~{models.VISION_APPROX_TOTAL_MB} MB, one-time)"
    )

    summary_prefix = "Downloading vision model"

    def already_present(self):
        return models.is_vision_model_present()

    def download_fn(self, *, progress_cb=None):
        models.download_vision_all(progress_cb=progress_cb)

    def on_success(self):
        models.reset_vision_sessions()


# ---------------------------------------------------------------------------
# Result-card interactions
# ---------------------------------------------------------------------------


class SEMSEARCH_OT_toggle_card(Operator):
    bl_idname = "semsearch.toggle_card"
    bl_label = "Toggle Result Card"
    bl_options = {"INTERNAL"}

    result_index: IntProperty(default=-1)

    def execute(self, context):
        state = context.window_manager.semsearch
        if self.result_index < 0 or self.result_index >= len(state.results):
            return {"CANCELLED"}
        target = state.results[self.result_index]
        was_expanded = target.is_expanded
        for item in state.results:
            item.is_expanded = False
        target.is_expanded = not was_expanded
        _redraw_panels(context)
        return {"FINISHED"}


class SEMSEARCH_OT_reveal(Operator):
    bl_idname = "semsearch.reveal"
    bl_label = "Reveal in Asset Browser"
    bl_description = "Switch the Asset Browser to this asset's library and filter to its name"

    result_index: IntProperty(default=-1)

    @classmethod
    def poll(cls, context):
        return _is_asset_browser(context)

    def execute(self, context):
        state = context.window_manager.semsearch
        if self.result_index < 0 or self.result_index >= len(state.results):
            return {"CANCELLED"}
        result = state.results[self.result_index]

        params = context.space_data.params
        target_name = result.library_name

        applied = False
        for attr in ("asset_library_reference", "asset_library_ref"):
            if hasattr(params, attr):
                try:
                    setattr(params, attr, target_name)
                    applied = True
                    break
                except (TypeError, AttributeError) as exc:
                    self.report({"WARNING"}, f"Could not set library: {exc}")

        if not applied:
            self.report(
                {"WARNING"},
                f"Asset library '{target_name}' not selectable in this Asset Browser",
            )

        try:
            params.filter_search = result.name
        except (TypeError, AttributeError) as exc:
            self.report({"WARNING"}, f"Could not set filter: {exc}")

        _redraw_panels(context)
        return {"FINISHED"}


classes = (
    SEMSEARCH_OT_build_index,
    SEMSEARCH_OT_cancel_index,
    SEMSEARCH_OT_reindex,
    SEMSEARCH_OT_progress_tick,
    SEMSEARCH_OT_download_model,
    SEMSEARCH_OT_download_vision_model,
    SEMSEARCH_OT_toggle_card,
    SEMSEARCH_OT_reveal,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
