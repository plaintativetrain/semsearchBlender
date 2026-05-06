import os

import bpy
from bpy.props import IntProperty
from bpy.types import Operator

from . import index_runner, storage


def _is_asset_browser(context) -> bool:
    space = getattr(context, "space_data", None)
    if not space or space.type != "FILE_BROWSER":
        return False
    return getattr(space, "browse_mode", None) == "ASSETS"


def _redraw_panels(context):
    if context.area:
        context.area.tag_redraw()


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
    state.last_run_summary = run.summary or ""


class SEMSEARCH_OT_build_index(Operator):
    bl_idname = "semsearch.build_index"
    bl_label = "Build Search Index"
    bl_description = "Scan all configured asset libraries and build the search index"

    def invoke(self, context, event):
        state = context.window_manager.semsearch
        if state.is_indexing:
            return {"CANCELLED"}

        state.results.clear()
        state.is_indexing = True
        state.index_built = False
        state.progress_current = 0
        state.progress_total = 0
        state.last_run_summary = ""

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
    SEMSEARCH_OT_toggle_card,
    SEMSEARCH_OT_reveal,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
