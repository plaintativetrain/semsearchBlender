import bpy
from bpy.props import IntProperty
from bpy.types import Operator

from . import stub_index


def _is_asset_browser(context) -> bool:
    space = getattr(context, "space_data", None)
    if not space or space.type != "FILE_BROWSER":
        return False
    return getattr(space, "browse_mode", None) == "ASSETS"


def _redraw_panels(context):
    if context.area:
        context.area.tag_redraw()


class SEMSEARCH_OT_build_index(Operator):
    bl_idname = "semsearch.build_index"
    bl_label = "Build Search Index"
    bl_description = "Scan all configured asset libraries and build the search index"

    _timer = None
    _generator = None

    def invoke(self, context, event):
        state = context.window_manager.semsearch
        if state.is_indexing:
            return {"CANCELLED"}

        stub_index.clear()
        state.results.clear()
        state.index_built = False
        state.is_indexing = True
        state.progress_current = 0
        state.progress_total = 0

        self._generator = stub_index.scan_libraries()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        _redraw_panels(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        state = context.window_manager.semsearch

        if event.type == "ESC":
            return self._finish(context, cancelled=True)

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        try:
            done, total = next(self._generator)
            state.progress_current = done
            state.progress_total = total
            _redraw_panels(context)
            return {"RUNNING_MODAL"}
        except StopIteration:
            return self._finish(context, cancelled=False)

    def _finish(self, context, cancelled: bool):
        state = context.window_manager.semsearch
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        self._generator = None
        state.is_indexing = False
        if cancelled:
            stub_index.clear()
            state.index_built = False
        else:
            state.index_built = True
        _redraw_panels(context)
        return {"CANCELLED"} if cancelled else {"FINISHED"}


class SEMSEARCH_OT_cancel_index(Operator):
    bl_idname = "semsearch.cancel_index"
    bl_label = "Cancel"
    bl_description = "Cancel the running index build"

    def execute(self, context):
        state = context.window_manager.semsearch
        state.is_indexing = False
        stub_index.clear()
        state.index_built = False
        _redraw_panels(context)
        return {"FINISHED"}


class SEMSEARCH_OT_reindex(Operator):
    bl_idname = "semsearch.reindex"
    bl_label = "Re-Index"
    bl_description = "Rebuild the search index from scratch"

    def invoke(self, context, event):
        state = context.window_manager.semsearch
        state.query = ""
        state.results.clear()
        state.index_built = False
        return bpy.ops.semsearch.build_index("INVOKE_DEFAULT")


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
    SEMSEARCH_OT_toggle_card,
    SEMSEARCH_OT_reveal,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
