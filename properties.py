import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from . import search


def _on_query_update(self, context):
    # Phase 2: the actual search runs after a 200 ms debounce so that fast
    # typists don't trigger one ONNX inference per keystroke. The debounced
    # callback writes results back via `_apply_search_results` below.
    search.schedule_query(self.query)


def _apply_search_results(results):
    """Wired into `search.set_results_writer` at register time. Called from
    the debounce timer's fire callback (no operator context, so we're
    restricted to mutating window-manager properties)."""
    wm = bpy.context.window_manager
    if wm is None or not hasattr(wm, "semsearch"):
        return
    state = wm.semsearch
    state.results.clear()
    for entry in results:
        item = state.results.add()
        item.name = entry["name"]
        item.library_name = entry["library_name"]
        item.library_root = entry.get("library_root", "")
        item.blend_path = entry["blend_path"]
        item.asset_type = entry["asset_type"]
        item.description = entry.get("description", "")
        item.tags = entry.get("tags", "")
        item.catalog_path = entry.get("catalog_path", "")
        item.preview_hash = entry.get("preview_hash", "")
        item.score = float(entry.get("score", 0.0))
        item.is_expanded = False


class SemsearchResultItem(PropertyGroup):
    name: StringProperty()
    library_name: StringProperty()
    library_root: StringProperty()
    blend_path: StringProperty()
    asset_type: StringProperty()
    description: StringProperty()
    tags: StringProperty()
    catalog_path: StringProperty()
    preview_hash: StringProperty()
    score: bpy.props.FloatProperty(default=0.0)
    is_expanded: BoolProperty(default=False)


class SemsearchState(PropertyGroup):
    index_built: BoolProperty(default=False)
    is_indexing: BoolProperty(default=False)
    progress_current: IntProperty(default=0)
    progress_total: IntProperty(default=0)
    last_run_summary: StringProperty(default="")
    # Phase 4: panel uses this to decide whether to render a "Retry"
    # affordance after a partially- or fully-failed indexing run. Set by
    # `operators._on_run_complete` based on the merge-stage summary.
    last_run_had_failures: BoolProperty(default=False)
    query: StringProperty(
        name="Search",
        description="Type a query to search indexed assets",
        default="",
        update=_on_query_update,
    )
    results: CollectionProperty(type=SemsearchResultItem)


classes = (SemsearchResultItem, SemsearchState)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.semsearch = bpy.props.PointerProperty(type=SemsearchState)
    search.set_results_writer(_apply_search_results)


def unregister():
    search.cancel_pending()
    search.set_results_writer(None)
    del bpy.types.WindowManager.semsearch
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
