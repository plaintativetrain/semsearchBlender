import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from . import index_runner


def _on_query_update(self, context):
    results_data = index_runner.search_substring(self.query, limit=20)
    self.results.clear()
    for entry in results_data:
        item = self.results.add()
        item.name = entry["name"]
        item.library_name = entry["library_name"]
        item.blend_path = entry["blend_path"]
        item.asset_type = entry["asset_type"]
        item.description = entry.get("description", "")
        item.tags = entry.get("tags", "")
        item.catalog_path = entry.get("catalog_path", "")
        item.preview_hash = entry.get("preview_hash", "")
        item.is_expanded = False


class SemsearchResultItem(PropertyGroup):
    name: StringProperty()
    library_name: StringProperty()
    blend_path: StringProperty()
    asset_type: StringProperty()
    description: StringProperty()
    tags: StringProperty()
    catalog_path: StringProperty()
    preview_hash: StringProperty()
    is_expanded: BoolProperty(default=False)


class SemsearchState(PropertyGroup):
    index_built: BoolProperty(default=False)
    is_indexing: BoolProperty(default=False)
    progress_current: IntProperty(default=0)
    progress_total: IntProperty(default=0)
    last_run_summary: StringProperty(default="")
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


def unregister():
    del bpy.types.WindowManager.semsearch
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
