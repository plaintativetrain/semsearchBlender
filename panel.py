import os

import bpy
from bpy.types import Panel


class ASSETBROWSER_PT_semsearch(Panel):
    bl_space_type = "FILE_BROWSER"
    bl_region_type = "TOOL_PROPS"
    bl_category = "Asset Search"
    bl_label = "Semantic Search"

    @classmethod
    def poll(cls, context):
        space = context.space_data
        if not space or space.type != "FILE_BROWSER":
            return False
        return getattr(space, "browse_mode", None) == "ASSETS"

    def draw(self, context):
        state = context.window_manager.semsearch
        layout = self.layout

        if state.is_indexing:
            self._draw_progress(layout, state)
        elif not state.index_built:
            self._draw_pre_index(layout)
        else:
            self._draw_post_index(layout, state)

    def _draw_pre_index(self, layout):
        col = layout.column()
        col.label(text="Semantic Asset Search")
        col.separator()
        wrap = col.column(align=True)
        wrap.scale_y = 0.85
        wrap.label(text="Builds a searchable index of all assets")
        wrap.label(text="across your configured asset libraries.")
        col.separator()
        col.operator("semsearch.build_index", icon="VIEWZOOM", text="Build Search Index")

    def _draw_progress(self, layout, state):
        col = layout.column(align=True)
        total = state.progress_total or 0
        done = state.progress_current or 0
        if total > 0:
            col.label(text=f"Indexing {done} of {total} .blend files…")
            factor = done / total if total else 0.0
            if hasattr(col, "progress"):
                col.progress(factor=factor, type="BAR")
        else:
            col.label(text="Scanning libraries…")
        col.separator()
        col.operator("semsearch.cancel_index", icon="CANCEL", text="Cancel")

    def _draw_post_index(self, layout, state):
        layout.prop(state, "query", text="", icon="VIEWZOOM")

        if not state.query.strip():
            hint = layout.column()
            hint.scale_y = 0.85
            hint.label(text="Type to search indexed assets.")
        elif len(state.results) == 0:
            empty = layout.column()
            empty.scale_y = 0.85
            empty.label(text="No matches.")
        else:
            for index, result in enumerate(state.results):
                self._draw_card(layout, index, result)

        layout.separator()
        layout.operator("semsearch.reindex", icon="FILE_REFRESH", text="Re-Index")

    def _draw_card(self, layout, index, result):
        box = layout.box()

        header = box.row(align=True)
        toggle = header.operator(
            "semsearch.toggle_card",
            text="",
            icon="DOWNARROW_HLT" if result.is_expanded else "RIGHTARROW",
            emboss=False,
        )
        toggle.result_index = index

        title = header.column(align=True)
        title.scale_y = 0.9
        name_row = title.row()
        name_row.label(text=result.name, icon="ASSET_MANAGER")
        sub_row = title.row()
        sub_row.active = False
        blend_filename = os.path.basename(result.blend_path) if result.blend_path else ""
        sub_row.label(text=f"{result.library_name} • {blend_filename}")

        if result.is_expanded:
            body = box.column(align=True)
            body.separator()
            if result.description:
                body.label(text="Description:")
                desc = body.column(align=True)
                desc.scale_y = 0.85
                desc.label(text=result.description)
            else:
                muted = body.row()
                muted.active = False
                muted.label(text="No description")

            if result.tags:
                body.label(text=f"Tags: {result.tags}")
            if result.catalog_path:
                body.label(text=f"Catalog: {result.catalog_path}")
            if result.asset_type:
                body.label(text=f"Type: {result.asset_type}")

            body.separator()
            reveal = body.operator(
                "semsearch.reveal",
                icon="ZOOM_SELECTED",
                text="Reveal in Asset Browser",
            )
            reveal.result_index = index


classes = (ASSETBROWSER_PT_semsearch,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
