import os

import bpy
from bpy.types import Panel

from . import models, preferences, preview_cache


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
            self._draw_pre_index(layout, state)
        else:
            self._draw_post_index(layout, state)

    # ------------------------------------------------------------------ states

    def _draw_pre_index(self, layout, state):
        col = layout.column()
        col.label(text="Semantic Asset Search")
        col.separator()
        wrap = col.column(align=True)
        wrap.scale_y = 0.85
        wrap.label(text="Builds a searchable index of all assets")
        wrap.label(text="across your configured asset libraries.")
        col.separator()

        captioning_on = preferences.is_captioning_enabled()
        text_ok = models.is_model_present()
        vision_ok = (not captioning_on) or models.is_vision_model_present()

        if not text_ok:
            box = col.box()
            box.label(text="Search model not downloaded.", icon="ERROR")
            sub = box.column(align=True)
            sub.scale_y = 0.85
            sub.label(text=f"~{models.APPROX_TOTAL_MB} MB, one-time download.")
            if not bpy.app.online_access:
                sub.label(text="Enable Online Access in System prefs first.", icon="INFO")
            box.operator(
                "semsearch.download_model",
                icon="IMPORT",
                text="Download Search Model",
            )

        if captioning_on and not models.is_vision_model_present():
            vbox = col.box()
            vbox.label(text="Vision captioning model missing.", icon="ERROR")
            sub = vbox.column(align=True)
            sub.scale_y = 0.85
            sub.label(text=f"~{models.VISION_APPROX_TOTAL_MB} MB, one-time download.")
            sub.label(text="Captioning is enabled in Add-on preferences.")
            vbox.operator(
                "semsearch.download_vision_model",
                icon="IMPORT",
                text="Download Vision Model",
            )

        if text_ok and vision_ok:
            row = col.row()
            if captioning_on:
                row.label(text="Vision captioning ON", icon="OUTLINER_OB_LIGHT")
            col.operator(
                "semsearch.build_index", icon="VIEWZOOM", text="Build Search Index"
            )

        if state.last_run_summary:
            footer = col.column()
            footer.scale_y = 0.85
            footer.active = False
            footer.label(text=state.last_run_summary)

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
        # If onnxruntime/model is gone, don't pretend search works.
        if not models.is_model_present():
            warn = layout.box()
            warn.label(text="Embedding model missing.", icon="ERROR")
            warn.operator(
                "semsearch.download_model", icon="IMPORT", text="Download Search Model"
            )
            return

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

    # ----------------------------------------------------------------- card UI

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

        # Small thumbnail next to the name. Falls back to a placeholder icon
        # when the preview PNG isn't on disk (or the addon is reloading).
        icon_id = preview_cache.get_icon_id(result.library_root, result.preview_hash)

        title = header.column(align=True)
        title.scale_y = 0.9
        name_row = title.row(align=True)
        if icon_id:
            name_row.label(text="", icon_value=icon_id)
        name_row.label(text=result.name, icon="NONE" if icon_id else "ASSET_MANAGER")
        sub_row = title.row()
        sub_row.active = False
        blend_filename = os.path.basename(result.blend_path) if result.blend_path else ""
        score_str = f"  ({result.score:.2f})" if result.score else ""
        sub_row.label(text=f"{result.library_name} • {blend_filename}{score_str}")

        if result.is_expanded:
            body = box.column(align=True)
            body.separator()

            # Larger preview at the top of the expanded body.
            if icon_id:
                preview_row = body.row()
                preview_row.alignment = "CENTER"
                preview_row.template_icon(icon_value=icon_id, scale=6.0)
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
