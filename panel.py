import os

import bpy
from bpy.types import Panel

from . import index_runner, models, preferences, preview_cache

# Below this many pixels of region width, switch result cards to a fully
# vertical layout — horizontal rows wrap badly in narrow sidebars.
NARROW_WIDTH_PX = 250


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

        # Failure-recovery banner: shown across all states whenever the
        # last indexing run reported a partial or total worker failure.
        # The user sees what happened + a one-click Retry, instead of
        # having to mentally parse the summary line.
        if state.last_run_had_failures and not state.is_indexing:
            self._draw_failure_banner(layout, state)

        # Library-health banner: warn about libraries that have been moved
        # on disk, point at any newly-added libraries that haven't been
        # indexed yet, etc.
        if not state.is_indexing:
            self._draw_library_health_banner(layout)

        if state.is_indexing:
            self._draw_progress(layout, state)
        elif not state.index_built:
            self._draw_pre_index(layout, state)
        else:
            self._draw_post_index(layout, context, state)

    # ------------------------------------------------------------- banners

    def _draw_failure_banner(self, layout, state):
        box = layout.box()
        row = box.row()
        row.alert = True
        row.label(text="Last indexing run had failures", icon="ERROR")
        sub = box.column(align=True)
        sub.scale_y = 0.85
        sub.active = False
        # The summary already has the per-library detail (e.g. "User
        # Library: +0 -101 (workers [0,1] failed)" or "ALL N workers
        # failed"). Wrap-friendly: split on "; " so each library lands
        # on its own line.
        for chunk in (state.last_run_summary or "").split("; "):
            if chunk:
                sub.label(text=chunk)
        sub.label(text="See _semindex/shards/run_summary.json for diag.")
        box.operator("semsearch.reindex", icon="FILE_REFRESH", text="Retry indexing")

    def _draw_library_health_banner(self, layout):
        try:
            issues = [h for h in index_runner.library_health() if h["status"] != "ok"]
        except Exception:
            issues = []
        if not issues:
            return
        # Don't show "unindexed" warnings before the very first build —
        # the pre-index UI is already on screen and would just be noise.
        # Once any index exists, surface unindexed libraries as something
        # actionable.
        any_indexed = any(h["status"] == "ok" for h in index_runner.library_health())
        visible = [h for h in issues if h["status"] != "unindexed" or any_indexed]
        if not visible:
            return
        box = layout.box()
        head = box.row()
        head.label(text="Library status", icon="INFO")
        info = box.column(align=True)
        info.scale_y = 0.85
        for entry in visible:
            icon = {
                "missing": "ERROR",
                "moved": "FILE_REFRESH",
                "unindexed": "QUESTION",
            }.get(entry["status"], "INFO")
            info.label(text=entry["message"], icon=icon)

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

    def _draw_post_index(self, layout, context, state):
        # If onnxruntime/model is gone, don't pretend search works.
        if not models.is_model_present():
            warn = layout.box()
            warn.label(text="Embedding model missing.", icon="ERROR")
            warn.operator(
                "semsearch.download_model", icon="IMPORT", text="Download Search Model"
            )
            return

        layout.prop(state, "query", text="", icon="VIEWZOOM")

        narrow = self._is_narrow(context)

        if not state.query.strip():
            # Onboarding hint: clarify that this is meaning-based search,
            # not the substring filter the Asset Browser already has.
            # Mounted at idle to set expectations the first time the user
            # focuses the field.
            hint = layout.column(align=True)
            hint.scale_y = 0.85
            hint.active = False
            hint.label(text="Searches by meaning, not name.")
            hint.label(text="Try: 'rusty metal', 'low-poly stone wall'.")
        elif len(state.results) == 0:
            empty = layout.column()
            empty.scale_y = 0.85
            empty.label(text="No matches.")
        else:
            for index, result in enumerate(state.results):
                self._draw_card(layout, index, result, narrow=narrow)

        layout.separator()
        layout.operator("semsearch.reindex", icon="FILE_REFRESH", text="Re-Index")

    @staticmethod
    def _is_narrow(context) -> bool:
        region = getattr(context, "region", None)
        if region is None:
            return False
        try:
            return region.width < NARROW_WIDTH_PX
        except AttributeError:
            return False

    # ----------------------------------------------------------------- card UI

    def _draw_card(self, layout, index, result, *, narrow: bool = False):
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
        # In narrow sidebars (<250px) we drop the inline thumbnail in the
        # header — the asset-manager icon plus a wrapping name reads
        # better than three columns squashed together. The expanded body
        # still shows a large preview, so no information is lost.
        if icon_id and not narrow:
            name_row.label(text="", icon_value=icon_id)
        name_row.label(text=result.name, icon="NONE" if icon_id and not narrow else "ASSET_MANAGER")
        sub_row = title.row()
        sub_row.active = False
        blend_filename = os.path.basename(result.blend_path) if result.blend_path else ""
        score_str = f"  ({result.score:.2f})" if result.score else ""
        # Narrow layout: stack library and filename on separate lines so
        # neither gets ellipsised into uselessness.
        if narrow:
            sub_row.label(text=f"{result.library_name}{score_str}")
            if blend_filename:
                fn_row = title.row()
                fn_row.active = False
                fn_row.label(text=blend_filename)
        else:
            sub_row.label(text=f"{result.library_name} • {blend_filename}{score_str}")

        if result.is_expanded:
            body = box.column(align=True)
            body.separator()

            # Larger preview at the top of the expanded body. Shrink in
            # narrow sidebars so it doesn't overflow the column width.
            if icon_id:
                preview_row = body.row()
                preview_row.alignment = "CENTER"
                preview_row.template_icon(
                    icon_value=icon_id, scale=4.0 if narrow else 6.0
                )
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
