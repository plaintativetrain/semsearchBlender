"""Addon preferences.

Surfaced under Edit → Preferences → Add-ons → Semsearch → expand the panel.

The vision-captioning toggle is the user-visible Phase 3 control. Defaulted
off because captioning roughly doubles the indexing time (PRD §12 risk #2)
and the model adds ~90 MB to the on-disk footprint. Power users opt in.
"""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty
from bpy.types import AddonPreferences

from . import models


# `__package__` resolves to the addon's installed identifier (e.g.
# `bl_ext.user_default.semsearch` for an extension install, or `semsearch`
# for a legacy add-on install). Either way, AddonPreferences must use it.
ADDON_PACKAGE = __package__ or "semsearch"


def get_prefs(context=None):
    """Return the addon's AddonPreferences instance, or None if the addon
    is somehow not registered yet."""
    ctx = context or bpy.context
    addons = ctx.preferences.addons
    entry = addons.get(ADDON_PACKAGE)
    if entry is None:
        return None
    return entry.preferences


def is_captioning_enabled() -> bool:
    """Convenience used outside of UI draw context (e.g. from
    `index_runner.start`). Safe to call when no preferences entry exists —
    returns False in that case."""
    prefs = get_prefs()
    if prefs is None:
        return False
    return bool(getattr(prefs, "enable_vision_captioning", False))


class SemsearchAddonPreferences(AddonPreferences):
    bl_idname = ADDON_PACKAGE

    enable_vision_captioning: BoolProperty(
        name="Vision Captioning",
        description=(
            "Run a vision model on every asset's preview during indexing and "
            "include the generated caption in the embedded document. Improves "
            "search recall for assets with no description / tags but roughly "
            "doubles indexing time and downloads ~90 MB of model files"
        ),
        default=False,
    )

    def draw(self, context):
        layout = self.layout

        # Indexing options
        box = layout.box()
        box.label(text="Indexing", icon="SETTINGS")
        box.prop(self, "enable_vision_captioning")

        sub = box.column(align=True)
        sub.scale_y = 0.9
        sub.active = False
        sub.label(text="Adds a Visual: caption to each asset's synthetic")
        sub.label(text="document so the embedding model has more signal.")

        # Vision model status
        vbox = layout.box()
        vbox.label(text="Vision Captioning Model", icon="OUTLINER_OB_LIGHT")
        if models.is_vision_model_present():
            row = vbox.row()
            row.label(text="Downloaded", icon="CHECKMARK")
        else:
            row = vbox.row()
            row.label(text="Not downloaded", icon="ERROR")

        info = vbox.column(align=True)
        info.scale_y = 0.85
        info.active = False
        info.label(text=f"~{models.VISION_APPROX_TOTAL_MB} MB, downloads on first use.")

        if not bpy.app.online_access:
            warn = vbox.column()
            warn.scale_y = 0.85
            warn.label(text="Enable Online Access in System prefs first.", icon="INFO")

        vbox.operator(
            "semsearch.download_vision_model",
            icon="IMPORT",
            text="Re-download Vision Model" if models.is_vision_model_present() else "Download Vision Model",
        )

        # Text embedding model status (always required)
        ebox = layout.box()
        ebox.label(text="Text Embedding Model", icon="FONT_DATA")
        if models.is_model_present():
            ebox.label(text="Downloaded", icon="CHECKMARK")
        else:
            ebox.label(text="Not downloaded", icon="ERROR")
            ebox.operator(
                "semsearch.download_model",
                icon="IMPORT",
                text="Download Text Model",
            )


classes = (SemsearchAddonPreferences,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
