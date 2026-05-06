"""Assemble the synthetic document used as input to the text embedding model.

Per PRD §7.2, fields are concatenated into a single string with empty fields
dropped. The output is capped at ~2000 characters so it fits inside the
embedding model's 512-token context window.
"""

from __future__ import annotations

from typing import Iterable, List

MAX_DOC_CHARS = 2000


def _join_nonempty(values: Iterable[str], sep: str = ", ") -> str:
    return sep.join(v for v in (str(x).strip() for x in values) if v)


def build_document(extracted: dict) -> str:
    """Build the synthetic document string from an extracted-fields dict.

    `extracted` keys (all optional except `name` and `asset_type`):
        name, asset_type, library_name, blend_filename,
        path_tokens (list[str]), catalog_path,
        description, tags (list[str]),
        modifiers (list[str]), texture_filenames (list[str]),
        node_types (list[str]), socket_names (list[str]),
        mesh_stats (str), visual_caption
    """
    lines: List[str] = []

    head_parts = [
        extracted.get("name", ""),
        extracted.get("asset_type", ""),
        extracted.get("library_name", ""),
        extracted.get("blend_filename", ""),
    ]
    head = ". ".join(p for p in (str(p).strip() for p in head_parts) if p)
    if head:
        lines.append(head + ".")

    path_tokens = extracted.get("path_tokens") or []
    if path_tokens:
        lines.append(f"Path: {_join_nonempty(path_tokens, sep=' / ')}.")

    catalog_path = extracted.get("catalog_path", "")
    if catalog_path:
        lines.append(f"Catalog: {catalog_path}.")

    description = extracted.get("description", "")
    if description:
        lines.append(f"Description: {description}.")

    tags = extracted.get("tags") or []
    if tags:
        lines.append(f"Tags: {_join_nonempty(tags)}.")

    modifiers = extracted.get("modifiers") or []
    if modifiers:
        lines.append(f"Modifiers: {_join_nonempty(modifiers)}.")

    node_types = extracted.get("node_types") or []
    if node_types:
        lines.append(f"Nodes: {_join_nonempty(node_types)}.")

    texture_filenames = extracted.get("texture_filenames") or []
    if texture_filenames:
        lines.append(f"Textures: {_join_nonempty(texture_filenames)}.")

    socket_names = extracted.get("socket_names") or []
    if socket_names:
        lines.append(f"Sockets: {_join_nonempty(socket_names)}.")

    mesh_stats = extracted.get("mesh_stats", "")
    if mesh_stats:
        lines.append(f"Mesh: {mesh_stats}.")

    visual_caption = extracted.get("visual_caption", "")
    if visual_caption:
        lines.append(f"Visual: {visual_caption}.")

    doc = "\n".join(lines).strip()
    if len(doc) > MAX_DOC_CHARS:
        doc = doc[:MAX_DOC_CHARS].rstrip()
    return doc
