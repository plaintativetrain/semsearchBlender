"""Parse `blender_assets.cats.txt` files at the root of asset libraries.

File format (Blender 4.x):

    # comment lines start with '#'
    VERSION 1

    {uuid}:{catalog/path/with/slashes}:{simple_name}
    ...
"""

from __future__ import annotations

import os
from typing import Dict


def load_catalogs(library_root: str) -> Dict[str, str]:
    """Return a mapping of catalog UUID -> "category/path" for the given library."""
    cats_file = os.path.join(library_root, "blender_assets.cats.txt")
    if not os.path.isfile(cats_file):
        return {}

    mapping: Dict[str, str] = {}
    try:
        with open(cats_file, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("VERSION"):
                    continue
                parts = line.split(":", 2)
                if len(parts) < 2:
                    continue
                uuid_str = parts[0].strip()
                catalog_path = parts[1].strip()
                if uuid_str and catalog_path:
                    mapping[uuid_str] = catalog_path
    except OSError:
        return {}

    return mapping
