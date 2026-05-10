#!/usr/bin/env python3
"""Download `onnxruntime` wheels for every Blender-supported platform and
regenerate the `wheels = [...]` block in `blender_manifest.toml`.

Run once per development setup (and again when bumping the pinned version):

    python3 tools/fetch_wheels.py

Why this exists
---------------
Blender 4.2+ extensions can declare third-party Python wheels in the
manifest; Blender then vendors them into the addon's private site-packages
at install time. End users never run `pip` themselves — they install the
extension zip the normal way and `import onnxruntime` Just Works.

To produce a release zip per platform after running this script:

    blender --command extension build --split-platforms

That writes one zip per platform, each containing only its own wheel —
without `--split-platforms` every user would download every platform's
binary, ~4× the download size.

For local development (the addon is symlinked into Blender's extensions
folder), reloading the addon after this script runs is enough — Blender
processes `wheels = [...]` at addon-enable time regardless of how the addon
got there.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Blender 4.2-4.5 ships Python 3.11. Bump this when targeting newer Blender.
PYTHON_VERSION = "3.11"

# Platform tuples: (Blender platform id, pip --platform tag).
#
# `onnxruntime` for macOS ships as a `universal2` wheel — a single fat binary
# containing both arm64 and x86_64 code. Pip resolves either macOS arch tag
# to the same file, and Blender matches `universal2` wheels to both
# `macos-arm64` and `macos-x64` platforms. So we only need ONE pip download
# call for macOS even though the manifest declares both Blender platforms.
#
# `onnxruntime` does not ship `windows-arm64` or `linux-arm64` wheels on
# PyPI, so those Blender platforms are intentionally excluded.
PLATFORMS = [
    ("macos-arm64", "macosx_11_0_arm64"),  # universal2 also covers macos-x64
    ("linux-x64", "manylinux_2_28_x86_64"),
    ("windows-x64", "win_amd64"),
]

# Blender platforms declared in the manifest. The macOS universal2 wheel
# covers both macos-arm64 and macos-x64.
MANIFEST_PLATFORMS = [
    "macos-arm64",
    "macos-x64",
    "linux-x64",
    "windows-x64",
]

PACKAGE = "onnxruntime"

REPO_ROOT = Path(__file__).resolve().parent.parent
WHEELS_DIR = REPO_ROOT / "wheels"
MANIFEST = REPO_ROOT / "blender_manifest.toml"

WHEELS_BEGIN = "# semsearch:wheels-begin"
WHEELS_END = "# semsearch:wheels-end"


def _run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.check_call(cmd)


def fetch_wheels() -> list[str]:
    WHEELS_DIR.mkdir(exist_ok=True)
    # Drop any wheels older than this run so the manifest list reflects
    # exactly what's on disk.
    for old in WHEELS_DIR.glob("onnxruntime-*.whl"):
        old.unlink()

    for blender_plat, pip_plat in PLATFORMS:
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                PACKAGE,
                "--no-deps",
                "--only-binary=:all:",
                f"--python-version={PYTHON_VERSION}",
                f"--platform={pip_plat}",
                "--dest",
                str(WHEELS_DIR),
            ]
        )

    return sorted(p.name for p in WHEELS_DIR.glob("onnxruntime-*.whl"))


def _wheel_paths_for_platform(wheels: list[str], pip_plat: str) -> list[str]:
    return [f"./wheels/{w}" for w in wheels if pip_plat in w]


def update_manifest(wheels: list[str]) -> None:
    text = MANIFEST.read_text()

    quoted = ",\n".join(f'    "./wheels/{w}"' for w in wheels)
    block = (
        f"{WHEELS_BEGIN}\n"
        f"platforms = [\n"
        + ",\n".join(f'    "{p}"' for p in MANIFEST_PLATFORMS)
        + "\n]\n\n"
        f"wheels = [\n{quoted}\n]\n"
        f"{WHEELS_END}"
    )

    if WHEELS_BEGIN in text and WHEELS_END in text:
        # Replace existing block.
        pattern = re.compile(
            re.escape(WHEELS_BEGIN) + ".*?" + re.escape(WHEELS_END),
            flags=re.DOTALL,
        )
        new_text = pattern.sub(block, text)
    else:
        # Append at end.
        new_text = text.rstrip() + "\n\n" + block + "\n"

    MANIFEST.write_text(new_text)
    print(f"\nUpdated {MANIFEST.relative_to(REPO_ROOT)} with {len(wheels)} wheel(s).")


def main() -> int:
    wheels = fetch_wheels()
    if not wheels:
        print("No wheels were downloaded — check pip / network.")
        return 1
    print(f"\nDownloaded {len(wheels)} wheel(s):")
    for w in wheels:
        size_mb = (WHEELS_DIR / w).stat().st_size / (1024 * 1024)
        print(f"  {w}  ({size_mb:.1f} MB)")

    update_manifest(wheels)
    print(
        "\nDone. In Blender, reload the addon or restart Blender — "
        "onnxruntime will be auto-vendored on enable.\n"
        "To produce per-platform release zips:\n"
        "    blender --command extension build --split-platforms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
