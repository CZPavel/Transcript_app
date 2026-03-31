from __future__ import annotations

from pathlib import Path


PORTABLE_RELEASE_VERSION = "V02"
PORTABLE_DIST_DIR_NAME = f"TranscriptGpuApp_{PORTABLE_RELEASE_VERSION}"
PORTABLE_EXE_NAME = "TranscriptGpuApp.exe"

ICON_SOURCE_RELATIVE_PATH = Path("assets") / "source" / "transcript_app_icon_source.png"
ICON_OUTPUT_RELATIVE_PATH = Path("assets") / "app_icon_v02.ico"

RELEASE_NOTES_SOURCE_RELATIVE_PATH = Path("docs") / "releases" / f"{PORTABLE_RELEASE_VERSION}.md"
RELEASE_NOTES_BUNDLE_NAME = f"RELEASE_NOTES_{PORTABLE_RELEASE_VERSION}.md"
