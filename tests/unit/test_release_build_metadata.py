from __future__ import annotations

from pathlib import Path

from app.transcribe.release_info import (
    ICON_OUTPUT_RELATIVE_PATH,
    ICON_SOURCE_RELATIVE_PATH,
    PORTABLE_DIST_DIR_NAME,
    PORTABLE_EXE_NAME,
    PORTABLE_RELEASE_VERSION,
    RELEASE_NOTES_BUNDLE_NAME,
)


def test_release_metadata_matches_v03_packaging() -> None:
    assert PORTABLE_RELEASE_VERSION == "V03"
    assert PORTABLE_DIST_DIR_NAME == "TranscriptGpuApp_V03"
    assert PORTABLE_EXE_NAME == "TranscriptGpuApp.exe"
    assert ICON_SOURCE_RELATIVE_PATH.as_posix().endswith("assets/source/transcript_app_icon_source.png")
    assert ICON_OUTPUT_RELATIVE_PATH.as_posix().endswith("assets/app_icon_v02.ico")
    assert RELEASE_NOTES_BUNDLE_NAME == "RELEASE_NOTES_V03.md"


def test_spec_references_v02_icon_asset_and_df_runtime() -> None:
    root = Path(__file__).resolve().parents[2]
    spec_text = (root / "transcribe_app.spec").read_text(encoding="utf-8")
    assert 'root / "assets" / "app_icon_v02.ico"' in spec_text
    assert "icon=str(icon_path)" in spec_text
    assert 'collect_data_files("faster_whisper"' in spec_text
    assert 'assets/*' in spec_text
    assert 'collect_submodules("df")' in spec_text
    assert 'collect_installed_package_tree("df", "df")' in spec_text
    assert '"df.deepfilternet3"' in spec_text
    assert 'models/deepfilternet/DeepFilterNet3' in spec_text


def test_build_script_targets_versioned_dist_folder() -> None:
    root = Path(__file__).resolve().parents[2]
    script_text = (root / "scripts" / "build_transcribe_app.ps1").read_text(encoding="utf-8")
    assert "TranscriptGpuApp_V03" in script_text
    assert "RELEASE_NOTES_V03.md" in script_text
    assert "generate_app_icon.py" in script_text
    assert "portable-manifest.txt" in script_text
    assert "fetch_deepfilternet_model.py" in script_text
    assert "download.pytorch.org/whl/cu128" in script_text
