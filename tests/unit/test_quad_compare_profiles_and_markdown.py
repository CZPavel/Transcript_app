from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.transcribe.compare_markdown import choose_anchor_profile, render_quad_compare_markdown
from app.transcribe.formatting import build_primary_output_path
from app.transcribe.preprocessing import build_preprocess_plan
from app.transcribe.preprocess_profiles import (
    QUAD_COMPARE_PROFILE_IDS,
    build_quad_compare_profile_ids,
    get_preprocess_profile,
)
from app.transcribe.types import (
    LANGUAGE_STRATEGY_MIXED,
    ModelResolution,
    PREPROCESS_PROFILE_AI_FAR_FIELD,
    PREPROCESS_PROFILE_AI_UNIVERSAL,
    PreprocessPlan,
    RUN_MODE_QUAD_COMPARE,
    TranscriptionRequest,
    TranscriptionRunResult,
    TranscriptSegment,
    TripleCompareProfileResult,
)


def _profile_result(
    profile_id: str,
    *,
    success: bool = True,
    segments: tuple[TranscriptSegment, ...] = (),
    error_text: str = "",
) -> TripleCompareProfileResult:
    if profile_id in {PREPROCESS_PROFILE_AI_UNIVERSAL, PREPROCESS_PROFILE_AI_FAR_FIELD}:
        plan = PreprocessPlan(
            enabled=True,
            profile=profile_id,
            effective_filter_chain=get_preprocess_profile(profile_id).filter_chain_template,
        )
    else:
        plan = build_preprocess_plan(enabled=True, profile=profile_id, arnndn_model_path=Path(__file__))
    return TripleCompareProfileResult(
        profile=get_preprocess_profile(profile_id),
        plan=plan,
        transcript=(
            TranscriptionRunResult(
                segments=segments,
                resolution=ModelResolution(
                    resolved_path="C:/cache/large-v3",
                    source_kind="known_cache",
                    local_only=True,
                ),
                detected_language="cs",
                language_probability=1.0,
                audio_duration=10.0,
                model_load_seconds=1.0,
                transcription_seconds=2.0,
            )
            if success
            else None
        ),
        success=success,
        error_text=error_text,
    )


def test_quad_compare_profiles_build_expected_plans(tmp_path: Path) -> None:
    arnndn_model = tmp_path / "std.rnnn"
    arnndn_model.write_bytes(b"x")
    for profile_id in QUAD_COMPARE_PROFILE_IDS:
        profile = get_preprocess_profile(profile_id)
        plan = build_preprocess_plan(enabled=True, profile=profile_id, arnndn_model_path=arnndn_model)
        assert plan.enabled is True
        assert plan.profile == profile_id
        assert plan.used_arnndn is True
        assert plan.degraded is False
        assert "arnndn=m=" in plan.effective_filter_chain
        assert profile.filter_chain_template


def test_build_quad_compare_profile_ids_adds_two_ai_branches() -> None:
    assert build_quad_compare_profile_ids(False) == QUAD_COMPARE_PROFILE_IDS
    expanded = build_quad_compare_profile_ids(True)
    assert expanded == (
        "speech_enhance",
        "universal_balanced",
        "far_field_voice_focus",
        "noisy_meeting_multispeaker",
        "ai_universal",
        "ai_far_field",
    )


def test_quad_compare_profiles_fallback_without_arnndn() -> None:
    for profile_id in QUAD_COMPARE_PROFILE_IDS:
        plan = build_preprocess_plan(enabled=True, profile=profile_id, arnndn_model_path=Path("C:/missing.rnnn"))
        assert plan.enabled is True
        assert plan.used_arnndn is False
        assert plan.degraded is True
        assert "arnndn" not in plan.effective_filter_chain


def test_build_primary_output_path_for_quad_compare(tmp_path: Path) -> None:
    output = build_primary_output_path(tmp_path / "meeting.mp3", tmp_path, RUN_MODE_QUAD_COMPARE)
    assert output.name == "meeting.quad_compare.md"


def test_render_quad_compare_markdown_structure_and_failed_profile() -> None:
    enhanced_segments = (
        TranscriptSegment(3.2, 8.7, "Enhanced text A"),
        TranscriptSegment(8.7, 12.0, "Enhanced text B"),
    )
    universal_segments = (
        TranscriptSegment(3.3, 8.7, "Universal text A"),
        TranscriptSegment(8.8, 12.0, "Universal text B"),
    )
    far_segments = (
        TranscriptSegment(3.5, 8.6, "Far field text A"),
        TranscriptSegment(9.0, 11.8, "Far field text B"),
    )
    meeting_segments = (
        TranscriptSegment(3.2, 8.7, "Meeting text A"),
        TranscriptSegment(8.7, 12.0, "Meeting text B"),
    )
    results = [
        _profile_result(QUAD_COMPARE_PROFILE_IDS[0], segments=enhanced_segments),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[1], segments=universal_segments),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[2], segments=far_segments),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[3], segments=meeting_segments),
    ]
    request = TranscriptionRequest(
        input_path=Path("C:/audio/meeting.mp3"),
        output_dir=Path("C:/out"),
        run_mode=RUN_MODE_QUAD_COMPARE,
        language_strategy=LANGUAGE_STRATEGY_MIXED,
        language="",
    )

    markdown = render_quad_compare_markdown(
        source_path=request.input_path,
        request=request,
        profile_results=results,
        anchor_profile_id=choose_anchor_profile(results),
        generated_at=datetime(2026, 3, 21, 14, 0, 0),
    )

    assert "# Quad Compare Transcript" in markdown
    assert "Language strategy: `Mixed`" in markdown
    assert "Anchor profile: `speech_enhance`" in markdown
    assert "Anchor rationale: `ENHANCED` is the preferred reference layer" in markdown
    assert "## Merge guidance" in markdown
    assert "Detected languages: `cs` (all successful profiles)" in markdown
    assert "detected language: `cs (1.000)`" in markdown
    assert "## Chunk 0001" in markdown
    assert "Time: 00:00:03.200 --> 00:00:08.700" in markdown
    assert markdown.index("**ENHANCED**") < markdown.index("**UNIVERSAL**") < markdown.index("**FAR_FIELD**") < markdown.index("**MEETING**")
    assert "Primary anchor and preferred base wording for final consolidation." in markdown
    assert "**UNIVERSAL**" in markdown
    assert "**FAR_FIELD**" in markdown
    assert "**MEETING**" in markdown
    assert "**ENHANCED**" in markdown
    assert "Enhanced text A" in markdown
    assert "Universal text A" in markdown
    assert "Far field text A" in markdown
    assert "Meeting text A" in markdown


def test_render_quad_compare_markdown_supports_ai_branches() -> None:
    base_segment = (TranscriptSegment(1.0, 2.0, "Enhanced base"),)
    results = [
        _profile_result("speech_enhance", segments=base_segment),
        _profile_result("universal_balanced", segments=(TranscriptSegment(1.0, 2.0, "Universal base"),)),
        _profile_result("far_field_voice_focus", segments=(TranscriptSegment(1.0, 2.0, "Far base"),)),
        _profile_result("noisy_meeting_multispeaker", segments=(TranscriptSegment(1.0, 2.0, "Meeting base"),)),
        _profile_result("ai_universal", segments=(TranscriptSegment(1.0, 2.0, "AI universal"),)),
        _profile_result("ai_far_field", success=False, error_text="AI backend failed"),
    ]
    request = TranscriptionRequest(
        input_path=Path("C:/audio/meeting.mp3"),
        output_dir=Path("C:/out"),
        run_mode=RUN_MODE_QUAD_COMPARE,
        language_strategy=LANGUAGE_STRATEGY_MIXED,
        language="",
        add_ai_enhance=True,
    )

    markdown = render_quad_compare_markdown(
        source_path=request.input_path,
        request=request,
        profile_results=results,
        anchor_profile_id=choose_anchor_profile(results),
        generated_at=datetime(2026, 3, 31, 12, 0, 0),
    )

    assert "Add AI Enhance: `on`" in markdown
    assert "AI enhancement backend: `DeepFilterNet`" in markdown
    assert markdown.index("**ENHANCED**") < markdown.index("**UNIVERSAL**") < markdown.index("**FAR_FIELD**")
    assert markdown.index("**MEETING**") < markdown.index("**AI_UNIVERSAL**") < markdown.index("**AI_FAR_FIELD**")
    assert "AI universal" in markdown
    assert "_(profile failed)_" in markdown


def test_choose_anchor_profile_falls_back_to_universal_when_enhanced_missing() -> None:
    results = [
        _profile_result(QUAD_COMPARE_PROFILE_IDS[0], success=False, error_text="failed"),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[1], segments=(TranscriptSegment(0.0, 1.0, "A"),)),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[2], segments=(TranscriptSegment(0.0, 1.0, "B"),)),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[3], segments=(TranscriptSegment(0.0, 1.0, "C"),)),
    ]
    assert choose_anchor_profile(results) == QUAD_COMPARE_PROFILE_IDS[1]


def test_choose_anchor_profile_falls_back_to_meeting_before_far_field() -> None:
    results = [
        _profile_result(QUAD_COMPARE_PROFILE_IDS[0], success=False, error_text="failed"),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[1], success=False, error_text="failed"),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[2], segments=(TranscriptSegment(0.0, 1.0, "Far"),)),
        _profile_result(QUAD_COMPARE_PROFILE_IDS[3], segments=(TranscriptSegment(0.0, 1.0, "Meeting"),)),
    ]
    assert choose_anchor_profile(results) == QUAD_COMPARE_PROFILE_IDS[3]
