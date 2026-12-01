from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .audio import AudioMetadata
from .formatting import format_seconds_markdown_timestamp
from .types import (
    LANGUAGE_STRATEGY_MIXED,
    PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
    PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
    PREPROCESS_PROFILE_SPEECH_ENHANCE,
    PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
    TripleCompareProfileResult,
    TranscriptionRequest,
    TranscriptSegment,
    language_strategy_label,
)


@dataclass(slots=True)
class ChunkComparison:
    start_seconds: float
    end_seconds: float
    texts_by_profile: dict[str, str]


def _segment_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _join_segments(segments: list[TranscriptSegment]) -> str:
    parts: list[str] = []
    for segment in sorted(segments, key=lambda item: (item.start_seconds, item.end_seconds)):
        text = segment.text.strip()
        if not text:
            continue
        if parts and parts[-1] == text:
            continue
        parts.append(text)
    return " ".join(parts).strip()


def build_chunk_comparisons(
    profile_results: list[TripleCompareProfileResult],
    *,
    anchor_profile_id: str,
) -> list[ChunkComparison]:
    ordered_profile_ids = [item.profile.profile_id for item in profile_results]
    result_map = {item.profile.profile_id: item for item in profile_results}
    anchor_result = result_map[anchor_profile_id]
    anchor_segments = list(anchor_result.transcript.segments if anchor_result.transcript else ())
    chunks: list[ChunkComparison] = []
    for anchor_segment in anchor_segments:
        texts: dict[str, str] = {}
        for profile_id in ordered_profile_ids:
            profile_result = result_map[profile_id]
            if not profile_result.success or profile_result.transcript is None:
                texts[profile_id] = "_(profile failed)_"
                continue
            overlapping = [
                segment
                for segment in profile_result.transcript.segments
                if _segment_overlap(
                    anchor_segment.start_seconds,
                    anchor_segment.end_seconds,
                    segment.start_seconds,
                    segment.end_seconds,
                )
                > 0.0
            ]
            texts[profile_id] = _join_segments(overlapping) or "_(no aligned text)_"
        chunks.append(
            ChunkComparison(
                start_seconds=anchor_segment.start_seconds,
                end_seconds=anchor_segment.end_seconds,
                texts_by_profile=texts,
            )
        )
    return chunks


def choose_anchor_profile(profile_results: list[TripleCompareProfileResult]) -> str:
    result_map = {item.profile.profile_id: item for item in profile_results}
    anchor_priority = (
        PREPROCESS_PROFILE_SPEECH_ENHANCE,
        PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
        PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
        PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
    )
    preferred = result_map.get(anchor_priority[0])
    if preferred is not None and preferred.success and preferred.transcript and preferred.transcript.segments:
        return preferred.profile.profile_id
    for profile_id in anchor_priority:
        candidate = result_map.get(profile_id)
        if candidate is not None and candidate.success and candidate.transcript and candidate.transcript.segments:
            return profile_id
    for profile_id in anchor_priority:
        candidate = result_map.get(profile_id)
        if candidate is not None and candidate.success:
            return profile_id
    raise RuntimeError("Quad Compare requires at least one successful profile result.")


def _render_merge_guidance(request: TranscriptionRequest) -> list[str]:
    lines = [
        "## Merge guidance",
        "- Prefer `ENHANCED` as the base wording and primary reference transcript.",
        "- Use `UNIVERSAL` as the safest fallback when `ENHANCED` looks over-processed or unstable.",
        "- Use `MEETING` for noisier multi-speaker passages where multiple voices are preserved better.",
        "- Use `FAR_FIELD` when distant speakers are clearer there than in the other variants.",
    ]
    if request.add_ai_enhance:
        lines.extend(
            [
                "- Use `AI_UNIVERSAL` when the balanced baseline still contains masking noise after standard preprocessing.",
                "- Use `AI_FAR_FIELD` when distant speech remains weak even after the standard FAR_FIELD rescue profile.",
            ]
        )
    return lines


def render_quad_compare_markdown(
    *,
    source_path: Path,
    request: TranscriptionRequest,
    profile_results: list[TripleCompareProfileResult],
    anchor_profile_id: str,
    generated_at: datetime | None = None,
    source_audio: AudioMetadata | None = None,
) -> str:
    generated = generated_at or datetime.now()
    ordered_profile_ids = [item.profile.profile_id for item in profile_results]
    result_map = {item.profile.profile_id: item for item in profile_results}
    anchor_result = result_map[anchor_profile_id]
    chunks = build_chunk_comparisons(profile_results, anchor_profile_id=anchor_profile_id)
    language = "-"
    if anchor_result.transcript is not None and anchor_result.transcript.detected_language:
        language = anchor_result.transcript.detected_language
    detected_languages = [
        item.transcript.detected_language
        for item in profile_results
        if item.success and item.transcript is not None and item.transcript.detected_language
    ]
    unique_detected_languages = sorted(set(detected_languages))

    lines: list[str] = [
        "# Quad Compare Transcript",
        f"Source: `{source_path}`",
        f"Model: `Whisper {request.model_name}` / `faster-whisper` / `{request.device}` / `{request.compute_type}`",
        f"Language strategy: `{language_strategy_label(request.language_strategy)}`",
        f"Language: `{language}`",
        f"Run mode: `{request.run_mode}`",
        (
            "Transcribe params: "
            f"`beam_size={request.beam_size}` "
            f"`vad_filter={request.vad_filter}` "
            f"`word_timestamps={request.word_timestamps}` "
            f"`condition_on_previous_text={request.condition_on_previous_text}`"
        ),
        f"Add AI Enhance: `{'on' if request.add_ai_enhance else 'off'}`",
        f"Generated: `{generated.isoformat(timespec='seconds')}`",
        f"Anchor profile: `{anchor_profile_id}`",
        "Anchor rationale: `ENHANCED` is the preferred reference layer for chunk alignment and final GPT consolidation.",
    ]
    if source_audio is not None:
        method = "Converted" if source_audio.conversion_reason else "Direct decoding"
        lines.insert(2, f"Source audio: {source_audio.describe()} | {method}")
    if request.add_ai_enhance:
        lines.append("AI enhancement backend: `DeepFilterNet`")
    lines.extend(
        [
            "",
            "> Comparative transcript for downstream GPT-based unification and editorial consolidation.",
            "",
            *_render_merge_guidance(request),
            "",
            "## Profiles",
        ]
    )
    if request.language_strategy == LANGUAGE_STRATEGY_MIXED:
        if len(unique_detected_languages) == 1:
            lines.extend(
                [
                    f"Detected languages: `{unique_detected_languages[0]}` (all successful profiles)",
                    "",
                ]
            )
        elif unique_detected_languages:
            lines.extend(
                [
                    "Detected languages: mixed across profiles (see per-profile details below)",
                    "",
                ]
            )

    for profile_id in ordered_profile_ids:
        item = result_map[profile_id]
        status = "ok" if item.success else f"failed: {item.error_text or 'unknown error'}"
        chain = item.plan.effective_filter_chain if item.plan is not None else item.profile.filter_chain_template
        detected_language_text = "-"
        if item.transcript is not None and item.transcript.detected_language:
            detected_language_text = item.transcript.detected_language
            if item.transcript.language_probability is not None:
                detected_language_text += f" ({item.transcript.language_probability:.3f})"
        processing_summary = item.processing_summary or chain
        lines.extend(
            [
                f"- `{item.profile.display_name}` ({item.profile.short_heading}) - {item.profile.description}",
                f"  - consolidation role: {item.profile.consolidation_role}",
                f"  - status: `{status}`",
                f"  - detected language: `{detected_language_text}`",
                f"  - chain: `{chain}`",
                f"  - processing summary: `{processing_summary}`",
            ]
        )

    lines.extend(["", "---"])

    if not chunks:
        lines.extend(
            [
                "",
                "No aligned chunks were produced. The compare run completed, but the anchor profile returned no segments.",
            ]
        )
        return "\n".join(lines).rstrip() + "\n"

    for idx, chunk in enumerate(chunks, start=1):
        lines.extend(
            [
                "",
                f"## Chunk {idx:04d}",
                f"Time: {format_seconds_markdown_timestamp(chunk.start_seconds)} --> {format_seconds_markdown_timestamp(chunk.end_seconds)}",
                "",
            ]
        )
        for profile_id in ordered_profile_ids:
            item = result_map[profile_id]
            lines.append(f"**{item.profile.short_heading}**")
            lines.append(chunk.texts_by_profile.get(profile_id, "_(no aligned text)_"))
            lines.append("")
        lines.append("---")

    return "\n".join(lines).rstrip() + "\n"


def render_triple_compare_markdown(
    *,
    source_path: Path,
    request: TranscriptionRequest,
    profile_results: list[TripleCompareProfileResult],
    anchor_profile_id: str,
    generated_at: datetime | None = None,
) -> str:
    return render_quad_compare_markdown(
        source_path=source_path,
        request=request,
        profile_results=profile_results,
        anchor_profile_id=anchor_profile_id,
        generated_at=generated_at,
    )
