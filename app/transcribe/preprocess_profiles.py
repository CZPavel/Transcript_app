from __future__ import annotations

from .types import (
    PREPROCESS_PROFILE_AI_FAR_FIELD,
    PREPROCESS_PROFILE_AI_UNIVERSAL,
    PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
    PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
    PREPROCESS_PROFILE_OFF,
    PREPROCESS_PROFILE_SPEECH_ENHANCE,
    PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
    PreprocessProfileDefinition,
)


PREPROCESS_PROFILES: dict[str, PreprocessProfileDefinition] = {
    PREPROCESS_PROFILE_OFF: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_OFF,
        short_heading="RAW",
        display_name="Raw transcript",
        description="No preprocessing. Uses the source MP3 directly.",
        filter_chain_template="(none)",
        consolidation_role="Not used in compare mode.",
    ),
    PREPROCESS_PROFILE_SPEECH_ENHANCE: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_SPEECH_ENHANCE,
        short_heading="ENHANCED",
        display_name="Speech enhancement",
        description="Existing single-run enhancement profile for noisy or distant speech.",
        filter_chain_template="highpass=f=120,arnndn=m=<model>:mix=1.00,speechnorm=e=6.25:r=0.00001:l=1",
        consolidation_role="Primary anchor and preferred base wording for final consolidation.",
        pre_filters=("highpass=f=120",),
        arnndn_mix=1.00,
        post_filters=("speechnorm=e=6.25:r=0.00001:l=1",),
        supports_single_mode=True,
    ),
    PREPROCESS_PROFILE_UNIVERSAL_BALANCED: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
        short_heading="UNIVERSAL",
        display_name="universal_balanced",
        description="Safe universal profile for most recordings.",
        filter_chain_template=(
            "highpass=f=110,arnndn=m=<model>:mix=0.82,"
            "speechnorm=e=4.5:r=0.00008:l=1,alimiter=limit=0.95"
        ),
        consolidation_role="Use as the safest fallback when ENHANCED is unclear or over-processed.",
        pre_filters=("highpass=f=110",),
        arnndn_mix=0.82,
        post_filters=(
            "speechnorm=e=4.5:r=0.00008:l=1",
            "alimiter=limit=0.95",
        ),
    ),
    PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
        short_heading="FAR_FIELD",
        display_name="far_field_voice_focus",
        description="More aggressive profile for distant and quiet speakers.",
        filter_chain_template=(
            "highpass=f=150,lowpass=f=4200,arnndn=m=<model>:mix=1.00,"
            "acompressor=threshold=-26dB:ratio=3.5:attack=10:release=250,"
            "speechnorm=e=8.0:r=0.00003:l=1,alimiter=limit=0.92"
        ),
        consolidation_role="Use mainly when distant speakers disappear or weaken in other variants.",
        pre_filters=("highpass=f=150", "lowpass=f=4200"),
        arnndn_mix=1.00,
        post_filters=(
            "acompressor=threshold=-26dB:ratio=3.5:attack=10:release=250",
            "speechnorm=e=8.0:r=0.00003:l=1",
            "alimiter=limit=0.92",
        ),
    ),
    PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
        short_heading="MEETING",
        display_name="noisy_meeting_multispeaker",
        description="Compromise profile for noisier meetings with multiple speakers.",
        filter_chain_template=(
            "highpass=f=120,arnndn=m=<model>:mix=0.76,"
            "acompressor=threshold=-21dB:ratio=2.2:attack=8:release=180,"
            "speechnorm=e=5.5:r=0.00005:l=1,alimiter=limit=0.95"
        ),
        consolidation_role="Use for noisier multi-speaker sections where preserving multiple voices matters.",
        pre_filters=("highpass=f=120",),
        arnndn_mix=0.76,
        post_filters=(
            "acompressor=threshold=-21dB:ratio=2.2:attack=8:release=180",
            "speechnorm=e=5.5:r=0.00005:l=1",
            "alimiter=limit=0.95",
        ),
    ),
    PREPROCESS_PROFILE_AI_UNIVERSAL: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_AI_UNIVERSAL,
        short_heading="AI_UNIVERSAL",
        display_name="ai_universal",
        description="Universal balanced preprocessing followed by DeepFilterNet speech enhancement.",
        filter_chain_template="universal_balanced -> DeepFilterNet",
        consolidation_role="Use when UNIVERSAL still leaves background noise or masking around quieter speech.",
        direct_preprocess_supported=False,
        derived_from_profile_id=PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
        ai_enhance_backend="DeepFilterNet",
    ),
    PREPROCESS_PROFILE_AI_FAR_FIELD: PreprocessProfileDefinition(
        profile_id=PREPROCESS_PROFILE_AI_FAR_FIELD,
        short_heading="AI_FAR_FIELD",
        display_name="ai_far_field",
        description="Far-field preprocessing followed by DeepFilterNet speech enhancement.",
        filter_chain_template="far_field_voice_focus -> DeepFilterNet",
        consolidation_role="Use when distant speakers remain weak even after the standard FAR_FIELD rescue profile.",
        direct_preprocess_supported=False,
        derived_from_profile_id=PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
        ai_enhance_backend="DeepFilterNet",
    ),
}

QUAD_COMPARE_BASE_PROFILE_IDS: tuple[str, str, str, str] = (
    PREPROCESS_PROFILE_SPEECH_ENHANCE,
    PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
    PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
    PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
)
QUAD_COMPARE_PROFILE_IDS: tuple[str, str, str, str] = QUAD_COMPARE_BASE_PROFILE_IDS


def build_quad_compare_profile_ids(add_ai_enhance: bool) -> tuple[str, ...]:
    if not add_ai_enhance:
        return QUAD_COMPARE_BASE_PROFILE_IDS
    return (
        *QUAD_COMPARE_BASE_PROFILE_IDS,
        PREPROCESS_PROFILE_AI_UNIVERSAL,
        PREPROCESS_PROFILE_AI_FAR_FIELD,
    )


def get_preprocess_profile(profile_id: str) -> PreprocessProfileDefinition:
    try:
        return PREPROCESS_PROFILES[profile_id]
    except KeyError as exc:
        raise ValueError(f"Unknown preprocess profile: {profile_id}") from exc
