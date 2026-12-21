# SPDX-FileCopyrightText: 2026 Carmine Cristallo Scalzi (IAMCCS)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import copy
import gc
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths
from .iamccs_h3_advisor import (ANYFLOW2_NAME, ANYFLOW2_PROFILE, ANYFLOW2_SOURCE, TURBO_FUSION_STEPS,
                              TURBO_FUSION_SOURCE, TURBO_FUSION_NAME, anyflow2_assets, describe_asset,
                              recipes, turbo_fusion_assets, validate_settings)
from .iamccs_h3_lora_catalog import is_native_pdd_candidate
from .iamccs_h3_face_swap import settings_schema as face_swap_schema, face_swap_settings, validate_plan as validate_face_swap_plan
from .iamccs_h3_graytracking import settings_schema as graytracking_schema, configuration as graytracking_configuration
from .iamccs_h3_character_swap_lora import settings_schema as character_swap_schema, swap_plan
from .iamccs_h3_vfx_edit import settings_schema as vfx_edit_schema
from .iamccs_h3_omni import configure as configure_omni
from .iamccs_h3_pika_flex import configure as configure_pika, schema as pika_schema, PROFILE as PIKA_PROFILE, VALUES as PIKA_VALUES
from .iamccs_h3_video_decoder import configure as configure_video_decoder, schema as video_decoder_schema
from .iamccs_h3_final_finish import FIELDS as final_finish_schema, configuration as final_finish_configuration
from .iamccs_h3_plate_refine import configure as configure_plate_refine, schema as plate_refine_schema
# from . import iamccs_h3_move as h3_move  # MOVE disabled
from .iamccs_h3_continuity_guard import settings_schema as continuity_guard_schema, configuration as continuity_guard_configuration
from .iamccs_minimax_h3_open_refine import settings_schema as open_h3_refine_schema, configuration as open_h3_refine_configuration

from .iamccs_minimax_h3_shotboard_core import (
    H3_FPS,
    H3_MAX_TRAINED_FRAMES,
    H3_MIN_TRAINED_FRAMES,
    build_shotplan,
    plan_json,
)
from .iamccs_prompter import SUPERNODE_LINX_TYPE, apply_prompter_to_minimax
from .audio.dialogue_tag_editor import apply_dialogue_to_minimax
from .iamccs_supernodes_linx import build_stage_linx_payload


SHOTPLAN_TYPE = "IAMCCS_MINIMAX_H3_SHOTPLAN"
CATEGORY = "IAMCCS/MiniMax H3"
LOG = logging.getLogger("IAMCCS.MiniMaxH3.Standalone")

H3_DIMENSION_MULTIPLE = 32
H3_MIN_DIMENSION = 256
H3_MAX_DIMENSION = 5760

H3_LINKED_STAGE_PAIRS = {
    f"{lw}x{lh} -> {hw}x{hh}": (lw, lh, hw, hh)
    for pair in [
        (640, 384, 1280, 768), (768, 448, 1536, 896), (896, 512, 1792, 1024),
        (1024, 576, 2048, 1152), (1280, 736, 2560, 1472), (736, 416, 1504, 832),
        (864, 480, 1728, 960), (960, 544, 1920, 1088), (1280, 736, 1920, 1088),
        (1024, 576, 1536, 864), (640, 384, 960, 576), (960, 576, 1280, 768),
        (960, 576, 1600, 960), (960, 576, 1920, 1152), (1120, 672, 1920, 1152),
        (1280, 768, 1920, 1152), (768, 384, 1536, 768), (1024, 512, 2048, 1024),
        (768, 320, 1536, 640), (1152, 480, 1536, 640), (1152, 480, 1920, 800),
        (1536, 640, 1920, 800), (1024, 768, 1536, 1152), (1152, 768, 1728, 1152),
        (768, 768, 1536, 1536),
    ]
    for lw, lh, hw, hh in (pair, (pair[1], pair[0], pair[3], pair[2]))
}


def _speed_preset_contract(
    *,
    acceleration: str,
    turbo_mode: str,
    turbo_lora_name: str,
    fused_sigma_preset: str,
) -> dict[str, Any] | None:
    """Resolve an authored speed preset to its documented sampling contract.

    Complete/distilled presets own their training grid.  Returning a contract
    here lets Shotboard compile old/stale widget values back to the recipe that
    belongs to the selected adapter instead of merely validating after Queue.
    Native/manual sampling deliberately stays editable.
    """

    book = recipes()
    mode = str(acceleration or "native").strip().lower()
    recipe_id = None
    if mode == ANYFLOW2_PROFILE:
        return {"id": mode, "source": ANYFLOW2_SOURCE, "values": {
            "steps": 4, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
            "shift_video": 12.0, "shift_audio": 3.0,
        }}
    if mode in TURBO_FUSION_STEPS:
        return {"id": mode, "source": TURBO_FUSION_SOURCE, "values": {
            "steps": TURBO_FUSION_STEPS[mode], "sampler_name": "euler", "scheduler": "simple",
            "denoise": 1.0, "shift_video": 12.0, "shift_audio": 3.0, "turbo_strength": 1.0,
        }}
    if mode == PIKA_PROFILE:
        return {"id": PIKA_PROFILE, "values": dict(PIKA_VALUES)}
    if mode in {"pdd_native_8step", "iamccs_progressive_pdd_2stage"}:
        recipe_id = "pdd_8"
    elif mode == "fasth3_dense_6step":
        recipe_id = "fasth3_6"
    elif mode == "h3_sla":
        recipe_id = "lightx_768_sla_4"
    elif mode == "matlowai_fused_turbo_manual_sigma":
        sigma = str(fused_sigma_preset or "4_step").strip().lower()
        if sigma not in {"4_step", "6_step", "8_step"}:
            sigma = "4_step"
        return {
            "id": f"matlowai_fused_{sigma}",
            "values": {
                "steps": int(sigma.split("_", 1)[0]),
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": 1.0,
                "shift_video": 12.0,
                "shift_audio": 3.0,
            },
            "source": "https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot",
        }
    elif str(turbo_mode or "off").strip().lower() != "off" and str(turbo_lora_name or "").strip():
        name = str(turbo_lora_name).strip()
        try:
            path = folder_paths.get_full_path("loras", name)
        except Exception:
            path = None
        if path:
            descriptor = describe_asset(name, path)
            candidate = str(descriptor.get("recipe") or "")
            if candidate in book:
                recipe_id = candidate

    if not recipe_id or recipe_id not in book:
        return None
    recipe = book[recipe_id]
    return {
        "id": recipe_id,
        "values": copy.deepcopy(recipe.get("values") or {}),
        "source": str(recipe.get("source") or ""),
    }


# R21 keeps every value that shipped in previous workflows and adds one new,
# deliberately distinct route for the v16-style pre-sampler audio latent.
# ``h3_ref2va_audio`` must never be silently reinterpreted as custom drive:
# it selects MiniMax's reference-conditioning path and still generates a new
# output soundtrack. ``h3_custom_audio_drive`` instead reserves a runtime
# AUDIO tensor supplied by CineInfoH3 for an atomic latent-drive backend.
H3_AUDIO_MODES = (
    "h3_native_generated",
    "h3_ref2va_audio",
    "h3_custom_audio_drive",
    "external_audio_post",
)
H3_AUDIO_MODE_ALIASES = {
    "": "h3_native_generated",
    "native": "h3_native_generated",
    "native_generated": "h3_native_generated",
    "h3_native": "h3_native_generated",
    "generated_audio": "h3_native_generated",
    "ref2va_audio": "h3_ref2va_audio",
    "audio_reference": "h3_ref2va_audio",
    # Historical IAMCCS wording. Preserve its old REF2VA meaning.
    "driven_audio": "h3_ref2va_audio",
    "custom_audio": "h3_custom_audio_drive",
    "custom_audio_drive": "h3_custom_audio_drive",
    "audio_driven": "h3_custom_audio_drive",
    "force_audio_latent": "h3_custom_audio_drive",
    "external_post": "external_audio_post",
    "post_audio": "external_audio_post",
}
H3_AUDIO_MODE_CONTRACTS = {
    "h3_native_generated": {
        "label": "Native H3 generated audio",
        "conditioning": "joint_h3_av_sampling",
        "runtime_resource": "none",
        "final_track": "h3_generated_audio",
    },
    "h3_ref2va_audio": {
        "label": "REF2VA audio reference",
        "conditioning": "minimax_ref_audio_conditioning",
        "runtime_resource": "iamccs_minimax_h3_ref_audio",
        "final_track": "h3_generated_audio",
    },
    "h3_custom_audio_drive": {
        "label": "Custom audio drive / forced AV latent",
        "conditioning": "pre_sampler_audio_latent_replacement",
        "runtime_resource": "iamccs_minimax_h3_custom_audio",
        "final_track": "original_custom_audio_preferred",
    },
    "external_audio_post": {
        "label": "External audio post / no video conditioning",
        "conditioning": "none",
        "runtime_resource": "audioboard_or_explicit_post_audio",
        "final_track": "external_post_mix",
    },
}


def _normalise_h3_audio_mode(value: Any) -> str:
    """Return one of the four R21 audio routes without breaking old boards."""
    mode = str(value or "").strip().lower()
    mode = H3_AUDIO_MODE_ALIASES.get(mode, mode)
    return mode if mode in H3_AUDIO_MODES else "h3_native_generated"


def _is_true_4k_delivery(width: Any, height: Any) -> bool:
    """Return True only for UHD/DCI-class delivery canvases.

    The RTX stage is a final delivery pass, not a generic 2x switch.  Requiring
    both a 4K-class long edge and a cinema-usable short edge also covers
    portrait and scope canvases without treating 2048x1152 as "4K".
    """
    target_width = max(0, int(_finite_float(width, 0, 0)))
    target_height = max(0, int(_finite_float(height, 0, 0)))
    return max(target_width, target_height) >= 3840 and min(target_width, target_height) >= 1600


def _finite_float(value: Any, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    if minimum is not None:
        number = max(float(minimum), number)
    if maximum is not None:
        number = min(float(maximum), number)
    return number


def _saved_h3_settings(timeline_data: Any) -> dict[str, Any]:
    """Read the name-keyed Settings snapshot written by the Shotboard UI."""
    try:
        timeline = timeline_data if isinstance(timeline_data, dict) else json.loads(str(timeline_data or "{}"))
    except (TypeError, ValueError):
        return {}
    settings = timeline.get("h3_saved_settings") if isinstance(timeline, dict) else None
    return settings if isinstance(settings, dict) else {}


# The external Settings node deliberately mirrors the typed Shotboard controls
# by *name*.  Keeping this order here makes the plain ComfyUI node readable
# while the Shotboard keeps the richer modal presentation of the same values.
_H3_SETTINGS_NODE_GROUPS = (
    ("01 · SHOT & CANVAS", (
        "duration_seconds", "frame_rate", "guide_policy", "min_guide_gap_seconds",
        "max_guides", "default_force", "promptrelay_epsilon", "ltx_round_mode",
        "width", "height", "image_width", "image_height", "image_resize_method",
        "image_multiple_of", "img_compression",
    )),
    ("02 · GENERATION & AUDIO", (
        "task_mode", "audio_mode", "prompt_mapping", "performance_profile",
        "text_encoder_device", "seed", "seed_stride", "steps", "sampler_name",
        "scheduler", "denoise", "shift_video", "shift_audio",
    )),
    ("03 · TURBO & REFERENCE FIT", (
        "turbo_mode", "turbo_lora_name", "turbo_strength", "turbo_sampler_mode",
        "reference_resize_policy", "reference_resize_megapixels", "reference_resize_filter",
        "acceleration", "ref_image_size", "sol_conditioning", "spectrum_profile",
        "vram_clean_before_decode", "rife_mode",
    )),
    ("04 · REFERENCE ROLES", (
        "reference_role_1", "reference_role_2", "reference_role_3", "reference_role_4",
        "reference_video_role", "reference_audio_role", "voice_reference_picture_index",
    )),
    ("05 · V2VA SOURCE", (
        "v2v_guide_mode", "v2v_source_range_policy", "v2v_source_offset_seconds",
        "v2v_source_fit", "v2v_source_end_policy", "v2v_audio_pairing",
    )),
    ("06 · FLF CONTINUITY", (
        "flf_join_mode", "flf_overlap_frames", "flf_continuity_mode",
        "flf_continuity_tail_frames", "flf_continuity_audio",
    )),
    ("07 · UPSCALE & LTX DELIVERY", (
        "upscale_mode", "upscale_enabled", "upscale_width", "upscale_height",
        "upscale_prompt", "upscale_sage", "upscale_seed_offset", "wan_upscale_denoise",
        "ltx_seam_safe", "ltx_detailer_enabled", "ltx_detailer_lora_name",
        "ltx_detailer_strength", "ltx_4k_enabled", "ltx_4k_quality",
        "ltx_looper_temporal_tile_size", "ltx_looper_temporal_overlap",
        "ltx_looper_guiding_strength", "ltx_looper_overlap_strength",
        "ltx_looper_cond_image_strength", "ltx_looper_horizontal_tiles",
        "ltx_looper_vertical_tiles", "ltx_looper_spatial_overlap",
    )),
    ("08 · OPTIONAL H3 FACE DETAILER", (
        "face_detailer_enabled", "face_detailer_profile", "face_detailer_mode",
        "face_detailer_max_faces", "face_detailer_min_coverage", "face_detailer_use_sam_mask",
        "face_detailer_canvas_width", "face_detailer_canvas_height", "face_detailer_crop_factor",
        "face_detailer_confidence", "face_detailer_steps", "face_detailer_denoise",
        "face_detailer_window_frames", "face_detailer_window_overlap",
        "face_detailer_strength_small_face", "face_detailer_strength_large_face",
        "face_detailer_blend", "face_detailer_paste_region", "face_detailer_feather",
    )),
)

# R38 controls exist only on the external Settings node.  The Shotboard keeps
# its historical widget array byte-for-byte stable and carries the selected
# route through the existing upscale_mode/width/height fields.
_H3_LATENT_UPRES_SETTINGS_NODE_FIELDS = (
    "h3_upres_model_name", "h3_upres_precision", "h3_upres_device",
    "h3_upres_keep_models_resident", "h3_upres_steps", "h3_upres_denoise",
    "h3_upres_sampler", "h3_upres_scheduler", "h3_upres_temporal_chunk",
    "h3_upres_temporal_overlap", "h3_upres_anchor_strength", "h3_upres_tile_width",
    "h3_upres_tile_height", "h3_upres_overlap_width", "h3_upres_overlap_height",
    "h3_upres_fade_width", "h3_upres_fade_height", "h3_upres_min_tile_size",
    "h3_upres_overlap_mode", "h3_upres_overlap_blend", "h3_upres_rtx_enabled",
    "h3_upres_rtx_quality",
    "h3_upres_pixel_groups", "h3_upres_window_frames", "h3_upres_window_overlap", "h3_upres_pixel_method",
)

# Appended only after the existing R38 fields on IAMCCS_ShotboardH3Settings.
# Keeping these outside the historical groups preserves every serialized
# widget index in already-saved Settings nodes.
_H3_SECONDARY_LORA_SETTINGS_NODE_FIELDS = (
    "secondary_lora_enabled", "secondary_lora_name", "secondary_lora_strength",
)
# Native PDD controls are appended after every historical Settings widget.
# They stay out of the automatic planner grouping so adding them cannot shift
# the persisted R38/R39/R40 fields.
_H3_PDD_SETTINGS_NODE_FIELDS = (
    "pdd_lora_name", "pdd_strength",
)
# R44 Face MultiFace controls are append-only on Settings / Settings PRO.
# They deliberately stay outside the historical Shotboard widget groups so
# existing serialized positional widget arrays keep their meaning.
_H3_FACE_MULTIFACE_SETTINGS_NODE_FIELDS = (
    "face_detailer_mode", "face_detailer_max_faces", "face_detailer_min_coverage",
)
# Native Fun ControlNet fields are append-only after PDD.  They stay outside
# the historical grouping pass so no pre-R41 Settings widget index moves.
_H3_FUN_CONTROLNET_SETTINGS_NODE_FIELDS = (
    "h3_controlnet_enabled", "h3_controlnet_name", "h3_controlnet_kind",
    "h3_controlnet_strength", "h3_controlnet_start_percent", "h3_controlnet_end_percent",
    "h3_controlnet_frame_scope", "h3_controlnet_end_policy",
)
# R40 Stage-1 scout controls are appended after every R39 field.  Candidate
# selection and the Stage-2 reroll seed deliberately live on the downstream
# R40 Shot Lab Control node, otherwise ComfyUI would invalidate the cached
# first pass whenever either value changes.
_H3_R40_SCOUT_SETTINGS_NODE_FIELDS = (
    "h3_r40_seed_scout_enabled", "h3_r40_candidate_count", "h3_r40_seed_stride",
    "h3_r40_preview_max_frames", "h3_r40_sparse_enabled",
    "h3_r40_sparse_video_budget", "h3_r40_sparse_denser_edges",
)
# Append-only controls for the isolated MATLOWAI fused Turbo trunk.  They are
# deliberately not folded into an existing LoRA field: this is a complete
# diffusion model loaded through Kijai's loader, not a compatible H3 LoRA.
_H3_FUSED_TURBO_SETTINGS_NODE_FIELDS = (
    "fused_turbo_model_name", "fused_turbo_sigma_preset",
)
# FL2VA Extended AV controls are append-only on Settings/Settings PRO.
# Keep them out of the automatic planner grouping pass; otherwise adding
# them to the ShotPlanner would insert them before historical post-R40
# Settings widgets and shift saved positional widget arrays.
_H3_EXTENDED_AV_SETTINGS_NODE_FIELDS = (
    "extended_av_profile", "extended_av_pin_mode", "extended_av_mask_profile",
    "extended_av_custom_window_frames", "extended_av_custom_overlap_frames",
    "extended_av_handover_mode", "extended_av_level_lock_mode",
    "extended_av_joint_refine_mode", "extended_av_joint_window_frames",
    "extended_av_joint_window_overlap",
)
_H3_PIXEL_TILED_SETTINGS_NODE_FIELDS = (
    "h3_pixel_tiled_method", "h3_pixel_tiled_model_name",
    "h3_pixel_tiled_tile_size", "h3_pixel_tiled_overlap",
)
_H3_CONTINUATION_SETTINGS_NODE_FIELDS = (
    "h3_continuation_checkpoint", "h3_continuation_context_frames",
    "h3_continuation_handover_mode", "h3_continuation_manual_tail_frames",
)
_H3_REFMOD_SETTINGS_NODE_FIELDS = (
    "h3_refmod_enabled", "h3_refmod_name", "h3_refmod_strength",
    "h3_refmod_retention", "h3_refmod_max_tokens",
)
_H3_SETTINGS_SEED_CONTROL_COMPAT_FIELD = "seed_control_after_generate_compat"
_H3_SETTINGS_NODE_EXCLUDED_FIELDS = frozenset(("global_prompt", "timeline_data", "image_paths"))
# These are editor/legacy compatibility widgets rather than MiniMax H3
# generation controls.  Keep their hidden inputs on the node for positional
# workflow compatibility, but never publish them through the Settings CineLinX.
_H3_SETTINGS_CINELINX_OMITTED_FIELDS = frozenset((
    "h3_advisor_state",
    "frame_rate", "guide_policy", "min_guide_gap_seconds", "max_guides", "default_force",
    "promptrelay_epsilon", "ltx_round_mode", "image_width", "image_height",
    "image_resize_method", "image_multiple_of", "img_compression",
    _H3_SETTINGS_SEED_CONTROL_COMPAT_FIELD,
))
_H3_SETTINGS_SHOTBOARD_AUTHORITY_FIELDS = frozenset((
    # Audio routing remains an authored Shotboard fact. Duration is different:
    # Shotboard owns it without external Settings; connected Settings/PRO owns
    # it and the PRO UI mirrors it back into the visible board.
    "audio_mode",
))
_H3_SETTINGS_PRO_SHOTBOARD_OWNED_FIELDS = frozenset((
    # Duration is deliberately absent: connected Settings PRO is its master.
    *_H3_SETTINGS_SHOTBOARD_AUTHORITY_FIELDS,
))
_H3_SETTINGS_LINX_SCHEMA = "iamccs.minimax_h3.settings_cine_linx"


# Dynamic Settings PRO UI contract consumed by GOYA / PIANOSEQUENZA.
# The contract is intentionally carried inside ComfyUI /object_info metadata so
# there is only one runtime authority: the IAMCCS node actually loaded by the
# user's ComfyUI. New append-only settings therefore become visible in GOYA
# without a matching hard-coded React field list.
_H3_UI_CONTRACT_VERSION = 1
_H3_UI_GROUPS = {
    "mode": {"label": "MODE", "number": "1", "order": 10, "color": "#f0b817"},
    "native": {"label": "NATIVE / LINKED RESOLUTION", "number": "N", "order": 20, "color": "#eac45a"},
    "audio": {"label": "AUDIO", "number": "2", "order": 30, "color": "#24cbbb"},
    "memory": {"label": "MEMORY / CLIPPROJ", "number": "3", "order": 40, "color": "#c8a271"},
    "sampling": {"label": "H3 SAMPLE", "number": "4", "order": 50, "color": "#ee8124"},
    "speed": {"label": "H3 SPEED / MODELS", "number": "5", "order": 60, "color": "#d9ad2b"},
    "direction": {"label": "DIRECT", "number": "6", "order": 70, "color": "#ff9c2f"},
    "continuation": {"label": "CONTINUATION / AUTO EXTEND", "number": "7", "order": 80, "color": "#52aee8", "capabilities": ["continuation"]},
    "refmod": {"label": "REFMOD", "number": "8", "order": 90, "color": "#5bd0a0", "capabilities": ["refmod"]},
    "control": {"label": "CONTROLNET", "number": "C", "order": 100, "color": "#65c8ba", "capabilities": ["controlnet"]},
    "face": {"label": "SAM3 / FACE", "number": "9", "order": 110, "color": "#a979ee", "capabilities": ["sam3", "face_refine"]},
    "delivery": {"label": "OUTPUT / UPSCALE", "number": "10", "order": 120, "color": "#4da4ee"},
    "advanced": {"label": "ADVANCED / LIVE NODE", "number": "+", "order": 900, "color": "#7ca3c8", "capabilities": ["node_fields"]},
}

_H3_UI_MODE_FIELDS = frozenset(("task_mode", "duration_seconds", "width", "height"))
_H3_UI_NATIVE_FIELDS = frozenset((
    "upscale_link_to_native", "upscale_link_factor", "reference_resize_policy",
    "reference_resize_megapixels", "reference_resize_filter", "prompt_mapping",
))
_H3_UI_AUDIO_FIELDS = frozenset((
    "audio_mode", "reference_audio_role", "voice_reference_picture_index",
    # Phase B: audio-only controls for EXTEND native AV seams. These never
    # alter video masks, pinned-frame geometry, or the visual assembler.
    "extended_av_soft_audio_handover_ms",
    "extended_av_boundary_polish_ms",
    "extended_av_boundary_polish_strength",
))
_H3_UI_MEMORY_FIELDS = frozenset((
    "performance_profile", "text_encoder_device", "vram_clean_before_decode",
    "h3_exact_profile", "h3_exact_chunk_rows", "h3_exact_precision_mode",
    "h3_exact_qkv_streaming", "h3_exact_attention_memory",
    "h3_clipproj_profile", "h3_clipproj_load_mode",
))
_H3_UI_SAMPLING_FIELDS = frozenset((
    "seed", "seed_policy", "seed_stride", "steps", "sampler_name", "scheduler",
    "denoise", "shift_video", "shift_audio",
))
_H3_UI_SPEED_PREFIXES = ("turbo_", "pdd_", "secondary_lora_", "fused_turbo_")
_H3_UI_DIRECTION_PREFIXES = ("reference_role_", "v2v_", "flf_", "longvid_", "keyframe_", "motion_context_")
_H3_UI_DELIVERY_PREFIXES = ("upscale_", "h3_upres_", "h3_fast_latent_", "h3_pixel_tiled_", "ltx_", "wan_upscale_")
_H3_UI_HIDDEN_FIELDS = frozenset((_H3_SETTINGS_SEED_CONTROL_COMPAT_FIELD, "h3_advisor_state"))


def _h3_ui_group_for_field(name: str) -> str:
    if name in _H3_UI_MODE_FIELDS:
        return "mode"
    if name in _H3_UI_NATIVE_FIELDS:
        return "native"
    if name in _H3_UI_AUDIO_FIELDS:
        return "audio"
    if name in _H3_UI_MEMORY_FIELDS or name.startswith(("h3_exact_", "h3_clipproj_")):
        return "memory"
    if name in _H3_UI_SAMPLING_FIELDS:
        return "sampling"
    if name in {"acceleration", "h3_attention_backend"} or name.startswith(_H3_UI_SPEED_PREFIXES):
        return "speed"
    if (
        name.startswith("h3_continuation_")
        or name.startswith("h3_auto_extend_")
        or name.startswith("extended_av_")
    ):
        return "continuation"
    if name.startswith("h3_refmod_"):
        return "refmod"
    if name.startswith("h3_controlnet_"):
        return "control"
    if name.startswith(("face_detailer_", "h3_faceswap_")):
        return "face"
    if name == "upscale_mode" or name.startswith(_H3_UI_DELIVERY_PREFIXES) or name == "rife_mode":
        return "delivery"
    if name == "reference_video_role" or name.startswith(_H3_UI_DIRECTION_PREFIXES):
        return "direction"
    return "advanced"


def _h3_ui_label(name: str, options: dict[str, Any]) -> str:
    display = str(options.get("display_name") or "").strip()
    if display:
        # Existing IAMCCS display names usually encode a section prefix. Keep
        # the useful right-most label while moving section authority to the
        # explicit dynamic contract metadata below.
        parts = [part.strip() for part in display.split("·") if part.strip()]
        if len(parts) > 1:
            return parts[-1]
        return display
    return name.replace("_", " ").upper()


def _h3_ui_contract_annotate(specs: dict[str, Any]) -> dict[str, Any]:
    annotated: dict[str, Any] = {}
    group_positions: dict[str, int] = {}
    for name, spec in specs.items():
        cloned = copy.deepcopy(spec)
        if not isinstance(cloned, (tuple, list)) or not cloned:
            annotated[name] = cloned
            continue
        value_type = cloned[0]
        source_options = cloned[1] if len(cloned) > 1 and isinstance(cloned[1], dict) else {}
        options = dict(source_options)
        group_id = _h3_ui_group_for_field(str(name))
        group = _H3_UI_GROUPS[group_id]
        field_order = group_positions.get(group_id, 0)
        group_positions[group_id] = field_order + 1
        options.update({
            "iamccs_ui_contract_version": _H3_UI_CONTRACT_VERSION,
            "iamccs_ui_group": group_id,
            "iamccs_ui_group_label": group["label"],
            "iamccs_ui_group_number": group["number"],
            "iamccs_ui_group_order": group["order"],
            "iamccs_ui_group_color": group["color"],
            "iamccs_ui_field_order": field_order,
            "iamccs_ui_label": _h3_ui_label(str(name), options),
            "iamccs_ui_hidden": str(name) in _H3_UI_HIDDEN_FIELDS,
        })
        if group.get("capabilities"):
            options["iamccs_ui_capabilities"] = list(group["capabilities"])
        # Route-specific controls can stay in the canonical delivery section
        # while GOYA hides them until their route is relevant.
        if str(name).startswith("h3_fast_latent_"):
            options["iamccs_ui_visible_when_field"] = "upscale_mode"
            options["iamccs_ui_visible_when_values"] = ["h3_fast_latent_2pass"]
        annotated[name] = (value_type, options)
    return annotated


def _h3_settings_from_cine_linx(cine_linx: Any) -> dict[str, Any]:
    """Extract a named H3 Settings-node override from a CineLinX cable."""
    if not isinstance(cine_linx, dict):
        return {}
    resources = cine_linx.get("resources") if isinstance(cine_linx.get("resources"), dict) else {}
    outputs = cine_linx.get("outputs") if isinstance(cine_linx.get("outputs"), dict) else {}
    payload = resources.get("cine_payload") if isinstance(resources.get("cine_payload"), dict) else {}
    candidates = (
        resources.get("iamccs_minimax_h3_settings"),
        outputs.get("iamccs_minimax_h3_settings"),
        payload.get("iamccs_minimax_h3_settings"),
    )
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        if candidate.get("schema") == _H3_SETTINGS_LINX_SCHEMA:
            candidate = candidate.get("settings")
        if isinstance(candidate, dict):
            return copy.deepcopy(candidate)
    return {}


def _h3_legal_dimension(value: Any, default: int) -> int:
    """Round upward to H3's 32-pixel grid (720 -> 736), never returning NaN."""
    number = _finite_float(value, float(default), H3_MIN_DIMENSION, H3_MAX_DIMENSION)
    aligned = int(math.ceil(number / H3_DIMENSION_MULTIPLE) * H3_DIMENSION_MULTIPLE)
    return max(H3_MIN_DIMENSION, min(H3_MAX_DIMENSION, aligned))


def _model_file_available(folder_name: str, filename: Any) -> bool:
    name = str(filename or "").strip()
    if not name:
        return False
    try:
        return bool(folder_paths.get_full_path(folder_name, name))
    except Exception:
        return False


def _resolve_shotplan(value: Any) -> dict[str, Any]:
    """Read the private H3 plan from CineLinX, with legacy-plan tolerance."""
    if isinstance(value, dict) and value.get("schema") == "iamccs.minimax_h3.shotplan":
        return value
    if not isinstance(value, dict):
        raise ValueError("cine_linx MiniMax H3 non valido")

    resources = value.get("resources") if isinstance(value.get("resources"), dict) else {}
    outputs = value.get("outputs") if isinstance(value.get("outputs"), dict) else {}
    payload = resources.get("cine_payload") if isinstance(resources.get("cine_payload"), dict) else {}
    candidates = (
        resources.get("iamccs_minimax_h3_shotplan"),
        resources.get("minimax_h3_shotplan"),
        resources.get("shotplan"),
        outputs.get("shotplan"),
        payload.get("minimax_h3_shotplan"),
        payload.get("shotplan"),
    )
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("schema") == "iamccs.minimax_h3.shotplan":
            return candidate
    raise ValueError("cine_linx non contiene un piano IAMCCS MiniMax H3")


def _timeline_dict(timeline_data: Any) -> dict[str, Any]:
    if isinstance(timeline_data, dict):
        return copy.deepcopy(timeline_data)
    try:
        parsed = json.loads(str(timeline_data or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


AUTO_EXTEND_SLOT_THRESHOLD_SECONDS = 15.0


def _authored_slot_count_for_auto_extend(timeline_data: Any) -> int:
    """Count authored visual/prompt slots without treating audio lanes as shots.

    Phase B auto-EXTEND is deliberately a *same-slot* rule.  A programme may
    be longer than 15 s because it contains several editorial shots; that must
    never silently become one masked continuation chain.  Zero rows is treated
    by the caller as an implicit single externally-connected Picture/Prompt.
    """
    timeline = _timeline_dict(timeline_data)
    candidates = []
    nested = timeline.get("timeline")
    if isinstance(nested, dict):
        candidates.append(nested)
    candidates.append(timeline)
    rows = []
    for source in candidates:
        value = source.get("rows")
        if isinstance(value, list):
            rows = value
            break
        value = source.get("segments")
        if isinstance(value, list):
            rows = value
            break
    count = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_type = str(row.get("type", row.get("slotType", "image")) or "image").strip().lower()
        if row_type in {"audio", "motion", "video"} or bool(row.get("placeholder", False)):
            continue
        count += 1
    return count


def _visible_shotboard_global_prompt(timeline_data: Any, widget_prompt: Any) -> str:
    """Resolve the live overlay prompt without reviving a stale widget mirror.

    Current Shotboard overlays stamp a truth revision into ``timeline_data``.
    Once that marker exists, the prompt stored with the visible timeline is
    authoritative even when it is intentionally empty.  Legacy boards without
    a revision retain their historical standalone widget behaviour.
    """
    timeline = _timeline_dict(timeline_data)
    candidates = [timeline]
    nested = timeline.get("timeline")
    if isinstance(nested, dict):
        candidates.insert(0, nested)
    for source in candidates:
        revised = any(key in source for key in (
            "_iamccs_v3_truth_revision", "truth_revision", "truth_updated_at"
        ))
        if not revised:
            continue
        if "global_prompt" in source:
            return str(source.get("global_prompt") or "")
        if "prompt" in source:
            return str(source.get("prompt") or "")
    return str(widget_prompt or "")


def _nextframe_injection_from_linx(cine_linx: Any) -> dict[str, Any]:
    """Resolve the explicit NextFrame storyboard injection from CineLinX."""
    if not isinstance(cine_linx, dict):
        return {}
    resources = cine_linx.get("resources") if isinstance(cine_linx.get("resources"), dict) else {}
    outputs = cine_linx.get("outputs") if isinstance(cine_linx.get("outputs"), dict) else {}
    payload = resources.get("cine_payload") if isinstance(resources.get("cine_payload"), dict) else {}
    for candidate in (
        resources.get("iamccs_next_frame_injection"),
        outputs.get("next_frame_injection"),
        payload.get("next_frame_injection"),
    ):
        if isinstance(candidate, dict) and str(candidate.get("schema", "")).startswith(
            "iamccs.next_frame_builder.cine_linx"
        ):
            return copy.deepcopy(candidate)
    return {}


def _merge_nextframe_injection(
    timeline_data: Any,
    image_paths: Any,
    injection: dict[str, Any],
) -> tuple[str, str]:
    start_slot = max(0, int(injection.get("start_slot", 0) or 0))
    existing = _timeline_dict(timeline_data)
    injected = _timeline_dict(injection.get("timeline_data"))
    if injected:
        for key in ("segments", "rows"):
            prefix = existing.get(key) if isinstance(existing.get(key), list) else []
            replacement = injected.get(key) if isinstance(injected.get(key), list) else []
            injected[key] = copy.deepcopy(prefix[:start_slot]) + copy.deepcopy(replacement)
        injected["duration_seconds"] = max(
            float(existing.get("duration_seconds", 0) or 0),
            float(injected.get("duration_seconds", 0) or 0),
        )
    else:
        injected = existing

    old_paths: list[str] = []
    try:
        parsed_paths = json.loads(str(image_paths or "[]"))
        if isinstance(parsed_paths, list):
            old_paths = [str(path) for path in parsed_paths if str(path).strip()]
    except (TypeError, ValueError, json.JSONDecodeError):
        old_paths = [item.strip() for item in re.split(r"[\r\n,;]+", str(image_paths or "")) if item.strip()]
    selected = injection.get("selected_paths")
    selected_paths = [str(path) for path in selected] if isinstance(selected, list) else []
    return (
        json.dumps(injected, ensure_ascii=False),
        json.dumps(old_paths[:start_slot] + selected_paths, ensure_ascii=False),
    )


def _nextframe_image_from_linx(cine_linx: Any, index: int = 0) -> torch.Tensor | None:
    injection = _nextframe_injection_from_linx(cine_linx)
    if not injection:
        return None
    resources = cine_linx.get("resources") if isinstance(cine_linx.get("resources"), dict) else {}
    image_batch = resources.get("cine_multi_input", resources.get("multi_input"))
    selected_index = int(index) - max(0, int(injection.get("start_slot", 0) or 0))
    if selected_index < 0:
        return None
    if torch.is_tensor(image_batch) and image_batch.ndim == 4 and 0 <= selected_index < int(image_batch.shape[0]):
        return image_batch[selected_index : selected_index + 1]
    paths = injection.get("selected_paths")
    if isinstance(paths, list) and 0 <= selected_index < len(paths):
        return _load_image(str(paths[selected_index]))
    return None


def _apply_audioboard_to_minimax(
    cine_linx: Any,
    timeline_data: Any,
    audio_mode: Any = "h3_native_generated",
) -> tuple[str, dict[str, Any]]:
    """Merge the published AudioBoard lanes into an H3 timeline by field name.

    AudioBoard never replaces visual slots, prompts, duration or H3 settings.
    Its authority is limited to audio/editorial fields plus the proven V3 roll
    contract carried in CineLinX.
    """
    timeline = _timeline_dict(timeline_data)
    selected_audio_mode = _normalise_h3_audio_mode(audio_mode)
    if selected_audio_mode == "h3_native_generated":
        # A workflow can legitimately retain a connected AudioBoard or an old
        # serialized audio_data blob.  Native H3 is an explicit Shotboard
        # choice, therefore remove those editorial sources before compiling
        # guides and before publishing the downstream CineLinX contract.
        timeline["audioSegments"] = []
        timeline["audio_segments"] = []
        timeline["sourceAudioSegments"] = []
        timeline["use_custom_audio"] = False
        timeline["audioSyncMode"] = "h3_native_generated"
        timeline["audio_data"] = json.dumps({
            "audioSegments": [],
            "audioTrackCount": max(1, int(timeline.get("audioTrackCount", 1) or 1)),
            "audioSyncMode": "h3_native_generated",
            "use_custom_audio": False,
        }, ensure_ascii=False)
        return json.dumps(timeline, ensure_ascii=False), {
            "applied": False,
            "source": "shotboard",
            "reason": "native_h3_audio_selected",
            "discarded_stale_audioboard": True,
        }
    if isinstance(timeline.get("audioSegments"), list) and any(
        key in timeline for key in ("truth_revision", "_iamccs_v3_truth_revision", "truth_updated_at")
    ):
        return json.dumps(timeline, ensure_ascii=False), {
            "applied": False,
            "source": "shotboard",
            "reason": "visible_audio_is_queue_truth_use_explicit_publish",
        }
    if not isinstance(cine_linx, dict):
        return json.dumps(timeline, ensure_ascii=False), {"applied": False, "source": "none"}
    resources = cine_linx.get("resources") if isinstance(cine_linx.get("resources"), dict) else {}
    outputs = cine_linx.get("outputs") if isinstance(cine_linx.get("outputs"), dict) else {}
    payload = resources.get("cine_payload") if isinstance(resources.get("cine_payload"), dict) else {}
    tracks = resources.get("cine_audio_tracks") if isinstance(resources.get("cine_audio_tracks"), dict) else {}

    audio_timeline: dict[str, Any] = {}
    for candidate in (
        resources.get("cine_audio_timeline_json"),
        outputs.get("audio_timeline_json"),
        payload.get("audio_timeline_json"),
    ):
        parsed = _timeline_dict(candidate)
        if isinstance(parsed.get("audioSegments"), list):
            audio_timeline = parsed
            break

    raw_segments = tracks.get("shotboard_segments") if isinstance(tracks.get("shotboard_segments"), list) else None
    if raw_segments is None:
        raw_segments = audio_timeline.get("audioSegments") if isinstance(audio_timeline.get("audioSegments"), list) else []
    segments = [
        copy.deepcopy(item) for item in raw_segments
        if isinstance(item, dict)
        and not bool(item.get("placeholder", False))
        and bool(str(item.get("audioFile") or item.get("audio_file") or "").strip() or str(item.get("audioB64") or "").strip())
    ]
    if not segments:
        return json.dumps(timeline, ensure_ascii=False), {"applied": False, "source": "none", "reason": "no_concrete_audio"}

    track_count = max(
        1,
        int(tracks.get("shotboard_track_count") or audio_timeline.get("audioTrackCount") or max((int(item.get("track", 0) or 0) + 1 for item in segments), default=1)),
    )
    timeline["audioSegments"] = segments
    timeline["audioTrackCount"] = track_count
    timeline["audioSyncMode"] = str(audio_timeline.get("audioSyncMode") or payload.get("audioSyncMode") or "timeline_audio")
    timeline["use_custom_audio"] = bool(resources.get("cine_use_custom_audio", True))
    for key in ("trackSettings", "masterBus", "selectedMixer"):
        value = audio_timeline.get(key)
        if isinstance(value, (dict, list)):
            timeline[key] = copy.deepcopy(value)
    for key in ("masterAudioGain", "masterAudioNormalize", "masterMono", "audioBusMode", "onlyFirstTrack"):
        if key in audio_timeline:
            timeline[key] = copy.deepcopy(audio_timeline[key])

    roll = resources.get("cine_roll_contract")
    if not isinstance(roll, dict):
        roll = tracks.get("roll_contract") if isinstance(tracks.get("roll_contract"), dict) else {}
    if isinstance(roll, dict) and roll:
        timeline["roll"] = copy.deepcopy(roll)
        timeline["roll_contract"] = copy.deepcopy(roll)
    timeline["audio_data"] = json.dumps({
        "audioSegments": segments,
        "audioTrackCount": track_count,
        "audioSyncMode": timeline["audioSyncMode"],
        "use_custom_audio": timeline["use_custom_audio"],
        "roll": copy.deepcopy(roll),
    }, ensure_ascii=False)
    report = {
        "applied": True,
        "source": "IAMCCS_AudioBoardArranger",
        "audio_clips": len(segments),
        "audio_tracks": track_count,
        "roll_enabled": bool(isinstance(roll, dict) and roll.get("enabled")),
        "roll_pre_frames": int(roll.get("subsequent_take_pre_frames", 0) or 0) if isinstance(roll, dict) else 0,
        "roll_post_frames": int(roll.get("post_frames", 0) or 0) if isinstance(roll, dict) else 0,
        "duration_authority": "H3 settings/Shotboard (AudioBoard does not overwrite it)",
    }
    return json.dumps(timeline, ensure_ascii=False), report


def _build_minimax_cine_linx(
    upstream_linx: Any,
    plan: dict[str, Any],
    timeline_data: Any,
    global_prompt: str,
    report: str,
) -> dict[str, Any]:
    """Pack every former planner output into one standard CineLinX cable."""
    plan_text = plan_json(plan)
    prompt_map_text = json.dumps(plan.get("prompt_map", []), ensure_ascii=False, indent=2)
    timeline = _timeline_dict(timeline_data)
    slots = plan.get("slots") if isinstance(plan.get("slots"), list) else []
    chunks = plan.get("chunks") if isinstance(plan.get("chunks"), list) else []
    audio_segments = timeline.get("audioSegments")
    if not isinstance(audio_segments, list):
        audio_segments = timeline.get("audio_segments")
    if not isinstance(audio_segments, list):
        audio_segments = []
    local_prompts = " | ".join(
        str(slot.get("prompt", "")).strip()
        for slot in slots
        if isinstance(slot, dict) and str(slot.get("prompt", "")).strip()
    )
    segment_lengths = ",".join(
        str(int(chunk.get("frame_count", 0) or 0))
        for chunk in chunks
        if isinstance(chunk, dict)
    )
    effective_duration = float(plan.get("effective_duration_seconds", 0.0) or 0.0)
    total_segments = int(plan.get("total_segments", len(chunks)) or 0)
    audio_contract = (
        copy.deepcopy(plan.get("audio_contract"))
        if isinstance(plan.get("audio_contract"), dict)
        else {}
    )
    guide_track = copy.deepcopy(plan.get("guide_track")) if isinstance(plan.get("guide_track"), dict) else {}
    longvid_active = str(plan.get("task_mode", "")).lower() == "longvid_guides"

    payload = {
        "backend_mode": "minimax_h3_shotboard",
        "pipeline_kind": "minimax_h3",
        "schema": "iamccs.minimax_h3.cine_linx",
        "schema_version": 1,
        "shotplan_schema": str(plan.get("schema", "")),
        "global_prompt": str(global_prompt or ""),
        "local_prompts": local_prompts,
        "segment_lengths": segment_lengths,
        "duration_seconds": effective_duration,
        "effective_duration_seconds": effective_duration,
        "frame_rate": int(plan.get("fps", H3_FPS) or H3_FPS),
        "width": int(plan.get("width", 0) or 0),
        "height": int(plan.get("height", 0) or 0),
        "timeline_data": timeline,
        "visual_segments": slots,
        "audioSegments": audio_segments,
        "minimax_h3_audio_contract": audio_contract,
        "minimax_h3_guide_track": guide_track,
        "minimax_h3_shotplan": plan,
    }
    outputs = {
        "shotplan": plan,
        "shotplan_json": plan_text,
        "prompt_map_json": prompt_map_text,
        "total_segments": total_segments,
        "effective_duration": effective_duration,
        "report": report,
        "global_prompt": str(global_prompt or ""),
        "local_prompts": local_prompts,
        "segment_lengths": segment_lengths,
        "timeline_data": json.dumps(timeline, ensure_ascii=False),
        "audio_timeline_json": json.dumps({"audioSegments": audio_segments}, ensure_ascii=False),
        "guide_track": guide_track,
    }
    resources = {
        "cine_payload": payload,
        "cine_global_prompt": str(global_prompt or ""),
        "cine_local_prompts": local_prompts,
        "cine_segment_lengths": segment_lengths,
        "cine_duration_seconds": effective_duration,
        "cine_frame_rate": int(plan.get("fps", H3_FPS) or H3_FPS),
        "cine_width": int(plan.get("width", 0) or 0),
        "cine_height": int(plan.get("height", 0) or 0),
        "cine_timeline_data_json": json.dumps(timeline, ensure_ascii=False),
        "cine_visual_segments_json": json.dumps(slots, ensure_ascii=False),
        "cine_audio_timeline_json": json.dumps({"audioSegments": audio_segments}, ensure_ascii=False),
        "iamccs_minimax_h3_audio_contract": audio_contract,
        "iamccs_minimax_h3_guide_track": guide_track,
        "iamccs_minimax_h3_shotplan": plan,
        "iamccs_minimax_h3_shotplan_json": plan_text,
        "iamccs_minimax_h3_prompt_map": plan.get("prompt_map", []),
        "iamccs_minimax_h3_prompt_map_json": prompt_map_text,
        "iamccs_minimax_h3_total_segments": total_segments,
        "iamccs_minimax_h3_effective_duration": effective_duration,
        "cine_report": report,
    }
    cine_linx = build_stage_linx_payload(
        upstream_linx,
        stage_name="MiniMax H3 Shotboard",
        stage_kind="minimax_h3_shot_planner",
        payload=payload,
        report=report,
        outputs=outputs,
        resources=resources,
        policies={
            "minimax_h3_chunk_source": "longvid_global_guide_clock" if longvid_active else "timeline_box_trim",
            "minimax_h3_prompt_source": str(plan.get("prompt_mapping", "global_plus_local")),
            "minimax_h3_transport": "cine_linx",
            "minimax_h3_audio_route": str(plan.get("audio_mode", "h3_native_generated")),
            "audioboard_auto_drives_h3": longvid_active,
        },
        downstream_stages=("MiniMax H3 backend", "IAMCCS_CineInfo", "IAMCCS Audioboard"),
    )
    cine_linx["mode"] = "minimax_h3_shotboard"
    return cine_linx


def _node_class(name: str):
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(f"Nodo richiesto non disponibile: {name}. Riavvia ComfyUI e verifica i custom nodes.")
    return cls


def _release_cpu_text_encoder_memory(clip) -> str:
    """Unload CLIP and evict its recently touched GGUF pages before H3 sampling."""
    try:
        import comfy.model_management as model_management

        patcher = getattr(clip, "patcher", None)
        if patcher is not None:
            model_management.unload_model_and_clones(patcher, all_devices=True)
        model_management.soft_empty_cache()
    except Exception as exc:
        LOG.warning("MiniMax H3 text-encoder unload warning: %s", exc)
    gc.collect()
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(handle)
            return "cpu text encoder unloaded; Windows working set trimmed"
        except Exception as exc:
            LOG.warning("MiniMax H3 Windows working-set trim warning: %s", exc)
    return "cpu text encoder unloaded"


def _filename_list(*keys: str, suffix: str | None = None) -> list[str]:
    values: set[str] = set()
    for key in keys:
        try:
            values.update(folder_paths.get_filename_list(key))
        except Exception:
            continue
    clean = [value for value in values if not str(value).lower().endswith(".part")]
    if suffix:
        clean = [value for value in clean if str(value).lower().endswith(suffix.lower())]
    return sorted(clean, key=lambda value: ("minimax" not in value.lower() and "h3" not in value.lower(), value.lower()))


def _options(values: list[str], fallback: str) -> list[str]:
    return values or [fallback]


def _prefer(values: list[str], keyword: str) -> list[str]:
    return sorted(values, key=lambda value: (keyword not in value.lower(), value.lower()))


def _resolve_image_path(value: str) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    direct = Path(os.path.expandvars(os.path.expanduser(raw)))
    if direct.is_file():
        return direct
    try:
        annotated = folder_paths.get_annotated_filepath(raw)
        if annotated and os.path.isfile(annotated):
            return Path(annotated)
    except Exception:
        pass
    try:
        candidate = Path(folder_paths.get_input_directory()) / raw
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    raise FileNotFoundError(f"Immagine Shotplanner MiniMax non trovata: {raw}")


def _load_image(value: str) -> torch.Tensor | None:
    path = _resolve_image_path(value)
    if path is None:
        return None
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _black_image(width: int = 64, height: int = 64) -> torch.Tensor:
    return torch.zeros((1, max(1, int(height)), max(1, int(width)), 3), dtype=torch.float32)


def _audio_silence(duration_seconds: float, sample_rate: int = 32000) -> dict[str, Any]:
    samples = max(1, int(round(max(0.01, duration_seconds) * sample_rate)))
    return {"waveform": torch.zeros((1, 2, samples), dtype=torch.float32), "sample_rate": sample_rate}


def _slice_audio(audio: dict[str, Any] | None, start_seconds: float, duration_seconds: float) -> dict[str, Any]:
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        return _audio_silence(duration_seconds)
    waveform = audio["waveform"]
    sample_rate = int(audio.get("sample_rate", 32000))
    if waveform.ndim != 3:
        raise ValueError("AUDIO deve avere waveform [B,C,S]")
    start = max(0, int(round(float(start_seconds) * sample_rate)))
    length = max(1, int(round(float(duration_seconds) * sample_rate)))
    end = start + length
    sliced = waveform[:1, :, start:min(end, waveform.shape[-1])]
    if sliced.shape[-1] < length:
        sliced = torch.nn.functional.pad(sliced, (0, length - sliced.shape[-1]))
    return {"waveform": sliced, "sample_rate": sample_rate}


def _normalise_channels(waveform: torch.Tensor, channels: int = 2) -> torch.Tensor:
    waveform = waveform[:1]
    current = waveform.shape[1]
    if current == channels:
        return waveform
    if current == 1 and channels == 2:
        return waveform.repeat(1, 2, 1)
    if current > channels:
        return waveform[:, :channels, :]
    repeats = math.ceil(channels / current)
    return waveform.repeat(1, repeats, 1)[:, :channels, :]


def _resample(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    import torchaudio

    return torchaudio.functional.resample(waveform, source_rate, target_rate)


def _safe_name(value: str, fallback: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._")
    return clean or fallback


def _bridge_directory() -> Path:
    path = Path(folder_paths.get_output_directory()) / "minimax_h3_shotboard" / "bridges"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bridge_path(render_id: str) -> Path:
    from .iamccs_h3_output_storage import context_file

    return context_file(_bridge_directory() / f"last_frame_{_safe_name(render_id, 'default')}.png")


def _save_frame(path: Path, frame: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (frame.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def _load_frame(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        array = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _find_ffmpeg() -> str | None:
    forced = os.environ.get("VHS_FORCE_FFMPEG_PATH")
    if forced and os.path.isfile(forced):
        return forced
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        value = get_ffmpeg_exe()
        if value and os.path.isfile(value):
            return value
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _write_wav(audio: dict[str, Any] | None, output: Path) -> bool:
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        return False
    waveform = audio["waveform"][:1].detach().cpu().float()
    if waveform.ndim != 3:
        return False
    pcm = np.clip(np.nan_to_num(waveform.squeeze(0).numpy().T), -1.0, 1.0)
    pcm = (pcm * 32767.0).round().astype(np.int16)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(int(pcm.shape[1]))
        handle.setsampwidth(2)
        handle.setframerate(int(audio.get("sample_rate", 32000)))
        handle.writeframes(pcm.tobytes())
    return True


def _trim_audio_frames(audio: dict[str, Any] | None, frames: int, fps: float) -> dict[str, Any] | None:
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        return audio
    sample_rate = int(audio.get("sample_rate", 32000))
    waveform = audio["waveform"]
    samples = min(max(0, int(round(float(frames) / max(0.001, fps) * sample_rate))), max(0, waveform.shape[-1] - 1))
    return {"waveform": waveform[:, :, samples:], "sample_rate": sample_rate}


def _write_extend_audio_raw_float(
    audio: dict[str, Any] | None,
    frames: int,
    fps: float,
    output: Path,
) -> tuple[bool, int, int]:
    """OBVPM-equivalent EXTEND take audio input: native-rate interleaved f32le.

    No WAV/int16 quantisation, resample, async clock correction, pad or loudness
    filter is allowed here. The H3 decoded waveform is truncated on the video
    frame clock and handed directly to the single AAC encoder for this take.
    """
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        return False, 0, 0
    waveform = audio["waveform"]
    sample_rate = max(1, int(audio.get("sample_rate", 0) or 0))
    if sample_rate <= 0:
        return False, 0, 0
    wf = waveform[0] if waveform.ndim == 3 else waveform
    if wf.ndim != 2 or int(wf.shape[0]) < 1:
        return False, 0, 0
    # Match OBVPM nodes_save._write_audio_raw: ceil, not async resampling.
    want = max(1, int(math.ceil(sample_rate / max(0.001, float(fps)) * int(frames))))
    wf = wf[..., :want].detach().to(device="cpu", dtype=torch.float32).contiguous()
    interleaved = wf.transpose(0, 1).contiguous().numpy().astype(np.float32, copy=False)
    output.write_bytes(interleaved.tobytes(order="C"))
    return True, sample_rate, int(wf.shape[0])


def _encode_images(
    images: torch.Tensor,
    audio: dict[str, Any] | None,
    fps: float,
    output: Path,
    *,
    audio_policy: str = "legacy",
) -> None:
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non trovato: impossibile salvare i segmenti MiniMax H3")
    if not torch.is_tensor(images) or images.ndim != 4 or images.shape[0] < 1:
        raise ValueError("images deve essere un batch IMAGE [T,H,W,C]")
    if int(images.shape[-1]) < 3:
        raise ValueError(f"images deve avere almeno tre canali RGB, shape ricevuta: {tuple(images.shape)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="minimax_h3_segment_") as temp:
        temp_path = Path(temp)
        exact_audio = str(audio_policy or "legacy").strip().lower() == "extend_exact_float"
        wav_path = temp_path / "audio.wav"
        raw_audio_path = temp_path / "audio.f32le"
        height = int(images.shape[1])
        width = int(images.shape[2])
        total_frames = int(images.shape[0])
        exact_duration = total_frames / max(0.001, float(fps))
        if exact_audio:
            has_audio, audio_rate, audio_channels = _write_extend_audio_raw_float(
                audio, total_frames, fps, raw_audio_path
            )
        else:
            has_audio = _write_wav(audio, wav_path)
            audio_rate = int(audio.get("sample_rate", 32000)) if isinstance(audio, dict) else 32000
            audio_channels = (
                int(audio["waveform"].shape[-2])
                if isinstance(audio, dict) and torch.is_tensor(audio.get("waveform"))
                else 2
            )
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", f"{float(fps):.6f}", "-i", "pipe:0",
        ]
        if has_audio:
            if exact_audio:
                command += [
                    "-f", "f32le", "-ar", str(audio_rate), "-ac", str(audio_channels),
                    "-i", str(raw_audio_path),
                ]
            else:
                command += ["-i", str(wav_path)]
        command += ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
        if has_audio:
            if exact_audio:
                # Match OBVPM's take saver: native sample rate, one AAC encode,
                # no aresample=async/apad/atrim and no intermediate int16 WAV.
                command += ["-c:a", "aac"]
            else:
                # Legacy behaviour remains untouched for every non-EXTEND mode.
                command += [
                    "-af",
                    f"aresample=48000:async=1:first_pts=0,apad,atrim=duration={exact_duration:.9f}",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                ]
        command += ["-movflags", "+faststart", str(output)]
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            if process.stdin is None:
                raise RuntimeError("ffmpeg raw-video stdin non disponibile")
            for index, frame in enumerate(images):
                source = frame[..., :3].detach().to(device="cpu")
                if source.dtype == torch.uint8:
                    rgb = source.contiguous().numpy()
                else:
                    rgb = (
                        source.to(dtype=torch.float32)
                        .nan_to_num(nan=0.0, posinf=1.0, neginf=0.0)
                        .clamp_(0.0, 1.0)
                        .mul_(255.0)
                        .round_()
                        .to(dtype=torch.uint8)
                        .contiguous()
                        .numpy()
                    )
                process.stdin.write(rgb.tobytes())
                if index == 0 or (index + 1) % 24 == 0 or index + 1 == total_frames:
                    LOG.info("MiniMax H3 streaming video encode | %d/%d frames", index + 1, total_frames)
            process.stdin.close()
            error_bytes = process.stderr.read() if process.stderr is not None else b""
            if process.stderr is not None:
                process.stderr.close()
            return_code = process.wait()
        except Exception:
            process.kill()
            process.wait()
            raise
        if return_code != 0:
            error = error_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg segment encode failed: {error or f'exit {return_code}'}")


EXTEND_SOFT_AUDIO_DEFAULT_MS = 15.0
EXTEND_BOUNDARY_POLISH_DEFAULT_MS = 3.0
EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH = 1.0


def _extend_soft_audio_context_path(segment_path: Path) -> Path:
    return segment_path.with_suffix(segment_path.suffix + ".extend_soft_audio.npz")


def _save_extend_soft_audio_context(segment_path: Path, context: dict[str, Any] | None) -> Path | None:
    if not isinstance(context, dict) or not torch.is_tensor(context.get("waveform")):
        return None
    wave = context["waveform"]
    wave = wave[0] if wave.ndim == 3 else wave
    if wave.ndim != 2 or int(wave.shape[-1]) < 2:
        return None
    rate = max(1, int(context.get("sample_rate", 0) or 0))
    if rate <= 0:
        return None
    path = _extend_soft_audio_context_path(segment_path)
    np.savez_compressed(
        path,
        waveform=wave.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy(),
        sample_rate=np.asarray([rate], dtype=np.int32),
        duration_ms=np.asarray([float(context.get("duration_ms", wave.shape[-1] / rate * 1000.0))], dtype=np.float32),
    )
    return path


def _load_extend_soft_audio_context(segment_path: Path) -> tuple[np.ndarray, int] | None:
    path = _extend_soft_audio_context_path(segment_path)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            wave = np.asarray(data["waveform"], dtype=np.float32)
            rate = int(np.asarray(data["sample_rate"]).reshape(-1)[0])
    except Exception:
        LOG.warning("EXTEND Soft-AV audio context unreadable | %s", path, exc_info=True)
        return None
    if wave.ndim != 2 or wave.shape[-1] < 2 or rate <= 0:
        return None
    return np.ascontiguousarray(wave), rate


def _resample_extend_soft_audio_context(
    wave: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample hidden EXTEND Soft-AV PCM to the master take rate.

    New Phase 9.3 renders should normally never need this because R38B now
    preserves EXTEND audio at its native H3 rate.  It remains as a strict
    compatibility path for older 48 kHz R38B segments and alternate delivery
    routes.  PyAV is used so the conversion follows the same float-planar
    resampling family as the EXTEND master decoder.
    """
    source_rate = int(source_rate)
    target_rate = int(target_rate)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("EXTEND Soft-AV resample requires positive sample rates")
    wave = np.ascontiguousarray(wave, dtype=np.float32)
    if source_rate == target_rate:
        return wave
    if wave.ndim != 2 or int(wave.shape[0]) not in {1, 2, 6}:
        raise ValueError(f"EXTEND Soft-AV unsupported PCM shape for resample: {wave.shape}")
    import av

    layout = {1: "mono", 2: "stereo", 6: "5.1"}[int(wave.shape[0])]
    frame = av.AudioFrame.from_ndarray(wave, format="fltp", layout=layout)
    frame.sample_rate = source_rate
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout=layout, rate=target_rate
    )
    chunks: list[np.ndarray] = []
    converted = resampler.resample(frame)
    if converted is not None:
        if not isinstance(converted, list):
            converted = [converted]
        chunks.extend(np.asarray(one.to_ndarray(), dtype=np.float32) for one in converted)
    flushed = resampler.resample(None)
    if flushed is not None:
        if not isinstance(flushed, list):
            flushed = [flushed]
        chunks.extend(np.asarray(one.to_ndarray(), dtype=np.float32) for one in flushed)
    if not chunks:
        raise RuntimeError("EXTEND Soft-AV PyAV resampler returned no samples")
    return np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)


def _decode_extend_audio_part_obvpm(path: Path) -> tuple[np.ndarray, int, str]:
    """Decode one take exactly like OBVPM preview_route._decode_audio.

    The AAC stream is decoded with PyAV, resampled only to its OWN declared
    sample rate/layout, flushed, and returned as planar float32 [C,T].  No
    forced 48 kHz conversion and no ffmpeg async clock correction occurs.
    """
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise RuntimeError(f"EXTEND take has no audio stream: {path.name}")
        stream = container.streams.audio[0]
        sample_rate = int(stream.codec_context.sample_rate or 0)
        if sample_rate <= 0:
            raise RuntimeError(f"EXTEND take has no valid audio sample rate: {path.name}")
        channels = int(stream.codec_context.channels or 2)
        layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout=layout, rate=sample_rate
        )
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                chunks.append(np.asarray(rf.to_ndarray(), dtype=np.float32))
        for rf in resampler.resample(None):
            chunks.append(np.asarray(rf.to_ndarray(), dtype=np.float32))
    if not chunks:
        raise RuntimeError(f"EXTEND take decoded no audio samples: {path.name}")
    return np.concatenate(chunks, axis=1), sample_rate, layout


def _build_extend_audio_wave_master(
    paths: list[Path],
    frame_counts: list[int],
    *,
    declick_ms: float = 5.0,
    soft_av_ms: float = EXTEND_SOFT_AUDIO_DEFAULT_MS,
    boundary_polish_ms: float = EXTEND_BOUNDARY_POLISH_DEFAULT_MS,
    boundary_polish_strength: float = EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH,
) -> tuple[np.ndarray, int, str]:
    """Build the EXTEND master audio with hidden-context Soft AV seams.

    Phase 9.2 keeps the Phase 9.1 OBVPM-style native PCM decode/one-AAC
    contract, but changes the INTERNAL seam treatment.  When child B has a
    saved hidden-head context, the last ``soft_av_ms`` of A is handed over to
    that time-corresponding child context using equal-power/qsin amplitudes.
    The visible child then receives a duration-preserving micro-polish: its
    first sample is matched to the just-completed handover and that correction
    decays to zero over ``boundary_polish_ms``.  This removes the remaining
    sample/slope step without overlap, silence, or any video operation.

    If a context sidecar is missing, fall back only for that seam to the
    conservative Phase 9.1 5 ms cos^2 taper on both visible parts.
    """
    if len(paths) != len(frame_counts):
        raise ValueError("EXTEND audio master needs one frame count per segment")
    parts: list[np.ndarray] = []
    sample_rate: int | None = None
    layout: str | None = None
    channels: int | None = None
    for path, frame_count in zip(paths, frame_counts):
        wave, rate, this_layout = _decode_extend_audio_part_obvpm(path)
        if sample_rate is None:
            sample_rate = int(rate)
            layout = this_layout
            channels = int(wave.shape[0])
        elif int(rate) != sample_rate or int(wave.shape[0]) != channels:
            raise RuntimeError(
                "EXTEND audio takes disagree on native format: "
                f"{path.name}={rate}Hz/{wave.shape[0]}ch, expected "
                f"{sample_rate}Hz/{channels}ch"
            )
        want = max(1, int(round(float(frame_count) / H3_FPS * sample_rate)))
        if int(wave.shape[1]) < want:
            raise RuntimeError(
                f"EXTEND audio take {path.name} is short: decoded={wave.shape[1]} "
                f"samples, need={want} from {frame_count}f"
            )
        parts.append(np.asarray(wave[..., :want].copy(), dtype=np.float32))

    if sample_rate is None or layout is None or not parts:
        raise RuntimeError("EXTEND audio master has no decoded PCM")

    soft_count = 0
    fallback_count = 0
    for child_index in range(1, len(parts)):
        previous = parts[child_index - 1]
        child = parts[child_index]
        context_bundle = _load_extend_soft_audio_context(paths[child_index])
        applied = False
        if context_bundle is not None:
            context, context_rate = context_bundle
            if int(context.shape[0]) == int(previous.shape[0]):
                if int(context_rate) != int(sample_rate):
                    try:
                        original_rate = int(context_rate)
                        context = _resample_extend_soft_audio_context(
                            context, original_rate, int(sample_rate)
                        )
                        context_rate = int(sample_rate)
                        LOG.info(
                            "EXTEND Soft-AV context rate conformed | child=%s | %dHz->%dHz | channels=%d",
                            paths[child_index].name, original_rate, int(sample_rate), int(context.shape[0]),
                        )
                    except Exception:
                        LOG.warning(
                            "EXTEND Soft-AV context resample failed | child=%s | context=%dHz | master=%dHz",
                            paths[child_index].name, int(context_rate), int(sample_rate), exc_info=True,
                        )
                if int(context_rate) == int(sample_rate):
                    max_soft = max(0, int(round(float(soft_av_ms) / 1000.0 * sample_rate)))
                    n = min(max_soft, int(context.shape[-1]), int(previous.shape[-1]))
                    if n > 1:
                        # Run & Gun Soft AV semantics: outgoing A converges into the
                        # FINAL, same-time hidden audio head of B. FFmpeg qsin/qsin
                        # is an equal-power cos/sin pair. The B visible head is NOT
                        # faded; it continues from its own hidden context.
                        theta = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float64)
                        out_gain = np.cos(theta).astype(np.float32)
                        in_gain = np.sin(theta).astype(np.float32)
                        previous[..., -n:] = (
                            previous[..., -n:] * out_gain
                            + context[..., -n:] * in_gain
                        )
                        soft_count += 1
                        applied = True

                        # Phase B audio-only boundary polish.  The Soft-AV
                        # handover ends on B's hidden same-time context, while
                        # the next sample comes from B's visible decode.  They
                        # are generated by the same child but can still differ
                        # by a tiny DC/phase step.  Match ONLY the first visible
                        # sample to the preceding master endpoint and decay the
                        # correction to zero over a few milliseconds.  Duration
                        # and video are untouched; no samples are inserted or
                        # removed and no fade to silence is introduced.
                        polish_ms = max(0.0, min(20.0, float(boundary_polish_ms)))
                        polish_strength = max(0.0, min(1.0, float(boundary_polish_strength)))
                        polish_n = min(
                            max(0, int(round(polish_ms / 1000.0 * sample_rate))),
                            int(child.shape[-1]),
                        )
                        jump_before = float(np.max(np.abs(child[..., :1] - previous[..., -1:])))
                        jump_after = jump_before
                        if polish_n > 1 and polish_strength > 0.0:
                            delta = previous[..., -1:] - child[..., :1]
                            decay = (
                                np.cos(np.linspace(0.0, np.pi / 2.0, polish_n, dtype=np.float64)) ** 2
                            ).astype(np.float32)
                            child[..., :polish_n] = (
                                child[..., :polish_n]
                                + delta * (decay[np.newaxis, :] * polish_strength)
                            )
                            jump_after = float(np.max(np.abs(child[..., :1] - previous[..., -1:])))
                        LOG.info(
                            "EXTEND Soft-AV audio seam | seam=%d/%d | policy=hidden_child_context_qsin | samples=%d | rate=%d | ms=%.3f",
                            child_index, len(parts) - 1, n, sample_rate, n / sample_rate * 1000.0,
                        )
                        LOG.info(
                            "EXTEND audio boundary polish | seam=%d/%d | ms=%.3f | strength=%.3f | samples=%d | jump_before=%.8f | jump_after=%.8f",
                            child_index, len(parts) - 1, polish_ms, polish_strength, polish_n, jump_before, jump_after,
                        )
            if not applied and int(context.shape[0]) != int(previous.shape[0]):
                LOG.warning(
                    "EXTEND Soft-AV context channel mismatch | child=%s | context=%dch | master=%dch",
                    paths[child_index].name, int(context.shape[0]), int(previous.shape[0]),
                )
        if not applied:
            # Missing/malformed context: preserve the known-safe Phase 9.1
            # behaviour for this seam only rather than silently hard-cutting.
            n = min(
                max(0, int(round(float(declick_ms) / 1000.0 * sample_rate))),
                int(previous.shape[-1]) // 2, int(child.shape[-1]) // 2,
            )
            if n > 1:
                ramp = np.cos(np.linspace(0.0, np.pi / 2.0, n)) ** 2
                previous[..., -n:] *= ramp.astype(np.float32)
                child[..., :n] *= ramp[::-1].astype(np.float32)
            fallback_count += 1
            LOG.warning(
                "EXTEND Soft-AV audio seam fallback | seam=%d/%d | policy=cos2_declick | child=%s",
                child_index, len(parts) - 1, paths[child_index].name,
            )

    LOG.info(
        "EXTEND audio master seam summary | soft_av=%d | fallback_declick=%d | seams=%d",
        soft_count, fallback_count, max(0, len(parts) - 1),
    )
    return np.concatenate(parts, axis=1), sample_rate, layout


def _mux_extend_video_audio_obvpm(
    video_path: Path,
    output: Path,
    wave: np.ndarray,
    sample_rate: int,
    layout: str,
) -> None:
    """Mux video + one continuous AAC track using OBVPM's PyAV pattern."""
    import av

    output.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path)) as source, av.open(
        str(output), mode="w", options={"movflags": "+faststart"}
    ) as target:
        if not source.streams.video:
            raise RuntimeError("EXTEND temporary master has no video stream")
        vin = source.streams.video[0]
        vout = target.add_stream_from_template(template=vin)
        aout = target.add_stream("aac", rate=int(sample_rate), layout=layout)
        for packet in source.demux(vin):
            if packet.dts is None:
                continue
            packet.stream = vout
            target.mux(packet)
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(wave, dtype=np.float32),
            format="fltp",
            layout=layout,
        )
        frame.sample_rate = int(sample_rate)
        frame.pts = 0
        target.mux(aout.encode(frame))
        target.mux(aout.encode())

def _build_locked_audio_wave_master(paths: list[Path], frame_counts: list[int]) -> tuple[np.ndarray, int, str]:
    parts = []
    rate = 0
    channels = 0
    for path, frames in zip(paths, frame_counts):
        with np.load(path.with_suffix(path.suffix + ".locked_audio.npz"), allow_pickle=False) as saved:
            wave = np.array(saved["waveform"], dtype=np.float32, copy=True)
            current_rate = int(saved["sample_rate"])
        if wave.ndim != 2 or wave.shape[0] not in {1, 2} or current_rate <= 0:
            raise ValueError(f"Invalid locked PCM sidecar: {path.name}")
        if parts and (current_rate != rate or wave.shape[0] != channels):
            raise ValueError("Locked audio segments must share one sample rate and channel layout")
        rate, channels = current_rate, wave.shape[0]
        wanted = int(round(frames * rate / H3_FPS))
        if wave.shape[-1] != wanted:
            raise ValueError(f"Locked PCM duration differs from video: {path.name}")
        parts.append(wave)
    return np.concatenate(parts, axis=1), rate, "mono" if channels == 1 else "stereo"


def _concat_videos(
    paths: list[Path],
    output: Path,
    *,
    audio_edge_fade_ms: float = 20.0,
    audio_join_policy: str = "legacy_filter",
    extend_soft_av_ms: float = EXTEND_SOFT_AUDIO_DEFAULT_MS,
    extend_boundary_polish_ms: float = EXTEND_BOUNDARY_POLISH_DEFAULT_MS,
    extend_boundary_polish_strength: float = EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH,
) -> None:
    """Join H3 delivery segments with exact video cuts and one audio master.

    ``legacy_filter`` preserves the existing independent-shot behaviour.
    ``extend_soft_av`` is the Phase 9.2 EXTEND audio policy: decode each
    delivered segment to exact native PCM, use the child hidden-head audio as
    a qsin/equal-power handover source at each seam, concatenate sample-
    accurately, and AAC encode once. ``sample_exact_declick`` remains accepted
    as the Phase 9.1 compatibility fallback. Video is identical in all policies.
    """
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non trovato: impossibile concatenare i segmenti MiniMax H3")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Segmenti mancanti: " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(paths) == 1:
        # A one-shot programme is already the exact native master.  Sending it
        # through the concat demuxer needlessly re-encodes AAC and may expose
        # H.264/AAC encoder priming as a one-frame A/V offset.  Preserve the
        # locked custom-audio timing and the native pixels byte-for-byte.
        shutil.copy2(paths[0], output)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        list_path = Path(handle.name)
        for path in paths:
            handle.write("file '" + str(path).replace("'", "'\\''") + "'\n")
    try:
        frame_counts: list[int] = []
        try:
            frame_counts = [_read_segment_frame_count(path) for path in paths]
        except Exception:
            # Legacy segments may pre-date the sidecar metadata.  They still
            # concatenate safely, only without boundary-aware micro-fades.
            frame_counts = []

        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        ]
        if frame_counts and len(frame_counts) == len(paths):
            # Do not stream-copy independent MP4 timelines. H.264 encoder
            # delay and non-zero segment PTS can make the concat demuxer hold
            # the last frame for roughly one second before the next chunk.
            # Decode each input through one exact frame clock, but never scale
            # a later FLF segment at the seam: a stale canvas is an error and
            # must be regenerated from the current Shotboard truth.
            _require_identical_segment_canvas(paths)
            for path in paths:
                command += ["-i", str(path)]

            _audio_policy = str(audio_join_policy or "legacy_filter").strip().lower()
            sample_exact_audio = _audio_policy in {"sample_exact_declick", "extend_soft_av", "locked_master"}
            master_wave: np.ndarray | None = None
            master_audio_rate = 0
            master_audio_layout = "stereo"
            video_only_path: Path | None = None
            if _audio_policy == "locked_master":
                master_wave, master_audio_rate, master_audio_layout = _build_locked_audio_wave_master(paths, frame_counts)
            elif sample_exact_audio:
                master_wave, master_audio_rate, master_audio_layout = _build_extend_audio_wave_master(
                    paths, frame_counts,
                    declick_ms=float(audio_edge_fade_ms),
                    soft_av_ms=float(extend_soft_av_ms),
                    boundary_polish_ms=float(extend_boundary_polish_ms),
                    boundary_polish_strength=float(extend_boundary_polish_strength),
                )

            filters: list[str] = []
            labels: list[str] = []
            video_labels: list[str] = []
            for index in range(len(paths)):
                label = f"vsrc{index}"
                filters.append(
                    f"[{index}:v]setpts=PTS-STARTPTS,"
                    f"format=yuv420p[{label}]"
                )
                video_labels.append(label)
            filters.append(
                f"{''.join(f'[{label}]' for label in video_labels)}"
                f"concat=n={len(video_labels)}:v=1:a=0[vjoined]"
            )
            exact_duration = sum(frame_counts) / H3_FPS
            if sample_exact_audio:
                command += [
                    "-filter_complex", ";".join(filters),
                    "-map", "[vjoined]", "-an",
                ]
            else:
                edge_seconds = max(0.0, min(0.100, float(audio_edge_fade_ms) / 1000.0))
                for index, frame_count in enumerate(frame_counts):
                    duration = max(1.0 / H3_FPS, float(frame_count) / H3_FPS)
                    fade = min(edge_seconds, duration / 4.0)
                    chain = (
                        f"[{index}:a]aresample=48000:async=1:first_pts=0,"
                        f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        f"atrim=duration={duration:.9f},asetpts=PTS-STARTPTS"
                    )
                    if edge_seconds > 0 and index > 0:
                        chain += f",afade=t=in:st=0:d={fade:.9f}:curve=qsin"
                    if edge_seconds > 0 and index + 1 < len(paths):
                        chain += (
                            f",afade=t=out:st={max(0.0, duration - fade):.9f}:"
                            f"d={fade:.9f}:curve=qsin"
                        )
                    label = f"acut{index}"
                    filters.append(f"{chain}[{label}]")
                    labels.append(label)
                audio_inputs = "".join(f"[{label}]" for label in labels)
                filters.append(
                    f"{audio_inputs}concat=n={len(labels)}:v=0:a=1,"
                    "loudnorm=I=-16:LRA=11:TP=-1.5,"
                    f"apad,atrim=duration={exact_duration:.9f}[amaster]"
                )
                command += [
                    "-filter_complex", ";".join(filters),
                    "-map", "[vjoined]", "-map", "[amaster]",
                ]
            if sample_exact_audio:
                tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                video_only_path = Path(tmp_video.name)
                tmp_video.close()
                video_only_path.unlink(missing_ok=True)
                command += [
                    "-frames:v", str(sum(frame_counts)), "-r", f"{H3_FPS:.6f}",
                    "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "16", "-pix_fmt", "yuv420p", "-t", f"{exact_duration:.9f}",
                    "-movflags", "+faststart", str(video_only_path),
                ]
            else:
                command += [
                    "-frames:v", str(sum(frame_counts)), "-r", f"{H3_FPS:.6f}",
                    "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-b:a", "192k", "-ar", "48000", "-t", f"{exact_duration:.9f}",
                    "-movflags", "+faststart", str(output),
                ]
        else:
            command += ["-f", "concat", "-safe", "0", "-i", str(list_path)]
            command += [
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(output),
            ]
        result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr.strip() or result.stdout.strip()}")
        if (
            'sample_exact_audio' in locals() and sample_exact_audio
            and video_only_path is not None and master_wave is not None
        ):
            _mux_extend_video_audio_obvpm(
                video_only_path, output, master_wave,
                master_audio_rate, master_audio_layout,
            )
    finally:
        list_path.unlink(missing_ok=True)
        try:
            if 'video_only_path' in locals() and video_only_path is not None:
                video_only_path.unlink(missing_ok=True)
        except Exception:
            pass


def _continuation_soft_context_path(
    output_folder: Path, base_name: str, render_id: str, stage_label: str,
) -> Path:
    return (
        output_folder / "_iamccs_continuation_soft_av_cache" /
        f"{base_name}_{render_id}_{stage_label}_incoming_context.mp4"
    )


def _soften_outgoing_segment_with_context(
    previous: Path,
    context: Path,
    output: Path,
    *,
    video_frames: int,
    video_curve: str,
    audio_ms: float,
    fps: float,
) -> dict[str, Any]:
    """Build one duration-preserving outgoing segment for a Soft AV boundary.

    ``context`` is the final time-corresponding portion of the incoming clip's
    hidden AV head. Only the outgoing segment is rewritten: its last frames and
    samples are replaced by context-aligned blends, while the incoming visible
    clip stays byte-for-byte authored and the programme length remains exact.
    """
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non trovato: impossibile creare il join Continuation Soft AV")
    if not previous.is_file() or not context.is_file():
        raise FileNotFoundError(f"Soft AV input missing: previous={previous}, context={context}")
    previous_frames = _read_segment_frame_count(previous)
    context_frames = _read_segment_frame_count(context)
    requested = max(0, min(16, int(video_frames)))
    blend_frames = min(requested, previous_frames - 1, context_frames)
    _require_identical_segment_canvas([previous, context])
    fps = max(1.0, float(fps))
    previous_duration = previous_frames / fps
    context_duration = context_frames / fps
    audio_seconds = min(
        max(0.0, float(audio_ms) / 1000.0),
        previous_duration / 4.0,
        context_duration,
    )
    if blend_frames < 1 and audio_seconds <= 0:
        shutil.copy2(previous, output)
        _write_segment_metadata(output, previous_frames, fps, "soft_av_disabled")
        return {"video_frames": 0, "audio_ms": 0.0, "curve": str(video_curve), "frame_count": previous_frames}

    if blend_frames > 0:
        previous_prefix_frames = previous_frames - blend_frames
        context_start_frame = context_frames - blend_frames
        x = f"((N+1)/{blend_frames + 1})"
        if str(video_curve or "smoothstep").strip().lower() == "linear":
            weight = x
            resolved_curve = "linear"
        else:
            weight = f"({x}*{x}*(3-2*{x}))"
            resolved_curve = "smoothstep"
        blend_expr = f"A*(1-{weight})+B*{weight}"
        filters = [
            "[0:v]setpts=PTS-STARTPTS,format=yuv420p[vprev]",
            "[1:v]setpts=PTS-STARTPTS,format=yuv420p[vctx]",
            f"[vprev]split=2[vprefixsrc][vtailsrc]",
            f"[vprefixsrc]trim=end_frame={previous_prefix_frames},setpts=PTS-STARTPTS[vprefix]",
            f"[vtailsrc]trim=start_frame={previous_prefix_frames},setpts=PTS-STARTPTS[vtail]",
            f"[vctx]trim=start_frame={context_start_frame}:end_frame={context_frames},setpts=PTS-STARTPTS[vhead]",
            f"[vtail][vhead]blend=all_expr='{blend_expr}':shortest=1[vblend]",
            "[vprefix][vblend]concat=n=2:v=1:a=0[vout]",
        ]
    else:
        resolved_curve = "smoothstep"
        filters = ["[0:v]setpts=PTS-STARTPTS,format=yuv420p[vout]"]
    if audio_seconds > 0:
        previous_audio_prefix = max(0.0, previous_duration - audio_seconds)
        context_audio_start = max(0.0, context_duration - audio_seconds)
        filters.extend([
            "[0:a]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[aprev]",
            "[1:a]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[actx]",
            "[aprev]asplit=2[aprefixsrc][atailsrc]",
            f"[aprefixsrc]atrim=end={previous_audio_prefix:.9f},asetpts=PTS-STARTPTS[aprefix]",
            f"[atailsrc]atrim=start={previous_audio_prefix:.9f}:duration={audio_seconds:.9f},asetpts=PTS-STARTPTS[atail]",
            f"[actx]atrim=start={context_audio_start:.9f}:duration={audio_seconds:.9f},asetpts=PTS-STARTPTS[ahead]",
            f"[atail][ahead]acrossfade=d={audio_seconds:.9f}:c1=qsin:c2=qsin[ablend]",
            "[aprefix][ablend]concat=n=2:v=0:a=1,apad," +
            f"atrim=duration={previous_duration:.9f}[aout]",
        ])
    else:
        filters.append(
            "[0:a]aresample=48000:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=duration={previous_duration:.9f},asetpts=PTS-STARTPTS[aout]"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-i", str(previous), "-i", str(context),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-frames:v", str(previous_frames), "-r", f"{fps:.6f}", "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{previous_duration:.9f}",
        "-movflags", "+faststart", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg Continuation Soft AV failed: {result.stderr.strip() or result.stdout.strip()}")
    _write_segment_metadata(
        output, previous_frames, fps, "context_aligned_soft_av_outgoing",
        provenance={
            "source_segment": _portable_output_path(previous),
            "incoming_hidden_context_asset": context.name,
            "incoming_hidden_context_consumed": True,
            "video_frames": blend_frames,
            "video_curve": resolved_curve,
            "audio_ms": round(audio_seconds * 1000.0, 3),
            "duration_preserved": True,
        },
    )
    return {
        "video_frames": blend_frames,
        "audio_ms": round(audio_seconds * 1000.0, 3),
        "curve": resolved_curve,
        "frame_count": previous_frames,
    }


def _segment_meta_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".iamccs.json")


def _continuation_chain_sidecar(checkpoint_path: Path) -> Path:
    """Sidecar carrying media lineage for external run-and-gun continuation."""
    return Path(checkpoint_path).with_suffix(".chain.json")


def _portable_output_path(path: Path | str) -> str:
    root = Path(folder_paths.get_output_directory()).resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_output_media_path(value: Any) -> Path:
    path = Path(str(value or "").strip())
    if not path.is_absolute():
        path = Path(folder_paths.get_output_directory()) / path
    return path.resolve()


def _infer_continuation_chain_from_output(checkpoint: Path) -> dict[str, Any] | None:
    """Retrofit lineage for checkpoints created before .chain.json existed.

    Native checkpoint media already carries IAMCCS provenance beside each MP4.
    The external AV filename is ``<render_id>_<clip_index:05d>.safetensors``;
    use that render id to find the original per-segment native assets.  This is
    intentionally a fallback only, so modern explicit chain sidecars stay the
    source of truth.
    """
    stem = checkpoint.stem
    match = re.match(r"^(.*)_([0-9]{5})$", stem)
    render_hint = match.group(1) if match else stem
    output_root = Path(folder_paths.get_output_directory()).resolve()
    candidates: list[tuple[int, int, Path]] = []
    try:
        metadata_files = output_root.rglob(f"*{render_hint}*.mp4.iamccs.json")
        for meta_path in metadata_files:
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            provenance = None
            if isinstance(payload, dict):
                # v1 IAMCCS segment sidecars have always written this block as
                # `generation`. Accept the short-lived `provenance` spelling as
                # a compatibility fallback for developer builds.
                provenance = payload.get("generation")
                if not isinstance(provenance, dict):
                    provenance = payload.get("provenance")
            if not isinstance(provenance, dict):
                continue
            if str(provenance.get("render_id", "") or "") != render_hint:
                continue
            # Per-segment Native Checkpoint metadata carries segment_index.
            # Master/delivery files are deliberately ignored to avoid duplicate
            # programme material in a reconstructed lineage.
            if "segment_index" not in provenance:
                continue
            media_text = str(meta_path)[:-len(".iamccs.json")]
            media_path = Path(media_text)
            if not media_path.is_file():
                continue
            stage = str(provenance.get("stage", "") or "").lower()
            # Prefer the Native Checkpoint segment that produced the latent.
            # R38B/LTX/other delivery copies may share the render id but should
            # not silently replace the native lineage before B has finished its
            # own delivery pass.
            delivery_stage = (
                "pixel_refine" in stage or "native_windowed" in stage
                or "ltx" in stage or stage.endswith("_master")
            )
            candidates.append((
                int(provenance.get("segment_index", 0) or 0),
                1 if delivery_stage else 0,
                media_path.resolve(),
            ))
    except Exception as exc:
        LOG.warning("MiniMax H3 continuation lineage fallback scan failed | %s", exc)
        return None

    if not candidates:
        return None
    # Keep one media asset per segment index; a retry with the same render id
    # should not duplicate a segment in the cumulative master.
    by_index: dict[int, Path] = {}
    for index, delivery_rank, path in sorted(candidates, key=lambda item: (item[0], item[1], str(item[2]))):
        del delivery_rank
        by_index.setdefault(index, path)
    segments = [by_index[index] for index in sorted(by_index)]
    payload = {
        "schema": "iamccs.minimax_h3.continuation_chain.v1",
        "chain_id": render_hint,
        "checkpoint": _portable_output_path(checkpoint),
        "segments": [_portable_output_path(path) for path in segments],
        "master_path": "",
        "parent_checkpoint": "",
        "retrofitted": True,
        "resolved_checkpoint": checkpoint,
        "resolved_segments": segments,
    }
    try:
        sidecar = _continuation_chain_sidecar(checkpoint)
        serializable = {k: v for k, v in payload.items() if not k.startswith("resolved_")}
        sidecar.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        LOG.info(
            "MiniMax H3 continuation chain retrofitted | checkpoint=%s | render=%s | segments=%d",
            checkpoint, render_hint, len(segments),
        )
    except Exception as exc:
        LOG.warning("MiniMax H3 continuation chain retrofit could not write sidecar | %s", exc)
    return payload


def _load_continuation_chain(checkpoint_value: Any, _seen: set[Path] | None = None) -> dict[str, Any] | None:
    """Read original-segment lineage saved beside an IAMCCS AV checkpoint."""
    raw = str(checkpoint_value or "").strip()
    if not raw:
        return None
    checkpoint = _resolve_output_media_path(raw)
    _seen = set() if _seen is None else _seen
    if checkpoint in _seen:
        LOG.warning("MiniMax H3 continuation chain cycle ignored | checkpoint=%s", checkpoint)
        return None
    _seen.add(checkpoint)
    sidecar = _continuation_chain_sidecar(checkpoint)
    if not sidecar.is_file():
        return _infer_continuation_chain_from_output(checkpoint)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as exc:
        LOG.warning("MiniMax H3 continuation chain sidecar unreadable | %s | %s", sidecar, exc)
        return None
    if not isinstance(payload, dict) or payload.get("schema") != "iamccs.minimax_h3.continuation_chain.v1":
        return None
    if payload.get("archived_master") is True:
        from .iamccs_h3_output_storage import archived_continuation_master

        master = archived_continuation_master(payload)
        if master is None:
            LOG.warning("MiniMax H3 continuation archive unavailable | checkpoint=%s", checkpoint)
            return None
        return {**payload, "resolved_checkpoint": checkpoint, "resolved_segments": [master],
                "resolved_soft_segments": [master], "resolved_master": master}
    paths: list[Path] = []
    missing_media = False
    for item in payload.get("segments", []):
        try:
            candidate = _resolve_output_media_path(item)
        except Exception:
            missing_media = True
            continue
        if candidate.is_file():
            paths.append(candidate)
        else:
            missing_media = True
    # Repair/extend early v1 sidecars that stored only the current clip even
    # though parent_checkpoint was present. Recursing through original MP4
    # assets keeps A+B(+C) lossless and also makes already-created B checkpoints
    # usable without deleting their preview or manifest.
    parent_value = payload.get("parent_checkpoint")
    if missing_media or not paths:
        # Old manifests may still have the complete movie even if their pieces
        # are gone. A child-only preview must never stand in for a full chain.
        if payload.get("master_path"):
            master = _resolve_output_media_path(payload["master_path"])
            if master.is_file():
                try:
                    metadata = json.loads(_segment_meta_path(master).read_text(encoding="utf-8"))
                    generation = metadata.get("generation", {})
                except (OSError, ValueError, AttributeError):
                    generation = {}
                cumulative = isinstance(generation, dict) and generation.get("run_and_gun") is True
                if not parent_value or cumulative:
                    return {**payload, "resolved_checkpoint": checkpoint, "resolved_segments": [master],
                            "resolved_soft_segments": [master], "resolved_master": master}
        if missing_media:
            LOG.warning("MiniMax H3 continuation chain incomplete | checkpoint=%s", checkpoint)
            return None
    if parent_value:
        parent_chain = _load_continuation_chain(parent_value, _seen)
        if isinstance(parent_chain, dict):
            inherited = list(parent_chain.get("resolved_segments") or [])
            deduped: list[Path] = []
            seen_media: set[Path] = set()
            for candidate in inherited + paths:
                resolved = candidate.resolve()
                if resolved not in seen_media:
                    seen_media.add(resolved)
                    deduped.append(resolved)
            paths = deduped
    if not paths:
        return None
    result = dict(payload)
    result["resolved_checkpoint"] = checkpoint
    result["resolved_segments"] = paths
    soft_paths: list[Path] = []
    for item in payload.get("soft_segments", []):
        try:
            candidate = _resolve_output_media_path(item)
        except Exception:
            continue
        if candidate.is_file():
            soft_paths.append(candidate)
    # Soft lineage is optional and append-only. Old checkpoints deliberately
    # fall back to their original segments, so the first new Soft AV boundary
    # can upgrade a legacy A checkpoint without migration.
    result["resolved_soft_segments"] = soft_paths if len(soft_paths) == len(paths) else list(paths)
    master = payload.get("master_path")
    if master:
        try:
            result["resolved_master"] = _resolve_output_media_path(master)
        except Exception:
            pass
    return result


def _write_continuation_chain(
    checkpoint_path: Path | str,
    *,
    chain_id: str,
    segments: list[Path],
    soft_segments: list[Path] | None = None,
    master_path: Path | None = None,
    parent_checkpoint: Any = None,
    archived_master: bool = False,
) -> Path:
    checkpoint = Path(checkpoint_path).resolve()
    sidecar = _continuation_chain_sidecar(checkpoint)
    payload = {
        "schema": "iamccs.minimax_h3.continuation_chain.v1",
        "chain_id": str(chain_id or ""),
        "checkpoint": _portable_output_path(checkpoint),
        "segments": [_portable_output_path(path) for path in segments],
        "soft_segments": [_portable_output_path(path) for path in (soft_segments or [])],
        "master_path": _portable_output_path(master_path) if master_path is not None else "",
        "parent_checkpoint": _portable_output_path(_resolve_output_media_path(parent_checkpoint)) if str(parent_checkpoint or "").strip() else "",
    }
    if archived_master:
        payload["archived_master"] = True
    sidecar.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return sidecar


def _sidecar_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): _sidecar_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sidecar_json_safe(item) for item in value]
    return str(value)[:512]


def _write_segment_metadata(path: Path, frame_count: int, fps: float, audio_join_policy: str = "crossfade",
                            *, provenance: dict[str, Any] | None = None, source_workflow: Any = None) -> None:
    metadata = {
        "schema": "iamccs.minimax_h3.segment",
        "frame_count": max(1, int(frame_count)),
        "fps": float(fps),
        "audio_join_policy": str(audio_join_policy or "crossfade"),
    }
    if provenance:
        metadata["generation"] = _sidecar_json_safe(provenance)
    if isinstance(source_workflow, str):
        try:
            source_workflow = json.loads(source_workflow)
        except json.JSONDecodeError:
            source_workflow = None
    if isinstance(source_workflow, dict) and source_workflow.get("nodes") is not None:
        source_path = path.with_suffix(path.suffix + ".source_workflow.json")
        source_path.write_text(json.dumps(_sidecar_json_safe(source_workflow), ensure_ascii=False, indent=2), encoding="utf-8")
        metadata["source_workflow_file"] = source_path.name
    _segment_meta_path(path).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_segment_frame_count(path: Path) -> int:
    meta_path = _segment_meta_path(path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadati frame mancanti per il concat overlap: {meta_path}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    count = int(data.get("frame_count", 0))
    if count < 1:
        raise ValueError(f"Frame count non valido nei metadati: {meta_path}")
    return count


def _joined_frame_count(paths: list[Path], overlap_frames: int = 0) -> int:
    """Match the per-boundary overlap caps used by the ffmpeg join."""
    counts = [_read_segment_frame_count(path) for path in paths]
    requested = max(0, int(overlap_frames))
    if requested < 1 or len(counts) < 2:
        return sum(counts)
    return sum(counts) - sum(
        min(requested, left - 1, right - 1)
        for left, right in zip(counts, counts[1:])
    )


def _read_segment_dimensions(path: Path) -> tuple[int, int]:
    """Read the encoded canvas without decoding the whole segment."""
    try:
        import av

        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"Segmento senza video: {path}")
            stream = container.streams.video[0]
            return max(2, int(stream.width)), max(2, int(stream.height))
    except Exception as exc:
        raise ValueError(f"Impossibile leggere la risoluzione del segmento {path}: {exc}") from exc


def _require_identical_segment_canvas(paths: list[Path]) -> tuple[int, int]:
    """Reject a stale chunk instead of silently resizing it at an FLF seam."""
    dimensions = [_read_segment_dimensions(path) for path in paths]
    target = dimensions[0]
    mismatches = [
        f"{path.name}={width}x{height}"
        for path, (width, height) in zip(paths, dimensions)
        if (width, height) != target
    ]
    if mismatches:
        raise ValueError(
            "FLF segment canvas mismatch: every chunk must be regenerated from the current "
            f"Shotboard resolution {target[0]}x{target[1]}; automatic seam resizing is disabled. "
            + ", ".join(mismatches)
        )
    return target


def _read_segment_audio_join_policy(path: Path) -> str:
    try:
        data = json.loads(_segment_meta_path(path).read_text(encoding="utf-8"))
        return str(data.get("audio_join_policy", "crossfade") or "crossfade")
    except Exception:
        return "crossfade"


def _checkpoint_join_contract(cine_linx, current_segment: int, trim_head_frames: int) -> dict[str, Any]:
    """Resolve delivery stitching without confusing context trim with overlap.

    Motion Context's provider Trim node removes its injected AV head before the
    frames reach the checkpoint.  Its ``trim_frames`` output is therefore an
    audit value, not a request to dissolve decoded clips.  A decoded overlap is
    legal only when the Shotboard plan explicitly declares WAN overlap blend.

    Older graphs do not connect ``cine_linx`` to the checkpoint.  In that case
    a multi-frame trim must default to direct concat: inventing a crossfade from
    the integer alone is precisely what creates the long frozen dissolve seam.
    """
    trim_count = max(0, int(trim_head_frames or 0))
    plan = None
    chunk: dict[str, Any] = {}
    if isinstance(cine_linx, dict):
        try:
            plan = _resolve_shotplan(cine_linx)
            chunks = plan.get("chunks") if isinstance(plan, dict) else None
            if isinstance(chunks, list) and 0 <= int(current_segment) < len(chunks):
                candidate = chunks[int(current_segment)]
                if isinstance(candidate, dict):
                    chunk = candidate
        except Exception as exc:
            LOG.warning("MiniMax H3 checkpoint could not inspect the explicit join contract: %s", exc)

    extended_cfg = (plan or {}).get("extended_av")
    if (
        int(current_segment) > 0
        and isinstance(extended_cfg, dict)
        and bool(extended_cfg.get("enabled", False))
        and str((plan or {}).get("task_mode", "") or "").strip().lower() == "fl2va_extended_av"
    ):
        # EXTEND-style masked EXTEND does NOT deliver a decoded overlap. The parent
        # tail is pinned into the child's RAW latent head, sampled there, then
        # removed by H3TrimPinned semantics before this checkpoint.  The
        # delivered child therefore starts at frame 0 and butt-joins the
        # parent's delivered end.  ``trim_head_frames`` is audit geometry,
        # never a request for crossfade/overlap concat.
        overlap = max(0, int(extended_cfg.get("overlap_frames", 0) or 0))
        planned_trim = max(0, int(chunk.get("extended_av_trim_head_frames", overlap) or 0))
        if overlap < 1 or planned_trim < 1:
            raise ValueError("FL2VA Extended AV masked extend lost its pinned-head trim contract.")
        if bool(chunk.get("extended_av_retain_overlap", False)):
            raise ValueError("FL2VA Extended AV v2 must not retain decoded overlap at checkpoint delivery.")
        return {
            "mode": "masked_extend",
            "overlap_frames": 0,
            "context_pretrimmed": True,
            "trim_head_frames": planned_trim,
            "pinned_head_frames": overlap,
            "audio_join_policy": "extended_av_masked_trim",
            "plan_join_mode": "extended_av_masked_extend",
            "chunk_join_mode": str(chunk.get("join_mode", "extended_av_masked_extend")),
            "handover_mode": "masked_trim",
            "level_lock_mode": "off",
            "mask_profile": str(extended_cfg.get("mask_profile", "exact") or "exact"),
        }

    latent_tail_junction = (plan or {}).get("longvid_latent_tail_junction")
    if (
        int(current_segment) > 0
        and isinstance(latent_tail_junction, dict)
        and bool(latent_tail_junction.get("enabled", False))
    ):
        # The carried tail is technical H3 sampling context, not decoded overlap.
        return {
            "mode": "direct",
            "overlap_frames": 0,
            "context_pretrimmed": True,
            "audio_join_policy": "direct",
            "plan_join_mode": "longvid_latent_tail_exact_cut",
            "chunk_join_mode": "longvid_latent_tail_exact_cut",
        }

    plan_join = str((plan or {}).get("flf_join_mode", "") or "").strip().lower()
    chunk_join = str(chunk.get("join_mode", "") or "").strip().lower()
    planned_overlap = max(0, int(chunk.get("overlap_frames", 0) or 0))
    decoded_overlap = bool(
        plan_join == "wan_overlap_blend"
        and chunk_join == "wan_overlap_blend"
        and planned_overlap > 1
    )
    context_trim = max(0, int(chunk.get("motion_context_trim_frames", 0) or 0))
    context_pretrimmed = bool(
        trim_count > 1
        and not decoded_overlap
        and (
            context_trim == trim_count
            or chunk_join == "motion_context_native_av"
            or not chunk
        )
    )
    return {
        "mode": "decoded_overlap" if decoded_overlap else "direct",
        "overlap_frames": planned_overlap if decoded_overlap else 0,
        "context_pretrimmed": context_pretrimmed,
        "trim_head_frames": trim_count,
        "plan_join_mode": plan_join,
        "chunk_join_mode": chunk_join,
    }


def _delivery_join_frames(cine_linx, current_segment: int, trim_head_frames: int) -> int:
    """Latent-tail context is technical; delivery trims only the duplicate bridge head."""
    trim = max(0, int(trim_head_frames or 0))
    if trim <= 1:
        return trim
    return int(_checkpoint_join_contract(cine_linx, current_segment, trim)["overlap_frames"])


def _concat_videos_overlap(
    paths: list[Path],
    output: Path,
    overlap_frames: int,
    fps: float,
    *,
    video_curve: str = "linear",
    audio_mode: str = "legacy",
    normalize_audio: bool = True,
) -> None:
    """Decoded overlap assembler. Legacy defaults remain byte-compatible.

    ``video_curve=equal_power`` is reserved for FL2VA Extended AV and blends
    two renderings of the SAME timeline interval, never two different moments.
    ``audio_mode=same_time_hard`` keeps the parent audio for that shared
    interval and enters each child only after its hard-preserved AV prefix.
    """

    # Legacy/WAN mode below remains a delivery stitch between independently
    # generated H3 chunks. Extended AV reaches this assembler only through the
    # dedicated same-time wrapper above/below and therefore has provenance
    # proving that corresponding tail/head frames cover the same interval.
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non trovato: impossibile concatenare i segmenti MiniMax H3 con overlap")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Segmenti mancanti: " + ", ".join(missing))
    if len(paths) < 2:
        return _concat_videos(paths, output)

    frame_counts = [_read_segment_frame_count(path) for path in paths]
    fps = max(1.0, float(fps))
    requested_overlap = max(1, int(overlap_frames))
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n"]
    for path in paths:
        command += ["-i", str(path)]

    # A decoded overlap is legal only on identical canvases.  Resizing a later
    # chunk here changes the authored FLF framing and was the visible regression
    # reported after the delivery refactor.
    _require_identical_segment_canvas(paths)

    overlaps = [
        min(requested_overlap, frame_counts[index] - 1, frame_counts[index + 1] - 1)
        for index in range(len(paths) - 1)
    ]
    if any(overlap < 1 for overlap in overlaps):
        raise ValueError(f"Overlap non valido tra i segmenti: {overlaps}")

    filters: list[str] = []
    video_parts: list[str] = []
    for index in range(len(paths)):
        filters.append(
            f"[{index}:v]setpts=PTS-STARTPTS,"
            f"format=yuv420p[vbase{index}]"
        )
    first_prefix_end = frame_counts[0] - overlaps[0]
    filters.append(f"[vbase0]trim=end_frame={first_prefix_end},setpts=PTS-STARTPTS[vprefix0]")
    video_parts.append("vprefix0")

    for boundary, overlap in enumerate(overlaps):
        left = boundary
        right = boundary + 1
        left_start = frame_counts[left] - overlap
        filters.append(
            f"[vbase{left}]trim=start_frame={left_start},setpts=PTS-STARTPTS[vtail{boundary}]"
        )
        filters.append(
            f"[vbase{right}]trim=end_frame={overlap},setpts=PTS-STARTPTS[vhead{boundary}]"
        )
        if str(video_curve).lower() == "equal_power":
            from . import iamccs_minimax_h3_extended_av as _extended_av
            blend_expr = _extended_av.equal_power_weight_expression(overlap)
        elif str(video_curve).lower() == "parent_hold":
            # Exact masked continuation: the parent is the one canonical
            # rendering of the preserved interval; child enters after it.
            blend_expr = "A"
        else:
            denominator = overlap + 1
            blend_expr = f"A*(1-(N+1)/{denominator})+B*((N+1)/{denominator})"
        filters.append(
            f"[vtail{boundary}][vhead{boundary}]"
            f"blend=all_expr='{blend_expr}':shortest=1"
            f"[vblend{boundary}]"
        )
        video_parts.append(f"vblend{boundary}")

        if right < len(paths) - 1:
            middle_start = overlap
            middle_end = frame_counts[right] - overlaps[right]
            if middle_end > middle_start:
                filters.append(
                    f"[vbase{right}]trim=start_frame={middle_start}:end_frame={middle_end},"
                    f"setpts=PTS-STARTPTS[vbody{right}]"
                )
                video_parts.append(f"vbody{right}")
        else:
            filters.append(
                f"[vbase{right}]trim=start_frame={overlap},setpts=PTS-STARTPTS[vsuffix{right}]"
            )
            video_parts.append(f"vsuffix{right}")

    video_inputs = "".join(f"[{label}]" for label in video_parts)
    filters.append(f"{video_inputs}concat=n={len(video_parts)}:v=1:a=0[vjoined]")

    trim_locked_audio = all(
        _read_segment_audio_join_policy(path) == "trim_silent_tail"
        for path in paths
    )
    for index in range(len(paths)):
        filters.append(f"[{index}:a]aresample=48000,asetpts=PTS-STARTPTS[a{index}]")
    accumulated_frames = sum(frame_counts) - sum(overlaps)
    if str(audio_mode).lower() == "same_time_hard":
        # Masked Extended AV owns the shared audio ticks verbatim. Keep the
        # parent's copy of each overlap, then enter the child *after* the same
        # interval. This is a decoded concat followed by one AAC encode, not an
        # AAC packet splice, so there is no packet-edge fade/click workaround.
        audio_parts = []
        for index, frame_count in enumerate(frame_counts):
            start_frames = overlaps[index - 1] if index > 0 else 0
            start_seconds = start_frames / fps
            end_seconds = frame_count / fps
            label = f"ahard{index}"
            filters.append(
                f"[a{index}]atrim=start={start_seconds:.9f}:end={end_seconds:.9f},"
                f"asetpts=PTS-STARTPTS[{label}]"
            )
            audio_parts.append(label)
        audio_label = "ajoined"
        filters.append(f"{''.join(f'[{label}]' for label in audio_parts)}concat=n={len(audio_parts)}:v=0:a=1[{audio_label}]")
    elif trim_locked_audio:
        # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
        # FLF custom-drive owns waveform timing: discard only the silent
        # visual-overlap tail, never crossfade dialogue performances.
        audio_parts = []
        for index, frame_count in enumerate(frame_counts):
            end_seconds = (frame_count - (overlaps[index] if index < len(overlaps) else 0)) / fps
            label = f"atrim{index}"
            filters.append(f"[a{index}]atrim=duration={end_seconds:.9f}[{label}]")
            audio_parts.append(label)
        audio_label = "ajoined"
        filters.append(f"{''.join(f'[{label}]' for label in audio_parts)}concat=n={len(audio_parts)}:v=0:a=1[{audio_label}]")
    else:
        audio_label = "a0"
        for index, overlap in enumerate(overlaps, start=1):
            duration = overlap / fps
            next_audio = f"ax{index}"
            filters.append(
                f"[{audio_label}][a{index}]acrossfade=d={duration:.9f}:c1=tri:c2=tri[{next_audio}]"
            )
            audio_label = next_audio
    exact_duration = accumulated_frames / fps
    audio_finish = (
        f"[{audio_label}]loudnorm=I=-16:LRA=11:TP=-1.5,apad,atrim=duration={exact_duration:.9f}[amaster]"
        if bool(normalize_audio)
        else f"[{audio_label}]apad,atrim=duration={exact_duration:.9f}[amaster]"
    )
    filters.append(audio_finish)

    command += [
        "-filter_complex", ";".join(filters),
        "-map", "[vjoined]", "-map", "[amaster]",
        "-frames:v", str(accumulated_frames), "-r", f"{fps:.6f}", "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{exact_duration:.9f}",
        "-movflags", "+faststart", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg overlap concat failed: {result.stderr.strip() or result.stdout.strip()}")
    LOG.info(
        "MiniMax H3 overlap concat complete | chunks=%d | overlap=%df | output_frames=%d | fps=%.3f",
        len(paths), requested_overlap, accumulated_frames, fps,
    )


def _concat_videos_same_time_handover(
    paths: list[Path], output: Path, overlap_frames: int, fps: float
) -> None:
    """Extended-AV seam: hand rendering authority across the same moment.

    This must never be used as a generic transition. Every child passed here
    contains its parent's RAW-AV interval as a retained head prefix. The blend
    therefore replaces the parent's tail in place and cannot create a dissolve
    between different timeline times.
    """
    return _concat_videos_overlap(
        paths, output, overlap_frames, fps,
        video_curve="equal_power",
        audio_mode="same_time_hard",
        normalize_audio=False,
    )


def _concat_videos_same_time_direct(
    paths: list[Path], output: Path, overlap_frames: int, fps: float
) -> None:
    """Exact masked seam: parent owns overlap, child begins after it."""
    return _concat_videos_overlap(
        paths, output, overlap_frames, fps,
        video_curve="parent_hold",
        audio_mode="same_time_hard",
        normalize_audio=False,
    )


def _output_location(prefix: str) -> tuple[Path, str]:
    parts = [part for part in str(prefix or "MiniMaxH3/segment").replace("\\", "/").split("/") if part and part not in {".", ".."}]
    if not parts:
        parts = ["MiniMaxH3", "segment"]
    base = Path(folder_paths.get_output_directory())
    folder = base.joinpath(*[_safe_name(part, "output") for part in parts[:-1]])
    folder.mkdir(parents=True, exist_ok=True)
    return folder, _safe_name(parts[-1], "segment")


def _decode_video_master(
    path: Path,
    *,
    fps: float,
    fallback_audio: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Decode the completed native master for the one-film upscale pass.

    PyAV is already a ComfyUI/VHS dependency.  Video is kept as uint8 until
    the final tensor conversion to avoid constructing a list of full-size
    float frames.  Audio is conformed to stereo/48 kHz and sample-aligned to
    the decoded picture duration.
    """
    if not path.is_file():
        raise FileNotFoundError(f"MiniMax H3 native master not found: {path}")
    try:
        import av
    except Exception as exc:
        raise RuntimeError(
            "PyAV is required to load the concatenated MiniMax H3 master before upscale"
        ) from exc

    video_arrays: list[np.ndarray] = []
    target_width: int | None = None
    target_height: int | None = None
    resolution_warning_emitted = False
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"Native master has no video stream: {path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if target_width is None or target_height is None:
                target_width, target_height = int(frame.width), int(frame.height)
            elif int(frame.width) != target_width or int(frame.height) != target_height:
                if not resolution_warning_emitted:
                    LOG.warning(
                        "MiniMax H3 master contains a resolution change %dx%d -> %dx%d; conforming to the opening canvas",
                        int(frame.width), int(frame.height), target_width, target_height,
                    )
                    resolution_warning_emitted = True
                frame = frame.reformat(width=target_width, height=target_height, format="rgb24")
            video_arrays.append(frame.to_ndarray(format="rgb24"))
    if not video_arrays:
        raise ValueError(f"Native master decoded zero video frames: {path}")
    packed_video = np.stack(video_arrays, axis=0)
    del video_arrays
    frames = torch.from_numpy(packed_video).to(dtype=torch.float32).div_(255.0)
    del packed_video

    sample_rate = 48000
    audio_arrays: list[np.ndarray] = []
    with av.open(str(path)) as container:
        if container.streams.audio:
            audio_stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sample_rate)
            for frame in container.decode(audio_stream):
                converted = resampler.resample(frame)
                if converted is None:
                    continue
                if not isinstance(converted, list):
                    converted = [converted]
                for audio_frame in converted:
                    values = audio_frame.to_ndarray()
                    if values.ndim == 1:
                        values = values.reshape(1, -1)
                    audio_arrays.append(values.astype(np.float32, copy=False))
            flushed = resampler.resample(None)
            if flushed is not None:
                if not isinstance(flushed, list):
                    flushed = [flushed]
                for audio_frame in flushed:
                    values = audio_frame.to_ndarray()
                    if values.ndim == 1:
                        values = values.reshape(1, -1)
                    audio_arrays.append(values.astype(np.float32, copy=False))

    if audio_arrays:
        packed_audio = np.concatenate(audio_arrays, axis=1)
        waveform = torch.from_numpy(packed_audio).to(dtype=torch.float32).unsqueeze(0)
    elif isinstance(fallback_audio, dict) and torch.is_tensor(fallback_audio.get("waveform")):
        waveform = fallback_audio["waveform"][:1].detach().cpu().float()
        source_rate = int(fallback_audio.get("sample_rate", sample_rate))
        if source_rate != sample_rate:
            import torchaudio.functional as AF

            waveform = AF.resample(waveform, source_rate, sample_rate)
    else:
        waveform = torch.zeros((1, 2, 1), dtype=torch.float32)

    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif waveform.shape[1] > 2:
        waveform = waveform[:, :2, :]
    target_samples = max(1, int(round(int(frames.shape[0]) / max(1.0, float(fps)) * sample_rate)))
    if int(waveform.shape[-1]) < target_samples:
        waveform = torch.nn.functional.pad(waveform, (0, target_samples - int(waveform.shape[-1])))
    else:
        waveform = waveform[..., :target_samples]
    audio = {"waveform": waveform.contiguous(), "sample_rate": sample_rate}
    LOG.info(
        "MiniMax H3 native master decoded for one-film upscale | frames=%d | resolution=%dx%d | audio_samples=%d",
        int(frames.shape[0]), int(frames.shape[2]), int(frames.shape[1]), target_samples,
    )
    return frames.contiguous(), audio


def _resolve_native_master_path(expected: Path, render_id: str, total_segments: int) -> Path:
    """Find the checkpoint asset identified by the stable render id.

    Prefix and stage label are editable widgets.  A downstream master loader
    must therefore not assume that another node kept its own defaults.  Prefer
    a completed native ``*_full.mp4``; a single encoded segment is a valid
    fallback only when the plan genuinely contains one segment.
    """
    if expected.is_file():
        return expected

    safe_render_id = _safe_name(str(render_id or "").strip(), "minimax_h3_render")
    output_root = Path(folder_paths.get_output_directory())
    search_roots: list[Path] = []
    if expected.parent.exists():
        search_roots.append(expected.parent)
    if output_root not in search_roots:
        search_roots.append(output_root)

    def find(suffix: str) -> list[Path]:
        matches: dict[str, Path] = {}
        pattern = f"*{safe_render_id}*{suffix}"
        for root in search_roots:
            try:
                for path in root.rglob(pattern):
                    if path.is_file():
                        matches[str(path.resolve()).lower()] = path
            except OSError:
                continue

        def rank(path: Path) -> tuple[int, int, float]:
            text = str(path).lower()
            return (
                1 if "native" in path.name.lower() else 0,
                1 if "native_segment" in text else 0,
                path.stat().st_mtime,
            )

        return sorted(matches.values(), key=rank, reverse=True)

    full = find("_full.mp4")
    if full:
        LOG.warning(
            "MiniMax H3 native master path reconciled | expected=%s | actual=%s",
            expected, full[0],
        )
        return full[0]
    if max(1, int(total_segments)) == 1:
        single = find("_seg_0001.mp4")
        if single:
            LOG.warning(
                "MiniMax H3 single native segment promoted to master | expected=%s | actual=%s",
                expected, single[0],
            )
            return single[0]
    return expected


def _next_numbered_render_id(output_folder: Path, base_name: str, requested_render_id: str,
                             saved_take_folder: Path | None = None) -> str:
    """Return a never-reused render id with a monotonically increasing suffix.

    Historical unnumbered outputs count as render 0001. Every stage label is
    considered a collision, so retakes never overwrite native, delivery, or
    custom-audio checkpoint files created by a prior render.
    """
    root = _safe_name(requested_render_id, "minimax_h3_render")
    escaped_base = re.escape(_safe_name(base_name, "segment"))
    escaped_root = re.escape(root)
    pattern = re.compile(
        rf"^{escaped_base}_{escaped_root}(?:_(\d{{4,}}))?_(?:[a-z0-9][a-z0-9_-]*_)?(?:full|seg_\d{{4,}})\.mp4$",
        re.IGNORECASE,
    )
    used_numbers: set[int] = set()
    try:
        candidates = output_folder.iterdir()
    except FileNotFoundError:
        candidates = ()
    for path in candidates:
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if match is None:
            continue
        suffix = match.group(1)
        used_numbers.add(int(suffix) if suffix is not None else 1)
    if saved_take_folder is not None:
        saved_take = re.compile(rf"^{escaped_root}(?:_(\d{{4,}}))?_\d{{5,}}\.safetensors$", re.IGNORECASE)
        for path in saved_take_folder.glob(f"{root}_*.safetensors"):
            match = saved_take.fullmatch(path.name)
            if match:
                used_numbers.add(int(match[1]) if match[1] else 1)

    next_number = max(used_numbers, default=0) + 1
    while True:
        candidate = f"{root}_{next_number:04d}"
        safe_base = _safe_name(base_name, "segment")
        stage_collision = any(output_folder.glob(f"{safe_base}_{candidate}_*.mp4"))
        if not stage_collision:
            return candidate
        next_number += 1


def _require_new_output_path(path: Path) -> None:
    if path.exists():
        raise FileExistsError(
            f"IAMCCS protegge i render esistenti: il file non verrà sovrascritto: {path}"
        )


def _current_prompt():
    import server

    prompt_server = getattr(server.PromptServer, "instance", None)
    running = getattr(getattr(prompt_server, "prompt_queue", None), "currently_running", {})
    if not running:
        raise RuntimeError("Prompt ComfyUI corrente non disponibile")
    current = next(iter(running.values()))
    if len(current) == 6:
        _, _, prompt, extra_data, outputs, sensitive = current
    else:
        _, _, prompt, extra_data, outputs = current
        sensitive = {}
    return prompt, extra_data, outputs, sensitive


def _editor_continuation_outputs(prompt: dict[str, Any], outputs: Any) -> list[str]:
    """Keep the direct H3 editor collector alive across checkpoint re-queues.

    ComfyUI's ``currently_running`` output list can contain only the output
    node that is being processed when the checkpoint schedules the next H3
    segment. Reusing that transient list verbatim lets native segment files
    continue rendering while silently dropping the Video Editor collector
    after S001. Only workflows containing the explicit H3 editor route opt in.
    """
    normalized = [str(value) for value in (outputs or [])]
    has_direct_editor_route = any(
        isinstance(node, dict)
        and node.get("class_type") == "IAMCCS_MiniMaxH3EditorTakeRoute"
        for node in prompt.values()
    )
    if not has_direct_editor_route:
        return normalized

    manual_editorial_types = {
        "IAMCCS_ShotboardVideoEditorRenderV1",
        "IAMCCS_shotboarder_aud+vid_exporter_PRO",
    }
    normalized = [
        node_id for node_id in normalized
        if not (
            isinstance(prompt.get(str(node_id)), dict)
            and prompt[str(node_id)].get("class_type") in manual_editorial_types
        )
    ]

    # Automatic H3 continuation is allowed to collect native slot assets only.
    # Render and delivery are editorial actions: keeping either one in this
    # list makes the last checkpoint export before the user has finished the
    # Video Editor cut (and can also impose an optional master-audio policy).
    continuation_output_types = {"IAMCCS_ShotboardVideoEditorV1"}
    for node_id, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") in continuation_output_types:
            node_key = str(node_id)
            if node_key not in normalized:
                normalized.append(node_key)
    return normalized


def _enqueue(prompt: dict[str, Any], extra_data=None, outputs=None, sensitive=None) -> None:
    import nodes as comfy_nodes
    import server

    prompt_server = server.PromptServer.instance
    if extra_data is None or outputs is None or sensitive is None:
        _, live_extra, live_outputs, live_sensitive = _current_prompt()
        extra_data = live_extra if extra_data is None else extra_data
        outputs = live_outputs if outputs is None else outputs
        sensitive = live_sensitive if sensitive is None else sensitive
    original_outputs = [str(value) for value in (outputs or [])]
    outputs = _editor_continuation_outputs(prompt, outputs)
    editor_outputs_added = [value for value in outputs if value not in original_outputs]
    manual_outputs_removed = [value for value in original_outputs if value not in outputs]
    if editor_outputs_added:
        LOG.info(
            "MiniMax H3 editor continuation preserved | output_nodes_added=%s",
            ",".join(editor_outputs_added),
        )
    if manual_outputs_removed:
        LOG.info(
            "MiniMax H3 manual editorial outputs excluded from automatic continuation | output_nodes_removed=%s",
            ",".join(manual_outputs_removed),
        )
    if not outputs:
        outputs = [
            str(node_id) for node_id, node in prompt.items()
            if getattr(comfy_nodes.NODE_CLASS_MAPPINGS.get(node.get("class_type")), "OUTPUT_NODE", False)
        ]
    if not outputs:
        raise RuntimeError("Nessun output node disponibile per rilanciare il segmento successivo")
    number = -prompt_server.number
    prompt_server.number += 1
    prompt_server.prompt_queue.put((number, str(uuid.uuid4()), prompt, extra_data or {}, [str(value) for value in outputs], sensitive or {}))


class IAMCCS_MiniMaxH3GGUFLoader:
    @classmethod
    def INPUT_TYPES(cls):
        unets = _options(_filename_list("unet_gguf", "unet", "diffusion_models", suffix=".gguf"), "NO_H3_GGUF_UNET_FOUND")
        clips = _options(_filename_list("clip_gguf", "clip", "text_encoders", suffix=".gguf"), "NO_H3_GGUF_CLIP_FOUND")
        vaes = _filename_list("vae")
        video_vaes = _options(_prefer(vaes, "video"), "NO_H3_VIDEO_VAE_FOUND")
        audio_vaes = _options(_prefer(vaes, "audio"), "NO_H3_AUDIO_VAE_FOUND")
        return {
            "required": {
                "unet_name": (unets,),
                "clip_name": (clips,),
                "video_vae_name": (video_vaes,),
                "audio_vae_name": (audio_vaes,),
                "model_task": (["fl2va", "ref2va"], {"default": "fl2va"}),
                "acceleration": (["native", "spectrum_conservative", "spectrum_aggressive"], {"default": "spectrum_conservative"}),
                "spectrum_history": (["system_ram", "vram"], {"default": "system_ram"}),
                "spectrum_debug": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "text_encoder_device": (["gpu_auto", "cpu_direct", "auto", "cpu_safe_12gb"], {"default": "gpu_auto"}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "video_vae", "audio_vae", "model_task", "report")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(
        self,
        unet_name,
        clip_name,
        video_vae_name,
        audio_vae_name,
        model_task,
        acceleration,
        spectrum_history,
        spectrum_debug,
        text_encoder_device="gpu_auto",
    ):
        if str(unet_name).startswith("NO_") or str(clip_name).startswith("NO_"):
            raise FileNotFoundError("GGUF H3 UNET/CLIP non disponibili. Attendi la fine dei download e riavvia ComfyUI.")
        if str(video_vae_name).startswith("NO_") or str(audio_vae_name).startswith("NO_"):
            raise FileNotFoundError("VAE video/audio MiniMax H3 non disponibili")

        unet_cls = _node_class("UnetLoaderGGUFAdvanced")
        model = unet_cls().load_unet(
            unet_name,
            dequant_dtype="default",
            patch_dtype="default",
            patch_on_device=False,
        )[0]
        clip_cls = _node_class("CLIPLoaderGGUF")
        clip = clip_cls().load_clip(clip_name, type="minimax")[0]
        requested_text_encoder_device = str(text_encoder_device or "gpu_auto").lower()
        text_encoder_device = {
            "auto": "gpu_auto",
            "cpu_safe_12gb": "cpu_direct",
        }.get(requested_text_encoder_device, requested_text_encoder_device)
        if text_encoder_device not in {"gpu_auto", "cpu_direct"}:
            raise ValueError(f"Unsupported MiniMax H3 text encoder device mode: {requested_text_encoder_device}")
        vae_cls = _node_class("VAELoader")
        video_vae = vae_cls().load_vae(video_vae_name)[0]
        audio_vae = vae_cls().load_vae(audio_vae_name)[0]

        spectrum_report = "Spectrum OFF"
        if acceleration != "native":
            spectrum_cls = _node_class("SpectrumApplyMiniMaxH3")
            aggressive = acceleration == "spectrum_aggressive"
            model = spectrum_cls().apply(
                model=model,
                enabled=True,
                blend_weight=0.75 if aggressive else 0.50,
                degree=4,
                ridge_lambda=0.10,
                window_size=2.0,
                flex_window=3.0 if aggressive else 0.75,
                warmup_steps=5,
                tail_actual_steps=1,
                max_history=8,
                debug=bool(spectrum_debug),
                history_storage=spectrum_history,
            )[0]
            spectrum_report = f"Spectrum {acceleration} history={spectrum_history}"

        lower_name = str(unet_name).lower()
        warning = ""
        if model_task == "ref2va" and "ref2va" not in lower_name:
            warning = " | ATTENZIONE: task ref2va selezionato ma il filename non contiene ref2va"
        if model_task == "fl2va" and "ref2va" in lower_name:
            warning = " | ATTENZIONE: modello ref2va selezionato per task fl2va"
        report = (
            f"MiniMax H3 GGUF loaded | task={model_task} | unet={unet_name} | clip={clip_name} | "
            f"video_vae={video_vae_name} | audio_vae={audio_vae_name} | "
            f"text_encoder={text_encoder_device} | {spectrum_report}{warning}"
        )
        return model, clip, video_vae, audio_vae, str(model_task), report


class IAMCCS_MiniMaxH3ShotPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        samplers = list(comfy.samplers.SAMPLER_NAMES)
        schedulers = list(comfy.samplers.SCHEDULER_NAMES)
        # Keep combo validation independent of compatibility discovery. Saved
        # workflows may select a converted adapter with an arbitrary filename.
        all_installed_loras = folder_paths.get_filename_list("loras")
        installed_pdd_loras = sorted(
            (name for name in all_installed_loras if is_native_pdd_candidate(name)),
            key=str.lower,
        )
        # The LTX finishing slot intentionally exposes the complete ComfyUI
        # LoRA registry. Some useful LTX LoRAs (including community Crisp
        # variants) do not carry reliable "ltx/detail/enhance" tokens in the
        # filename or parent folder. Runtime compatibility remains the user's
        # choice; keeping the historical field name preserves old workflows.
        installed_ltx_detailer_loras = all_installed_loras
        crisp_ltx_loras = sorted(
            (
                name for name in installed_ltx_detailer_loras
                if "ltx" in name.lower() and "crisp" in name.lower()
            ),
            key=lambda name: (
                0 if Path(name).name.lower() == "ltx2.3_crisp_enhance.safetensors" else 1,
                name.lower(),
            ),
        )
        preferred_ltx_detailer_lora = crisp_ltx_loras[0] if crisp_ltx_loras else ""
        # Only expose files that really exist. The web migration converts old
        # saved missing filenames to the empty/Base-H3 choice before validation.
        turbo_loras = list(dict.fromkeys(("", *all_installed_loras)))
        pdd_loras = list(dict.fromkeys(("", *installed_pdd_loras)))
        # Default to a real installed native PDD file when one exists.  The
        # value is discovered from ComfyUI's LoRA registry at startup, never a
        # hardcoded community filename; empty remains the safe fallback.
        default_pdd_lora = installed_pdd_loras[0] if installed_pdd_loras else ""
        default_acceleration = "pdd_native_8step" if default_pdd_lora else "low_vram_auto"
        default_native_steps = 8 if default_pdd_lora else 16
        default_native_sampler = "euler" if default_pdd_lora and "euler" in samplers else (samplers[0] if samplers else "euler")
        default_native_scheduler = "simple" if "simple" in schedulers else (schedulers[0] if schedulers else "simple")
        ltx_detailer_loras = list(dict.fromkeys(("", *installed_ltx_detailer_loras)))
        installed_h3_controlnets = sorted(
            (
                name for name in dict.fromkeys((
                    *folder_paths.get_filename_list("model_patches"),
                    *folder_paths.get_filename_list("controlnet"),
                ))
                if (
                    ("minimax" in name.lower() and "h3" in name.lower() and "control" in name.lower())
                    or ("h3" in name.lower() and "fun" in name.lower() and "control" in name.lower())
                )
            ),
            key=str.lower,
        )
        h3_controlnets = list(dict.fromkeys(("", *installed_h3_controlnets)))
        default_h3_controlnet = installed_h3_controlnets[0] if installed_h3_controlnets else ""
        fused_turbo_models = list(dict.fromkeys((
            "",
            *(name for name in folder_paths.get_filename_list("diffusion_models")
              if "minimax" in name.lower() and "h3" in name.lower() and name.lower().endswith(".safetensors")),
        )))
        if "res_multistep" in samplers:
            samplers.remove("res_multistep")
            samplers.insert(0, "res_multistep")
        if "simple" in schedulers:
            schedulers.remove("simple")
            schedulers.insert(0, "simple")
        return {
            "required": {
                "global_prompt": ("STRING", {"default": "one continuous cinematic shot with coherent motion, stable identity, controlled camera and native stereo audio", "multiline": True}),
                "timeline_data": ("STRING", {"default": "", "multiline": True, "iamccs_contracts": ["iamccs.h3.evolving.v1"]}),
                "duration_seconds": ("FLOAT", {"default": 10.0, "min": 0.01, "max": 36000.0, "step": 0.01}),
                "task_mode": ([
                    "auto_from_timeline", "t2va", "i2va", "fl2va", "ref2va", "ref2va_vfx_edit", "reference_image",
                    "v2va_controlnet", "v2va_object_swap", "v2va_face_swap", "v2va_face_swap_lora",
                    "longvid_multishot_hardcut", "longvid_keyframe_continuous", "pianosequenza_true_long",
                    "longvid_guides", "keyframe_joint_native", "latent_go_ahead", "longvid_guided_lipsync",
                    "ref2vid_lipsync", "longvid_ref2vid_lipsync", "longvid_motion_context", "longvid_continuous_guided",
                    "longvid_masked_loop_guided", "guided_av_loop_experimental",
                    # Isolated R44 research path. Existing modes retain their
                    # historical join/continuity behavior unless this task is
                    # selected explicitly.
                    "fl2va_extended_av", "t2va_continuous",
                ], {"default": "auto_from_timeline"}),
                "audio_mode": (list(H3_AUDIO_MODES), {"default": "h3_native_generated"}),
                "prompt_mapping": (["global_plus_local", "local_only", "global_only"], {"default": "global_plus_local"}),
                "upscale_mode": ([
                    "off", "rtx_final", "pixel_tiled_low_vram", "h3_fast_latent_2pass", "h3_pixel_refine",
                    "h3_ultimate_tiled", "h3_latent_upres", "ltx23", "ltx23_per_chunk", "wan22_5b",
                ], {"default": "off"}),
                # 0.5 MP / 16:9 is the practical Dynamic-VRAM default used by
                # the proven H3 reference pipeline on a 12 GiB card.  The UI
                # still lets the user choose any valid H3 resolution.
                "width": ("INT", {"default": 960, "min": 256, "max": 5760, "step": 32}),
                "height": ("INT", {"default": 544, "min": 256, "max": 5760, "step": 32}),
                # Private V3-editor contract. These widgets are hidden by the
                # dedicated MiniMax UI and never become H3 sampler controls.
                "frame_rate": ("INT", {"default": 24, "min": 24, "max": 24, "step": 1}),
                "guide_policy": (["every_checked_row"], {"default": "every_checked_row"}),
                "min_guide_gap_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.0, "step": 0.05}),
                "max_guides": ("INT", {"default": 50, "min": 50, "max": 50, "step": 1}),
                "default_force": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 1.0, "step": 0.01}),
                "promptrelay_epsilon": ("FLOAT", {"default": 0.001, "min": 0.001, "max": 0.001, "step": 0.0001}),
                "ltx_round_mode": (["none"], {"default": "none"}),
                "image_paths": ("STRING", {"default": "", "multiline": True}),
                "image_width": ("INT", {"default": 960, "min": 256, "max": 5760, "step": 32}),
                "image_height": ("INT", {"default": 544, "min": 256, "max": 5760, "step": 32}),
                "image_resize_method": (["crop", "pad", "keep proportion", "stretch", ""], {"default": "crop"}),
                "image_multiple_of": ("INT", {"default": 32, "min": 32, "max": 32, "step": 1}),
                "img_compression": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                # H3-native backend controls.  The dedicated Shotboard UI
                # renders these above the timeline and hides the raw widgets.
                "acceleration": ([
                    "low_vram_auto", "native", "h3_sage", "h3_sla", "sol_low_vram", "sol_adaptive_safe",
                    "sol_adaptive_balanced", "adaptive_safe", "spectrum", "sage_spectrum",
                    "auto_3060", "sage", "sage_sol", "comfy_kitchen", "h3_exact", "pdd_native_8step", "fasth3_dense_6step", "pika_h3_flex_6step", "turbo_fusion_4step", "turbo_fusion_8step", "anyflow2_4step", "matlowai_fused_turbo_manual_sigma",
                    "iamccs_progressive_2stage", "iamccs_progressive_3stage", "iamccs_progressive_pdd_2stage",
                ], {"default": default_acceleration}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
                "reference_role_1": (["subject_identity", "keyframe", "composition", "style", "disabled"], {"default": "subject_identity"}),
                "reference_role_2": (["subject_identity", "keyframe", "composition", "style", "disabled"], {"default": "subject_identity"}),
                "reference_role_3": (["subject_identity", "keyframe", "composition", "style", "disabled"], {"default": "composition"}),
                "reference_role_4": (["subject_identity", "keyframe", "composition", "style", "disabled"], {"default": "style"}),
                "reference_video_role": (["off", "motion_camera", "temporal_structure", "video_edit", "continuation"], {"default": "off"}),
                "reference_audio_role": (["off", "voice_timbre", "rhythm_timing", "audio_reuse", "sound_reference"], {"default": "off"}),
                "sol_conditioning": (["exact_kv_and_rows", "exact_kv"], {"default": "exact_kv_and_rows"}),
                "spectrum_profile": (["low_vram", "quality", "aggressive", "conservative_3060", "conservative_quality"], {"default": "low_vram"}),
                "vram_clean_before_decode": ("BOOLEAN", {"default": True}),
                "rife_mode": (["off", "rife_48fps", "rife_60fps"], {"default": "off"}),
                "upscale_enabled": ("BOOLEAN", {"default": False}),
                # Post-generation delivery controls.  These values travel in
                # CineLinX and drive the optional lazy LTX/Wan branches in the
                # connected workflow; model files remain selectable in those
                # branches instead of being hardcoded in the Shotboard.
                "upscale_width": ("INT", {"default": 1920, "min": 256, "max": 7680, "step": 8}),
                "upscale_height": ("INT", {"default": 1080, "min": 256, "max": 4320, "step": 8}),
                "upscale_prompt": ("STRING", {"default": "", "multiline": True}),
                "upscale_sage": ("BOOLEAN", {"default": True}),
                "upscale_seed_offset": ("INT", {"default": 10000, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "wan_upscale_denoise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                # ComfyUI automatic placement is GPU-first. The atomic backend
                # retries on CPU only after a genuine CUDA out-of-memory error.
                "text_encoder_device": (["gpu_auto", "cpu_direct", "auto", "cpu_safe_12gb"], {"default": "gpu_auto"}),
                # These values are intentionally owned by the Shotboard.  The
                # generation node keeps legacy widgets only as a compatibility
                # fallback for shotplans created before schema v3.
                "performance_profile": ([
                    "rtx_xx60_safe", "rtx_xx70_balanced", "rtx_xx80_quality", "rtx_xx90_max",
                    "low_vram_draft", "low_vram_balanced", "low_vram_turbo", "h3_turbo_quality", "h3_native_quality", "custom",
                    "rtx3060_draft", "rtx3060_balanced", "rtx3060_turbo", "wide_character_12gb",
                ], {"default": "low_vram_balanced"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "seed_stride": ("INT", {"default": 1, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "steps": ("INT", {"default": default_native_steps, "min": 1, "max": 100, "step": 1}),
                "sampler_name": (samplers, {"default": default_native_sampler}),
                "scheduler": (schedulers, {"default": default_native_scheduler}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                # Turbo is kept inside the typed shotplan so the selected LoRA,
                # effective sampler and audio policy cannot drift apart.
                "turbo_mode": (["off", "early_8_10", "ckpt500_6_8"], {"default": "off"}),
                "turbo_lora_name": (turbo_loras, {"default": ""}),
                "turbo_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "turbo_sampler_mode": (["audio_fixed", "res_multistep_stock"], {"default": "audio_fixed"}),
                # Preserve source pixels by default. The native H3 conditioner
                # performs the single required Lanczos fit to the latent canvas.
                # Pre-resize remains available as an explicit Low VRAM option.
                "reference_resize_policy": (["canvas_crop", "canvas_pad", "total_pixels", "off"], {"default": "off"}),
                "reference_resize_megapixels": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.05}),
                "reference_resize_filter": (["area", "bilinear", "bicubic", "nearest-exact"], {"default": "area"}),
                # Optional LTX finishing controls. All installed LoRAs remain
                # selectable; an installed LTX Crisp variant is preselected.
                # The enable switch still owns whether the LoRA is applied.
                "ltx_detailer_enabled": ("BOOLEAN", {"default": False}),
                "ltx_detailer_lora_name": (
                    ltx_detailer_loras,
                    {"default": preferred_ltx_detailer_lora},
                ),
                "ltx_detailer_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
                "ltx_4k_enabled": ("BOOLEAN", {"default": False}),
                "ltx_4k_quality": (["ULTRA", "HIGH", "MEDIUM", "LOW"], {"default": "ULTRA"}),
                "ltx_seam_safe": ("BOOLEAN", {"default": True}),
                "flf_join_mode": (["h3_keyframe_cut", "wan_overlap_blend"], {"default": "h3_keyframe_cut"}),
                # Decoded-frame overlap is opt-in and legal only with
                # ``wan_overlap_blend``.  H3 keyframe cut uses its own single
                # shared boundary-frame trim and never a visual crossfade.
                "flf_overlap_frames": ("INT", {"default": 0, "min": 0, "max": 24, "step": 1}),
                # The LTX temporal looper is the delivery sampler for long
                # masters. These settings are Shotboard truth, not workflow
                # constants, so a saved board reproduces its VRAM strategy.
                "ltx_looper_temporal_tile_size": ("INT", {"default": 80, "min": 24, "max": 1000, "step": 8}),
                "ltx_looper_temporal_overlap": ("INT", {"default": 24, "min": 16, "max": 80, "step": 8}),
                "ltx_looper_guiding_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ltx_looper_overlap_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ltx_looper_cond_image_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ltx_looper_horizontal_tiles": ("INT", {"default": 1, "min": 1, "max": 6, "step": 1}),
                "ltx_looper_vertical_tiles": ("INT", {"default": 1, "min": 1, "max": 6, "step": 1}),
                "ltx_looper_spatial_overlap": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                # These must remain in the same serialized widget block as the
                # existing planner settings.  ComfyUI serializes optional widgets
                # before later required widgets; keeping them optional therefore
                # shifts every LTX field in saved boards and invalidates prompts.
                # Optional sockets are appended and never alter the serialized
                # required-widget block used by existing Shotboards.
                "v2v_guide_mode": (["", "raw_only", "raw_pose", "raw_depth", "raw_depth_pose"], {"default": "raw_only"}),
                "v2v_source_range_policy": (["", "timeline_segment", "sequential_requested", "repeat_from_offset"], {"default": "timeline_segment"}),
                "v2v_source_offset_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.01}),
                "v2v_source_fit": (["", "native_adapt", "canvas_pad", "canvas_crop", "stretch"], {"default": "canvas_pad"}),
                "v2v_source_end_policy": (["", "hold_last_for_grid", "hold_last_visible", "error"], {
                    "default": "hold_last_for_grid",
                    "tooltip": (
                        "HOLD LAST FOR GRID requires the complete visible source and freezes only H3's hidden 17k+5 tail (recommended). "
                        "HOLD LAST VISIBLE also extends a genuinely short source with its final frame and silence; continuity survives but lip-sync cannot continue beyond the real source. "
                        "ERROR requires real source frames even for the technical tail."
                    ),
                }),
                "v2v_audio_pairing": (["", "pair_with_source_video", "standalone_reference", "off"], {"default": "pair_with_source_video"}),
                # FL2VA only.  Stable planned keyframes remain the default;
                # the native AV option is an explicit experimental handoff
                # that makes the next chunk inherit a short decoded AV tail.
                # Optional + appended: old API prompts and board widgets stay
                # binary compatible.
                "flf_continuity_mode": (["stable_keyframes", "native_av_context", "longvid_latent_tail_experimental"], {"default": "stable_keyframes"}),
                "flf_continuity_tail_frames": (["22", "39", "56"], {"default": "22"}),
                "flf_continuity_audio": ("BOOLEAN", {"default": True}),
                "voice_reference_picture_index": ("INT", {"default": 0, "min": 0, "max": 4, "step": 1}),
                # Optional post-native branch. The actual 1:1 IAMCCS face
                # nodes expose every detector/crop/denoise/stitch control;
                # these named settings only decide whether their stitched
                # result replaces the native master before the optional
                # upscaler.
                "face_detailer_enabled": ("BOOLEAN", {"default": False}),
                "face_detailer_profile": (["balanced", "small_faces", "gentle", "sam_face_mask", "wide_character_12gb", "multi_face"], {"default": "balanced"}),
                "face_detailer_use_sam_mask": ("BOOLEAN", {"default": False}),
                # Optional creative/style H3 LoRA. It is model-only and never
                # changes the authored H3 sampling controls. These fields are
                # appended to preserve older Shotboard widget arrays.
                "secondary_lora_enabled": ("BOOLEAN", {"default": False}),
                "secondary_lora_name": (turbo_loras, {"default": ""}),
                "secondary_lora_strength": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                # Append-only native PDD controls. Converted PDD files use the
                # stock ComfyUI LoRA registry but never share the Turbo route.
                "pdd_lora_name": (pdd_loras, {"default": default_pdd_lora}),
                "pdd_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                # Append-only native Fun ControlNet controls. Media is injected
                # through IAMCCS Cine H3 Fun Control Input; these visible boxes
                # remain the Queue-time authority for model and timing.
                "h3_controlnet_enabled": ("BOOLEAN", {"default": False}),
                "h3_controlnet_name": (h3_controlnets, {"default": default_h3_controlnet}),
                "h3_controlnet_kind": (["pose_dwpose", "depth", "canny", "hed", "mlsd", "inpaint"], {"default": "pose_dwpose"}),
                "h3_controlnet_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "h3_controlnet_start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "h3_controlnet_end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "h3_controlnet_frame_scope": (["timeline_segment", "repeat_each_chunk"], {"default": "timeline_segment"}),
                "h3_controlnet_end_policy": (["strict_match", "hold_last"], {"default": "strict_match"}),
                # Append-only isolated fused-int8 Turbo trunk. The model is
                # selected from diffusion_models, never inferred from a name.
                "fused_turbo_model_name": (fused_turbo_models, {"default": ""}),
                "fused_turbo_sigma_preset": (["4_step", "6_step", "8_step"], {"default": "4_step"}),
                # FL2VA Extended AV · Experimental. Append-only so old board
                # widget positions and existing task behavior stay intact.
                # Window choices are restricted to the H3 video/audio shared
                # grid (39 + 51k) used by the preserved-prefix contract.
                "extended_av_profile": ([
                    "safe_8_12gb", "balanced_12_16gb", "quality_20_24gb",
                    "max_32gb_plus", "custom",
                ], {"default": "safe_8_12gb"}),
                "extended_av_pin_mode": (["masked", "both"], {"default": "masked"}),
                "extended_av_mask_profile": (["exact", "runway", "soft"], {"default": "exact"}),
                "extended_av_custom_window_frames": (["39", "90", "141", "192", "243", "294", "345"], {"default": "192"}),
                "extended_av_custom_overlap_frames": (["39", "90", "141", "192", "243", "294"], {"default": "39"}),
                "extended_av_handover_mode": (["auto", "same_time_equal_power", "direct"], {"default": "auto"}),
                "extended_av_level_lock_mode": (["auto", "off"], {"default": "auto"}),
                # Joint Refine geometry exists in the Phase-1 backend, but the
                # sampler is intentionally not exposed until a later workflow
                # phase wires and smoke-tests the one-master-latent pass.
                "extended_av_joint_refine_mode": (["off"], {"default": "off"}),
                "extended_av_joint_window_frames": (["39", "90", "141", "192", "243", "294", "345"], {"default": "192"}),
                "extended_av_joint_window_overlap": (["39", "90", "141", "192", "243", "294"], {"default": "39"}),
            },
            "optional": {
                "cine_linx": (
                    SUPERNODE_LINX_TYPE,
                    {
                        "tooltip": (
                            "Connect IAMCCS CineH3Input here to combine Settings, Prompter, Dialogue Tag Editor, "
                            "AudioBoard Arranger and other CineLinX modules through the historical single input."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = (SUPERNODE_LINX_TYPE,)
    RETURN_NAMES = ("cine_linx",)
    FUNCTION = "plan"
    CATEGORY = CATEGORY

    def plan(
        self,
        global_prompt,
        timeline_data,
        duration_seconds,
        task_mode,
        audio_mode,
        prompt_mapping,
        upscale_mode,
        width,
        height,
        frame_rate=24,
        guide_policy="every_checked_row",
        min_guide_gap_seconds=0.0,
        max_guides=50,
        default_force=1.0,
        promptrelay_epsilon=0.001,
        ltx_round_mode="none",
        image_paths="",
        image_width=960,
        image_height=544,
        image_resize_method="crop",
        image_multiple_of=32,
        img_compression=0,
        acceleration="low_vram_auto",
        ref_image_size="match",
        reference_role_1="subject_identity",
        reference_role_2="subject_identity",
        reference_role_3="composition",
        reference_role_4="style",
        reference_video_role="off",
        reference_audio_role="off",
        sol_conditioning="exact_kv_and_rows",
        spectrum_profile="low_vram",
        vram_clean_before_decode=True,
        rife_mode="off",
        upscale_enabled=False,
        upscale_width=1920,
        upscale_height=1080,
        upscale_prompt="",
        upscale_sage=True,
        upscale_seed_offset=10000,
        wan_upscale_denoise=0.2,
        text_encoder_device="gpu_auto",
        performance_profile="low_vram_balanced",
        seed=42,
        seed_stride=1,
        steps=16,
        sampler_name="res_multistep",
        scheduler="simple",
        denoise=1.0,
        shift_video=12.0,
        shift_audio=3.0,
        turbo_mode="off",
        turbo_lora_name="",
        turbo_strength=1.0,
        turbo_sampler_mode="audio_fixed",
        reference_resize_policy="off",
        reference_resize_megapixels=0.5,
        reference_resize_filter="area",
        ltx_detailer_enabled=False,
        ltx_detailer_lora_name="",
        ltx_detailer_strength=0.6,
        ltx_4k_enabled=False,
        ltx_4k_quality="ULTRA",
        ltx_seam_safe=True,
        flf_join_mode="h3_keyframe_cut",
        flf_overlap_frames=0,
        ltx_looper_temporal_tile_size=80,
        ltx_looper_temporal_overlap=24,
        ltx_looper_guiding_strength=1.0,
        ltx_looper_overlap_strength=0.5,
        ltx_looper_cond_image_strength=1.0,
        ltx_looper_horizontal_tiles=1,
        ltx_looper_vertical_tiles=1,
        ltx_looper_spatial_overlap=1,
        v2v_guide_mode="raw_only",
        v2v_source_range_policy="timeline_segment",
        v2v_source_offset_seconds=0.0,
        v2v_source_fit="canvas_pad",
        v2v_source_end_policy="hold_last_for_grid",
        v2v_audio_pairing="pair_with_source_video",
        flf_continuity_mode="stable_keyframes",
        flf_continuity_tail_frames="22",
        flf_continuity_audio=True,
        voice_reference_picture_index=0,
        face_detailer_enabled=False,
        face_detailer_profile="balanced",
        face_detailer_use_sam_mask=False,
        secondary_lora_enabled=False,
        secondary_lora_name="",
        secondary_lora_strength=0.0,
        pdd_lora_name="",
        pdd_strength=1.0,
        h3_controlnet_enabled=False,
        h3_controlnet_name="",
        h3_controlnet_kind="pose_dwpose",
        h3_controlnet_strength=1.0,
        h3_controlnet_start_percent=0.0,
        h3_controlnet_end_percent=1.0,
        h3_controlnet_frame_scope="timeline_segment",
        h3_controlnet_end_policy="strict_match",
        fused_turbo_model_name="",
        fused_turbo_sigma_preset="4_step",
        extended_av_profile="safe_8_12gb",
        extended_av_pin_mode="masked",
        extended_av_mask_profile="exact",
        extended_av_custom_window_frames="192",
        extended_av_custom_overlap_frames="39",
        extended_av_handover_mode="auto",
        extended_av_level_lock_mode="auto",
        extended_av_joint_refine_mode="off",
        extended_av_joint_window_frames="192",
        extended_av_joint_window_overlap="39",
        cine_linx=None,
    ):
        # Settings-less legacy workflows retain the original full H3 window.
        # The external Settings node can override this with a 12 GB-safe value
        # without appending another widget to the Shotboard itself.
        motion_context_window_frames = H3_MAX_TRAINED_FRAMES
        longvid_terminal_endpoint_mode = "hard_image"
        longvid_pianosequenza_2stage_enabled = False
        longvid_pianosequenza_stage_profile = "2_stage_full"
        longvid_pianosequenza_stage_count = "2_stage"
        longvid_pianosequenza_split_mode = "auto"
        longvid_pianosequenza_auto_profile = "balanced"
        longvid_pianosequenza_manual_stage1_steps = 4
        longvid_pianosequenza_manual_stage2_steps = 2
        longvid_pianosequenza_manual_stage3_steps = 1
        longvid_guide_window_policy = "legacy_auto"
        longvid_continuous_engine = "pianosequenza_1_native_tail"
        # Phase B append-only Settings PRO controls.  They live in 2 · AUDIO
        # and affect only EXTEND delivery audio, never the video junction.
        extended_av_soft_audio_handover_ms = EXTEND_SOFT_AUDIO_DEFAULT_MS
        extended_av_boundary_polish_ms = EXTEND_BOUNDARY_POLISH_DEFAULT_MS
        extended_av_boundary_polish_strength = EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH
        # Append-only Settings/PRO controls. They are intentionally NOT planner widgets,
        # so historical Shotboard widget positions remain byte-for-byte compatible.
        secondary_lora_continuation_only = False
        upscale_link_to_native = False
        upscale_link_factor = "640x384 -> 1280x768"
        import hashlib
        # The Shotboard overlay is the Queue Truth.  Its revisioned timeline
        # must win over the older standalone prompt widget, including when the
        # user cleared the visible prompt.  This prevents prompts embedded in
        # imported workflows from silently surviving later edits.
        global_prompt = _visible_shotboard_global_prompt(timeline_data, global_prompt)
        authored_snapshot = {
            "global_prompt": str(global_prompt or ""),
            "timeline": _timeline_dict(timeline_data),
            "image_paths": str(image_paths or ""),
            "duration_seconds": duration_seconds,
            "task_mode": task_mode,
        }
        authored_digest = hashlib.sha256(json.dumps(
            authored_snapshot, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()
        # Authoring tools must publish into the visible board before Queue.
        # Never recover images, timing or dialogue from upstream stale state.
        # AudioBoard/settings retain their separate, explicit bus contracts.
        global_prompt, timeline_data, prompter_injection = apply_prompter_to_minimax(
            cine_linx,
            global_prompt,
            timeline_data,
        )
        dialogue_injection = {
            "applied": False,
            "actual_target": "none",
            "reason": "shotboard_visible_fields_are_queue_truth_use_explicit_inject",
        }
        timeline_data, audioboard_injection = _apply_audioboard_to_minimax(
            cine_linx,
            timeline_data,
            audio_mode,
        )
        # A connected IAMCCS_ShotboardH3Settings node is the exclusive
        # generation-settings authority. Do not fill missing external fields
        # from the Shotboard snapshot: that would resurrect stale local Turbo,
        # model-family or delivery values and recreate a dual-truth regression.
        external_settings = _h3_settings_from_cine_linx(cine_linx)
        # Mode stays protected from stale Settings payloads. Duration is
        # accepted intentionally: without external Settings the Shotboard is
        # truth; with Settings/PRO connected its named duration is the master.
        external_settings = {
            name: value for name, value in external_settings.items()
            if name not in _H3_SETTINGS_SHOTBOARD_AUTHORITY_FIELDS
        }
        saved_settings = external_settings if external_settings else _saved_h3_settings(timeline_data)
        if saved_settings:
            saved_settings = {
                name: value for name, value in saved_settings.items()
                if name not in _H3_SETTINGS_SHOTBOARD_AUTHORITY_FIELDS
            }
            # A timeline-embedded legacy settings snapshot is not a connected
            # master. Its old duration must never override the live Shotboard
            # control. Only an actual external Settings CineLinX may own it.
            if not external_settings:
                saved_settings.pop("duration_seconds", None)
        if saved_settings:
            duration_seconds = saved_settings.get("duration_seconds", duration_seconds)
            frame_rate = saved_settings.get("frame_rate", frame_rate)
            guide_policy = saved_settings.get("guide_policy", guide_policy)
            min_guide_gap_seconds = saved_settings.get("min_guide_gap_seconds", min_guide_gap_seconds)
            max_guides = saved_settings.get("max_guides", max_guides)
            default_force = saved_settings.get("default_force", default_force)
            promptrelay_epsilon = saved_settings.get("promptrelay_epsilon", promptrelay_epsilon)
            ltx_round_mode = saved_settings.get("ltx_round_mode", ltx_round_mode)
            task_mode = saved_settings.get("task_mode", task_mode)
            audio_mode = saved_settings.get("audio_mode", audio_mode)
            prompt_mapping = saved_settings.get("prompt_mapping", prompt_mapping)
            width = saved_settings.get("width", width)
            height = saved_settings.get("height", height)
            image_width = saved_settings.get("image_width", image_width)
            image_height = saved_settings.get("image_height", image_height)
            image_resize_method = saved_settings.get("image_resize_method", image_resize_method)
            image_multiple_of = saved_settings.get("image_multiple_of", image_multiple_of)
            img_compression = saved_settings.get("img_compression", img_compression)
            acceleration = saved_settings.get("acceleration", acceleration)
            ref_image_size = saved_settings.get("ref_image_size", ref_image_size)
            reference_role_1 = saved_settings.get("reference_role_1", reference_role_1)
            reference_role_2 = saved_settings.get("reference_role_2", reference_role_2)
            reference_role_3 = saved_settings.get("reference_role_3", reference_role_3)
            reference_role_4 = saved_settings.get("reference_role_4", reference_role_4)
            reference_video_role = saved_settings.get("reference_video_role", reference_video_role)
            reference_audio_role = saved_settings.get("reference_audio_role", reference_audio_role)
            sol_conditioning = saved_settings.get("sol_conditioning", sol_conditioning)
            spectrum_profile = saved_settings.get("spectrum_profile", spectrum_profile)
            vram_clean_before_decode = saved_settings.get("vram_clean_before_decode", vram_clean_before_decode)
            rife_mode = saved_settings.get("rife_mode", rife_mode)
            upscale_enabled = saved_settings.get("upscale_enabled", upscale_enabled)
            upscale_mode = saved_settings.get("upscale_mode", upscale_mode)
            upscale_width = saved_settings.get("upscale_width", upscale_width)
            upscale_height = saved_settings.get("upscale_height", upscale_height)
            upscale_link_to_native = saved_settings.get("upscale_link_to_native", upscale_link_to_native)
            upscale_link_factor = saved_settings.get("upscale_link_factor", upscale_link_factor)
            longvid_pianosequenza_stage_count = saved_settings.get("longvid_pianosequenza_stage_count", longvid_pianosequenza_stage_count)
            longvid_pianosequenza_stage_profile = saved_settings.get("longvid_pianosequenza_stage_profile", longvid_pianosequenza_stage_profile)
            if "longvid_pianosequenza_stage_profile" not in saved_settings:
                longvid_pianosequenza_stage_profile = "3_stage_full" if str(longvid_pianosequenza_stage_count).startswith("3") else "2_stage_full"
            longvid_pianosequenza_split_mode = saved_settings.get("longvid_pianosequenza_split_mode", longvid_pianosequenza_split_mode)
            longvid_pianosequenza_auto_profile = saved_settings.get("longvid_pianosequenza_auto_profile", longvid_pianosequenza_auto_profile)
            longvid_pianosequenza_manual_stage1_steps = saved_settings.get("longvid_pianosequenza_manual_stage1_steps", longvid_pianosequenza_manual_stage1_steps)
            longvid_pianosequenza_manual_stage2_steps = saved_settings.get("longvid_pianosequenza_manual_stage2_steps", longvid_pianosequenza_manual_stage2_steps)
            longvid_pianosequenza_manual_stage3_steps = saved_settings.get("longvid_pianosequenza_manual_stage3_steps", longvid_pianosequenza_manual_stage3_steps)
            longvid_guide_window_policy = saved_settings.get(
                "longvid_guide_window_policy", longvid_guide_window_policy
            )
            upscale_prompt = saved_settings.get("upscale_prompt", upscale_prompt)
            upscale_sage = saved_settings.get("upscale_sage", upscale_sage)
            upscale_seed_offset = saved_settings.get("upscale_seed_offset", upscale_seed_offset)
            wan_upscale_denoise = saved_settings.get("wan_upscale_denoise", wan_upscale_denoise)
            text_encoder_device = saved_settings.get("text_encoder_device", text_encoder_device)
            performance_profile = saved_settings.get("performance_profile", performance_profile)
            seed = saved_settings.get("seed", seed)
            seed_stride = saved_settings.get("seed_stride", seed_stride)
            steps = saved_settings.get("steps", steps)
            sampler_name = saved_settings.get("sampler_name", sampler_name)
            scheduler = saved_settings.get("scheduler", scheduler)
            denoise = saved_settings.get("denoise", denoise)
            shift_video = saved_settings.get("shift_video", shift_video)
            shift_audio = saved_settings.get("shift_audio", shift_audio)
            turbo_mode = saved_settings.get("turbo_mode", turbo_mode)
            turbo_lora_name = saved_settings.get("turbo_lora_name", turbo_lora_name)
            turbo_strength = saved_settings.get("turbo_strength", turbo_strength)
            turbo_sampler_mode = saved_settings.get("turbo_sampler_mode", turbo_sampler_mode)
            reference_resize_policy = saved_settings.get("reference_resize_policy", reference_resize_policy)
            reference_resize_megapixels = saved_settings.get("reference_resize_megapixels", reference_resize_megapixels)
            reference_resize_filter = saved_settings.get("reference_resize_filter", reference_resize_filter)
            ltx_detailer_enabled = saved_settings.get("ltx_detailer_enabled", ltx_detailer_enabled)
            ltx_detailer_lora_name = saved_settings.get("ltx_detailer_lora_name", ltx_detailer_lora_name)
            ltx_detailer_strength = saved_settings.get("ltx_detailer_strength", ltx_detailer_strength)
            ltx_4k_enabled = saved_settings.get("ltx_4k_enabled", ltx_4k_enabled)
            ltx_4k_quality = saved_settings.get("ltx_4k_quality", ltx_4k_quality)
            ltx_seam_safe = saved_settings.get("ltx_seam_safe", ltx_seam_safe)
            flf_join_mode = saved_settings.get("flf_join_mode", flf_join_mode)
            flf_overlap_frames = saved_settings.get("flf_overlap_frames", flf_overlap_frames)
            ltx_looper_temporal_tile_size = saved_settings.get("ltx_looper_temporal_tile_size", ltx_looper_temporal_tile_size)
            ltx_looper_temporal_overlap = saved_settings.get("ltx_looper_temporal_overlap", ltx_looper_temporal_overlap)
            ltx_looper_guiding_strength = saved_settings.get("ltx_looper_guiding_strength", ltx_looper_guiding_strength)
            ltx_looper_overlap_strength = saved_settings.get("ltx_looper_overlap_strength", ltx_looper_overlap_strength)
            ltx_looper_cond_image_strength = saved_settings.get("ltx_looper_cond_image_strength", ltx_looper_cond_image_strength)
            ltx_looper_horizontal_tiles = saved_settings.get("ltx_looper_horizontal_tiles", ltx_looper_horizontal_tiles)
            ltx_looper_vertical_tiles = saved_settings.get("ltx_looper_vertical_tiles", ltx_looper_vertical_tiles)
            ltx_looper_spatial_overlap = saved_settings.get("ltx_looper_spatial_overlap", ltx_looper_spatial_overlap)
            v2v_guide_mode = saved_settings.get("v2v_guide_mode", v2v_guide_mode)
            v2v_source_range_policy = saved_settings.get("v2v_source_range_policy", v2v_source_range_policy)
            v2v_source_offset_seconds = saved_settings.get("v2v_source_offset_seconds", v2v_source_offset_seconds)
            v2v_source_fit = saved_settings.get("v2v_source_fit", v2v_source_fit)
            v2v_source_end_policy = saved_settings.get("v2v_source_end_policy", v2v_source_end_policy)
            v2v_audio_pairing = saved_settings.get("v2v_audio_pairing", v2v_audio_pairing)
            flf_continuity_mode = saved_settings.get("flf_continuity_mode", flf_continuity_mode)
            flf_continuity_tail_frames = saved_settings.get("flf_continuity_tail_frames", flf_continuity_tail_frames)
            flf_continuity_audio = saved_settings.get("flf_continuity_audio", flf_continuity_audio)
            voice_reference_picture_index = saved_settings.get("voice_reference_picture_index", voice_reference_picture_index)
            face_detailer_enabled = saved_settings.get("face_detailer_enabled", face_detailer_enabled)
            face_detailer_profile = saved_settings.get("face_detailer_profile", face_detailer_profile)
            face_detailer_use_sam_mask = saved_settings.get("face_detailer_use_sam_mask", face_detailer_use_sam_mask)
            secondary_lora_enabled = saved_settings.get("secondary_lora_enabled", secondary_lora_enabled)
            secondary_lora_name = saved_settings.get("secondary_lora_name", secondary_lora_name)
            secondary_lora_strength = saved_settings.get("secondary_lora_strength", secondary_lora_strength)
            secondary_lora_continuation_only = bool(saved_settings.get("secondary_lora_continuation_only", False))
            pdd_lora_name = saved_settings.get("pdd_lora_name", pdd_lora_name)
            pdd_strength = saved_settings.get("pdd_strength", pdd_strength)
            h3_controlnet_enabled = saved_settings.get("h3_controlnet_enabled", h3_controlnet_enabled)
            h3_controlnet_name = saved_settings.get("h3_controlnet_name", h3_controlnet_name)
            h3_controlnet_kind = saved_settings.get("h3_controlnet_kind", h3_controlnet_kind)
            h3_controlnet_strength = saved_settings.get("h3_controlnet_strength", h3_controlnet_strength)
            h3_controlnet_start_percent = saved_settings.get("h3_controlnet_start_percent", h3_controlnet_start_percent)
            h3_controlnet_end_percent = saved_settings.get("h3_controlnet_end_percent", h3_controlnet_end_percent)
            h3_controlnet_frame_scope = saved_settings.get("h3_controlnet_frame_scope", h3_controlnet_frame_scope)
            h3_controlnet_end_policy = saved_settings.get("h3_controlnet_end_policy", h3_controlnet_end_policy)
            fused_turbo_model_name = saved_settings.get("fused_turbo_model_name", fused_turbo_model_name)
            fused_turbo_sigma_preset = saved_settings.get("fused_turbo_sigma_preset", fused_turbo_sigma_preset)
            extended_av_profile = saved_settings.get("extended_av_profile", extended_av_profile)
            extended_av_pin_mode = saved_settings.get("extended_av_pin_mode", extended_av_pin_mode)
            extended_av_mask_profile = saved_settings.get("extended_av_mask_profile", extended_av_mask_profile)
            extended_av_custom_window_frames = saved_settings.get("extended_av_custom_window_frames", extended_av_custom_window_frames)
            extended_av_custom_overlap_frames = saved_settings.get("extended_av_custom_overlap_frames", extended_av_custom_overlap_frames)
            extended_av_handover_mode = saved_settings.get("extended_av_handover_mode", extended_av_handover_mode)
            extended_av_level_lock_mode = saved_settings.get("extended_av_level_lock_mode", extended_av_level_lock_mode)
            extended_av_joint_refine_mode = saved_settings.get("extended_av_joint_refine_mode", extended_av_joint_refine_mode)
            extended_av_joint_window_frames = saved_settings.get("extended_av_joint_window_frames", extended_av_joint_window_frames)
            extended_av_joint_window_overlap = saved_settings.get("extended_av_joint_window_overlap", extended_av_joint_window_overlap)
            extended_av_soft_audio_handover_ms = saved_settings.get(
                "extended_av_soft_audio_handover_ms", extended_av_soft_audio_handover_ms
            )
            extended_av_boundary_polish_ms = saved_settings.get(
                "extended_av_boundary_polish_ms", extended_av_boundary_polish_ms
            )
            extended_av_boundary_polish_strength = saved_settings.get(
                "extended_av_boundary_polish_strength", extended_av_boundary_polish_strength
            )
            motion_context_window_frames = saved_settings.get(
                "motion_context_window_frames", motion_context_window_frames
            )
            longvid_continuous_engine = str(saved_settings.get(
                "longvid_continuous_engine", longvid_continuous_engine
            ) or "pianosequenza_1_native_tail").strip().lower()
            # IAMCCS_LONGVID_PIANOSEQUENZA_V2_UPSTREAM_PARITY
            longvid_terminal_endpoint_mode = str(
                saved_settings.get("longvid_terminal_endpoint_mode", longvid_terminal_endpoint_mode)
                or "hard_image"
            ).strip().lower()
            if longvid_terminal_endpoint_mode == "latent_free":
                longvid_terminal_endpoint_mode = "latent_free_closure"
            if longvid_terminal_endpoint_mode not in {
                "hard_image", "latent_free_closure",
                "pianosequenza_linear", "pianosequenza_drift", "pianosequenza_native",
                "pianosequenza_phase", "pianosequenza_frozen", "pianosequenza_2stage", "pianosequenza_hd",
            }:
                longvid_terminal_endpoint_mode = "hard_image"
            explicit_multistage_toggle = "longvid_pianosequenza_2stage_enabled" in saved_settings
            longvid_pianosequenza_2stage_enabled = bool(saved_settings.get("longvid_pianosequenza_2stage_enabled", False))
            if longvid_terminal_endpoint_mode == "pianosequenza_2stage":
                # Migrate only workflows that predate the explicit boolean.
                # Once the toggle exists, OFF is authoritative and must never
                # be re-enabled by the legacy endpoint enum.
                if not explicit_multistage_toggle:
                    longvid_pianosequenza_2stage_enabled = True
                longvid_terminal_endpoint_mode = "pianosequenza_drift"
        from .iamccs_minimax_h3_timeline_director_restore import resolve_continuous_engine
        requested_longvid_mode = str(task_mode or "").lower()
        true_long_requested = requested_longvid_mode in {
            "longvid_keyframe_continuous", "pianosequenza_true_long",
        }
        if true_long_requested:
            task_mode = "longvid_keyframe_continuous"
        restored_engine = resolve_continuous_engine(longvid_continuous_engine) if str(task_mode or "").lower() == "longvid_keyframe_continuous" and not true_long_requested else None
        native_restored_engine = restored_engine if restored_engine and restored_engine["backend_family"] == "native_tail" else None
        extended_selected_engine = restored_engine if restored_engine and restored_engine["backend_family"] == "extended_av" else None
        if native_restored_engine is not None:
            # Native TimelineDirector owns incoming overlap. Honour the explicit
            # 22/39/56-frame selector instead of hard-coding 22 for every take.
            flf_continuity_mode = "longvid_latent_tail_experimental"
            longvid_guide_window_policy = "standard_positioned"
            longvid_terminal_endpoint_mode = native_restored_engine["terminal_endpoint_mode"]
            longvid_pianosequenza_2stage_enabled = False
            if bool(upscale_enabled) and str(upscale_mode or "off").strip().lower() not in {"", "off", "none"}:
                raise ValueError("LONG KEYFRAME CONTINUOUS native TimelineDirector requires Native Delivery. Disable inline upscale; perform whole-sequence spatial/upscale only after the continuous native master is assembled.")
            upscale_enabled = False
            upscale_mode = "off"
        if extended_selected_engine is not None:
            # Real Extended AV backend: never route through the native Tail
            # sampler. Exact masked pin and trimmed-head assembly are mandatory.
            extended_av_pin_mode = "masked"
            extended_av_mask_profile = "exact"
            longvid_terminal_endpoint_mode = "latent_free_closure"
        requested_text_encoder_device = str(text_encoder_device or "gpu_auto").strip().lower()
        text_encoder_device = {
            "auto": "gpu_auto",
            "cpu_safe_12gb": "cpu_direct",
        }.get(requested_text_encoder_device, requested_text_encoder_device)
        if text_encoder_device not in {"gpu_auto", "cpu_direct"}:
            text_encoder_device = "gpu_auto"
        audio_mode = _normalise_h3_audio_mode(audio_mode)
        # MOVE disabled:
        # move_requested = str(task_mode or "").strip().lower() == h3_move.MODE
        # if move_requested:
        #     task_mode = h3_move.native_task(saved_settings)
        requested_task_key = str(task_mode or "").strip().lower()
        # LongVid lip-sync deliberately remains on the proven T2VA/AddGuide
        # topology.  The older REF2VA+AddGuide hybrid is accepted only as a
        # serialized alias and is migrated to the safe guided audio-drive
        # route by ``build_shotplan``.
        longvid_lipsync_requested = requested_task_key in {
            "longvid_guided_lipsync", "longvid_audio_drive_lipsync",
            "longvid_ref2vid_lipsync", "longvid_lipsync", "longvid_ref2va_lipsync",
        }
        motion_context_requested = requested_task_key in {
            "longvid_motion_context", "longvid_motion_context_auto_chain", "motion_context_auto_chain",
            "longvid_continuous_guided", "long_continuous_guided",
        }
        continuous_guided_requested = requested_task_key in {
            "longvid_continuous_guided", "long_continuous_guided",
        }
        masked_loop_requested = requested_task_key in {
            "longvid_keyframe_continuous",
            "longvid_masked_loop_guided", "masked_loop_guided", "long_masked_loop_guided",
            "guided_av_loop_experimental", "longvid_guided_av_loop_experimental",
        }
        multishot_hardcut_requested = requested_task_key in {
            "longvid_multishot_hardcut", "long_hardcut_video", "longvid_hardcut_video",
        }
        # Keep the positioned-guides controls in their own mode family.  The
        # Settings PRO node intentionally remembers every panel's values, so a
        # value selected while LongVid was active can still be present after
        # switching to I2V/FL2V/REF2V.  Remembered is not the same as active.
        longvid_guides_requested = requested_task_key in {
            "longvid_guides", "longvid", "long_video_guides",
        }
        extended_av_requested = requested_task_key in {
            "fl2va_extended_av", "extended_av", "long_i2v_extended_av",
        }
        longvid_requested = (
            longvid_guides_requested
            or extended_av_requested
            or requested_task_key == "keyframe_joint_native"
            or longvid_lipsync_requested
            or motion_context_requested
            or masked_loop_requested
            or multishot_hardcut_requested
        )
        lipsync_requested = requested_task_key in {"ref2vid_lipsync", "lipsync_ref2vid"} or longvid_lipsync_requested
        requested_legacy_audio_mode = audio_mode
        # LipSync uses one actual AudioBoard source in two compatible stock-H3
        # contexts: Ref2VA/AddGuide conditioning and a locked AV latent.
        timeline_audio_owned = longvid_requested or lipsync_requested
        lipsync_audio_forced = lipsync_requested and audio_mode != "h3_custom_audio_drive"
        longvid_guided_audio_drive = longvid_requested and (
            longvid_lipsync_requested or audio_mode == "h3_custom_audio_drive"
        )
        longvid_audio_normalized = (
            longvid_requested
            and not longvid_lipsync_requested
            and audio_mode not in {"h3_native_generated", "h3_custom_audio_drive"}
        )
        if lipsync_requested:
            audio_mode = "h3_custom_audio_drive"
        elif longvid_audio_normalized:
            audio_mode = "h3_native_generated"
        v2v_guide_mode = str(v2v_guide_mode or "raw_only")
        if v2v_guide_mode not in {"raw_only", "raw_pose", "raw_depth", "raw_depth_pose"}:
            v2v_guide_mode = "raw_only"
        v2v_source_range_policy = str(v2v_source_range_policy or "timeline_segment")
        if v2v_source_range_policy not in {"timeline_segment", "sequential_requested", "repeat_from_offset"}:
            v2v_source_range_policy = "timeline_segment"
        v2v_source_fit = str(v2v_source_fit or "canvas_pad")
        if v2v_source_fit not in {"native_adapt", "canvas_pad", "canvas_crop", "stretch"}:
            v2v_source_fit = "canvas_pad"
        v2v_source_end_policy = str(v2v_source_end_policy or "hold_last_for_grid")
        if v2v_source_end_policy not in {"hold_last_for_grid", "hold_last_visible", "error"}:
            v2v_source_end_policy = "hold_last_for_grid"
        v2v_audio_pairing = str(v2v_audio_pairing or "pair_with_source_video")
        if v2v_audio_pairing not in {"pair_with_source_video", "standalone_reference", "off"}:
            v2v_audio_pairing = "pair_with_source_video"
        flf_continuity_mode = str(flf_continuity_mode or "stable_keyframes")
        if flf_continuity_mode not in {"stable_keyframes", "native_av_context", "longvid_latent_tail_experimental"}:
            flf_continuity_mode = "stable_keyframes"
        try:
            flf_continuity_tail_frames = int(flf_continuity_tail_frames)
        except (TypeError, ValueError):
            flf_continuity_tail_frames = 22
        if flf_continuity_tail_frames not in {22, 39, 56}:
            flf_continuity_tail_frames = 22
        longvid_guide_window_policy = str(longvid_guide_window_policy or "legacy_auto").strip().lower()
        if longvid_guide_window_policy not in {"legacy_auto", "standard_positioned", "adaptive_latent_tail"}:
            longvid_guide_window_policy = "legacy_auto"
        legacy_adaptive_window_requested = (
            flf_continuity_mode == "longvid_latent_tail_experimental"
        )
        adaptive_guide_windows_selected = bool(
            longvid_guide_window_policy == "adaptive_latent_tail"
            or (longvid_guide_window_policy == "legacy_auto" and legacy_adaptive_window_requested)
        )
        adaptive_guide_windows_enabled = bool(
            longvid_guides_requested and adaptive_guide_windows_selected
        )
        linked_stage_pairs = H3_LINKED_STAGE_PAIRS
        linked_factor_text = str(upscale_link_factor or "640x384 -> 1280x768").strip()
        # v1.2/v1.3 exposed 2x/3x/4x for a short-lived delivery-link experiment.
        # Preserve those serialized values without allowing them to change the new stage contract.
        if linked_factor_text.lower() in {"2x", "3x", "4x", "false", "none", ""}:
            linked_factor_text = "640x384 -> 1280x768"
        if linked_factor_text not in linked_stage_pairs:
            linked_factor_text = "640x384 -> 1280x768"
        stage_low_width, stage_low_height, stage_high_width, stage_high_height = linked_stage_pairs[linked_factor_text]
        longvid_multistage_selected = bool(longvid_pianosequenza_2stage_enabled)
        linked_stage_active = bool(
            longvid_guides_requested
            and upscale_link_to_native
            and longvid_multistage_selected
        )
        if linked_stage_active:
            # Queue truth: the visible/native H3 canvas becomes the HIGH stage.
            # The 2-stage sampler receives the linked LOW stage separately.
            width, height = stage_high_width, stage_high_height
        width = _h3_legal_dimension(width, 960)
        height = _h3_legal_dimension(height, 544)
        image_width = _h3_legal_dimension(image_width, width)
        image_height = _h3_legal_dimension(image_height, height)
        reference_resize_megapixels = _finite_float(reference_resize_megapixels, 0.5, 0.1, 2.0)
        selected_ltx_detailer = str(ltx_detailer_lora_name or "").strip()
        ltx_detailer_requested = bool(ltx_detailer_enabled)
        ltx_detailer_available = _model_file_available("loras", selected_ltx_detailer)
        effective_ltx_detailer = ltx_detailer_requested and ltx_detailer_available
        # Delivery upscale remains independent. The link above controls only the
        # generation-time LOW/HIGH pair of Pianosequenza 2 Stage.
        upscale_target_width = max(256, int(_finite_float(upscale_width, width * 2, 256, 7680)))
        upscale_target_height = max(256, int(_finite_float(upscale_height, height * 2, 256, 4320)))
        ltx_4k_requested = bool(ltx_4k_enabled)
        true_4k_target = _is_true_4k_delivery(upscale_target_width, upscale_target_height)
        effective_ltx_4k = (
            ltx_4k_requested
            and bool(upscale_enabled)
            and str(upscale_mode) in {"ltx23", "ltx23_per_chunk"}
            and true_4k_target
        )
        ltx_4k_quality = str(ltx_4k_quality or "ULTRA").upper()
        if ltx_4k_quality not in {"ULTRA", "HIGH", "MEDIUM", "LOW"}:
            ltx_4k_quality = "ULTRA"
        face_detailer_profile = str(face_detailer_profile or "balanced").lower()
        if face_detailer_profile not in {"balanced", "small_faces", "gentle", "sam_face_mask", "wide_character_12gb", "multi_face"}:
            face_detailer_profile = "balanced"
        face_detailer_mode = str(saved_settings.get("face_detailer_mode", "auto_from_profile") or "auto_from_profile").strip().lower()
        if face_detailer_mode not in {"auto_from_profile", "single", "multi_face"}:
            face_detailer_mode = "auto_from_profile"
        face_detailer_max_faces = max(1, min(8, int(_finite_float(saved_settings.get("face_detailer_max_faces", 4), 4, 1, 8))))
        face_detailer_min_coverage = max(0.0, min(1.0, _finite_float(saved_settings.get("face_detailer_min_coverage", 0.10), 0.10, 0.0, 1.0)))

        requested_turbo_mode = str(turbo_mode or "off")
        fusion_profile = str(acceleration or "").lower()
        fusion_steps = TURBO_FUSION_STEPS.get(fusion_profile)
        anyflow_lora = ""
        if fusion_profile == ANYFLOW2_PROFILE:
            if requested_task_key not in {"t2va", "ref2va"}:
                raise ValueError("NVIDIA AnyFlow 2.0 requires the H3 T2VA or Ref2VA task.")
            import nodes as comfy_nodes

            installed = anyflow2_assets(folder_paths.get_filename_list("loras"), folder_paths.get_full_path,
                                        comfy_nodes.NODE_CLASS_MAPPINGS)[requested_task_key]
            if not installed:
                raise ValueError(f"NVIDIA AnyFlow 2.0: install both ComfyUI nodes and the matching {requested_task_key.upper()} 4-step LoRA.")
            if ANYFLOW2_NAME.search(str(turbo_lora_name or "")) and turbo_lora_name not in installed:
                raise ValueError(f"Select the {requested_task_key.upper()} AnyFlow 2.0 adapter for this task.")
            anyflow_lora = turbo_lora_name if turbo_lora_name in installed else installed[0]
            requested_turbo_mode = "off"
            saved_settings["h3_omni_enabled"] = False
            saved_settings["h3_veda_enabled"] = False
            if secondary_lora_enabled and re.search(r"(?:anyflow|turbo|pika.*flex)", str(secondary_lora_name), re.IGNORECASE):
                raise ValueError("AnyFlow 2.0 uses its own four-step model and schedule. Remove the additional speed LoRA.")
        if fusion_steps:
            if requested_task_key != "ref2va":
                raise ValueError("LightX2V Turbo Fusion requires the H3 Ref2VA task.")
            if saved_settings.get("h3_omni_enabled"):
                raise ValueError("Disable FastH3 Omni before using LightX2V Turbo Fusion.")
            installed = turbo_fusion_assets(folder_paths.get_filename_list("loras"), folder_paths.get_full_path)[fusion_profile]
            if not installed:
                raise ValueError(f"Install the LightX2V Turbo Fusion {fusion_steps}-step ComfyUI LoRA before queuing.")
            if TURBO_FUSION_NAME.search(str(turbo_lora_name or "")) and turbo_lora_name not in installed:
                raise ValueError(f"Select an installed Turbo Fusion {fusion_steps}-step ComfyUI LoRA.")
            turbo_lora_name = turbo_lora_name if turbo_lora_name in installed else installed[0]
            requested_turbo_mode = "early_8_10"
            turbo_sampler_mode = "stock"
            if secondary_lora_enabled and re.search(r"(?:anyflow|turbo|pika.*flex)", str(secondary_lora_name), re.IGNORECASE):
                raise ValueError("Turbo Fusion already contains its acceleration adapters. Remove the additional speed LoRA.")
        validate_settings({"task_mode": task_mode, "turbo_mode": requested_turbo_mode,
                           "turbo_lora_name": turbo_lora_name, "pdd_lora_name": pdd_lora_name,
                           "acceleration": acceleration, "audio_mode": audio_mode,
                           "fused_turbo_model_name": fused_turbo_model_name,
                           "secondary_lora_enabled": secondary_lora_enabled})
        auto_extend_mode = str(saved_settings.get("h3_auto_extend_mode", "off") or "off").strip().lower()
        if auto_extend_mode not in {"off", "motion_context_auto_chain"}:
            auto_extend_mode = "off"
        auto_extend_continue_audio = bool(saved_settings.get("h3_auto_extend_continue_audio", True))
        native_window_seconds = float(H3_MAX_TRAINED_FRAMES) / float(H3_FPS)

        # Phase B: duration is editorial truth; >15 s on ONE authored image or
        # prompt slot automatically selects the production EXTEND-style engine.
        # This is intentionally independent of the old manual AUTO EXTEND
        # switch, which remains serialized only for workflow compatibility.
        authored_slot_count = _authored_slot_count_for_auto_extend(timeline_data)
        same_authored_slot = authored_slot_count <= 1
        phase_b_extend_supported_tasks = {
            "auto", "auto_from_timeline", "auto_from_shotboard",
            "t2va", "t2va_continuous", "i2va", "fl2va", "fl2va_stable", "fl2va_continuous",
            "ref2va", "ref2va_audio", "ref2va_reference",
        }
        phase_b_auto_extend_requested = bool(
            not longvid_requested
            and not (saved_settings.get("h3_omni_enabled", False) and requested_task_key == "ref2va")
            and requested_task_key in phase_b_extend_supported_tasks
            and same_authored_slot
            and float(duration_seconds) > AUTO_EXTEND_SLOT_THRESHOLD_SECONDS + 1e-6
        )
        legacy_auto_extend_requested = bool(
            not phase_b_auto_extend_requested
            and auto_extend_mode != "off"
            and not longvid_requested
            and requested_task_key in {
                "auto", "auto_from_timeline", "auto_from_shotboard",
                "t2va", "i2va", "fl2va", "fl2va_stable", "fl2va_continuous",
            }
            and float(duration_seconds) > native_window_seconds + 1e-6
        )
        auto_extend_requested = bool(phase_b_auto_extend_requested or legacy_auto_extend_requested)
        if phase_b_auto_extend_requested:
            compiled_task_mode = "t2va_continuous" if requested_task_key == "t2va_continuous" else "fl2va_extended_av"
        elif legacy_auto_extend_requested:
            compiled_task_mode = "motion_context_auto_chain"
        else:
            compiled_task_mode = "ref2va" if task_mode == "reference_image" else task_mode
        if native_restored_engine is not None:
            compiled_task_mode = "longvid_guides"
        elif extended_selected_engine is not None:
            compiled_task_mode = "fl2va_extended_av"
        if compiled_task_mode != requested_task_key:
            if anyflow_lora:
                raise ValueError("The selected extension changes the AnyFlow task. Use a native T2VA or Ref2VA take.")
            if fusion_steps:
                raise ValueError("The selected extension changes the Turbo Fusion task. Use a native Ref2VA take.")
        extended_av_root_task = "ref2va" if requested_task_key.startswith("ref2va") else "t2va"
        if extended_selected_engine is not None:
            # For a board opened with Picture 1, Extended AV MUST begin with
            # image-to-video, not silently fall back to a text-only root.
            active_timeline = _timeline_dict(timeline_data)
            visual_rows = active_timeline.get("rows", [])
            has_opening_image = bool(active_timeline.get("image_paths") or any(
                isinstance(row, dict) and str(row.get("type", "")).lower() == "image"
                and (row.get("imageFile") or row.get("image_path") or row.get("path"))
                for row in (visual_rows if isinstance(visual_rows, list) else [])
            ))
            extended_av_root_task = "i2va" if has_opening_image else "t2va"
        compiled_motion_context_tail_frames = 0 if native_restored_engine is not None else int(flf_continuity_tail_frames)
        if legacy_auto_extend_requested and compiled_motion_context_tail_frames not in {22, 39, 56}:
            compiled_motion_context_tail_frames = 22
        compiled_motion_context_audio = bool(auto_extend_continue_audio) if legacy_auto_extend_requested else bool(flf_continuity_audio)
        if phase_b_auto_extend_requested:
            LOG.info(
                "MiniMax H3 AUTO EXTEND-style | requested_task=%s | compiled_task=fl2va_extended_av | root_task=%s | duration=%.3fs | authored_slots=%d | threshold=%.3fs | junction=masked_exact",
                requested_task_key or str(task_mode), extended_av_root_task, float(duration_seconds),
                int(authored_slot_count), AUTO_EXTEND_SLOT_THRESHOLD_SECONDS,
            )
        elif legacy_auto_extend_requested:
            LOG.info(
                "MiniMax H3 legacy auto-extend | requested_task=%s | compiled_task=%s | duration=%.3fs | threshold=%.3fs | tail=%df | continue_audio=%s",
                requested_task_key or str(task_mode), compiled_task_mode, float(duration_seconds),
                native_window_seconds, int(compiled_motion_context_tail_frames), bool(compiled_motion_context_audio),
            )
        selected_turbo_lora = str(turbo_lora_name or "").strip()
        fasth3_requested = str(acceleration or "").lower() == "fasth3_dense_6step"
        if fasth3_requested and requested_turbo_mode != "off":
            raise ValueError("FastH3 Dense 6-Step is a complete distilled native sampling profile; set Turbo mode to off")
        turbo_requested = requested_turbo_mode != "off"
        turbo_available = _model_file_available("loras", selected_turbo_lora)
        effective_turbo_mode = requested_turbo_mode if turbo_requested and turbo_available else "off"
        selected_secondary_lora = str(secondary_lora_name or "").strip()
        secondary_strength = _finite_float(secondary_lora_strength, 0.0, -2.0, 2.0)
        secondary_lora_requested = bool(secondary_lora_enabled) and bool(selected_secondary_lora) and abs(secondary_strength) > 1e-8
        secondary_lora_available = _model_file_available("loras", selected_secondary_lora)
        secondary_lora_duplicate = bool(
            secondary_lora_requested
            and (effective_turbo_mode != "off" or fasth3_requested)
            and selected_secondary_lora.casefold() == selected_turbo_lora.casefold()
        )
        selected_pdd_lora = str(pdd_lora_name or "").strip()
        pdd_strength_value = _finite_float(pdd_strength, 1.0, 0.0, 2.0)
        pdd_requested = str(acceleration or "").lower() in {
            "pdd_native_8step", "iamccs_progressive_pdd_2stage",
        }
        pdd_available = _model_file_available("loras", selected_pdd_lora)
        selected_controlnet = str(h3_controlnet_name or "").strip()
        # CONTROLNET V2V is a first-class filmmaker mode as well as an
        # advanced optional patch. Selecting the mode must therefore activate
        # the lazy branch even when an older serialized toggle is still OFF.
        controlnet_mode_requested = requested_task_key in {
            "v2va_controlnet", "controlnet_v2v", "h3_fun_controlnet",
        }
        controlnet_requested = bool(h3_controlnet_enabled) or controlnet_mode_requested
        controlnet_available = (
            _model_file_available("model_patches", selected_controlnet)
            or _model_file_available("controlnet", selected_controlnet)
        )
        controlnet_kind = str(h3_controlnet_kind or "pose_dwpose").strip().lower()
        if controlnet_kind not in {"pose_dwpose", "depth", "canny", "hed", "mlsd", "inpaint"}:
            controlnet_kind = "pose_dwpose"
        controlnet_strength = _finite_float(h3_controlnet_strength, 1.0, 0.0, 2.0)
        controlnet_start = _finite_float(h3_controlnet_start_percent, 0.0, 0.0, 1.0)
        controlnet_end = _finite_float(h3_controlnet_end_percent, 1.0, 0.0, 1.0)
        # Stale/legacy widget values must not block workflows that are not
        # using H3 Fun ControlNet.  The interval is meaningful only while the
        # feature is explicitly enabled; keep the strict validation in that
        # case so an active ControlNet can never receive an empty range.
        if controlnet_requested and controlnet_end <= controlnet_start:
            raise ValueError("H3 Fun ControlNet end percent must be greater than start percent")
        if not controlnet_requested:
            controlnet_start, controlnet_end = 0.0, 1.0
        controlnet_scope = str(h3_controlnet_frame_scope or "timeline_segment").strip().lower()
        if controlnet_scope not in {"timeline_segment", "repeat_each_chunk"}:
            controlnet_scope = "timeline_segment"
        controlnet_end_policy = str(h3_controlnet_end_policy or "strict_match").strip().lower()
        if controlnet_end_policy not in {"strict_match", "hold_last"}:
            controlnet_end_policy = "strict_match"
        requested_steps = max(1, int(_finite_float(steps, 16, 1, 100)))
        fused_turbo_requested = str(acceleration or "").lower() == "matlowai_fused_turbo_manual_sigma"
        fused_turbo_model = str(fused_turbo_model_name or "").strip()
        fused_convrot = "convrot" in fused_turbo_model.lower()
        fused_supported_tasks = {"t2va", "i2va", "fl2va", "ref2va"} if fused_convrot else {"t2va"}
        fused_turbo_sigma = str(fused_turbo_sigma_preset or "4_step").strip().lower()
        if fused_turbo_sigma not in {"4_step", "6_step", "8_step"}:
            fused_turbo_sigma = "4_step"
        if fused_turbo_requested:
            if not fused_turbo_model or not _model_file_available("diffusion_models", fused_turbo_model):
                raise ValueError("Fused Fast H3 needs a selected installed MiniMax H3 model in diffusion_models")
            if requested_turbo_mode != "off" or pdd_requested or secondary_lora_requested:
                raise ValueError("Fused Fast H3 is a complete model profile: turn Turbo, PDD and secondary LoRA off")
            if str(task_mode or "auto_from_timeline").lower() not in fused_supported_tasks | {"auto_from_timeline"}:
                raise ValueError(
                    "Fused Fast H3 is restricted to T2VA. "
                    "Use the standard H3 backend for every image, reference, V2VA, LongVid and Multi-Shot route."
                )
        # Distilled/complete speed presets own the sigma grid they were trained
        # on.  Compile their documented contract before planning so stale saved
        # workflow values cannot silently run PDD/SLA/FastH3/etc. on the wrong
        # step count or modality shifts.  Native/manual sampling remains freely
        # editable; selecting the Native UI preset merely restores its baseline.
        turbo_asset = (
            describe_asset(selected_turbo_lora, folder_paths.get_full_path("loras", selected_turbo_lora))
            if turbo_requested and turbo_available and not fasth3_requested and not pdd_requested and not fused_turbo_requested
            else {}
        )
        turbo_declared_steps = int(turbo_asset.get("declared_steps") or 0)
        three_step_turbo_active = bool(effective_turbo_mode != "off" and turbo_declared_steps == 3)
        effective_steps = 3 if three_step_turbo_active else requested_steps
        authored_sampling_request = {
            "steps": int(requested_steps),
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "denoise": float(denoise),
            "shift_video": float(shift_video),
            "shift_audio": float(shift_audio),
        }
        speed_preset_contract = None if requested_task_key == "v2va_face_swap_lora" else _speed_preset_contract(
            acceleration=str(acceleration),
            turbo_mode=str(effective_turbo_mode),
            turbo_lora_name=selected_turbo_lora,
            fused_sigma_preset=fused_turbo_sigma,
        )
        if speed_preset_contract:
            values = speed_preset_contract.get("values") or {}
            effective_steps = max(1, int(values.get("steps", effective_steps)))
            sampler_name = str(values.get("sampler_name", sampler_name))
            scheduler = str(values.get("scheduler", scheduler))
            denoise = float(values.get("denoise", denoise))
            shift_video = float(values.get("shift_video", shift_video))
            shift_audio = float(values.get("shift_audio", shift_audio))
            if "pdd_strength" in values:
                pdd_strength_value = float(values["pdd_strength"])
            if "turbo_strength" in values:
                turbo_strength = float(values["turbo_strength"])
            if "h3_sla_sparsity" in values:
                saved_settings["h3_sla_sparsity"] = float(values["h3_sla_sparsity"])
            if "h3_sla_dense_last_steps" in values:
                saved_settings["h3_sla_dense_last_steps"] = int(values["h3_sla_dense_last_steps"])
            LOG.info(
                "H3 sampling preset contract | preset=%s | steps=%d | sampler=%s | scheduler=%s | shifts=%.2f/%.2f",
                speed_preset_contract.get("id", "unknown"), effective_steps, sampler_name, scheduler,
                shift_video, shift_audio,
            )
        plan = build_shotplan(
            defer_reference_windows=bool(saved_settings.get("h3_omni_enabled", False) and compiled_task_mode == "ref2va"),
            multishot_boundary_mode=str(saved_settings.get("h3_multishot_boundary_mode", "joint")),
            timeline_data=timeline_data,
            global_prompt=global_prompt,
            duration_seconds=duration_seconds,
            task_mode=compiled_task_mode,
            audio_mode=audio_mode,
            prompt_mapping=prompt_mapping,
            flf_join_mode=flf_join_mode,
            flf_overlap_frames=flf_overlap_frames,
            upscale_mode=upscale_mode,
            width=width,
            height=height,
            acceleration=acceleration,
            ref_image_size=ref_image_size,
            text_encoder_device=text_encoder_device,
            reference_roles=[reference_role_1, reference_role_2, reference_role_3, reference_role_4],
            reference_video_role=reference_video_role,
            reference_audio_role=reference_audio_role,
            sol_conditioning=sol_conditioning,
            spectrum_profile=spectrum_profile,
            vram_clean_before_decode=vram_clean_before_decode,
            rife_mode=rife_mode,
            upscale_enabled=upscale_enabled,
            voice_reference_picture_index=voice_reference_picture_index,
            motion_context_tail_frames=compiled_motion_context_tail_frames,
            timeline_director_native=bool(restored_engine),
            latent_tail_context_frames=(
                int(flf_continuity_tail_frames)
                if (
                    (str(task_mode or "").strip().lower() == "longvid_guides"
                     and adaptive_guide_windows_enabled) or bool(native_restored_engine)
                )
                else 0
            ),
            motion_context_audio=bool(compiled_motion_context_audio),
            motion_context_window_frames=motion_context_window_frames,
            longvid_terminal_endpoint_mode=(
                longvid_terminal_endpoint_mode if (longvid_guides_requested or native_restored_engine or extended_selected_engine) else "hard_image"
            ),
            keyframe_joint_latent_new=bool(saved_settings.get("keyframe_joint_latent_new", True)),
            extended_av_profile=str(extended_av_profile or "safe_8_12gb"),
            extended_av_window_policy=str(saved_settings.get("extended_av_window_policy", "max_native")),
            extended_av_pin_mode=str(extended_av_pin_mode or "masked"),
            extended_av_mask_profile=str(extended_av_mask_profile or "exact"),
            extended_av_custom_window_frames=int(extended_av_custom_window_frames or 192),
            extended_av_custom_overlap_frames=int(extended_av_custom_overlap_frames or 39),
            extended_av_handover_mode=str(extended_av_handover_mode or "auto"),
            extended_av_level_lock_mode=str(extended_av_level_lock_mode or "auto"),
            extended_av_joint_refine_mode=str(extended_av_joint_refine_mode or "off"),
            extended_av_joint_window_frames=int(extended_av_joint_window_frames or 192),
            extended_av_joint_window_overlap=int(extended_av_joint_window_overlap or 39),
            extended_av_root_task=str(extended_av_root_task),
            extended_av_soft_audio_handover_ms=float(extended_av_soft_audio_handover_ms),
            extended_av_boundary_polish_ms=float(extended_av_boundary_polish_ms),
            extended_av_boundary_polish_strength=float(extended_av_boundary_polish_strength),
        )
        if plan.get("extended_av", {}).get("window_policy") == "max_native":
            LOG.info(
                "H3 Continuous/Evolving max window | root=%s | sampled=%df | context=%df | hidden_tail=%df | first_visible=%df | continuation_capacity=%df | segments=%d",
                plan["extended_av_root_task"], plan["chunk_max_frames"],
                plan["extended_av"]["overlap_frames"], plan["extended_av"]["boundary_runway_frames"],
                plan["chunks"][0]["visible_frame_count"], plan["extended_av"]["unique_capacity_frames"],
                len(plan["chunks"]),
            )
        if isinstance(plan, dict):
            plan["duration_authority"] = (
                "settings_pro" if "duration_seconds" in external_settings else "shotboard"
            )
            plan["duration_master_seconds"] = float(duration_seconds)
            plan["requested_task_mode"] = str(task_mode)
            plan["auto_extended_duration"] = {
                "schema": "iamccs.minimax_h3.auto_extended_duration.v2",
                "enabled": bool(auto_extend_requested),
                "engine": (
                    "extend_style_masked_exact" if phase_b_auto_extend_requested
                    else "legacy_motion_context_auto_chain" if legacy_auto_extend_requested
                    else "native_single_window"
                ),
                "mode": "automatic_same_slot" if phase_b_auto_extend_requested else str(auto_extend_mode),
                "requested_task_mode": str(task_mode),
                "compiled_task_mode": str(compiled_task_mode),
                "root_task": str(extended_av_root_task) if phase_b_auto_extend_requested else "",
                "authored_slot_count": int(authored_slot_count),
                "same_authored_slot": bool(same_authored_slot),
                "threshold_seconds": float(AUTO_EXTEND_SLOT_THRESHOLD_SECONDS if phase_b_auto_extend_requested else native_window_seconds),
                "continue_audio": bool(True if phase_b_auto_extend_requested else compiled_motion_context_audio) if auto_extend_requested else False,
                "context_frames": int(extended_av_custom_overlap_frames if phase_b_auto_extend_requested else compiled_motion_context_tail_frames) if auto_extend_requested else 0,
                "reason": (
                    "same_authored_slot_exceeds_15s" if phase_b_auto_extend_requested
                    else "legacy_duration_exceeds_native_window" if legacy_auto_extend_requested
                    else "single_window_or_multishot"
                ),
            }
        if native_restored_engine is not None:
            from .iamccs_minimax_h3_timeline_director_restore import (annotate_restored_plan, apply_evolving_native_conditioning)
            annotate_restored_plan(plan, native_restored_engine, overlap_frames=int(flf_continuity_tail_frames))
            if native_restored_engine["engine"] == "pianosequenza_evolving":
                apply_evolving_native_conditioning(plan, _timeline_dict(timeline_data), global_prompt)
        elif extended_selected_engine is not None:
            if plan.get("task_mode") != "fl2va_extended_av" or not isinstance(plan.get("extended_av"), dict):
                raise RuntimeError("Extended AV dropdown selected, but real masked Extended AV backend was not compiled")
            plan["requested_task_mode"] = "longvid_keyframe_continuous"
            plan["longvid_engine"] = "extended_av_continuous"
            plan["mode_contract"]["selected_engine"] = "extended_av_continuous"
            plan["mode_contract"]["public_mode"] = "longvid_keyframe_continuous"
            plan["mode_contract"]["native_incoming_overlap"] = False
            plan["mode_contract"]["extended_av_trimmed_prefix"] = True
        if true_long_requested:
            if not isinstance(plan.get("iamccs_continuous_av"), dict):
                raise RuntimeError("True_long requires the native continuous AV plan")
            plan["longvid_engine"] = "pianosequenza_true_long"
            plan["requested_task_mode"] = requested_longvid_mode
            plan["iamccs_continuous_av"]["segment_checkpoints"] = True
            plan.setdefault("mode_contract", {}).update({
                "public_name": "LONGVID · PIANOSEQUENZA TRUE LONG",
                "public_mode": "longvid_keyframe_continuous",
                "selected_engine": "pianosequenza_true_long",
                "engine_selector_ignored": True,
            })
        longvid_guides_active = bool(
            isinstance(plan, dict)
            and str(plan.get("task_mode", "") or "").strip().lower() == "longvid_guides"
        )
        if isinstance(plan, dict):
            # Mode isolation is enforced in the planner, not merely by hiding
            # controls in JavaScript.  This makes queued/API workflows safe as
            # well and lets Settings PRO keep per-mode selections for later.
            plan["pianosequenza_2stage_enabled"] = bool(
                longvid_guides_active and longvid_multistage_selected
            )
            plan["pianosequenza_hd_enabled"] = bool(
                longvid_guides_active
                and str(longvid_terminal_endpoint_mode).lower() == "pianosequenza_hd"
            )
            plan["pianosequenza_hd_settings"] = {
                "lowres_scale": 0.5,
                "high_step_fraction": 0.25,
                "tail_frames": int(flf_continuity_tail_frames),
                "drift_each_continuation": True,
                "fixed_stage_count": 2,
            }
            plan["pianosequenza_2stage_settings"] = {
                "resolution_link_enabled": bool(linked_stage_active),
                "resolution_pair": linked_factor_text,
                "low_width": int(stage_low_width),
                "low_height": int(stage_low_height),
                "high_width": int(width),
                "high_height": int(height),
                "stage_profile": str(longvid_pianosequenza_stage_profile or "2_stage_full"),
                "stage_count": str(longvid_pianosequenza_stage_count or "2_stage"),
                "split_mode": str(longvid_pianosequenza_split_mode or "auto"),
                "auto_profile": str(longvid_pianosequenza_auto_profile or "balanced"),
                "manual_stage1_steps": int(longvid_pianosequenza_manual_stage1_steps or 0),
                "manual_stage2_steps": int(longvid_pianosequenza_manual_stage2_steps or 0),
                "manual_stage3_steps": int(longvid_pianosequenza_manual_stage3_steps or 0),
            }
            plan["upscale_link_to_native"] = bool(linked_stage_active)
            plan["upscale_link_factor"] = linked_factor_text
            plan["longvid_guide_window_policy"] = {
                "requested": (
                    str(longvid_guide_window_policy)
                    if longvid_guides_active
                    else "not_applicable"
                ),
                "adaptive_enabled": bool(adaptive_guide_windows_enabled),
                "window_frames": (
                    int(motion_context_window_frames) if longvid_guides_active else 0
                ),
                "tail_frames": int(flf_continuity_tail_frames) if adaptive_guide_windows_enabled else 0,
                "standard_contract": "positioned_guides_no_hidden_latent_prefix",
            }
            if plan["pianosequenza_2stage_enabled"]:
                LOG.info(
                    "MiniMax H3 MULTI-STAGE LINK | enabled=%s | pair=%s | low=%dx%d | high=%dx%d | profile=%s | task=%s",
                    bool(linked_stage_active), linked_factor_text, int(stage_low_width), int(stage_low_height),
                    int(width), int(height), str(longvid_pianosequenza_stage_profile), str(task_mode),
                )
        if str(task_mode) == "v2va_face_swap":
            plan["face_swap"] = face_swap_settings(saved_settings)
            validate_face_swap_plan({**plan, "face_detailer_enabled": face_detailer_enabled})
        plan["h3_sla"] = {
            "sparsity": max(0.0, min(0.95, float(saved_settings.get("h3_sla_sparsity", 0.85)))),
            "dense_last_steps": max(0, min(20, int(saved_settings.get("h3_sla_dense_last_steps", 0)))),
        }
        continuity_requested = flf_continuity_mode == "native_av_context"
        # Native AV tail injection is implemented only for true FL2VA chunks.
        # REF2VA audio/reference and V2VA are deliberately independent/hard
        # cut routes, even if an old board retains FLF widget values.
        continuity_enabled = bool(
            continuity_requested
            and not continuous_guided_requested
            and bool(plan.get("flf_anchor_mode"))
            and int(plan.get("total_segments", 0)) > 1
            and all(str(chunk.get("task_mode", "")).lower() == "fl2va" for chunk in plan.get("chunks", []))
        )
        plan["native_av_continuity"] = {
            "schema": "iamccs.minimax_h3.native_av_continuity",
            "schema_version": 1,
            "mode": flf_continuity_mode,
            "enabled": continuity_enabled,
            "tail_frames": flf_continuity_tail_frames,
            "continue_audio": bool(flf_continuity_audio),
            "audio_tail_seconds": 4.0,
            "source": "shotboard",
        }
        # Adaptive Guide Windows are now an explicit policy. STANDARD_POSITIONED
        # keeps ordinary positioned-guide technical windows (typically 362f)
        # without a hidden 22f latent prefix. LEGACY_AUTO preserves old saves.
        latent_tail_requested = bool(
            (longvid_guides_active and adaptive_guide_windows_enabled) or bool(native_restored_engine)
        )
        if latent_tail_requested:
            if str(audio_mode or "").strip().lower() != "h3_native_generated":
                raise ValueError(
                    "LONG KEYFRAME native sampled AV AudioCon currently requires H3 NATIVE AUDIO. "
                    "Select h3_native_generated; custom waveform join is not an AudioCon substitute."
                )
            if int(plan.get("total_segments", 0) or 0) < 2:
                LOG.info(
                    "MiniMax H3 Latent Tail Phase 2 selected on a single technical chunk; "
                    "no handoff is required."
                )
        latent_tail_enabled = bool(latent_tail_requested)
        multishot_isolated = plan.get("multishot_boundary_mode") == "isolated_shots"
        multishot_tail_enabled = bool(multishot_hardcut_requested and (
            any(not c.get("isolated_shot_start", True) for c in plan.get("chunks", []))
            if multishot_isolated else len(plan.get("chunks", [])) > 1
        ))
        latent_tail_enabled = latent_tail_enabled or multishot_tail_enabled
        active_tail_frames = 22 if multishot_hardcut_requested else int(flf_continuity_tail_frames)
        plan["longvid_latent_tail"] = {
            "schema": "iamccs.minimax_h3.longvid_latent_tail.v2",
            "enabled": latent_tail_enabled,
            "tail_frames": active_tail_frames if latent_tail_enabled else 0,
            "video_only": False,
            "native_av_tail": True,
            "taper": "linear_0_to_1",
            "max_handoffs": max(0, int(plan.get("total_segments", 0) or 0) - 1),
            "preserve_rgb_bridge": True,
            "source": "timeline_director_restore_r47" if native_restored_engine else "shotboard_optional_guide_windows_v2",
        }
        plan["longvid_latent_tail_junction"] = {
            "schema": "iamccs.minimax_h3.longvid_latent_tail_junction.v2",
            "enabled": latent_tail_enabled,
            "overlap_frames": 0,
            "latent_context_frames": active_tail_frames if latent_tail_enabled else 0,
            "strategy": "latent_context_exact_bridge_cut",
            "owner": "incoming_segment",
            "audio_overlap": False,
            "source": "shotboard_optional_guide_windows_v2",
        }
        if latent_tail_enabled:
            LOG.info(
                "MiniMax H3 Adaptive Guide Window planner | chunks=%d | sample_windows=%s | tail=%df",
                int(plan.get("total_segments", 0) or 0),
                [
                    int(chunk.get("frame_count", 0) or 0)
                    for chunk in (plan.get("chunks") or [])
                    if isinstance(chunk, dict)
                ],
                int(flf_continuity_tail_frames),
            )

        plan["prompter_injection"] = prompter_injection
        plan["authored_source"] = {
            "schema": "iamccs.h3.shotboard_queue_truth.v1",
            "sha256": authored_digest,
            "snapshot": authored_snapshot,
            "upstream_visual_prompt_injection": False,
        }
        plan["dialogue_injection"] = dialogue_injection
        plan["audioboard_injection"] = audioboard_injection
        plan["audio_mode"] = audio_mode
        longvid_active = str(plan.get("task_mode", "")).lower() in {
            "longvid_multishot_hardcut", "longvid_keyframe_continuous",
            "longvid_guides", "longvid_ref2vid_lipsync", "longvid_motion_context", "longvid_continuous_guided",
            "longvid_masked_loop_guided", "guided_av_loop_experimental",
        }
        longvid_lipsync_active = bool(longvid_active and longvid_guided_audio_drive and longvid_lipsync_requested)
        active_longvid_mode = str(plan.get("task_mode", "") or "").lower()
        if active_longvid_mode == "longvid_multishot_hardcut" and multishot_isolated:
            timeline_audio_contract = (
                "LONG MULTI-SHOT · ISOLATED SHOTS: each camera is sampled and decoded separately, "
                "with a discarded 17-frame tail handle and exact editorial cuts. Local shot prompts take priority. "
                "Custom Audio retains the global performance clock; native audio is generated separately per shot."
            )
        elif active_longvid_mode == "longvid_multishot_hardcut":
            timeline_audio_contract = (
                "LONG MULTI-SHOT · FL2VA: multiple authored camera slots share one joint AV latent per native window. "
                "Image guides and cut prompts follow Shotboard intervals. AudioBoard remains one locked global performance; "
                "native generated audio continues through sampled AV tails between technical windows."
            )
        elif bool(native_restored_engine):
            timeline_audio_contract = (
                "LONG KEYFRAME native TimelineDirector: sampled video/audio latent tails carry motion and sound "
                "between technical H3 chunks; native overlap belongs to the incoming segment, and AudioCon "
                "hands off the exact editorial endpoint."
            )
        elif bool(extended_selected_engine):
            timeline_audio_contract = (
                "LONG KEYFRAME Extended AV: masked RAW video/audio latent pinning, trimmed technical prefix, "
                "direct join and separate extended_av profile. This is not incoming-owned overlap."
            )
        elif longvid_lipsync_active:
            timeline_audio_contract = (
                "LongVid Guided LipSync: timeline images remain positioned T2VA/AddGuide guides while AudioBoard is rebased per H3 chunk, "
                "locked into the native H3 AV latent before sampling, and restored as the exact final soundtrack. No REF2VA reference block is materialized."
            )
        elif longvid_active and longvid_guided_audio_drive:
            timeline_audio_contract = "R31 LongVid Guided Audio Drive: timeline images remain positioned T2VA guides while each rebased AudioBoard chunk is both injected via MiniMaxH3AddGuide and locked into the native H3 AV latent before sampling"
        elif str(plan.get("task_mode", "")).lower() == "longvid_continuous_guided":
            timeline_audio_contract = "Long Continuous Guided: native H3 AV state is carried into every FL2VA interval; each following Shotboard image is the destination keyframe, never a new hard-cut shot"
        elif str(plan.get("task_mode", "")).lower() in {
            "longvid_keyframe_continuous", "longvid_masked_loop_guided", "guided_av_loop_experimental",
        }:
            timeline_audio_contract = (
                "IAMCCS Continuous AV: every chronological Shotboard image is an FL2VA destination; "
                "the complete generated video+audio latent passes into the next interval and the "
                "phase-aligned engine owns the seam"
            )
        elif longvid_active:
            timeline_audio_contract = "R31 LongVid: every imported main AudioBoard slot is sliced on the global 24fps clock and injected into the matching H3 chunk via MiniMaxH3AddGuide"
        elif str(plan.get("task_mode", "")).lower() in {"ref2vid_lipsync", "lipsync_ref2vid"}:
            timeline_audio_contract = "Ref2Vid LipSync: each hard-cut performance slot receives its matching AudioBoard clip as <Audio 1> and locks that exact clip into the H3 AV latent; lyrics/transcripts are never required in text."
        else:
            timeline_audio_contract = "AudioBoard lanes remain editorial/post metadata until explicitly rendered or published as AUDIO"
        plan["audio_contract"] = {
            "schema": "iamccs.minimax_h3.audio_route",
            "schema_version": 1,
            "selected_mode": audio_mode,
            **copy.deepcopy(H3_AUDIO_MODE_CONTRACTS[audio_mode]),
            "reference_audio_resource": "iamccs_minimax_h3_ref_audio",
            "custom_audio_resource": "iamccs_minimax_h3_custom_audio",
            "timeline_audio_contract": timeline_audio_contract,
            "automatic_audioboard_drive": timeline_audio_owned,
            "requested_legacy_audio_mode": requested_legacy_audio_mode if timeline_audio_owned else None,
            "normalized_for_longvid": longvid_audio_normalized if longvid_active else False,
            "guided_audio_drive": longvid_guided_audio_drive if longvid_active else False,
            "forced_locked_for_lipsync": lipsync_audio_forced,
            "normalized_for_ref2vid_lipsync": False,
            "source": "shotboard",
        }
        from .iamccs_h3_veda import veda_plan
        plan["veda"] = veda_plan(saved_settings)
        plan["attention_backend"] = str(saved_settings.get("h3_attention_backend", "from_acceleration"))
        plan["character_swap_lora"] = swap_plan(saved_settings, str(task_mode))
        plan["edit_video_source"] = str(saved_settings.get("h3_edit_video_source", "auto"))
        plan["vfx_edit"] = {"enabled": task_mode == "ref2va_vfx_edit",
                            "lora_name": saved_settings.get("h3_vfx_lora_name", "minimax_h3_vfx_edit_v1.0_r128.safetensors"),
                            "strength": float(saved_settings.get("h3_vfx_lora_strength", 1)),
                            "video_source": plan["edit_video_source"]}
        plan["performance_profile"] = str(performance_profile)
        plan["sampling"] = {
            "seed_policy": str(saved_settings.get("seed_policy", "fixed_per_generation")),
            "seed": int(seed),
            "seed_stride": int(seed_stride),
            "steps": effective_steps,
            "requested_steps": requested_steps,
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "denoise": float(denoise),
            "shift_video": float(shift_video),
            "shift_audio": float(shift_audio),
            "source": "preset_contract" if speed_preset_contract else "shotboard",
            "authored_request": authored_sampling_request,
            "preset_contract": (
                {
                    "id": str(speed_preset_contract.get("id") or ""),
                    "source": str(speed_preset_contract.get("source") or ""),
                    "automatic": True,
                }
                if speed_preset_contract else None
            ),
        }
        plan["turbo"] = {
            "mode": effective_turbo_mode,
            "requested_mode": requested_turbo_mode,
            "enabled": effective_turbo_mode != "off",
            "requested": turbo_requested,
            "available": turbo_available,
            "fallback_to_base": turbo_requested and not turbo_available,
            "lora_name": selected_turbo_lora,
            "strength": float(turbo_strength),
            "sampler_mode": str(turbo_sampler_mode),
            "source": "shotboard",
        }
        plan["reference_resize"] = {
            "policy": str(reference_resize_policy),
            "megapixels": reference_resize_megapixels,
            "filter": str(reference_resize_filter),
            "multiple_of": 32,
            "downscale_only": True,
            "source": "shotboard",
        }
        effective_v2v_audio_pairing = (
            "pair_with_source_video"
            if audio_mode == "h3_ref2va_audio"
            else "off"
        )
        plan["v2v_settings"] = {
            "schema": "iamccs.minimax_h3.v2v.settings",
            "schema_version": 1,
            "guide_mode": str(v2v_guide_mode),
            "source_range_policy": str(v2v_source_range_policy),
            "source_offset_seconds": float(_finite_float(v2v_source_offset_seconds, 0.0, 0.0, 86400.0)),
            "source_fit": str(v2v_source_fit),
            "source_end_policy": str(v2v_source_end_policy),
            "audio_behavior": audio_mode,
            "audio_pairing": effective_v2v_audio_pairing,
            "requested_audio_pairing": str(v2v_audio_pairing),
            "source_media": "CineInfoH3V2V",
            "model_family": "ref2va",
            "source": "shotboard",
        }
        plan["fused_turbo_preview"] = {
            "schema": "iamccs.minimax_h3.fused_turbo_preview",
            "enabled": fused_turbo_requested,
            "model_name": fused_turbo_model,
            "sigma_preset": fused_turbo_sigma,
            "steps": {"4_step": 4, "6_step": 6, "8_step": 8}[fused_turbo_sigma],
            "sampler": "res_multistep" if fused_convrot else "euler",
            "scheduler": "simple" if fused_convrot else "manual_sigmas",
            "required_shifts": {"video": 12.0, "audio": 3.0},
            "source": "shotboard",
        }
        if fused_turbo_requested:
            unsupported = sorted({
                str(chunk.get("task_mode", "")).lower()
                for chunk in plan.get("chunks", [])
                if str(chunk.get("task_mode", "")).lower() not in fused_supported_tasks
            })
            if unsupported:
                raise ValueError(
                    "Fused Fast H3 supports only T2VA chunks; "
                    f"the timeline resolved unsupported mode(s): {', '.join(unsupported)}."
                )
            # This profile is deliberately explicit, not a hidden override:
            # the UI action populates exactly these values before Queue.
            plan["sampling"].update({
                "steps": plan["fused_turbo_preview"]["steps"], "sampler_name": "res_multistep" if fused_convrot else "euler",
                "scheduler": "simple", "denoise": 1.0, "shift_video": 12.0, "shift_audio": 3.0,
            })
        plan["fasth3"] = {
            "schema": "iamccs.minimax_h3.fasth3_dense",
            "schema_version": 1,
            "profile": "dense_6step_distilled",
            "enabled": bool(fasth3_requested),
            "requested": bool(fasth3_requested),
            "lora_name": selected_turbo_lora,
            "strength": float(turbo_strength),
            "steps": 6,
            "loader": "ComfyUI LoraLoaderModelOnly",
            "source": "shotboard",
        }
        plan["secondary_lora"] = {
            "enabled": bool(secondary_lora_requested and secondary_lora_available and not secondary_lora_duplicate),
            "requested": bool(secondary_lora_requested),
            "available": bool(secondary_lora_available),
            "fallback_to_base": bool(secondary_lora_requested and not secondary_lora_available),
            "duplicate_of_turbo": bool(secondary_lora_duplicate),
            "lora_name": selected_secondary_lora,
            "strength": float(secondary_strength),
            "continuation_only": bool(secondary_lora_continuation_only),
            "loader": "ComfyUI LoraLoaderModelOnly",
            "source": "shotboard",
        }
        plan["pdd"] = {
            "schema": "iamccs.minimax_h3.pdd_native",
            "schema_version": 1,
            "mode": "native_8step",
            "enabled": bool(pdd_requested and pdd_available),
            "requested": bool(pdd_requested),
            "available": bool(pdd_available),
            "lora_name": selected_pdd_lora,
            "strength": float(pdd_strength_value),
            "loader": "ComfyUI LoraLoaderModelOnly",
            "source": "shotboard",
        }
        plan["fun_controlnet"] = {
            "schema": "iamccs.minimax_h3.fun_controlnet",
            "schema_version": 1,
            "enabled": bool(controlnet_requested),
            "requested": bool(controlnet_requested),
            "available": bool(controlnet_available),
            "control_net_name": selected_controlnet,
            "kind": controlnet_kind,
            "strength": float(controlnet_strength),
            "start_percent": float(controlnet_start),
            "end_percent": float(controlnet_end),
            "frame_scope": controlnet_scope,
            "end_policy": controlnet_end_policy,
            "media_resource": "iamccs_minimax_h3_control_video",
            "loader": "ComfyUI ModelPatchLoader + MiniMaxH3FunControlNetApply",
            "source": "shotboard",
        }
        # Append-only Settings fields control this opt-in path.  The profile is
        # descriptive; the visible box values below remain the execution truth.
        # Historical Shotboards have no such fields and therefore keep their
        # previous acceleration and 32B/GGUF CLIP route unchanged.
        exact_precision = str(saved_settings.get("h3_exact_precision_mode", "Preserve native") or "Preserve native")
        if exact_precision not in {"Auto", "BF16", "Preserve native", "Force quant"}:
            exact_precision = "Preserve native"
        exact_qkv = str(saved_settings.get("h3_exact_qkv_streaming", "Auto") or "Auto")
        if exact_qkv not in {"Off", "Auto", "Forced"}:
            exact_qkv = "Auto"
        exact_attention_memory = str(saved_settings.get("h3_exact_attention_memory", "Standard") or "Standard")
        if exact_attention_memory not in {"Standard", "Lower VRAM (slower)"}:
            exact_attention_memory = "Standard"
        clipproj_profile = str(saved_settings.get("h3_clipproj_profile", "4b_v3.1") or "4b_v3.1").lower()
        if clipproj_profile not in {"off", "4b_v3.1", "8b_v3.1"}:
            clipproj_profile = "4b_v3.1"
        clipproj_load_mode = str(saved_settings.get("h3_clipproj_load_mode", "dynamic") or "dynamic").lower()
        if clipproj_load_mode not in {"dynamic", "streaming"}:
            clipproj_load_mode = "dynamic"
        plan["h3_exact_optimization"] = {
            "schema": "iamccs.minimax_h3.exact_optimization",
            "schema_version": 1,
            "enabled": str(acceleration).lower() == "h3_exact",
            "profile": str(saved_settings.get("h3_exact_profile", "rtx_xx60_8_12gb_124") or "rtx_xx60_8_12gb_124"),
            "precision_mode": exact_precision,
            "qkv_streaming": exact_qkv,
            "chunk_rows": max(256, min(65536, int(_finite_float(saved_settings.get("h3_exact_chunk_rows", 2048), 2048, 256, 65536)))),
            "attention_memory": exact_attention_memory,
            "clipproj_profile": clipproj_profile,
            "clipproj_load_mode": clipproj_load_mode,
            "window_frames": int(motion_context_window_frames),
            "turbo_steps_are_authored": int(effective_steps),
            "source": "IAMCCS H3 Settings box values",
        }
        # R40-only plan data. R39 and every earlier backend ignore this block.
        plan["seed_scout_settings"] = {
            "schema": "iamccs.minimax_h3.seed_scout.r40",
            "enabled": bool(saved_settings.get("h3_r40_seed_scout_enabled", False)),
            "candidate_count": max(1, min(4, int(_finite_float(saved_settings.get("h3_r40_candidate_count", 1), 1, 1, 4)))),
            "seed_stride": max(1, int(_finite_float(saved_settings.get("h3_r40_seed_stride", 1000003), 1000003, 1, 0xFFFFFFFFFFFFFFFF))),
            "preview_max_frames": max(1, min(209, int(_finite_float(saved_settings.get("h3_r40_preview_max_frames", 49), 49, 1, 209)))),
            "sparse_enabled": bool(saved_settings.get("h3_r40_sparse_enabled", False)),
            "sparse_video_budget": float(_finite_float(saved_settings.get("h3_r40_sparse_video_budget", 0.30), 0.30, 0.05, 1.0)),
            "sparse_denser_edges": bool(saved_settings.get("h3_r40_sparse_denser_edges", True)),
            "source": "IAMCCS H3 Settings box values",
        }
        installed_h3_upres_models = [
            name for name in folder_paths.get_filename_list("latent_upscale_models")
            if all(token in name.lower() for token in ("minimax", "h3", "upscaler", "3d"))
        ]
        installed_h3_upres_models = sorted(
            installed_h3_upres_models,
            key=lambda name: (0 if "fp16" in name.lower() else 1, name.lower()),
        )
        default_h3_upres_model = installed_h3_upres_models[0] if installed_h3_upres_models else ""
        h3_upres_model_name = str(saved_settings.get("h3_upres_model_name", "") or "").strip() or default_h3_upres_model
        h3_upres_precision = str(saved_settings.get("h3_upres_precision", "fp16") or "fp16").lower()
        if h3_upres_precision not in {"fp16", "bf16", "fp32"}:
            h3_upres_precision = "fp16"
        h3_upres_device = str(saved_settings.get("h3_upres_device", "cuda") or "cuda").lower()
        if h3_upres_device not in {"cuda", "cpu"}:
            h3_upres_device = "cuda"
        h3_fast_latent_temporal_chunk = str(
            saved_settings.get("h3_fast_latent_temporal_chunk", "AUTO") or "AUTO"
        ).strip().upper()
        if h3_fast_latent_temporal_chunk not in {"AUTO", "32", "24", "16"}:
            h3_fast_latent_temporal_chunk = "AUTO"
        h3_fast_latent_stage2_window = str(
            saved_settings.get("h3_fast_latent_stage2_window", "AUTO") or "AUTO"
        ).strip().upper()
        if h3_fast_latent_stage2_window not in {"AUTO", "39", "56", "73", "107", "FULL"}:
            h3_fast_latent_stage2_window = "AUTO"
        h3_fast_latent_stage2_overlap = str(
            saved_settings.get("h3_fast_latent_stage2_overlap", "AUTO") or "AUTO"
        ).strip().upper()
        if h3_fast_latent_stage2_overlap not in {"AUTO", "5", "22"}:
            h3_fast_latent_stage2_overlap = "AUTO"
        h3_upres_temporal_chunk = max(17, int(_finite_float(saved_settings.get("h3_upres_temporal_chunk", 85), 85, 17, 1700)))
        h3_upres_temporal_chunk = max(17, round(h3_upres_temporal_chunk / 17) * 17)
        h3_upres_temporal_overlap = max(0, int(_finite_float(saved_settings.get("h3_upres_temporal_overlap", 17), 17, 0, 850)))
        h3_upres_temporal_overlap = max(0, round(h3_upres_temporal_overlap / 17) * 17)
        h3_upres_temporal_overlap = min(h3_upres_temporal_overlap, h3_upres_temporal_chunk - 17)

        def h3_upres_grid_setting(name, default, low=0, high=4096):
            value = int(_finite_float(saved_settings.get(name, default), default, low, high))
            return max(low, round(value / 32) * 32)

        h3_upres_settings = {
            "schema": "iamccs.minimax_h3.latent_upres.r38",
            "schema_version": 1,
            "model_name": h3_upres_model_name,
            "model_available": _model_file_available("latent_upscale_models", h3_upres_model_name),
            "precision": h3_upres_precision,
            "device": h3_upres_device,
            "fast_latent_temporal_chunk": h3_fast_latent_temporal_chunk,
            "fast_latent_stage2_window": h3_fast_latent_stage2_window,
            "fast_latent_stage2_overlap": h3_fast_latent_stage2_overlap,
            "fast_latent_stage2_native_windows": bool(saved_settings.get("h3_fast_latent_stage2_native_windows", False)),
            "fast_latent_stage2_guides": str(saved_settings.get("h3_fast_latent_stage2_guides", "soft")).lower(),
            "keep_models_resident": bool(saved_settings.get("h3_upres_keep_models_resident", False)),
            "steps": max(1, int(_finite_float(saved_settings.get("h3_upres_steps", 1), 1, 1, 20))),
            "seed": int(saved_settings.get("h3_upres_seed", -1)),
            "denoise": float(_finite_float(saved_settings.get("h3_upres_denoise", 0.2), 0.2, 0.0, 1.0)),
            "sampler": str(saved_settings.get("h3_upres_sampler", "sa_solver") or "sa_solver"),
            "scheduler": str(saved_settings.get("h3_upres_scheduler", "simple") or "simple"),
            "temporal_chunk": h3_upres_temporal_chunk,
            "temporal_overlap": h3_upres_temporal_overlap,
            "anchor_strength": float(_finite_float(saved_settings.get("h3_upres_anchor_strength", 0.999), 0.999, 0.0, 1.0)),
            "tile_width": h3_upres_grid_setting("h3_upres_tile_width", 864, 32),
            "tile_height": h3_upres_grid_setting("h3_upres_tile_height", 480, 32),
            "overlap_width": h3_upres_grid_setting("h3_upres_overlap_width", 128),
            "overlap_height": h3_upres_grid_setting("h3_upres_overlap_height", 128),
            "fade_width": h3_upres_grid_setting("h3_upres_fade_width", 32),
            "fade_height": h3_upres_grid_setting("h3_upres_fade_height", 32),
            "min_tile_size": h3_upres_grid_setting("h3_upres_min_tile_size", 256),
            "overlap_mode": str(saved_settings.get("h3_upres_overlap_mode", "earlier") or "earlier"),
            "overlap_blend": str(saved_settings.get("h3_upres_overlap_blend", "linear") or "linear"),
            "rtx_requested": bool(saved_settings.get("h3_upres_rtx_enabled", False)),
            "rtx_quality": str(saved_settings.get("h3_upres_rtx_quality", "ULTRA") or "ULTRA").upper(),
            "pixel_groups": int(_finite_float(saved_settings.get("h3_upres_pixel_groups", 1), 1, 1, 16)),
            "window_frames": int(_finite_float(saved_settings.get("h3_upres_window_frames", 136), 136, 34, 510)),
            "window_overlap": int(_finite_float(saved_settings.get("h3_upres_window_overlap", 22), 22, 0, 170)),
            "pixel_method": str(saved_settings.get("h3_upres_pixel_method", "rtx_vsr") or "rtx_vsr"),
            "source": "IAMCCS_ShotboardH3Settings" if _h3_settings_from_cine_linx(cine_linx) else "r38_defaults",
        }
        plan["upscale_settings"] = {
            "target_width": upscale_target_width,
            "target_height": upscale_target_height,
            "prompt": str(upscale_prompt or "").strip(),
            "sage": bool(upscale_sage),
            "seed_offset": int(upscale_seed_offset),
            "wan_denoise": float(wan_upscale_denoise),
            "ltx_detailer_requested": ltx_detailer_requested,
            "ltx_detailer_enabled": effective_ltx_detailer,
            "ltx_detailer_available": ltx_detailer_available,
            "ltx_detailer_lora_name": selected_ltx_detailer,
            "ltx_detailer_strength": float(ltx_detailer_strength),
            "ltx_4k_requested": ltx_4k_requested,
            "ltx_4k_target_valid": true_4k_target,
            "ltx_4k_enabled": effective_ltx_4k,
            "ltx_4k_quality": ltx_4k_quality,
            "ltx_seam_safe": bool(ltx_seam_safe),
            "ltx_vae_encode_temporal_size": 500 if bool(ltx_seam_safe) else 64,
            "ltx_vae_encode_temporal_overlap": 4 if bool(ltx_seam_safe) else 8,
            "ltx_vae_decode_temporal_size": 64 if bool(ltx_seam_safe) else 16,
            "ltx_vae_decode_temporal_overlap": 4 if bool(ltx_seam_safe) else 1,
            "ltx_vae_decode_spatial_overlap": 4 if bool(ltx_seam_safe) else 1,
            "ltx_looper": {
                "sampler": "IAMCCS_MiniMaxH3LTXTiledSampler",
                "temporal_tile_size": max(24, min(1000, int(ltx_looper_temporal_tile_size))),
                "temporal_overlap": max(16, min(80, int(ltx_looper_temporal_overlap))),
                "guiding_strength": max(0.0, min(1.0, float(ltx_looper_guiding_strength))),
                "overlap_strength": max(0.0, min(1.0, float(ltx_looper_overlap_strength))),
                "cond_image_strength": max(0.0, min(1.0, float(ltx_looper_cond_image_strength))),
                "horizontal_tiles": max(1, min(6, int(ltx_looper_horizontal_tiles))),
                "vertical_tiles": max(1, min(6, int(ltx_looper_vertical_tiles))),
                "spatial_overlap": max(1, min(8, int(ltx_looper_spatial_overlap))),
                "source": "shotboard",
            },
            "h3_latent_upres": h3_upres_settings,
            "pixel_tiled": {
                "schema": "iamccs.minimax_h3.pixel_tiled.v1",
                "method": str(saved_settings.get("h3_pixel_tiled_method", "cpu_lanczos") or "cpu_lanczos"),
                "model_name": str(saved_settings.get("h3_pixel_tiled_model_name", "") or ""),
                "tile_size": max(128, min(2048, int(_finite_float(saved_settings.get("h3_pixel_tiled_tile_size", 512), 512, 128, 2048)))),
                "overlap": max(0, min(512, int(_finite_float(saved_settings.get("h3_pixel_tiled_overlap", 64), 64, 0, 512)))),
                "frame_batch": 1,
            },
            "source": "shotboard",
        }
        plan["continuation_settings"] = {
            "schema": "iamccs.minimax_h3.continuation.v2",
            "enabled": bool(saved_settings.get("h3_continuation_enabled", False)),
            "save_enabled": bool(saved_settings.get("h3_continuation_save_enabled", False)),
            "checkpoint": str(saved_settings.get("h3_continuation_checkpoint", "") or ""),
            "context_frames": str(saved_settings.get("h3_continuation_context_frames", "22") or "22"),
            "handover_mode": str(saved_settings.get("h3_continuation_handover_mode", "terminal") or "terminal"),
            "manual_tail_frames": max(0, min(3400, int(_finite_float(saved_settings.get("h3_continuation_manual_tail_frames", 0), 0, 0, 3400)))),
            # auto_safe is the corrected R42/R43 contract: a one-image I2V
            # board must not turn its opening still into the endpoint of the
            # continued clip.  A distinct FLF last image remains a legitimate
            # future destination.
            "visual_handover": str(saved_settings.get("h3_continuation_visual_handover", "auto_safe") or "auto_safe"),
            "run_and_gun_enabled": bool(saved_settings.get("h3_continuation_run_and_gun_enabled", True)),
            "run_and_gun_join": str(saved_settings.get("h3_continuation_run_and_gun_join", "soft_av") or "soft_av"),
            "soft_video_frames": max(0, min(16, int(_finite_float(saved_settings.get("h3_continuation_soft_video_frames", 4), 4, 0, 16)))),
            "soft_video_curve": str(saved_settings.get("h3_continuation_soft_video_curve", "smoothstep") or "smoothstep"),
            "soft_audio_ms": max(0.0, min(100.0, _finite_float(saved_settings.get("h3_continuation_soft_audio_ms", 15.0), 15.0, 0.0, 100.0))),
        }
        plan["continuity_guard"] = continuity_guard_configuration(saved_settings)
        plan["refmod_settings"] = {
            "schema": "iamccs.minimax_h3.refmod.v1",
            "enabled": bool(saved_settings.get("h3_refmod_enabled", False)),
            "name": str(saved_settings.get("h3_refmod_name", "") or "").strip(),
            "strength": max(0.0, min(1.0, _finite_float(saved_settings.get("h3_refmod_strength", 1.0), 1.0, 0.0, 1.0))),
            "retention": max(0.0, min(1.0, _finite_float(saved_settings.get("h3_refmod_retention", 1.0), 1.0, 0.0, 1.0))),
            "max_tokens": max(0, min(1048576, int(_finite_float(saved_settings.get("h3_refmod_max_tokens", 0), 0, 0, 1048576)))),
        }
        resolved_face_mode = (
            "multi_face" if face_detailer_profile == "multi_face" else "single"
        ) if face_detailer_mode == "auto_from_profile" else face_detailer_mode
        plan["face_detailer_settings"] = {
            "schema": "iamccs.minimax_h3.face_detailer",
            "schema_version": 3,
            "enabled": bool(face_detailer_enabled),
            "profile": face_detailer_profile,
            "mode": face_detailer_mode,
            "resolved_mode": resolved_face_mode,
            "max_faces": int(face_detailer_max_faces),
            "min_face_coverage": float(face_detailer_min_coverage),
            "use_sam_mask": bool(face_detailer_use_sam_mask),
            "canvas_width": max(256, min(1536, int(_finite_float(saved_settings.get("face_detailer_canvas_width", 512), 512, 256, 1536)))),
            "canvas_height": max(256, min(1536, int(_finite_float(saved_settings.get("face_detailer_canvas_height", 512), 512, 256, 1536)))),
            "crop_factor": max(1.0, min(6.0, float(_finite_float(saved_settings.get("face_detailer_crop_factor", 2.5), 2.5, 1.0, 6.0)))),
            "confidence": max(0.01, min(1.0, float(_finite_float(saved_settings.get("face_detailer_confidence", 0.35), 0.35, 0.01, 1.0)))),
            "steps": max(1, min(100, int(_finite_float(saved_settings.get("face_detailer_steps", 4), 4, 1, 100)))),
            "denoise": max(0.0, min(1.0, float(_finite_float(saved_settings.get("face_detailer_denoise", 0.20), 0.20, 0.0, 1.0)))),
            "window_frames": max(34, min(510, int(_finite_float(saved_settings.get("face_detailer_window_frames", 73), 73, 34, 510)))),
            "window_overlap": max(0, min(170, int(_finite_float(saved_settings.get("face_detailer_window_overlap", 22), 22, 0, 170)))),
            "strength_small_face": max(0.0, min(1.0, float(_finite_float(saved_settings.get("face_detailer_strength_small_face", 1.0), 1.0, 0.0, 1.0)))),
            "strength_large_face": max(0.0, min(1.0, float(_finite_float(saved_settings.get("face_detailer_strength_large_face", 0.35), 0.35, 0.0, 1.0)))),
            "blend": max(0.0, min(1.0, float(_finite_float(saved_settings.get("face_detailer_blend", 0.70), 0.70, 0.0, 1.0)))),
            "paste_region": str(saved_settings.get("face_detailer_paste_region", "face_only") or "face_only"),
            "feather": max(0, min(128, int(_finite_float(saved_settings.get("face_detailer_feather", 6), 6, 0, 128)))),
            "route": "face_detailer_then_optional_upscale" if bool(face_detailer_enabled) else "native_then_optional_upscale",
            "source": "IAMCCS_ShotboardH3Settings" if _h3_settings_from_cine_linx(cine_linx) else "shotboard_defaults",
        }
        plan["open_h3_refine"] = open_h3_refine_configuration(saved_settings)
        plan["final_finish"] = final_finish_configuration(saved_settings)
        if anyflow_lora:
            plan["anyflow2"] = {"lora_name": anyflow_lora, "task": requested_task_key}
        configure_omni(plan, saved_settings)
        configure_pika(plan, saved_settings)
        configure_video_decoder(plan, saved_settings, folder_paths.get_filename_list("vae"))
        configure_plate_refine(plan, saved_settings)
        plan["graytracking"] = graytracking_configuration(saved_settings)
        # h3_move.configure(plan, saved_settings, move_requested)  # MOVE disabled
        chunk_frames = [int(chunk.get("frame_count", 0) or 0) for chunk in plan.get("chunks", [])]
        max_chunk_frames = max(chunk_frames, default=0)
        native_load = (float(width) * float(height) * max(1, max_chunk_frames)) / (960.0 * 544.0 * 124.0)
        warnings: list[str] = []
        if lipsync_audio_forced:
            warnings.append(
                f"{'LongVid Guided LipSync' if longvid_lipsync_requested else 'Ref2Vid LipSync'} locks the matching AudioBoard chunk before H3 sampling; "
                f"{requested_legacy_audio_mode} was replaced with h3_custom_audio_drive"
            )
        elif longvid_audio_normalized:
            warnings.append(f"LongVid uses positioned AudioBoard guides; incompatible {requested_legacy_audio_mode} was normalized to h3_native_generated")
        elif longvid_guided_audio_drive:
            if requested_task_key == "longvid_keyframe_continuous":
                warnings.append("LONG KEYFRAME CONTINUOUS Custom Audio: phase-aligned FL2VA intervals use the exact AudioBoard master as a locked pre-sampler AV-audio authority; final soundtrack is restored from the pristine source.")
            elif multishot_hardcut_requested:
                warnings.append("LONG MULTI-SHOT Custom Audio: each independent shot receives its exact global AudioBoard slice as locked H3 performance timing; hard cuts do not reset the soundtrack master.")
            else:
                warnings.append("LongVid Guided Audio Drive: positioned images use AddGuide; the exact rebased AudioBoard chunk uses VAEEncodeAudio + zero-mask AV-latent lock and is not duplicated as an audio AddGuide")
        lipsync_contract = plan.get("lipsync") if isinstance(plan.get("lipsync"), dict) else {}
        if bool(lipsync_contract.get("enabled")) and not bool(lipsync_contract.get("dialogue_tags_present", False)):
            warnings.append(
                "LipSync prompt has no <d>[Language] verbatim dialogue/lyrics</d>. The audio latent remains locked, but the official MiniMax prompt contract and the working v20 workflow use <d> tags for visible speech."
            )
        if continuity_requested and not continuity_enabled:
            warnings.append(
                "Native AV continuity requires FL2VA with at least two adjacent image-keyframe chunks; using stable planned keyframes"
            )
        if ltx_detailer_requested and not ltx_detailer_available:
            warnings.append(f"Optional LTX detailer unavailable ({selected_ltx_detailer or 'no LoRA selected'}); continuing without it")
        if ltx_4k_requested and not effective_ltx_4k:
            if not true_4k_target:
                warnings.append(
                    f"RTX VSR 4K ignored for {upscale_target_width}x{upscale_target_height}; "
                    "ordinary 2x delivery stays on the direct LTX path"
                )
            else:
                warnings.append("RTX VSR 4K is available only when LTX 2.3 upscale is enabled")
        if effective_ltx_4k:
            warnings.append(
                "4K delivery uses a protected LTX intermediate that never downsamples the native H3 frames, "
                "then NVIDIA RTX VSR reaches the final canvas"
            )
        if requested_text_encoder_device == "auto":
            warnings.append("Legacy text encoder setting 'auto' mapped to GPU Auto")
        elif requested_text_encoder_device == "cpu_safe_12gb":
            warnings.append("Legacy text encoder setting 'cpu_safe_12gb' mapped to CPU Direct")
        elif requested_text_encoder_device not in {"gpu_auto", "cpu_direct"}:
            warnings.append(f"Unknown text encoder setting '{requested_text_encoder_device}' mapped to GPU Auto")
        if text_encoder_device == "cpu_direct":
            warnings.append("CPU Direct selected: Qwen never attempts a GPU allocation; Ref2VA/FL2VA conditioning is slower but avoids a GPU-OOM retry")
        low_vram_profile = str(performance_profile).startswith(("low_vram", "rtx3060", "rtx_xx60"))
        if low_vram_profile and max_chunk_frames > 124:
            warnings.append("Low VRAM: trim this timeline box to 124 frames or less; use a following box for continuation")
        if low_vram_profile and int(width) * int(height) > 960 * 544:
            warnings.append("Low VRAM: generate at 960x544 or below, then upscale for a 1280-class delivery")
        if (
            low_vram_profile
            and bool(plan.get("pianosequenza_2stage_enabled", False))
            and str(longvid_pianosequenza_stage_profile) == "2_stage_full"
            and int(width) * int(height) >= 1280 * 768
        ):
            warnings.append(
                "12 GB OOM risk: learned latent lift does not reduce the HIGH H3 sampling peak. "
                "Use 2_stage_safe_delivery to skip HIGH H3, or reduce canvas and window length."
            )
        if low_vram_profile and bool(upscale_enabled) and str(upscale_mode) == "h3_fast_latent_2pass":
            warnings.append(
                "FAST LATENT 2-PASS saves low-resolution render time but still runs H3 refine "
                "at the Stage-2 canvas; test 124 frames before a longer film."
            )
        if str(acceleration).lower() == "h3_exact" and clipproj_profile == "8b_v3.1":
            warnings.append("H3 Exact 8B ClipProj is selectable but heavy on 12 GB VRAM; 4B v3.1 is the recommended 8–12 GB route")
        if str(acceleration).lower() == "h3_exact" and int(motion_context_window_frames) >= 209:
            warnings.append("H3 Exact 209-frame window is an opt-in long window; use 124 frames if the 12 GB card approaches OOM")
        if str(acceleration) in {"sage_sol", "sol_low_vram", "sol_adaptive_safe", "sol_adaptive_balanced"}:
            warnings.append("Sol-Attn is experimental, has a slower first compile, and is not validated for every Low VRAM configuration")
        if str(acceleration) in {"spectrum", "sage_spectrum"} and effective_steps < 14:
            warnings.append("Spectrum saves few transformer calls below 14 steps because warmup and final native steps remain mandatory")
        turbo_enabled = effective_turbo_mode != "off"
        if turbo_requested and not turbo_available:
            missing_name = selected_turbo_lora or "no LoRA selected"
            warnings.append(f"Optional Turbo LoRA unavailable ({missing_name}); using base H3 at the authored {effective_steps} steps")
        if secondary_lora_requested and not secondary_lora_available:
            warnings.append(f"Optional secondary H3 LoRA unavailable ({selected_secondary_lora}); continuing without it")
        if secondary_lora_duplicate:
            warnings.append("Secondary H3 LoRA matches the active Turbo LoRA; duplicate application was skipped")
        lightx2v_turbo = "lightx2v" in selected_turbo_lora.lower()
        if turbo_enabled and lightx2v_turbo and not 0.6 <= float(turbo_strength) <= 1.0:
            warnings.append("Lightx2v Turbo strength is outside its tested 0.6-1.0 quality range")
        elif turbo_enabled and not lightx2v_turbo and not 0.8 <= float(turbo_strength) <= 1.8:
            warnings.append("Turbo LoRA strength is outside the tested 0.8-1.8 range")
        if three_step_turbo_active:
            warnings.append(
                f"Active Turbo LoRA declares an exact 3-step schedule; sampling steps compiled from {requested_steps} to 3"
            )
        elif not fusion_steps and effective_turbo_mode == "early_8_10" and not 8 <= effective_steps <= 10:
            warnings.append("Early/non-ckpt500 Turbo is normally used at 8-10 steps")
        if effective_turbo_mode == "ckpt500_6_8" and not 6 <= effective_steps <= 8:
            warnings.append("Turbo ckpt500 is normally used at 6-8 steps")
        if str(acceleration) in {"adaptive_safe", "sol_adaptive_safe", "sol_adaptive_balanced"}:
            warnings.append("Adaptive Cache is approximate; use Safe for faces, hands, dialogue and lip sync")
        if turbo_enabled and str(acceleration) in {"spectrum", "sage_spectrum"}:
            warnings.append("Spectrum has little room to forecast at Turbo step counts; Sage-only is the Low VRAM default")
        if turbo_enabled and str(turbo_sampler_mode) == "res_multistep_stock" and int(steps) < 10:
            warnings.append("Stock res_multistep can over-step H3 audio at low Turbo step counts; use Audio-fixed sampler")
        plan["performance"] = {
            "profile": str(performance_profile),
            "relative_native_load_vs_960x544x124": round(native_load, 3),
            "max_chunk_frames": max_chunk_frames,
            "warnings": warnings,
        }
        plan["control_contract"] = {
            "model_route": ["task_mode", "reference roles", "V2VA Object Swap -> REF2VA"],
            "conditioning": ["width", "height", "timeline trim", "prompt mapping", "references", "four-way audio route"],
            "sampling": ["seed", "steps", "sampler", "scheduler", "denoise", "H3 shifts", "acceleration", "H3 exact memory policy", "Turbo LoRA", "secondary model-only H3 LoRA", "Turbo audio sampler"],
            "reference_preprocess": ["resize policy", "target megapixels", "filter", "multiple of 32"],
            "delivery": ["FLF join mode", "FLF overlap frames", "native AV continuity mode", "native AV continuity tail", "VRAM clean", "RIFE", "upscale enabled", "upscale mode", "upscale target", "upscale prompt", "upscale seed", "LTX seam-safe VAE", "LTX detailer LoRA", "optional RTX VSR 4K"],
            "audio": {
                "selected": audio_mode,
                "native": "joint H3 AV generation",
                "reference": "REF2VA conditioning through CineInfoH3 reference_audio",
                "custom_drive": "distinct CineInfoH3 custom_audio runtime tensor for pre-sampler AV latent replacement",
                "external_post": "post-generation soundtrack; never implied to condition lips or motion",
                "audioboard": "editorial lanes only unless explicitly rendered/published as AUDIO",
            },
            "transport": "one IAMCCS_SUPERNODE_LINX cable; the private H3 plan stays inside CineLinX",
            "v2v": {
                "source_media": "CineInfoH3V2V outside the timeline",
                "shotboard_owns": "prompt, duration and source ranges",
                "guide_mode": str(v2v_guide_mode),
                "source_range_policy": str(v2v_source_range_policy),
                "raw_source_occurrences": 1,
            },
            "face_detailer": {
                "route": plan["face_detailer_settings"]["route"],
                "nodes": "optional IAMCCS 1:1 H3 Face Track/Crop -> latent inject -> per-frame denoise -> Face Stitch -> IAMCCS Face Detailer Router",
                "upscale_order": "native -> optional face stitch -> optional upscale",
            },
        }
        injection_summary = str(prompter_injection.get("actual_target", "none")) if prompter_injection.get("applied") else "none"
        dialogue_summary = (
            f"{dialogue_injection.get('actual_target', 'global_plus_local')}:{int(dialogue_injection.get('local_slots_applied', 0) or 0)}"
            if dialogue_injection.get("applied") else "none"
        )
        audioboard_summary = (
            f"{int(audioboard_injection.get('audio_clips', 0) or 0)}clips/{int(audioboard_injection.get('audio_tracks', 0) or 0)}tracks"
            f"/roll={'on' if audioboard_injection.get('roll_enabled') else 'off'}"
            if audioboard_injection.get("applied") else "none"
        )
        guide_track = plan.get("guide_track") if isinstance(plan.get("guide_track"), dict) else {}
        guide_summary = (
            f"r31_guides=image:{int(guide_track.get('visual_guide_count', 0))}/audio:{int(guide_track.get('audio_guide_count', 0))}"
            if guide_track
            else "r31_guides=off"
        )
        report = (
            f"MiniMax H3 Shotboard | shots={len(plan['slots'])} | keyframes={plan['total_keyframes']} | chunks={plan['total_segments']} | "
            f"duration={plan['effective_duration_seconds']:.3f}s | grid=17k+5 @24fps | "
            f"task={task_mode} | {guide_summary} | frames=timeline trim (max 362 per box) | prompt={prompt_mapping} | "
            f"v2v={v2v_guide_mode}/{v2v_source_range_policy}+{float(v2v_source_offset_seconds):.2f}s/"
            f"{v2v_source_fit}/{audio_mode}->{effective_v2v_audio_pairing} | "
            f"join={plan.get('flf_join_mode')}:{plan.get('flf_overlap_frames')}f | "
            f"continuity={flf_continuity_mode}:{'on' if (continuity_enabled or latent_tail_enabled) else 'off'}@{flf_continuity_tail_frames}f | "
            f"audio={audio_mode} | resolution={width}x{height} | performance={performance_profile} "
            f"load={native_load:.2f}x | sampler={effective_steps}x{sampler_name}+{scheduler} | acceleration={acceleration} | "
            f"turbo={effective_turbo_mode}:{selected_turbo_lora or 'none'}@{float(turbo_strength):.2f}/{turbo_sampler_mode} | "
            f"secondary_lora={'on' if plan['secondary_lora']['enabled'] else 'off'}:"
            f"{selected_secondary_lora or 'none'}@{float(secondary_strength):.2f} | "
            f"ref_resize={reference_resize_policy}:{reference_resize_megapixels:.2f}MP/{reference_resize_filter} | "
            f"ref_size={ref_image_size} | text_encoder={plan.get('text_encoder_device', 'auto')} | "
            f"h3_exact={'on' if str(acceleration).lower() == 'h3_exact' else 'off'}:"
            f"{clipproj_profile}/{exact_precision}/{exact_qkv}/{plan['h3_exact_optimization']['chunk_rows']}rows/"
            f"{int(motion_context_window_frames)}f | "
            f"RIFE={rife_mode} | upscale={'on' if upscale_enabled else 'off'}:{plan['upscale_mode']} "
            f"->{upscale_target_width}x{upscale_target_height} sage={'on' if upscale_sage else 'off'} "
            f"ltx_detailer={'on' if effective_ltx_detailer else 'off'}:{selected_ltx_detailer or 'none'}@{float(ltx_detailer_strength):.2f} "
            f"ltx_seam_safe={'on' if ltx_seam_safe else 'off'} ltx_4k={'on' if effective_ltx_4k else 'off'}:{ltx_4k_quality} "
            f"ltx_looper={int(ltx_looper_temporal_tile_size)}/{int(ltx_looper_temporal_overlap)} "
            f"wan_denoise={float(wan_upscale_denoise):.2f} | "
            f"face_detailer={'on' if bool(face_detailer_enabled) else 'off'}:{face_detailer_profile}/mode={resolved_face_mode}/max={face_detailer_max_faces}/coverage={face_detailer_min_coverage:.2f}/sam={'on' if bool(face_detailer_use_sam_mask) else 'off'} | "
            f"prompter={injection_summary} | dialogue={dialogue_summary} | audioboard={audioboard_summary} | "
            f"warnings={'; '.join(warnings) if warnings else 'none'}"
        )
        if task_mode == "reference_image":
            from .iamccs_h3_reference_image import reference_image_plan
            plan = reference_image_plan(plan, global_prompt)
            image_sources = _timeline_dict(timeline_data).get("img_generator_reference_paths")
            if isinstance(image_sources, list):
                # Prompter visual has first authority. These are fallback
                # references only when the Prompter did not carry a visual.
                plan["reference_image"]["fallback_paths"] = [str(path) for path in image_sources[:4] if path]
            report += " | REFERENCE IMAGE: Prompter REF2V first, project references fallback; one exact PNG; video delivery disabled"
        # Queue-time audit trail.  These are the exact visible Shotboard values
        # used to build the H3 conditioning for this execution.  Log filenames
        # and text only (never image tensors/audio payloads), without truncating
        # or silently substituting prompts from an imported workflow.
        LOG.info(
            "MiniMax H3 SHOTBOARD QUEUE TRUTH | sha256=%s | task=%s | global_prompt=%s",
            authored_digest,
            str(plan.get("task_mode", task_mode)),
            json.dumps(str(global_prompt or ""), ensure_ascii=False),
        )
        for queue_chunk in plan.get("chunks", []):
            if not isinstance(queue_chunk, dict):
                continue
            LOG.info(
                "MiniMax H3 SHOTBOARD CHUNK TRUTH | chunk=%d/%d | slot=%s | first_image=%s | last_image=%s | local_prompt=%s | conditioning_prompt=%s",
                int(queue_chunk.get("index", 0)) + 1,
                max(1, int(plan.get("total_segments", len(plan.get("chunks", []))) or 1)),
                json.dumps(str(queue_chunk.get("slot_id", "")), ensure_ascii=False),
                json.dumps(str(queue_chunk.get("first_image", "")), ensure_ascii=False),
                json.dumps(str(queue_chunk.get("last_image", "")), ensure_ascii=False),
                json.dumps(str(queue_chunk.get("local_prompt", "")), ensure_ascii=False),
                json.dumps(str(queue_chunk.get("prompt", "")), ensure_ascii=False),
            )
        return (_build_minimax_cine_linx(cine_linx, plan, timeline_data, global_prompt, report),)


def _plan_chunk(cine_linx: dict[str, Any], segment_index: int) -> dict[str, Any]:
    shotplan = _resolve_shotplan(cine_linx)
    chunks = shotplan.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("shotplan MiniMax H3 senza chunks")
    index = int(segment_index)
    if index < 0 or index >= len(chunks):
        raise IndexError(f"segment_index={index} fuori intervallo 0..{len(chunks) - 1}")
    return chunks[index]


class IAMCCS_MiniMaxH3PromptRelayMap:
    """Compatibility node: returns the one static H3 prompt for a chunk.

    MiniMax H3 has no PromptRelay/conditioning schedule in the native ComfyUI
    implementation. The legacy class id is retained so older workflows open.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
            },
            "optional": {"prompt_override": ("STRING", {"default": "", "multiline": True})},
        }

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "start_seconds", "duration_seconds", "frame_count", "total_segments", "report")
    FUNCTION = "map_prompt"
    CATEGORY = CATEGORY

    def map_prompt(self, cine_linx, segment_index, prompt_override=""):
        shotplan = _resolve_shotplan(cine_linx)
        chunk = _plan_chunk(shotplan, segment_index)
        prompt = str(prompt_override or "").strip() or str(chunk.get("prompt", ""))
        report = (
            f"H3 Static Prompt Map (no Text Relay) | segment={int(segment_index) + 1}/{shotplan['total_segments']} | "
            f"slot={chunk.get('slot_label')} | frames={chunk['frame_count']} | "
            f"mapping={shotplan.get('prompt_mapping')}"
        )
        return (
            prompt,
            float(chunk["timeline_start_seconds"]),
            float(chunk["duration_seconds"]),
            int(chunk["frame_count"]),
            int(shotplan["total_segments"]),
            report,
        )


class IAMCCS_MiniMaxH3LumosPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "instruction": ("STRING", {"default": "Rewrite the shot as a precise MiniMax H3 prompt. Preserve intent. Include camera, motion, continuity and audio timing. Return only the final prompt.", "multiline": True}),
                "max_new_tokens": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {"reference_image": ("IMAGE",)},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("enhanced_prompt", "report")
    FUNCTION = "enhance"
    CATEGORY = CATEGORY

    def enhance(self, clip, cine_linx, segment_index, instruction, max_new_tokens, temperature, seed, reference_image=None):
        chunk = _plan_chunk(cine_linx, segment_index)
        source_prompt = str(chunk.get("prompt", ""))
        request = f"{instruction.strip()}\n\nSOURCE SHOT PROMPT:\n{source_prompt}"
        images = [reference_image[:1]] if torch.is_tensor(reference_image) else []
        tokens = clip.tokenize(request, images=images)
        token_ids = clip.generate(
            tokens,
            do_sample=float(temperature) > 0.0,
            max_length=int(max_new_tokens),
            temperature=float(temperature),
            top_k=50,
            top_p=0.92,
            min_p=0.02,
            repetition_penalty=1.05,
            seed=int(seed),
        )
        result = str(clip.decode(token_ids)).strip()
        return result, f"Lumos-compatible Qwen3-VL prompt rewrite | segment={int(segment_index) + 1} | image={'yes' if images else 'no'}"


class IAMCCS_MiniMaxH3PlanFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("first_frame", "last_frame", "has_first", "has_last", "report")
    FUNCTION = "frames"
    CATEGORY = CATEGORY

    def frames(self, cine_linx, segment_index):
        shotplan = _resolve_shotplan(cine_linx)
        chunk = _plan_chunk(shotplan, segment_index)
        first = _load_image(str(chunk.get("first_image", "")))
        last = _load_image(str(chunk.get("last_image", "")))
        width = int(shotplan.get("width", 64))
        height = int(shotplan.get("height", 64))
        return (
            first if first is not None else _black_image(width, height),
            last if last is not None else _black_image(width, height),
            int(first is not None),
            int(last is not None),
            f"Plan frames segment={int(segment_index) + 1} first={'yes' if first is not None else 'bridge/none'} last={'yes' if last is not None else 'none'}",
        )


class IAMCCS_MiniMaxH3Backend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
            },
            "optional": {
                "model_task": ("STRING", {"default": "auto"}),
                "loaded_model_task": ("STRING", {"forceInput": True}),
                "render_id": ("STRING", {"default": "minimax_h3_render"}),
                "driven_audio": ("AUDIO",),
                "bridge_frame": ("IMAGE",),
                "first_frame_override": ("IMAGE",),
                "last_frame_override": ("IMAGE",),
                "prompt_override": ("STRING", {"default": "", "multiline": True}),
                "release_text_encoder_memory": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "IMAGE", "IMAGE", "AUDIO", "STRING", "INT", "INT", "INT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = (
        "model",
        "positive",
        "latent",
        "first_frame",
        "last_frame",
        "driven_audio_slice",
        "prompt",
        "current_segment",
        "total_segments",
        "trim_head_frames",
        "timeline_start_seconds",
        "upscale_mode",
        "report",
    )
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(
        self,
        model,
        clip,
        video_vae,
        audio_vae,
        cine_linx,
        segment_index,
        model_task="auto",
        loaded_model_task=None,
        render_id="minimax_h3_render",
        driven_audio=None,
        bridge_frame=None,
        first_frame_override=None,
        last_frame_override=None,
        prompt_override="",
        release_text_encoder_memory=True,
    ):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo

        shotplan = _resolve_shotplan(cine_linx)
        chunk = _plan_chunk(shotplan, segment_index)
        width = int(shotplan.get("width", 960))
        height = int(shotplan.get("height", 544))
        frame_count = int(chunk["frame_count"])
        # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
        prompt = str(chunk.get("prompt", "")) or str(prompt_override or "").strip()

        planned_first = _load_image(str(chunk.get("first_image", "")))
        planned_last = _load_image(str(chunk.get("last_image", "")))
        first = planned_first if planned_first is not None else (first_frame_override if torch.is_tensor(first_frame_override) else None)
        use_bridge = bool(chunk.get("uses_bridge_first_frame"))
        if first is None and use_bridge and torch.is_tensor(bridge_frame):
            first = bridge_frame[:1]
        if first is None and use_bridge and str(render_id or "").strip():
            bridge_path = _bridge_path(str(render_id))
            if bridge_path.is_file():
                first = _load_frame(bridge_path)
        if first is None and use_bridge:
            raise FileNotFoundError(
                f"Bridge last-to-first mancante per il chunk {int(segment_index) + 1}. "
                "Avvia la coda dal segmento 0 o collega bridge_frame."
            )
        last = planned_last if planned_last is not None else (last_frame_override if torch.is_tensor(last_frame_override) else None)

        audio_slice = _slice_audio(
            driven_audio,
            float(chunk.get("timeline_start_seconds", 0.0)),
            float(chunk.get("duration_seconds", frame_count / H3_FPS)),
        )
        mode = str(chunk.get("task_mode", "t2va"))
        loaded_task = str(loaded_model_task or model_task or "auto").lower()
        warning = ""

        if mode in {"ref2va_audio", "ref2va_reference"}:
            if loaded_task == "fl2va":
                warning = " | ATTENZIONE: il backend Ref2VA richiede pesi ref2va, non fl2va"
            refs: dict[str, torch.Tensor] = {}
            if first is not None:
                refs["ref_image_1"] = first[:1]
            if last is not None:
                refs[f"ref_image_{len(refs) + 1}"] = last[:1]
            if mode == "ref2va_reference" and not refs:
                raise ValueError("Ref2VA richiede almeno un'immagine di riferimento o bridge_frame")
            ref_audios = None
            tagged = []
            if first is not None:
                tagged.append("Use <Picture 1> as the subject, scene and opening-state reference.")
            if last is not None:
                tagged.append(f"Use <Picture {len(refs)}> as the desired end-state reference.")
            if mode == "ref2va_audio":
                if not isinstance(driven_audio, dict):
                    raise ValueError("ref2va_audio richiede driven_audio")
                ref_audios = {"ref_audio_1": audio_slice}
                tagged.append("Follow <Audio 1> for voice, rhythm, timing and audiovisual action.")
            tagged_prompt = "\n".join(tagged + [prompt])
            result = MiniMaxH3ReferenceToVideo.execute(
                clip=clip,
                vae=video_vae,
                audio_vae=audio_vae,
                prompt=tagged_prompt,
                width=width,
                height=height,
                length=frame_count,
                ref_image_size="match",
                ref_images=refs,
                ref_audios=ref_audios,
            )
            positive, latent = result[0], result[1]
            prompt = tagged_prompt
        else:
            if loaded_task == "ref2va":
                warning = " | ATTENZIONE: FL2VA/T2VA richiede pesi fl2va, non ref2va"
            conditioned_first = first if mode in {"i2v", "i2va", "fl2va"} else None
            conditioned_last = last if mode == "fl2va" else None
            result = MiniMaxH3ImageToVideo.execute(
                clip=clip,
                vae=video_vae,
                prompt=prompt,
                width=width,
                height=height,
                length=frame_count,
                first_frame=conditioned_first,
                last_frame=conditioned_last,
            )
            positive, latent = result[0], result[1]

        memory_report = "text encoder kept"
        clip_device = getattr(getattr(clip, "patcher", None), "load_device", None)
        if bool(release_text_encoder_memory) and str(clip_device) == "cpu":
            memory_report = _release_cpu_text_encoder_memory(clip)

        report = (
            f"MiniMax H3 Backend | segment={int(segment_index) + 1}/{shotplan['total_segments']} | "
            f"mode={mode} | frames={frame_count} | first={'yes' if first is not None else 'no'} | "
            f"last={'yes' if last is not None else 'no'} | audio={shotplan.get('audio_mode')} | "
            f"upscale={shotplan.get('upscale_mode')} | memory={memory_report}{warning}"
        )
        return (
            model,
            positive,
            latent,
            first if first is not None else _black_image(width, height),
            last if last is not None else _black_image(width, height),
            audio_slice,
            prompt,
            int(segment_index),
            int(shotplan["total_segments"]),
            int(chunk.get("trim_head_frames", 0)),
            float(chunk.get("timeline_start_seconds", 0.0)),
            str(shotplan.get("upscale_mode", "off")),
            report,
        )


class IAMCCS_MiniMaxH3RenderBackend:
    """Run one planned H3 chunk and decode both NestedTensor streams."""

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        samplers = list(comfy.samplers.SAMPLER_NAMES)
        schedulers = list(comfy.samplers.SCHEDULER_NAMES)
        # Match the stable MiniMax H3 Dynamic-VRAM reference pipeline.
        if "euler" in samplers:
            samplers.remove("euler")
            samplers.insert(0, "euler")
        if "simple" in schedulers:
            schedulers.remove("simple")
            schedulers.insert(0, "simple")
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "latent": ("LATENT",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "chunk_index": ("INT", {"forceInput": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "seed_stride": ("INT", {"default": 1, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "MODEL", "STRING")
    RETURN_NAMES = ("frames", "audio", "sampled_latent", "shifted_model", "report")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(
        self,
        model,
        positive,
        latent,
        video_vae,
        audio_vae,
        chunk_index,
        seed,
        seed_stride,
        steps,
        sampler_name,
        scheduler,
        denoise,
        shift_video,
        shift_audio,
    ):
        import nodes as comfy_nodes
        from comfy_extras.nodes_audio import VAEDecodeAudio
        from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

        actual_seed = (int(seed) + int(chunk_index) * int(seed_stride)) & 0xFFFFFFFFFFFFFFFF
        shifted_model = MiniMaxH3SigmaShift.execute(
            model=model,
            shift_video=float(shift_video),
            shift_audio=float(shift_audio),
        )[0]
        noise = RandomNoise.execute(noise_seed=actual_seed)[0]
        guider = BasicGuider.execute(model=shifted_model, conditioning=positive)[0]
        sampler = KSamplerSelect.execute(sampler_name=str(sampler_name))[0]
        sigmas = BasicScheduler.execute(
            model=shifted_model,
            scheduler=str(scheduler),
            steps=int(steps),
            denoise=float(denoise),
        )[0]
        sampled = SamplerCustomAdvanced.execute(
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=latent,
        )[0]
        frames = comfy_nodes.VAEDecode().decode(vae=video_vae, samples=sampled)[0]
        audio = VAEDecodeAudio.execute(vae=audio_vae, samples=sampled)[0]
        report = (
            f"MiniMax H3 Render Backend | chunk={int(chunk_index) + 1} | seed={actual_seed} | steps={int(steps)} | "
            f"sampler={sampler_name} | scheduler={scheduler} | denoise={float(denoise):.2f} | "
            f"shift_video={float(shift_video):.2f} | shift_audio={float(shift_audio):.2f}"
        )
        return frames, audio, sampled, shifted_model, report


class IAMCCS_MiniMaxH3BridgeLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "render_id": ("STRING", {"default": "minimax_h3_render"}),
            },
            "optional": {
                "fallback_image": ("IMAGE",),
                "cine_linx": (
                    SUPERNODE_LINX_TYPE,
                    {
                        "tooltip": (
                            "Connect IAMCCS NextFrameBuilder: selected storyboard frames become "
                            "the initial/slot bridge images."
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("image", "exists", "report")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, segment_index, render_id, fallback_image=None, cine_linx=None):
        nextframe_image = _nextframe_image_from_linx(cine_linx, int(segment_index))
        if int(segment_index) <= 0:
            if torch.is_tensor(nextframe_image):
                return nextframe_image[:1], 1, "MiniMax H3 bridge: first frame da IAMCCS NextFrameBuilder CineLinX"
            if torch.is_tensor(fallback_image):
                return fallback_image[:1], 0, "MiniMax H3 bridge: segmento iniziale, uso fallback_image"
            return _black_image(), 0, "MiniMax H3 bridge: segmento iniziale senza first frame forzato"

        bridge_path = _bridge_path(str(render_id))
        if torch.is_tensor(nextframe_image):
            return nextframe_image[:1], 1, (
                f"MiniMax H3 bridge: override esplicito NextFrame slot {int(segment_index) + 1}"
            )
        if bridge_path.is_file():
            return _load_frame(bridge_path), 1, f"MiniMax H3 bridge caricato: {bridge_path.name}"
        if torch.is_tensor(fallback_image):
            return fallback_image[:1], 0, f"MiniMax H3 bridge assente, uso fallback_image: {bridge_path.name}"
        raise FileNotFoundError(f"MiniMax H3 bridge non trovato: {bridge_path}")


class IAMCCS_MiniMaxH3NativeCheckpointSave:
    """Persist the native H3 result before any optional upscale branch.

    The node is deliberately a pass-through dependency.  Downstream LTX, Wan,
    or RTX processing cannot begin until the native segment has been encoded,
    so an upscale failure never discards the expensive H3 render.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "current_segment": ("INT", {"forceInput": True}),
                "total_segments": ("INT", {"forceInput": True}),
                "fps": ("INT", {"forceInput": True}),
                "trim_head_frames": ("INT", {"forceInput": True}),
            },
            "optional": {
                "bridge_images": ("IMAGE",),
                "resolved_render_id": ("STRING", {"forceInput": True}),
                "filename_prefix": ("STRING", {"default": "IAMCCS/MiniMaxH3/segment"}),
                "merge_segments": ("BOOLEAN", {"default": True}),
                "keep_segments": ("BOOLEAN", {"default": True}),
                "render_id": ("STRING", {"default": "minimax_h3_render"}),
                # The designated terminal checkpoint owns continuation. This
                # is explicit because a graph can contain both a native-master
                # checkpoint and a final-delivery checkpoint.
                "queue_next_segment": ("BOOLEAN", {"default": True}),
                "stage_label": ("STRING", {"default": "native"}),
                "sampled_latent": ("LATENT",),
                "motion_context": ("IAMCCS_H3_MOTION_CONTEXT",),
                "motion_state": ("IAMCCS_H3_MOTION_CONTEXT",),
                # Appended sockets preserve every legacy widget position.
                # Editor workflows use this policy to keep one file per H3
                # slot, while LongVid still materializes one programme asset.
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "editor_delivery_policy": (["legacy_master", "per_slot_except_longvid"], {"default": "legacy_master"}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("native_frames", "native_audio", "resolved_render_id", "report")
    FUNCTION = "checkpoint"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        # Saving is intentional on every queued render, even when ComfyUI can
        # reuse the surrounding graph cache.
        return float("nan")

    def checkpoint(
        self,
        images,
        audio,
        current_segment,
        total_segments,
        fps,
        trim_head_frames,
        bridge_images=None,
        resolved_render_id="",
        filename_prefix="IAMCCS/MiniMaxH3/segment",
        merge_segments=True,
        keep_segments=True,
        render_id="minimax_h3_render",
        queue_next_segment=True,
        stage_label="native",
        sampled_latent=None,
        motion_context=None,
        motion_state=None,
        cine_linx=None,
        editor_delivery_policy="legacy_master",
        prompt=None,
        unique_id=None,
        extra_pnginfo=None,
    ):
        if not torch.is_tensor(images) or images.ndim != 4 or int(images.shape[0]) < 1:
            raise ValueError("MiniMax H3 native checkpoint expects a non-empty IMAGE frame batch")
        if not isinstance(audio, dict):
            raise ValueError("MiniMax H3 native checkpoint expects the H3 AUDIO output")

        current_segment = int(current_segment)
        total_segments = int(total_segments)
        fps = max(1, int(fps))
        if current_segment < 0 or total_segments < 1 or current_segment >= total_segments:
            raise ValueError(f"Native checkpoint segment index is invalid: {current_segment + 1}/{total_segments}")

        from .iamccs_h3_output_storage import managed_prompt, publish_film, segment_directory

        managed = managed_prompt(prompt)
        saved_take_folder = None
        if managed:
            from .iamccs_minimax_h3_asset_library import _roots

            saved_take_folder = _roots("continuation")[0]
            base_name = _safe_name(str(filename_prefix).replace("\\", "/").rsplit("/", 1)[-1], "native_segment")
            output_folder = segment_directory(prompt, None, "Native")
            output_folder.mkdir(parents=True, exist_ok=True)
        else:
            output_folder, base_name = _output_location(filename_prefix)
        requested_render_id = _safe_name(str(render_id or "").strip(), "minimax_h3_render")
        safe_stage_label = _safe_name(str(stage_label or "native").strip(), "native")
        locked_render_id = str(resolved_render_id or "").strip()
        if locked_render_id:
            active_render_id = _safe_name(locked_render_id, requested_render_id)
        else:
            active_render_id = (
                _next_numbered_render_id(output_folder, base_name, requested_render_id, saved_take_folder)
                if current_segment == 0
                else requested_render_id
            )

        trim_count = max(0, int(trim_head_frames or 0))
        guard_report = sampled_latent.get("_iamccs_continuity_guard") if isinstance(sampled_latent, dict) else None
        if isinstance(guard_report, dict):
            from .iamccs_h3_continuity_guard import bind_checkpoint
            bind_checkpoint(folder_paths.get_output_directory(), guard_report, active_render_id)
        join_contract = _checkpoint_join_contract(cine_linx, current_segment, trim_count)
        motion_context_pretrimmed = bool(join_contract["context_pretrimmed"])
        overlap_stitch = join_contract["mode"] == "decoded_overlap"
        same_time_handover = join_contract["mode"] == "same_time_handover"
        same_time_direct = join_contract["mode"] == "same_time_direct"
        extended_same_time = same_time_handover or same_time_direct
        decoded_overlap_frames = int(join_contract["overlap_frames"])
        images_to_save = images
        audio_to_save = audio
        if trim_count == 1 and int(images_to_save.shape[0]) > trim_count:
            images_to_save = images[trim_count:, ...]
            audio_to_save = _trim_audio_frames(audio, trim_count, fps)

        provenance_plan = _resolve_shotplan(cine_linx) if cine_linx is not None else {}
        checkpoint_extended_mode = bool(
            isinstance(provenance_plan, dict)
            and str(provenance_plan.get("task_mode", "") or "").strip().lower() == "fl2va_extended_av"
            and isinstance(provenance_plan.get("extended_av"), dict)
            and bool(provenance_plan.get("extended_av", {}).get("enabled", False))
        )

        if checkpoint_extended_mode and isinstance(audio_to_save, dict) and torch.is_tensor(audio_to_save.get("waveform")):
            # Match OBVPM H3TrimPinned even for the root: the delivered video
            # frame count owns the soundtrack length before the take saver.
            _sr = max(1, int(audio_to_save.get("sample_rate", 0) or 0))
            _want = max(1, int(round(int(images_to_save.shape[0]) / float(fps) * _sr)))
            _wave = audio_to_save["waveform"]
            if int(_wave.shape[-1]) > _want:
                audio_to_save = dict(audio_to_save)
                audio_to_save["waveform"] = _wave[..., :_want]

        segment_name = f"{base_name}_{active_render_id}_{safe_stage_label}_seg_{current_segment + 1:04d}.mp4"
        segment_path = output_folder / segment_name
        _require_new_output_path(segment_path)
        _encode_images(
            images_to_save, audio_to_save, fps, segment_path,
            audio_policy="extend_exact_float" if checkpoint_extended_mode else "legacy",
        )
        if str(provenance_plan.get("audio_mode", "")) == "h3_custom_audio_drive":
            if not isinstance(audio_to_save, dict) or not torch.is_tensor(audio_to_save.get("waveform")):
                raise ValueError("Custom Audio Drive checkpoint requires the original locked audio slice")
            np.savez(
                segment_path.with_suffix(segment_path.suffix + ".locked_audio.npz"),
                waveform=audio_to_save["waveform"][0].detach().cpu().float().numpy(),
                sample_rate=int(audio_to_save["sample_rate"]),
            )
        if checkpoint_extended_mode:
            LOG.info(
                "MiniMax H3 EXTEND-style take audio | policy=native_float_pcm_direct_aac | "
                "wav_int16=off | async_resample=off | loudnorm=off"
            )
            _extended_soft_audio = (
                sampled_latent.get("_iamccs_extended_soft_audio")
                if isinstance(sampled_latent, dict) else None
            )
            _extended_soft_path = _save_extend_soft_audio_context(segment_path, _extended_soft_audio)
            if _extended_soft_path is not None:
                LOG.info(
                    "MiniMax H3 EXTEND-style hidden Soft-AV audio saved | segment=%d/%d | path=%s",
                    current_segment + 1, total_segments, _extended_soft_path,
                )
        audio_join_policy = (
            "extended_av_masked_trim"
            if join_contract.get("mode") == "masked_extend"
            else (
                "native_av_direct_join"
                if motion_context_pretrimmed
                else ("trim_silent_tail" if bool(audio.get("iamccs_flf_locked_audio_handles", False)) else "crossfade")
            )
        )
        _write_segment_metadata(
            segment_path, int(images_to_save.shape[0]), fps, audio_join_policy,
            provenance={"render_id": active_render_id, "stage": safe_stage_label,
                        "segment_index": current_segment, "total_segments": total_segments,
                        "shotplan": provenance_plan},
            source_workflow=extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None,
        )

        soft_context_path: Path | None = None
        soft_context = (
            sampled_latent.get("_iamccs_continuation_soft_av")
            if isinstance(sampled_latent, dict) else None
        )
        if isinstance(soft_context, dict) and torch.is_tensor(soft_context.get("images_rgb8")):
            context_images = soft_context["images_rgb8"]
            if context_images.ndim == 4 and int(context_images.shape[0]) > 0:
                soft_context_path = _continuation_soft_context_path(
                    output_folder, base_name, active_render_id,
                    f"{safe_stage_label}_seg_{current_segment + 1:04d}" if provenance_plan.get("fasth3_omni", {}).get("longvid") else safe_stage_label,
                )
                _require_new_output_path(soft_context_path)
                _encode_images(
                    context_images,
                    soft_context.get("audio") if isinstance(soft_context.get("audio"), dict) else None,
                    fps,
                    soft_context_path,
                )
                _write_segment_metadata(
                    soft_context_path, int(context_images.shape[0]), fps,
                    "hidden_context_soft_av_source",
                    provenance={
                        "render_id": active_render_id,
                        "stage": safe_stage_label,
                        "source_segment_index": current_segment,
                        "hidden_context": True,
                        "visible_timeline_frames": 0,
                    },
                )
                LOG.info(
                    "MiniMax H3 Continuation Soft AV context saved | %s | frames=%d",
                    soft_context_path, int(context_images.shape[0]),
                )

        omni_longvid = provenance_plan.get("fasth3_omni", {}).get("longvid", False)
        if omni_longvid and current_segment > 0:
            if soft_context_path is None:
                raise RuntimeError("Omni LongVid is missing its decoded AV handover context.")
            previous = output_folder / f"{base_name}_{active_render_id}_{safe_stage_label}_seg_{current_segment:04d}.mp4"
            softened = output_folder / "_iamccs_omni_soft_av" / previous.name
            _require_new_output_path(softened)
            cfg = provenance_plan["fasth3_omni"]
            _soften_outgoing_segment_with_context(
                previous, soft_context_path, softened,
                video_frames=int(cfg["soft_video_frames"]), video_curve="smoothstep",
                audio_ms=0.0 if provenance_plan.get("audio_mode") == "h3_custom_audio_drive" else float(cfg["soft_audio_ms"]), fps=fps)
            if provenance_plan.get("audio_mode") == "h3_custom_audio_drive":
                shutil.copy2(previous.with_suffix(previous.suffix + ".locked_audio.npz"),
                             softened.with_suffix(softened.suffix + ".locked_audio.npz"))

        bridge_source = bridge_images if torch.is_tensor(bridge_images) else images
        if checkpoint_extended_mode:
            # Masked EXTEND has exactly one continuity authority: the RAW AV
            # pin written into the next fresh target latent.  Do not persist a
            # decoded last-frame bridge that another route could accidentally
            # consume as a second opening anchor.
            LOG.info("FL2VA Extended AV bridge cache suppressed | authority=raw_av_masked_pin")
        elif torch.is_tensor(bridge_source) and int(bridge_source.shape[0]) > 0:
            bridge_path = _bridge_path(active_render_id)
            _save_frame(bridge_path, bridge_source[-1])
            LOG.info("MiniMax H3 last-frame bridge salvato in %s", bridge_path)

        # New Shotboard-owned continuity writes its config into the atomic
        # motion state.  The direct socket remains accepted for older graphs,
        # but no external helper node is required by newly saved workflows.
        effective_motion_context = motion_context
        if not isinstance(effective_motion_context, dict) and isinstance(motion_state, dict):
            candidate = motion_state.get("config")
            if isinstance(candidate, dict):
                effective_motion_context = candidate
        motion_saved = False
        if isinstance(effective_motion_context, dict) and bool(effective_motion_context.get("enabled")):
            try:
                from .iamccs_minimax_h3_continuity import save_reference_media
                motion_saved = save_reference_media(
                    active_render_id,
                    current_segment,
                    images,
                    audio,
                )
                LOG.info(
                    "MiniMax H3 optional reference carry-over cache | render=%s segment=%d saved=%s",
                    active_render_id,
                    current_segment + 1,
                    motion_saved,
                )
            except Exception as exc:
                LOG.warning("MiniMax H3 reference carry-over cache save skipped: %s", exc)

        latent_tail_saved = False
        if cine_linx is not None:
            _tail_plan = _resolve_shotplan(cine_linx)
            _tail_cfg = (
                _tail_plan.get("longvid_latent_tail")
                if isinstance(_tail_plan.get("longvid_latent_tail"), dict)
                else {}
            )
            _hd_tail = str(_tail_plan.get("terminal_endpoint_mode", "") or "").strip().lower() == "pianosequenza_hd"
            _tail_needed = bool(_tail_cfg.get("enabled", False)) or bool(_hd_tail)
            if _tail_needed and int(current_segment) < int(total_segments) - 1:
                if sampled_latent is None:
                    raise RuntimeError(
                        "Pianosequenza latent continuation is enabled but Native Checkpoint did not receive sampled_latent."
                    )
                from .iamccs_minimax_h3_continuity import save_longvid_sampled_latent_tail
                _endpoint_frames = None
                if _hd_tail or bool(_tail_plan.get("timeline_director_native", False)) or _tail_plan.get("task_mode") == "longvid_multishot_hardcut" or _tail_plan.get("fasth3_omni", {}).get("longvid"):
                    _chunks = _tail_plan.get("chunks") if isinstance(_tail_plan.get("chunks"), list) else []
                    _chunk = _chunks[int(current_segment)] if int(current_segment) < len(_chunks) else {}
                    if isinstance(_chunk, dict):
                        _visible = max(1, int(_chunk.get("unique_frames", _chunk.get("frame_count", 0)) or 0))
                        if bool(_chunk.get("latent_tail_adaptive_window", False)):
                            _head = max(0, int(_chunk.get("latent_tail_context_prefix_frames", 0) or 0))
                        elif bool(_chunk.get("pianosequenza_hd_hidden_context", False)):
                            _head = max(0, int(_chunk.get("pianosequenza_hd_context_prefix_frames", 0) or 0))
                        else:
                            _head = max(0, int(_chunk.get("trim_head_frames", 0) or 0))
                        if bool(_tail_plan.get("timeline_director_native", False)) and int(current_segment) > 0:
                            _head = max(0, int(_tail_cfg.get("tail_frames", 22) or 22))
                        _endpoint_frames = max(5, _head + _visible)
                        _sample_frames = max(5, int(_chunk.get("frame_count", _endpoint_frames) or _endpoint_frames))
                        _endpoint_frames = min(_sample_frames, _endpoint_frames)
                latent_tail_saved = save_longvid_sampled_latent_tail(
                    active_render_id,
                    current_segment,
                    sampled_latent,
                    tail_frames=int(_tail_cfg.get("tail_frames", 22) or 22),
                    endpoint_frames=_endpoint_frames,
                )
                if not latent_tail_saved:
                    raise RuntimeError(
                        f"Pianosequenza latent continuation could not persist segment {current_segment + 1} sampled latent tail."
                    )
                LOG.info(
                    "MiniMax H3 Pianosequenza tail cache saved | render=%s | segment=%d/%d | tail=%df | endpoint=%s | hd=%s | next_handoff=yes",
                    active_render_id,
                    current_segment + 1,
                    total_segments,
                    int(_tail_cfg.get("tail_frames", 22) or 22),
                    str(_endpoint_frames if _endpoint_frames is not None else "native_end"),
                    bool(_hd_tail),
                )

        extended_sidecar_saved = False
        extended_seam_report = None
        if cine_linx is not None:
            _extended_plan = _resolve_shotplan(cine_linx)
            _extended_cfg = (
                _extended_plan.get("extended_av")
                if isinstance(_extended_plan.get("extended_av"), dict)
                else {}
            )
            _extended_enabled = bool(
                _extended_cfg.get("enabled", False)
                and str(_extended_plan.get("task_mode", "") or "").strip().lower() == "fl2va_extended_av"
            )
            if _extended_enabled:
                if sampled_latent is None:
                    raise RuntimeError(
                        "FL2VA Extended AV requires sampled_latent at Native Checkpoint so RAW AV lineage can be persisted."
                    )
                from . import iamccs_minimax_h3_extended_av as _extended_av
                _chunks = _extended_plan.get("chunks") if isinstance(_extended_plan.get("chunks"), list) else []
                _chunk = _chunks[int(current_segment)] if int(current_segment) < len(_chunks) else {}
                if not isinstance(_chunk, dict):
                    raise RuntimeError("FL2VA Extended AV checkpoint cannot resolve its planner chunk.")
                _prefix = max(0, int(_chunk.get("extended_av_context_prefix_frames", 0) or 0))
                _visible = max(1, int(_chunk.get("unique_frames", _chunk.get("requested_frame_count", 0)) or 0))
                _padding = max(0, int(_chunk.get("extended_av_padding_frames", 0) or 0))
                _runway = max(0, int(_chunk.get("extended_av_boundary_runway_frames", 0) or 0))
                _grid_padding = max(0, int(_chunk.get("extended_av_grid_padding_frames", max(0, _padding - _runway)) or 0))
                _raw_frames = max(5, int(_chunk.get("frame_count", 0) or 0))
                # Every NON-FINAL take must itself be a reusable exact parent.
                # Profiles choose shared-grid raw run lengths for that reason.
                if int(current_segment) < int(total_segments) - 1 and not _extended_av.shared_av_window_ok(_raw_frames):
                    raise RuntimeError(
                        "FL2VA Extended AV non-final RAW run is off the shared AV grid: "
                        f"segment={current_segment + 1} raw={_raw_frames}f."
                    )
                _sidecar_path = _extended_av.save_sidecar(
                    active_render_id, current_segment, sampled_latent,
                    contract=_extended_cfg, delivered_frames=_visible,
                    pinned_head_frames=_prefix, padding_tail_frames=_padding,
                    boundary_runway_frames=_runway, grid_padding_frames=_grid_padding,
                    parent_segment_index=(current_segment - 1 if current_segment > 0 else None),
                )
                extended_sidecar_saved = True
                if current_segment > 0:
                    _parent_sidecar = _extended_av.load_sidecar(active_render_id, current_segment - 1)
                    if _parent_sidecar is None:
                        raise RuntimeError(
                            "FL2VA Extended AV saved the child but cannot reload its parent RAW AV sidecar for seam audit."
                        )
                    extended_seam_report = _extended_av.latent_seam_report(
                        sampled_latent, _parent_sidecar,
                        overlap_frames=int(_extended_cfg.get("overlap_frames", 39) or 39),
                    )
                    _extended_av.write_seam_report(active_render_id, current_segment, extended_seam_report)
                LOG.info(
                    "FL2VA Extended AV RAW AV sidecar saved | render=%s | segment=%d/%d | raw=%df | pinned_head=%df | "
                    "delivered=%df | boundary_runway=%df | grid_pad=%df | pad_tail=%df | editorial_endpoint_raw=%df | path=%s | seam=%s",
                    active_render_id, current_segment + 1, total_segments, _raw_frames, _prefix, _visible,
                    _runway, _grid_padding, _padding, _prefix + _visible, _sidecar_path,
                    json.dumps(extended_seam_report, ensure_ascii=False) if extended_seam_report else "root",
                )

        plan_mode = ""
        if str(editor_delivery_policy or "") == "per_slot_except_longvid" and isinstance(cine_linx, dict):
            try:
                plan_mode = str(_resolve_shotplan(cine_linx).get("task_mode", "") or "").strip().lower()
            except Exception:
                plan_mode = ""
        editor_longvid = plan_mode.startswith("longvid") or plan_mode == "fl2va_extended_av" or bool(omni_longvid)
        effective_merge_segments = bool(merge_segments)
        if str(editor_delivery_policy or "") == "per_slot_except_longvid":
            effective_merge_segments = bool(editor_longvid)

        messages = [f"{safe_stage_label.upper()} checkpoint saved: {segment_name}"]
        if join_contract.get("mode") == "masked_extend":
            messages.append(
                f"FL2VA Extended AV: {int(join_contract.get('pinned_head_frames', 0) or 0)}f RAW AV masked head "
                "trimmed before delivery; butt join; decoded crossfade OFF"
            )
        if motion_context_pretrimmed and join_contract.get("mode") != "masked_extend":
            messages.append(
                f"Motion Context direct join: {trim_count}f AV context already removed upstream; "
                "decoded overlap/crossfade disabled"
            )
        preview_path = segment_path
        if current_segment + 1 >= total_segments and effective_merge_segments:
            segment_paths = [
                output_folder / f"{base_name}_{active_render_id}_{safe_stage_label}_seg_{index + 1:04d}.mp4"
                for index in range(total_segments)
            ]
            final_name = f"{base_name}_{active_render_id}_{safe_stage_label}_full.mp4"
            final_path = output_folder / final_name
            _require_new_output_path(final_path)
            if omni_longvid:
                segment_paths = [output_folder / "_iamccs_omni_soft_av" / path.name for path in segment_paths[:-1]] + segment_paths[-1:]
                if not all(path.is_file() for path in segment_paths):
                    raise RuntimeError("Omni LongVid has an incomplete Soft AV segment chain.")
                _concat_videos(segment_paths, final_path, audio_edge_fade_ms=0.0,
                               audio_join_policy="locked_master" if provenance_plan.get("audio_mode") == "h3_custom_audio_drive" else "sample_exact_declick",
                               extend_soft_av_ms=0.0, extend_boundary_polish_ms=0.0,
                               extend_boundary_polish_strength=0.0)
                audio_join_policy = "omni_hidden_context_soft_av"
            elif same_time_handover:
                _concat_videos_same_time_handover(segment_paths, final_path, decoded_overlap_frames, fps)
            elif same_time_direct:
                _concat_videos_same_time_direct(segment_paths, final_path, decoded_overlap_frames, fps)
            elif overlap_stitch:
                _concat_videos_overlap(segment_paths, final_path, decoded_overlap_frames, fps)
            else:
                if str(provenance_plan.get("audio_mode", "")) == "h3_custom_audio_drive":
                    _concat_videos(segment_paths, final_path, audio_edge_fade_ms=0.0, audio_join_policy="locked_master")
                    audio_join_policy = "locked_master"
                    LOG.info("MiniMax H3 locked audio master | pristine_pcm | seam_processing=off | final_encode=single_aac")
                elif plan_mode == "fl2va_extended_av" or join_contract.get("mode") == "masked_extend":
                    # EXTEND-style RAW AV continuity owns the audio seam; do not
                    # add the generic independent-shot 20 ms fade-to-zero edges.
                    _concat_videos(
                        segment_paths, final_path,
                        audio_edge_fade_ms=5.0,
                        audio_join_policy="extend_soft_av",
                        extend_soft_av_ms=float((provenance_plan.get("extended_av") or {}).get("soft_audio_handover_ms", EXTEND_SOFT_AUDIO_DEFAULT_MS)),
                        extend_boundary_polish_ms=float((provenance_plan.get("extended_av") or {}).get("boundary_polish_ms", EXTEND_BOUNDARY_POLISH_DEFAULT_MS)),
                        extend_boundary_polish_strength=float((provenance_plan.get("extended_av") or {}).get("boundary_polish_strength", EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH)),
                    )
                    LOG.info(
                        "MiniMax H3 Extended AV audio master | policy=hidden_context_soft_av_qsin_boundary_polish | "
                        "hidden_child_context=on | silence_taper=off_when_context_available | final_encode=single_aac"
                    )
                else:
                    _concat_videos(segment_paths, final_path)
            master_frames = _joined_frame_count(
                segment_paths, decoded_overlap_frames if (overlap_stitch or extended_same_time) else 0
            )
            _write_segment_metadata(
                final_path, master_frames, fps, audio_join_policy,
                provenance={"render_id": active_render_id, "stage": safe_stage_label,
                            "total_segments": total_segments,
                            "segment_files": [path.name for path in segment_paths],
                            "shotplan": provenance_plan},
                source_workflow=extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None,
            )
            preview_path = final_path
            messages.append(f"{safe_stage_label.upper()} full video saved: {final_name}")
            if not bool(keep_segments):
                for path in segment_paths:
                    path.unlink(missing_ok=True)
                    _segment_meta_path(path).unlink(missing_ok=True)
                    path.with_suffix(path.suffix + ".source_workflow.json").unlink(missing_ok=True)
        elif str(editor_delivery_policy or "") == "per_slot_except_longvid":
            messages.append(
                ("Editor delivery: EXTENDED AV single final master" if plan_mode == "fl2va_extended_av"
                 else "Editor delivery: LongVid single master")
                if editor_longvid
                else f"Editor delivery: independent take T{current_segment + 1:02d} (automatic concat disabled)"
            )

        continuation = provenance_plan.get("continuation_settings")
        is_final_segment = current_segment + 1 >= total_segments
        current_chain_segments: list[Path] = []
        inherited_chain: dict[str, Any] | None = None
        inherited_segments: list[Path] = []
        inherited_soft_segments: list[Path] = []
        run_and_gun_master: Path | None = None
        run_and_gun_soft_segments: list[Path] = []
        continuation_archive: Path | None = None

        if is_final_segment:
            # Preserve the original per-shot assets as chain truth.  The
            # cumulative master is rebuilt from these files, never recursively
            # re-encoded from yesterday's cumulative master.
            current_chain_segments = [
                output_folder / f"{base_name}_{active_render_id}_{safe_stage_label}_seg_{index + 1:04d}.mp4"
                for index in range(total_segments)
            ]
            missing_chain = [path for path in current_chain_segments if not path.is_file()]
            if missing_chain:
                # Legacy/master-only workflows may deliberately delete their
                # per-chunk intermediates after building a full programme. In
                # that case the completed current master is still a valid
                # single lineage unit for future external continuation.
                if Path(preview_path).is_file():
                    current_chain_segments = [Path(preview_path)]
                    LOG.info(
                        "MiniMax H3 continuation chain using completed current master because %d source segment(s) were not retained",
                        len(missing_chain),
                    )
                else:
                    raise FileNotFoundError(
                        "Continuation chain is missing current segment asset(s): "
                        + ", ".join(str(path) for path in missing_chain)
                    )

            if (
                isinstance(continuation, dict)
                and bool(continuation.get("enabled", False))
                and str(continuation.get("checkpoint", "") or "").strip()
            ):
                inherited_chain = _load_continuation_chain(continuation.get("checkpoint"))
                if isinstance(inherited_chain, dict):
                    inherited_segments = list(inherited_chain.get("resolved_segments") or [])
                    inherited_soft_segments = list(
                        inherited_chain.get("resolved_soft_segments") or inherited_segments
                    )
                    LOG.info(
                        "MiniMax H3 continuation lineage resolved | checkpoint=%s | inherited_media=%s",
                        continuation.get("checkpoint"), [str(path) for path in inherited_segments],
                    )

            if (
                isinstance(continuation, dict)
                and bool(continuation.get("run_and_gun_enabled", False))
                and bool(continuation.get("enabled", False))
            ):
                if not inherited_segments:
                    LOG.warning(
                        "MiniMax H3 RUN & GUN cannot resolve parent media | checkpoint=%s",
                        continuation.get("checkpoint"),
                    )
                    messages.append(
                        "RUN & GUN skipped: the selected checkpoint has no complete source movie. "
                        "Restore its source media or save a new source take and continue from it."
                    )
                else:
                    all_chain_segments = inherited_segments + current_chain_segments
                    LOG.info(
                        "MiniMax H3 RUN & GUN concat inputs | %s",
                        [str(path) for path in all_chain_segments],
                    )
                    rag_name = f"{base_name}_{active_render_id}_{safe_stage_label}_run_and_gun_full.mp4"
                    run_and_gun_master = output_folder / rag_name
                    _require_new_output_path(run_and_gun_master)
                    requested_join = str(
                        continuation.get("run_and_gun_join", "soft_av") or "soft_av"
                    ).strip().lower()
                    applied_join = "direct"
                    master_segments = list(all_chain_segments)
                    soft_stats: dict[str, Any] = {}
                    if requested_join == "soft_av":
                        context_path = soft_context_path or _continuation_soft_context_path(
                            output_folder, base_name, active_render_id, safe_stage_label,
                        )
                        soft_sources = list(inherited_soft_segments or inherited_segments)
                        if soft_sources and context_path.is_file():
                            softened_name = (
                                f"{base_name}_{active_render_id}_{safe_stage_label}_"
                                f"soft_av_outgoing_{len(inherited_segments):04d}.mp4"
                            )
                            softened_path = output_folder / "_iamccs_continuation_soft_av" / softened_name
                            _require_new_output_path(softened_path)
                            soft_stats = _soften_outgoing_segment_with_context(
                                soft_sources[-1], context_path, softened_path,
                                video_frames=int(continuation.get("soft_video_frames", 4) or 0),
                                video_curve=str(continuation.get("soft_video_curve", "smoothstep") or "smoothstep"),
                                audio_ms=float(continuation.get("soft_audio_ms", 15.0) or 0.0),
                                fps=fps,
                            )
                            master_segments = soft_sources[:-1] + [softened_path] + current_chain_segments
                            run_and_gun_soft_segments = list(master_segments)
                            applied_join = "soft_av"
                            # The compact hidden-context clip is needed only to
                            # author this outgoing soft segment. The resulting
                            # duration-preserving segment is the persistent
                            # lineage asset used by future A+B(+C...) joins.
                            context_path.unlink(missing_ok=True)
                            _segment_meta_path(context_path).unlink(missing_ok=True)
                            try:
                                context_path.parent.rmdir()
                            except OSError:
                                pass
                        else:
                            LOG.warning(
                                "MiniMax H3 RUN & GUN Soft AV unavailable; falling back to Direct | context=%s | inherited_soft=%d",
                                context_path, len(soft_sources),
                            )
                            messages.append(
                                "RUN & GUN Soft AV fallback: matching hidden AV context was unavailable; Direct join used."
                            )
                    _concat_videos(
                        master_segments,
                        run_and_gun_master,
                        audio_edge_fade_ms=0.0 if applied_join == "soft_av" else 20.0,
                    )
                    LOG.info("MiniMax H3 RUN & GUN master written | %s", run_and_gun_master)
                    rag_frames = _joined_frame_count(master_segments, 0)
                    inherited_chain_id = str(inherited_chain.get("chain_id", "") or "") if inherited_chain else ""
                    _write_segment_metadata(
                        run_and_gun_master, rag_frames, fps,
                        "context_aligned_soft_av" if applied_join == "soft_av" else "native_av_direct_join",
                        provenance={
                            "render_id": active_render_id,
                            "stage": safe_stage_label,
                            "run_and_gun": True,
                            "chain_id": inherited_chain_id or active_render_id,
                            "segment_files": [path.name for path in master_segments],
                            "source_segment_files": [path.name for path in all_chain_segments],
                            "run_and_gun_join_requested": requested_join,
                            "run_and_gun_join_applied": applied_join,
                            "soft_av": soft_stats,
                            "duration_preserved": True,
                            "shotplan": provenance_plan,
                        },
                        source_workflow=extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None,
                    )
                    if managed:
                        run_and_gun_master = publish_film(run_and_gun_master, prompt, extra_pnginfo, provenance_plan)
                    preview_path = run_and_gun_master
                    messages.append(
                        f"RUN & GUN cumulative master saved: {run_and_gun_master.name} "
                        f"({len(all_chain_segments)} source segment asset(s), join={applied_join})"
                    )

        if (
            is_final_segment
            and isinstance(continuation, dict)
            and bool(continuation.get("save_enabled", False))
        ):
            if not isinstance(sampled_latent, dict) or sampled_latent.get("samples") is None:
                raise ValueError(
                    "SAVE TERMINAL AV is enabled, but the Native Checkpoint has no sampled_latent connection."
                )
            from .iamccs_minimax_h3_asset_library import (
                IAMCCS_MiniMaxH3ContinuationAnalyze,
                IAMCCS_MiniMaxH3ContinuationSave,
            )

            if managed and run_and_gun_master is None:
                # A first Saved Take also needs a durable source for its next join.
                source = Path(preview_path)
                if len(current_chain_segments) > 1 and source in current_chain_segments:
                    source = output_folder / f"{base_name}_{active_render_id}_{safe_stage_label}_continuation_source_full.mp4"
                    _require_new_output_path(source)
                    _concat_videos(current_chain_segments, source)
                    _write_segment_metadata(
                        source, _joined_frame_count(current_chain_segments, 0), fps,
                        provenance={"render_id": active_render_id, "stage": safe_stage_label,
                                    "segment_files": [path.name for path in current_chain_segments]},
                    )
                continuation_archive = publish_film(source, prompt, extra_pnginfo, provenance_plan)

            analysis = IAMCCS_MiniMaxH3ContinuationAnalyze().analyze(
                images,
                preset="Balanced",
                context_frames=str(continuation.get("context_frames", "22") or "22"),
            )
            handover = analysis[0]
            saved_path, saved_info = IAMCCS_MiniMaxH3ContinuationSave().save(
                sampled_latent,
                filename_prefix=f"IAMCCS/MiniMaxH3/CONTINUATION/{active_render_id}",
                clip_index=total_segments,
                handover=handover,
                head_context_frames=max(
                    0,
                    int(motion_state.get("context_frames", 0) or 0)
                    if isinstance(motion_state, dict) else 0,
                ),
                preview_image=bridge_source,
                visible_frame_count=int(images.shape[0]) if torch.is_tensor(images) and images.ndim == 4 else 0,
            )
            durable_prefix = managed and (run_and_gun_master is not None or not continuation.get("enabled"))
            master_path = run_and_gun_master or continuation_archive or (preview_path if Path(preview_path).is_file() else None)
            if durable_prefix:
                chain_segments = [master_path]
            else:
                current_media = [continuation_archive] if continuation_archive else current_chain_segments
                chain_segments = inherited_segments + current_media
            chain_id = (
                str(inherited_chain.get("chain_id", "") or "")
                if isinstance(inherited_chain, dict)
                else ""
            ) or active_render_id
            chain_sidecar = _write_continuation_chain(
                saved_path,
                chain_id=chain_id,
                segments=chain_segments or current_chain_segments,
                soft_segments=chain_segments if durable_prefix else run_and_gun_soft_segments,
                master_path=master_path,
                parent_checkpoint=(continuation.get("checkpoint") if bool(continuation.get("enabled", False)) else ""),
                archived_master=durable_prefix,
            )
            messages.append(
                f"Continuation terminal AV saved: {saved_path} ({saved_info}) | "
                f"chain={chain_sidecar.name}"
            )

        next_segment = current_segment + 1
        should_queue_next = bool(queue_next_segment) and next_segment < total_segments
        if should_queue_next:
            live_extra = None
            live_outputs = None
            live_sensitive = None
            base_prompt = prompt
            try:
                live_prompt, live_extra, live_outputs, live_sensitive = _current_prompt()
                if live_prompt is not None:
                    base_prompt = live_prompt
            except Exception:
                pass
            if base_prompt is None:
                raise RuntimeError("Prompt ComfyUI corrente non disponibile per accodare il prossimo segmento")

            prompt_copy = copy.deepcopy({str(key): value for key, value in base_prompt.items()})
            updated_segment_nodes = 0
            checkpoint_updated = False
            h3_segment_nodes = {
                "IAMCCS_MiniMaxH3AtomicModelRouter",
                "IAMCCS_MiniMaxH3AtomicConditioningBackend",
                "IAMCCS_MiniMaxH3DirectorFLFParityModelRouter",
                "IAMCCS_MiniMaxH3DirectorFLFParityConditioning",
            }
            for node_id, node in prompt_copy.items():
                inputs = node.setdefault("inputs", {})
                # Workflow widgets may be omitted from a serialized runtime
                # prompt when they still hold their default value. The H3
                # queue must nevertheless advance both controlling nodes.
                if "segment_index" in inputs or node.get("class_type") in h3_segment_nodes:
                    inputs["segment_index"] = next_segment
                    updated_segment_nodes += 1

                is_current_checkpoint = unique_id is not None and node_id == str(unique_id)
                if is_current_checkpoint:
                    inputs["render_id"] = active_render_id
                    checkpoint_updated = True
                elif "render_id" in inputs and not isinstance(inputs.get("render_id"), list):
                    inputs["render_id"] = active_render_id
                if node.get("class_type") in {
                    "IAMCCS_MiniMaxH3AtomicConditioningBackend",
                }:
                    # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
                    # The queued FLF chunk resolves its predecessor bridge by
                    # stable render id without creating a graph cycle.
                    inputs["render_id"] = active_render_id

            if updated_segment_nodes == 0:
                raise ValueError("Il checkpoint MiniMax H3 non trova nessun router o conditioning node H3 da avanzare")
            if not checkpoint_updated:
                raise ValueError("Il checkpoint MiniMax H3 non riesce ad aggiornare il proprio render_id")

            # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
            LOG.warning(
                "MiniMax H3 queue-next | render=%s | current=%d | next=%d | controlling_nodes=%d | checkpoint_updated=%s",
                active_render_id, current_segment, next_segment, updated_segment_nodes, checkpoint_updated,
            )
            _enqueue(prompt_copy, extra_data=live_extra, outputs=live_outputs, sensitive=live_sensitive)
            messages.append(f"Queued native segment {next_segment + 1}/{total_segments} before upscale")

        if join_contract.get("mode") == "masked_extend":
            _join_label = "masked_extend"
            _join_frames = int(join_contract.get("pinned_head_frames", 0) or 0)
        elif overlap_stitch:
            _join_label = "overlap_blend"
            _join_frames = decoded_overlap_frames
        elif trim_count == 1:
            _join_label = "keyframe_cut"
            _join_frames = 1
        else:
            _join_label = "cut"
            _join_frames = 0
        LOG.info(
            "MiniMax H3 %s checkpoint complete | render=%s | segment=%d/%d | fps=%d | join=%s:%df | motion_context=%s | queued_next=%s",
            safe_stage_label,
            active_render_id,
            current_segment + 1,
            total_segments,
            fps,
            _join_label,
            _join_frames,
            "saved" if motion_saved else "off",
            should_queue_next,
        )
        subfolder = os.path.relpath(
            preview_path.parent,
            folder_paths.get_output_directory(),
        ).replace("\\", "/")
        preview = {
            "filename": preview_path.name,
            "subfolder": "" if subfolder == "." else subfolder,
            "type": "output",
        }
        report = " | ".join(messages)
        return {
            "ui": {
                "text": messages,
                "images": [preview],
                "animated": (True,),
            },
            "result": (images, audio, active_render_id, report),
        }


class IAMCCS_MiniMaxH3NativeMasterLoad:
    """Expose the completed native movie only after the last H3 loop pass.

    On intermediate passes this is a cheap pass-through used only to expose
    ``master_ready=False``.  On the final pass it loads the already stitched
    native movie, so downstream LTX/Wan sees one programme rather than the
    last generated shot or an interleaved H3/upscale sequence.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "current_frames": ("IMAGE",),
                "current_audio": ("AUDIO",),
                "resolved_render_id": ("STRING", {"forceInput": True}),
                "current_segment": ("INT", {"forceInput": True}),
                "total_segments": ("INT", {"forceInput": True}),
                "fps": ("INT", {"forceInput": True}),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "IAMCCS/MiniMaxH3/segment"}),
                "stage_label": ("STRING", {"default": "native"}),
                # Append-only route input.  When LTX per-shot is selected the
                # current checkpointed chunk is the delivery source; the
                # existing one-film LTX contract remains unchanged.
                "cine_linx": (SUPERNODE_LINX_TYPE,),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "BOOLEAN", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "master_frames",
        "master_audio",
        "master_ready",
        "master_path",
        "resolved_render_id",
        "report",
    )
    FUNCTION = "load"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("nan")

    def load(
        self,
        current_frames,
        current_audio,
        resolved_render_id,
        current_segment,
        total_segments,
        fps,
        filename_prefix="IAMCCS/MiniMaxH3/segment",
        stage_label="native",
        cine_linx=None,
    ):
        current_segment = int(current_segment)
        total_segments = max(1, int(total_segments))
        active_render_id = _safe_name(str(resolved_render_id or "").strip(), "minimax_h3_render")
        route = "off"
        if cine_linx is not None:
            plan = _resolve_shotplan(cine_linx)
            if bool(plan.get("upscale_enabled", False)):
                route = str(plan.get("upscale_mode", "off") or "off").strip().lower()
        if route == "ltx23_per_chunk":
            report = (
                f"Native chunk ready for LTX per-shot | segment={current_segment + 1}/{total_segments} | "
                "audio=segment locked | master concat bypassed"
            )
            LOG.info(
                "MiniMax H3 LTX per-shot source ready | native=%d/%d | current chunk only | audio locked",
                current_segment + 1,
                total_segments,
            )
            return current_frames, current_audio, True, "", active_render_id, report
        if current_segment + 1 < total_segments:
            report = (
                f"Native master waiting | completed={current_segment + 1}/{total_segments} | "
                "upscale branch locked"
            )
            LOG.info(
                "MiniMax H3 one-film delivery waiting | native=%d/%d | LTX has not started yet",
                current_segment + 1, total_segments,
            )
            return current_frames, current_audio, False, "", active_render_id, report

        output_folder, base_name = _output_location(filename_prefix)
        safe_stage = _safe_name(str(stage_label or "native").strip(), "native")
        master_path = output_folder / f"{base_name}_{active_render_id}_{safe_stage}_full.mp4"
        master_path = _resolve_native_master_path(master_path, active_render_id, total_segments)
        master_frames, master_audio = _decode_video_master(
            master_path,
            fps=max(1, int(fps)),
            fallback_audio=current_audio,
        )
        report = (
            f"Native master ready | segments={total_segments} | frames={int(master_frames.shape[0])} | "
            f"path={master_path.name} | one-film upscale unlocked"
        )
        return master_frames, master_audio, True, str(master_path), active_render_id, report


class IAMCCS_MiniMaxH3FinalMasterSave:
    """Save exactly one delivery movie after native concat and optional upscale."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "master_ready": ("BOOLEAN", {"forceInput": True}),
                "master_path": ("STRING", {"forceInput": True}),
                "resolved_render_id": ("STRING", {"forceInput": True}),
                "fps": ("INT", {"forceInput": True}),
            },
            "optional": {
                "images": ("IMAGE", {"lazy": True}),
                "audio": ("AUDIO", {"lazy": True}),
                "filename_prefix": ("STRING", {"default": "IAMCCS/MiniMaxH3/final"}),
                "stage_label": ("STRING", {"default": "delivery"}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("nan")

    def check_lazy_status(
        self,
        master_ready,
        master_path,
        resolved_render_id,
        fps,
        images=None,
        audio=None,
        **kwargs,
    ):
        if not bool(master_ready):
            return []
        missing = []
        if images is None:
            missing.append("images")
        if audio is None:
            missing.append("audio")
        return missing

    def save(
        self,
        master_ready,
        master_path,
        resolved_render_id,
        fps,
        images=None,
        audio=None,
        filename_prefix="IAMCCS/MiniMaxH3/final",
        stage_label="delivery",
    ):
        if not bool(master_ready):
            return {
                "ui": {
                    "text": [
                        "MiniMax H3 native segment preview saved; waiting for the remaining segments before upscale"
                    ]
                }
            }
        if not torch.is_tensor(images) or images.ndim != 4 or int(images.shape[0]) < 1:
            raise ValueError("Final MiniMax H3 master save requires delivery IMAGE frames")
        if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
            raise ValueError("Final MiniMax H3 master save requires the concatenated AUDIO master")

        output_folder, base_name = _output_location(filename_prefix)
        active_render_id = _safe_name(str(resolved_render_id or "").strip(), "minimax_h3_render")
        safe_stage = _safe_name(str(stage_label or "delivery").strip(), "delivery")
        output_path = output_folder / f"{base_name}_{active_render_id}_{safe_stage}_full.mp4"
        _require_new_output_path(output_path)
        _encode_images(images, audio, max(1, int(fps)), output_path)
        subfolder = os.path.relpath(output_path.parent, folder_paths.get_output_directory()).replace("\\", "/")
        preview = {
            "filename": output_path.name,
            "subfolder": "" if subfolder == "." else subfolder,
            "type": "output",
        }
        message = (
            f"Final MiniMax H3 film saved after native concat and one-film upscale: {output_path.name} | "
            f"frames={int(images.shape[0])} | native_master={Path(master_path).name}"
        )
        LOG.info(message)
        return {"ui": {"text": [message], "images": [preview], "animated": (True,)}}


class IAMCCS_MiniMaxH3SegmentQueueLoop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "current_segment": ("INT", {"forceInput": True}),
                "total_segments": ("INT", {"forceInput": True}),
            },
            "optional": {
                "video": ("VIDEO",),
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "bridge_images": ("IMAGE",),
                "trim_head_frames": ("INT", {"forceInput": True}),
                "enabled": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "IAMCCS/MiniMaxH3/segment"}),
                "merge_segments": ("BOOLEAN", {"default": True}),
                "keep_segments": ("BOOLEAN", {"default": True}),
                "render_id": ("STRING", {"default": "minimax_h3_render"}),
                "segment_base_name": ("STRING", {"default": ""}),
                "resolved_render_id": ("STRING", {"forceInput": True}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "queue_next"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def queue_next(
        self,
        current_segment,
        total_segments,
        video=None,
        images=None,
        audio=None,
        bridge_images=None,
        trim_head_frames=0,
        enabled=True,
        filename_prefix="IAMCCS/MiniMaxH3/segment",
        merge_segments=True,
        keep_segments=True,
        render_id="minimax_h3_render",
        segment_base_name="",
        resolved_render_id="",
        prompt=None,
        unique_id=None,
        extra_pnginfo=None,
    ):
        current_segment = int(current_segment)
        total_segments = int(total_segments)
        if current_segment < 0:
            raise ValueError("current_segment non può essere negativo")
        if total_segments < 1 or current_segment >= total_segments:
            raise ValueError(f"Indice segmento non valido: {current_segment + 1}/{total_segments}")
        if not str(render_id or "").strip() and not str(segment_base_name or "").strip() and current_segment > 0:
            raise RuntimeError(
                "Il render riparte da un segmento successivo al primo senza render_id. "
                "Reimposta segment_index a 0 prima di una nuova generazione."
            )

        requested_render_id = _safe_name(
            str(render_id or "").strip() or uuid.uuid4().hex[:10],
            "minimax_h3_render",
        )
        output_folder, resolved_base_name = _output_location(filename_prefix)
        active_base_name = _safe_name(str(segment_base_name or "").strip(), resolved_base_name)
        locked_render_id = str(resolved_render_id or "").strip()
        if locked_render_id:
            active_render_id = _safe_name(locked_render_id, requested_render_id)
        else:
            active_render_id = (
                _next_numbered_render_id(output_folder, active_base_name, requested_render_id)
                if current_segment == 0
                else requested_render_id
            )
        if current_segment == 0:
            LOG.info("MiniMax H3 nuovo render numerato: %s", active_render_id)
        segment_name = f"{active_base_name}_{active_render_id}_seg_{current_segment + 1:04d}.mp4"
        segment_path = output_folder / segment_name
        _require_new_output_path(segment_path)

        images_to_save = images
        audio_to_save = audio
        trim_count = max(0, int(trim_head_frames or 0))
        overlap_stitch = trim_count > 1
        if trim_count == 1 and torch.is_tensor(images) and int(images.shape[0]) > trim_count:
            images_to_save = images[trim_count:, ...]
            audio_to_save = _trim_audio_frames(audio, trim_count, H3_FPS)

        if video is not None:
            if overlap_stitch:
                raise ValueError("Il concat H3 con overlap richiede l'input images, non il VIDEO opaco")
            try:
                from comfy_api.latest import Types

                video.save_to(str(segment_path), format=Types.VideoContainer("auto"), codec="auto", metadata=None)
            except Exception as exc:
                raise RuntimeError(f"Salvataggio VIDEO MiniMax H3 fallito: {exc}") from exc
        elif torch.is_tensor(images_to_save):
            _encode_images(images_to_save, audio_to_save, H3_FPS, segment_path)
            _write_segment_metadata(segment_path, int(images_to_save.shape[0]), H3_FPS)
        else:
            raise ValueError("Collega video oppure images al Segment Queue Loop")

        bridge_source = bridge_images if torch.is_tensor(bridge_images) else images
        if torch.is_tensor(bridge_source) and int(bridge_source.shape[0]) > 0:
            bridge_path = _bridge_path(active_render_id)
            _save_frame(bridge_path, bridge_source[-1])
            LOG.info("MiniMax H3 last-frame bridge salvato in %s", bridge_path)

        saved_message = f"Salvato segmento {current_segment + 1}/{total_segments}: {segment_name}"
        if not bool(enabled):
            return {"ui": {"text": [saved_message]}}

        next_segment = current_segment + 1
        if next_segment >= total_segments:
            messages = [saved_message]
            preview = None
            if bool(merge_segments):
                segment_paths = [
                    output_folder / f"{active_base_name}_{active_render_id}_seg_{index + 1:04d}.mp4"
                    for index in range(total_segments)
                ]
                final_name = f"{active_base_name}_{active_render_id}_full.mp4"
                final_path = output_folder / final_name
                _require_new_output_path(final_path)
                if overlap_stitch:
                    _concat_videos_overlap(segment_paths, final_path, trim_count, H3_FPS)
                else:
                    _concat_videos(segment_paths, final_path)
                messages.append(f"Video finale concatenato: {final_name}")
                subfolder = os.path.relpath(output_folder, folder_paths.get_output_directory()).replace("\\", "/")
                preview = {"filename": final_name, "subfolder": "" if subfolder == "." else subfolder, "type": "output"}
                if not bool(keep_segments):
                    for path in segment_paths:
                        path.unlink(missing_ok=True)
                        _segment_meta_path(path).unlink(missing_ok=True)
            ui = {"text": messages}
            if preview is not None:
                ui.update({"images": [preview], "animated": (True,)})
            return {"ui": ui}

        live_extra = None
        live_outputs = None
        live_sensitive = None
        base_prompt = prompt
        try:
            live_prompt, live_extra, live_outputs, live_sensitive = _current_prompt()
            if live_prompt is not None:
                base_prompt = live_prompt
        except Exception:
            pass
        if base_prompt is None:
            raise RuntimeError("Prompt ComfyUI corrente non disponibile per accodare il prossimo segmento")
        prompt_copy = copy.deepcopy({str(key): value for key, value in base_prompt.items()})

        loop_updated = False
        updated_segment_nodes = 0
        for node_id, node in prompt_copy.items():
            inputs = node.setdefault("inputs", {})
            if "segment_index" in inputs:
                inputs["segment_index"] = next_segment
                updated_segment_nodes += 1
            if "render_id" in inputs:
                inputs["render_id"] = active_render_id
            is_current_loop = unique_id is not None and node_id == str(unique_id)
            is_loop_fallback = unique_id is None and node.get("class_type") == "IAMCCS_MiniMaxH3SegmentQueueLoop"
            if is_current_loop or is_loop_fallback:
                inputs["render_id"] = active_render_id
                inputs["segment_base_name"] = active_base_name
                loop_updated = True

        if updated_segment_nodes == 0:
            raise ValueError("Il Segment Queue Loop non trova nessun nodo con input segment_index")
        if not loop_updated:
            raise ValueError("Il Segment Queue Loop non riesce ad aggiornare il proprio render_id")

        _enqueue(prompt_copy, extra_data=live_extra, outputs=live_outputs, sensitive=live_sensitive)
        return {
            "ui": {
                "text": [
                    saved_message,
                    f"Accodato segmento {next_segment + 1}/{total_segments}",
                ]
            }
        }


class IAMCCS_MiniMaxH3AudioConcat:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"audio_{index}": ("AUDIO",) for index in range(2, 17)}
        return {
            "required": {
                "audio_1": ("AUDIO",),
                "trim_head_frames": ("INT", {"default": 1, "min": 0, "max": 24, "step": 1}),
                "crossfade_ms": ("FLOAT", {"default": 41.67, "min": 0.0, "max": 1000.0, "step": 1.0}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 1.0}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "concat"
    CATEGORY = CATEGORY

    def concat(self, audio_1, trim_head_frames, crossfade_ms, fps, **kwargs):
        audios = [audio_1] + [kwargs.get(f"audio_{index}") for index in range(2, 17)]
        audios = [audio for audio in audios if isinstance(audio, dict) and torch.is_tensor(audio.get("waveform"))]
        if not audios:
            raise ValueError("Nessun audio da concatenare")
        sample_rate = int(audios[0].get("sample_rate", 32000))
        waves = []
        for audio in audios:
            wave = _normalise_channels(audio["waveform"], 2)
            wave = _resample(wave, int(audio.get("sample_rate", sample_rate)), sample_rate)
            waves.append(wave)

        output = waves[0]
        trim_samples = max(0, int(round((float(trim_head_frames) / max(1.0, float(fps))) * sample_rate)))
        requested_crossfade = max(0, int(round(float(crossfade_ms) / 1000.0 * sample_rate)))
        for wave in waves[1:]:
            trim = min(trim_samples, max(0, wave.shape[-1] - 1))
            overlap = min(trim, requested_crossfade, output.shape[-1], wave.shape[-1])
            if overlap > 0:
                phase = torch.linspace(0.0, math.pi / 2.0, overlap, device=output.device, dtype=output.dtype)
                fade_out = torch.cos(phase).view(1, 1, -1)
                fade_in = torch.sin(phase).view(1, 1, -1)
                blended = output[:, :, -overlap:] * fade_out + wave[:, :, :overlap] * fade_in
                output = torch.cat([output[:, :, :-overlap], blended, wave[:, :, trim:]], dim=-1)
            else:
                output = torch.cat([output, wave[:, :, trim:]], dim=-1)
        audio = {"waveform": output, "sample_rate": sample_rate}
        return audio, f"H3 audio concat | chunks={len(waves)} | sr={sample_rate} | trim={trim_head_frames}f | crossfade={crossfade_ms:.2f}ms"


class IAMCCS_MiniMaxH3AudioPolicy:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "h3_audio": ("AUDIO",),
                "mode": (["h3_native_generated", "h3_ref2va_audio", "external_audio_post"], {"default": "h3_native_generated"}),
                "h3_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "driven_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            },
            "optional": {"driven_audio": ("AUDIO",)},
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "select"
    CATEGORY = CATEGORY

    def select(self, h3_audio, mode, h3_gain, driven_gain, driven_audio=None):
        if mode in {"h3_native_generated", "h3_ref2va_audio"}:
            waveform = h3_audio["waveform"] * float(h3_gain)
            return {
                "waveform": torch.clamp(waveform, -1.0, 1.0),
                "sample_rate": int(h3_audio.get("sample_rate", 32000)),
            }, f"Audio policy: {mode} output generated by MiniMax H3"
        if not isinstance(driven_audio, dict) or not torch.is_tensor(driven_audio.get("waveform")):
            raise ValueError(f"Audio policy {mode} richiede driven_audio")
        waveform = driven_audio["waveform"] * float(driven_gain)
        return {
            "waveform": torch.clamp(waveform, -1.0, 1.0),
            "sample_rate": int(driven_audio.get("sample_rate", 32000)),
        }, "Audio policy: external audio after H3 (not a conditioning input)"


class IAMCCS_MiniMaxH3UpscaleRouter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "native_frames": ("IMAGE",),
                "audio": ("AUDIO",),
                "upscale_mode": (["off", "ltx23", "wan22_5b"], {"default": "off"}),
            },
            "optional": {
                "planned_upscale_mode": ("STRING", {"forceInput": True}),
                "ltx23_frames": ("IMAGE",),
                "wan22_frames": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("frames", "audio", "report")
    FUNCTION = "route"
    CATEGORY = CATEGORY

    def route(
        self,
        native_frames,
        audio,
        upscale_mode,
        planned_upscale_mode=None,
        ltx23_frames=None,
        wan22_frames=None,
    ):
        active_mode = str(planned_upscale_mode or upscale_mode or "off")
        if active_mode == "ltx23":
            if not torch.is_tensor(ltx23_frames):
                raise ValueError("upscale_mode=ltx23 ma il ramo LTX 2.3 non è collegato")
            return ltx23_frames, audio, "Upscale router: LTX 2.3"
        if active_mode == "wan22_5b":
            if not torch.is_tensor(wan22_frames):
                raise ValueError("upscale_mode=wan22_5b ma il ramo Wan 2.2 5B non è collegato")
            return wan22_frames, audio, "Upscale router: Wan 2.2 5B"
        return native_frames, audio, "Upscale router: native H3"


class IAMCCS_ShotboardH3Settings:
    """Named MiniMax H3 settings exported through one CineLinX output."""

    @classmethod
    def INPUT_TYPES(cls):
        # Reuse the exact contracts exposed by the Shotboard.  This keeps
        # future option-list changes (samplers and installed LoRAs in
        # particular) identical on both nodes rather than maintaining a
        # fragile second positional schema.
        planner_inputs = IAMCCS_MiniMaxH3ShotPlanner.INPUT_TYPES().get("required", {})
        grouped = []
        known = set()
        for group_name, names in _H3_SETTINGS_NODE_GROUPS:
            for name in names:
                if name in planner_inputs and name not in _H3_SETTINGS_NODE_EXCLUDED_FIELDS:
                    grouped.append((group_name, name))
                    known.add(name)
        for name in planner_inputs:
            if (
                name not in known
                and name not in _H3_SETTINGS_NODE_EXCLUDED_FIELDS
                and name not in _H3_SECONDARY_LORA_SETTINGS_NODE_FIELDS
                and name not in _H3_PDD_SETTINGS_NODE_FIELDS
                and name not in _H3_FUN_CONTROLNET_SETTINGS_NODE_FIELDS
                and name not in _H3_FUSED_TURBO_SETTINGS_NODE_FIELDS
                and name not in _H3_EXTENDED_AV_SETTINGS_NODE_FIELDS
                and name not in _H3_PIXEL_TILED_SETTINGS_NODE_FIELDS
                and name not in _H3_CONTINUATION_SETTINGS_NODE_FIELDS
                and name not in _H3_REFMOD_SETTINGS_NODE_FIELDS
                and name not in _H3_FACE_MULTIFACE_SETTINGS_NODE_FIELDS
            ):
                grouped.append(("08 · ADVANCED COMPATIBILITY", name))

        required = {}
        for group_name, name in grouped:
            # Older Settings nodes serialized ComfyUI's auxiliary seed-control
            # widget between ``seed`` and ``seed_stride``.  Removing that slot
            # shifts every later widget (steps becomes the old seed stride,
            # sampler becomes steps, and so on).  Preserve one hidden string
            # slot at the historical position; it is never published into the
            # named CineLinX settings payload.
            if name == "seed_stride":
                required[_H3_SETTINGS_SEED_CONTROL_COMPAT_FIELD] = (
                    "STRING",
                    {
                        "default": "fixed",
                        "display_name": "legacy seed control (hidden compatibility)",
                    },
                )
            source_spec = copy.deepcopy(planner_inputs[name])
            value_type = source_spec[0]
            source_options = source_spec[1] if len(source_spec) > 1 else {}
            options = dict(source_options) if isinstance(source_options, dict) else {}
            # This node is a persisted configuration source, not a sampler;
            # never create a second auto-seed control widget beside `seed`.
            options["control_after_generate"] = False
            options["display_name"] = f"{group_name} · {name.replace('_', ' ')}"
            required[name] = (value_type, options)

        import comfy.samplers

        upres_models = [
            name for name in folder_paths.get_filename_list("latent_upscale_models")
            if all(token in name.lower() for token in ("minimax", "h3", "upscaler", "3d"))
        ]
        upres_models = sorted(upres_models, key=lambda name: (0 if "fp16" in name.lower() else 1, name.lower()))
        # Empty is an explicit Auto choice and keeps pre-R38/native workflows
        # valid when their old non-serialized DOM widget occupied this position.
        model_options = [""] + upres_models
        samplers = list(comfy.samplers.SAMPLER_NAMES)
        schedulers = list(comfy.samplers.SCHEDULER_NAMES)
        preferred_sampler = "sa_solver" if "sa_solver" in samplers else ("euler" if "euler" in samplers else samplers[0])
        preferred_scheduler = "simple" if "simple" in schedulers else schedulers[0]
        upres_specs = {
            "h3_upres_model_name": (model_options, {"default": upres_models[0] if upres_models else "", "tooltip": "Choose an installed H3 3D latent upscaler. Auto uses an installed FP16 checkpoint first; no model is downloaded."}),
            "h3_upres_precision": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
            "h3_upres_device": (["cuda", "cpu"], {"default": "cuda"}),
            "h3_upres_keep_models_resident": ("BOOLEAN", {"default": False}),
            "h3_upres_steps": ("INT", {"default": 1, "min": 1, "max": 20, "step": 1}),
            "h3_upres_denoise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
            "h3_upres_sampler": (samplers, {"default": preferred_sampler}),
            "h3_upres_scheduler": (schedulers, {"default": preferred_scheduler}),
            "h3_upres_temporal_chunk": ("INT", {"default": 85, "min": 17, "max": 1700, "step": 17}),
            "h3_upres_temporal_overlap": ("INT", {"default": 17, "min": 0, "max": 850, "step": 17}),
            "h3_upres_anchor_strength": ("FLOAT", {"default": 0.999, "min": 0.0, "max": 1.0, "step": 0.001}),
            "h3_upres_tile_width": ("INT", {"default": 864, "min": 32, "max": 4096, "step": 32}),
            "h3_upres_tile_height": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
            "h3_upres_overlap_width": ("INT", {"default": 128, "min": 0, "max": 2048, "step": 32}),
            "h3_upres_overlap_height": ("INT", {"default": 128, "min": 0, "max": 2048, "step": 32}),
            "h3_upres_fade_width": ("INT", {"default": 32, "min": 0, "max": 2048, "step": 32}),
            "h3_upres_fade_height": ("INT", {"default": 32, "min": 0, "max": 2048, "step": 32}),
            "h3_upres_min_tile_size": ("INT", {"default": 256, "min": 0, "max": 4096, "step": 32}),
            "h3_upres_overlap_mode": (["earlier", "later"], {"default": "earlier"}),
            "h3_upres_overlap_blend": (["linear", "smoothstep", "overwrite", "midpoint"], {"default": "linear"}),
            "h3_upres_rtx_enabled": ("BOOLEAN", {"default": False}),
            "h3_upres_rtx_quality": (["ULTRA", "HIGH", "MEDIUM", "LOW"], {"default": "ULTRA"}),
            "h3_upres_pixel_groups": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
            "h3_upres_window_frames": ("INT", {"default": 136, "min": 34, "max": 510, "step": 1}),
            "h3_upres_window_overlap": ("INT", {"default": 22, "min": 0, "max": 170, "step": 1}),
            "h3_upres_pixel_method": (["rtx_vsr", "lanczos-ish bicubic", "bilinear", "nearest-exact"], {"default": "rtx_vsr"}),
        }
        for name in _H3_LATENT_UPRES_SETTINGS_NODE_FIELDS:
            value_type, source_options = copy.deepcopy(upres_specs[name])
            options = dict(source_options) if isinstance(source_options, dict) else {}
            options["display_name"] = f"07 · H3 DELIVERY UPRES · {name.replace('h3_upres_', '').replace('_', ' ')}"
            required[name] = (value_type, options)
        for name in _H3_SECONDARY_LORA_SETTINGS_NODE_FIELDS:
            value_type, source_options = copy.deepcopy(planner_inputs[name])
            options = dict(source_options) if isinstance(source_options, dict) else {}
            options["display_name"] = f"09 · CREATIVE / PROJECTION H3 LORA · {name.replace('secondary_lora_', '').replace('_', ' ')}"
            required[name] = (value_type, options)
        # Append-only: existing serialized Settings widget indexes stay valid.
        required["motion_context_window_frames"] = (
            "INT",
            {
                "default": H3_MAX_TRAINED_FRAMES,
                "min": 56,
                "max": H3_MAX_TRAINED_FRAMES,
                "step": 17,
                "display_name": "10 · MOTION CONTEXT · native H3 window frames",
                "tooltip": (
                    "Maximum native H3 sample window including the carried AV tail. "
                    "362 restores the proven R37/R41/R42 contract. Smaller values are explicit memory trade-offs."
                ),
            },
        )
        # Append-only R39 exact stack.  These widgets exist only on the
        # external Settings node, after every historical slot, so old workflow
        # arrays and the Shotboard's internal widget order cannot shift.
        required["h3_exact_profile"] = (
            [
                "rtx_xx60_8_12gb_124",
                "rtx_xx70_12_16gb_209",
                "rtx_xx80_16_24gb_294",
                "rtx_xx90_24gb_362",
                # Legacy labels stay valid for already saved R39 workflows.
                "rtx3060_12gb_124",
                "rtx3060_12gb_209",
                "custom",
            ],
            {
                "default": "rtx_xx60_8_12gb_124",
                "display_name": "11 · H3 EXACT · preset label (boxes remain truth)",
                "tooltip": (
                    "Editable hardware-class baseline: xx60 124f/5.17s, xx70 209f/8.71s, "
                    "xx80 294f/12.25s, xx90 362f/15.08s. It never overrides the visible "
                    "window, memory, ClipProj or sampling boxes."
                ),
            },
        )
        required["h3_exact_chunk_rows"] = (
            "INT",
            {
                "default": 2048,
                "min": 256,
                "max": 65536,
                "step": 256,
                "display_name": "11 · H3 EXACT · activation chunk rows",
                "tooltip": "2048 is the conservative 8–12 GB value. Larger values can be faster but use more activation memory.",
            },
        )
        required["h3_exact_precision_mode"] = (
            ["Preserve native", "Auto", "BF16", "Force quant"],
            {
                "default": "Preserve native",
                "display_name": "11 · H3 EXACT · precision",
                "tooltip": "Preserve native keeps INT8/W4A8 checkpoints in their released precision without an implicit conversion.",
            },
        )
        required["h3_exact_qkv_streaming"] = (
            ["Auto", "Forced", "Off"],
            {
                "default": "Auto",
                "display_name": "11 · H3 EXACT · QKV streaming",
                "tooltip": "Auto preserves the current dense attention backend and adds bounded Q/K/V carriers only where compatible.",
            },
        )
        required["h3_exact_attention_memory"] = (
            ["Standard", "Lower VRAM (slower)"],
            {
                "default": "Standard",
                "display_name": "11 · H3 EXACT · attention memory",
                "tooltip": "Lower VRAM performs extra exact attention work. It is a safety fallback, not an approximate cache.",
            },
        )
        required["h3_clipproj_profile"] = (
            ["4b_v3.1", "8b_v3.1", "off"],
            {
                "default": "4b_v3.1",
                "display_name": "11 · H3 EXACT · ClipProj encoder",
                "tooltip": (
                    "4B v3.1 is the default lower-memory conditioning encoder. 8B is larger and "
                    "heavier. Off uses the connected workflow fallback CLIP. This choice does not "
                    "replace the MiniMax H3 denoiser model."
                ),
            },
        )
        required["h3_clipproj_load_mode"] = (
            ["dynamic", "streaming"],
            {
                "default": "dynamic",
                "display_name": "11 · H3 EXACT · ClipProj load mode",
                "tooltip": "Dynamic uses ComfyUI-managed offload. Streaming lowers the peak further at a speed cost.",
            },
        )
        r40_specs = {
            "h3_r40_seed_scout_enabled": (
                "BOOLEAN",
                {
                    "default": False,
                    "display_name": "12 · SHOT SCOUT · enable candidate scout",
                    "tooltip": "Candidate-scout workflows only. Samples low-resolution candidates before one selected take enters delivery; ordinary generation workflows ignore this field.",
                },
            ),
            "h3_r40_candidate_count": (
                "INT",
                {
                    "default": 3, "min": 1, "max": 4, "step": 1,
                    "display_name": "12 · SHOT SCOUT · candidate count",
                    "tooltip": "1 keeps normal cost; 2-4 create independent cacheable seed candidates. Use 3 for hero-shot scouting, not for every automatic LongVid chunk.",
                },
            ),
            "h3_r40_seed_stride": (
                "INT",
                {
                    "default": 1000003, "min": 1, "max": 0xFFFFFFFFFFFFFFFF, "step": 1,
                    "display_name": "12 · SHOT SCOUT · candidate seed stride",
                    "tooltip": "Candidate N uses base seed + N × stride. 1,000,003 provides widely separated deterministic candidates without a hidden prompt or model override.",
                },
            ),
            "h3_r40_preview_max_frames": (
                "INT",
                {
                    "default": 49, "min": 1, "max": 209, "step": 1,
                    "display_name": "12 · SHOT SCOUT · preview frames",
                    "tooltip": "Limits each candidate preview batch only; it never shortens or changes the generated AV latent.",
                },
            ),
            "h3_r40_sparse_enabled": (
                "BOOLEAN",
                {
                    "default": False,
                    "display_name": "12 · SHOT SCOUT · Stage-1 sparse attention",
                    "tooltip": "Optional current H3SparseAttention. Faster/lower VRAM can change motion, detail or prompt adherence; Off is the quality-safe default.",
                },
            ),
            "h3_r40_sparse_video_budget": (
                "FLOAT",
                {
                    "default": 0.30, "min": 0.05, "max": 1.0, "step": 0.05,
                    "display_name": "12 · SHOT SCOUT · sparse video budget",
                    "tooltip": "Fraction of video KV attention retained. 1.0 is dense-equivalent routing; 0.30 is faster but is not lossless.",
                },
            ),
            "h3_r40_sparse_denser_edges": (
                "BOOLEAN",
                {
                    "default": True,
                    "display_name": "12 · SHOT SCOUT · denser early/late steps",
                    "tooltip": "Adds attention budget to the first and last sampling steps to protect layout, prompt adherence and final detail.",
                },
            ),
        }
        for name in _H3_R40_SCOUT_SETTINGS_NODE_FIELDS:
            required[name] = copy.deepcopy(r40_specs[name])
        pdd_specs = {
            "pdd_lora_name": (
                copy.deepcopy(planner_inputs["pdd_lora_name"]),
                "13 · PDD NATIVE · converted acceleration LoRA",
                "Select a native Kijai *_Acc-8Step*_comfy LoRA from models/loras and match FL2VA/Ref2VA to the loaded trunk. Legacy aptech pdd_acc files require their companion loader and are rejected here.",
            ),
            "pdd_strength": (
                copy.deepcopy(planner_inputs["pdd_strength"]),
                "13 · PDD NATIVE · strength",
                "Keep 1.0. Native shape-changing PDD head banks require full trained strength; any different visible Queue-truth value fails clearly instead of being silently replaced.",
            ),
        }
        for name in _H3_PDD_SETTINGS_NODE_FIELDS:
            source_spec, display_name, tooltip = pdd_specs[name]
            value_type = source_spec[0]
            source_options = source_spec[1] if len(source_spec) > 1 else {}
            options = dict(source_options) if isinstance(source_options, dict) else {}
            options["display_name"] = display_name
            options["tooltip"] = tooltip
            required[name] = (value_type, options)
        controlnet_labels = {
            "h3_controlnet_enabled": ("14 · H3 FUN CONTROLNET · enable", "OFF preserves the standard generation path exactly. ON requires a preprocessed control-video CineLinX module and an installed H3 Fun ControlNet."),
            "h3_controlnet_name": ("14 · H3 FUN CONTROLNET · model patch", "Select the MiniMax H3 Fun Union checkpoint from models/model_patches. Existing IAMCCS installs in models/controlnet remain compatible."),
            "h3_controlnet_kind": ("14 · H3 FUN CONTROLNET · preprocessor kind", "Declare the already-preprocessed input: DWPose, depth, Canny, HED, MLSD or inpaint. This does not run a hidden preprocessor."),
            "h3_controlnet_strength": ("14 · H3 FUN CONTROLNET · strength", "1.0 is the reference pose-control baseline. Lower values release structure; higher values can over-constrain identity and texture."),
            "h3_controlnet_start_percent": ("14 · H3 FUN CONTROLNET · start percent", "Sampling interval start. 0.0 applies control from the first denoise step."),
            "h3_controlnet_end_percent": ("14 · H3 FUN CONTROLNET · end percent", "Sampling interval end. 1.0 applies control throughout; earlier release can preserve more natural detail."),
            "h3_controlnet_frame_scope": ("14 · H3 FUN CONTROLNET · frame scope", "Timeline segment slices the full source by each Shotboard chunk start. Repeat each chunk restarts from source frame zero."),
            "h3_controlnet_end_policy": ("14 · H3 FUN CONTROLNET · short-source policy", "Strict match hard-fails before sampling if the source cannot cover the chunk. Hold last repeats the final control frame."),
        }
        for name in _H3_FUN_CONTROLNET_SETTINGS_NODE_FIELDS:
            value_type, source_options = copy.deepcopy(planner_inputs[name])
            options = dict(source_options) if isinstance(source_options, dict) else {}
            display_name, tooltip = controlnet_labels[name]
            options["display_name"] = display_name
            options["tooltip"] = tooltip
            required[name] = (value_type, options)
        fused_labels = {
            "fused_turbo_model_name": (
                "15 · FUSED FAST H3 · complete diffusion model",
                "Select the installed MATLOWAI/Kijai fused MiniMax H3 INT8 ConvRot model from diffusion_models. This is a full model, not a LoRA, and is restricted to T2VA.",
            ),
            "fused_turbo_sigma_preset": (
                "15 · FUSED FAST H3 · manual sigma profile",
                "4, 6 or 8 exact manual-sigma steps. The Fast Preview button sets Euler, 12/3 shifts, denoise 1 and turns other acceleration LoRAs off.",
            ),
        }
        for name in _H3_FUSED_TURBO_SETTINGS_NODE_FIELDS:
            value_type, source_options = copy.deepcopy(planner_inputs[name])
            options = dict(source_options) if isinstance(source_options, dict) else {}
            options["display_name"], options["tooltip"] = fused_labels[name]
            required[name] = (value_type, options)
        required["longvid_terminal_endpoint_mode"] = (
            ["hard_image", "latent_free_closure", "pianosequenza_linear", "pianosequenza_drift", "pianosequenza_native", "pianosequenza_phase", "pianosequenza_frozen", "latent_free", "pianosequenza_2stage", "pianosequenza_hd"],
            {
                "default": "hard_image",
                "display_name": "LONGVID ENDPOINT STRATEGY",
                "tooltip": (
                    "HARD IMAGE = legacy exact final AddGuide. LATENT FREE CLOSURE = soft sampled-latent closure. "
                    "PIANOSEQUENZA LINEAR = upstream-parity direct latent tail with static linear temporal release. "
                    "PIANOSEQUENZA DRIFT = upstream-parity frozen prefix plus sigma-matched dynamic release. "
                    "PIANOSEQUENZA NATIVE = upstream-parity native latent-tail keyframe on a fresh video target. "
                    "PIANOSEQUENZA PHASE = upstream-parity phase-aligned direct latent step guides. "
                    "PIANOSEQUENZA FROZEN = upstream-parity exact frozen tail as target prefix. "
                    "PIANOSEQUENZA 2 STAGE = legacy serialized alias for the separate Multi-Stage Spatial toggle. "
                    "PIANOSEQUENZA HD = self-contained two-stage 0.5x→1.0x progressive solve: every continuation chunk carries the previous native editorial tail, applies sigma-matched DRIFT on the protected prefix, solves LOW, performs the learned H3 latent lift, then completes the SAME sigma schedule at HIGH. The HD engine owns its two-stage contract; the separate Multi-Stage Spatial toggle is ignored while HD is selected. "
                    "Existing Pianosequenza modes remain unchanged; IAMCCS AudioCon remains authoritative."
                ),
            },
        )
        required["longvid_pianosequenza_2stage_enabled"] = (
            "BOOLEAN",
            {
                "default": False,
                "display_name": "LONGVID PIANOSEQUENZA · MULTI-STAGE SPATIAL",
                "tooltip": (
                    "OFF is authoritative one-stage generation. ON enables the IAMCCS progressive spatial path and reveals one Stage Profile dropdown for 2-stage/3-stage and safe/full behaviour. Legacy endpoint value pianosequenza_2stage is migrated to DRIFT but cannot override an explicit OFF toggle."
                ),
            },
        )
        required["longvid_pianosequenza_stage_count"] = (
            ["2_stage", "3_stage"],
            {
                "default": "2_stage",
                "display_name": "LONGVID PIANOSEQUENZA · spatial stage count",
                "tooltip": (
                    "2_STAGE = classic low→high progressive path. 3_STAGE = low→mid→high progressive spatial solve."
                ),
            },
        )
        required["longvid_pianosequenza_split_mode"] = (
            ["auto", "ratio_75_25", "ratio_80_20", "ratio_67_33", "manual"],
            {
                "default": "auto",
                "display_name": "LONGVID PIANOSEQUENZA · step split mode",
                "tooltip": (
                    "AUTO dynamically allocates LOW/MID/HIGH denoising steps from the total schedule. Manual uses the explicit stage step fields below."
                ),
            },
        )
        required["longvid_pianosequenza_auto_profile"] = (
            ["balanced", "low_authority", "high_refine", "fast_safe", "pdd_safe", "toetao_safe"],
            {
                "default": "balanced",
                "display_name": "LONGVID PIANOSEQUENZA · auto split profile",
                "tooltip": (
                    "BALANCED ≈ 75/25 total distribution. LOW_AUTHORITY keeps more steps in LOW. HIGH_REFINE gives more to later stages. FAST_SAFE is conservative on high-res. PDD_SAFE and TOETAO_SAFE are tuned for compact step budgets."
                ),
            },
        )
        required["longvid_pianosequenza_manual_stage1_steps"] = (
            "INT",
            {
                "default": 4, "min": 0, "max": 64,
                "display_name": "LONGVID PIANOSEQUENZA · manual stage-1 steps",
                "tooltip": "Manual split only. Stage 1 = LOW-resolution denoising steps.",
            },
        )
        required["longvid_pianosequenza_manual_stage2_steps"] = (
            "INT",
            {
                "default": 2, "min": 0, "max": 64,
                "display_name": "LONGVID PIANOSEQUENZA · manual stage-2 steps",
                "tooltip": "Manual split only. In 2-stage this is HIGH. In 3-stage this is MID.",
            },
        )
        required["longvid_pianosequenza_manual_stage3_steps"] = (
            "INT",
            {
                "default": 1, "min": 0, "max": 64,
                "display_name": "LONGVID PIANOSEQUENZA · manual stage-3 steps",
                "tooltip": "Manual split only. Used only when spatial stage count is 3_STAGE (final HIGH stage).",
            },
        )
        required["upscale_link_to_native"] = (
            "BOOLEAN",
            {
                "default": False,
                "display_name": "NATIVE · link multi-stage LOW/HIGH resolution",
                "tooltip": (
                    "Pianosequenza multi-stage only. ON makes the selected legal pair authoritative: "
                    "the first stage starts at LOW and the same LongVid sample finishes at HIGH. "
                    "Default pair is 640x384 → 1280x768. It does not enable post-delivery upscale."
                ),
            },
        )
        required["upscale_link_factor"] = (
            [*H3_LINKED_STAGE_PAIRS, "2x", "3x", "4x"],
            {
                "default": "640x384 -> 1280x768",
                "display_name": "NATIVE · multi-stage legal resolution pair",
                "tooltip": (
                    "Linked LOW → HIGH generation pair. 640x384 → 1280x768 is the default. "
                    "Legacy 2x/3x/4x saved values are accepted and normalized to the default pair."
                ),
            },
        )
        required["longvid_pianosequenza_stage_profile"] = (
            ["2_stage_full", "2_stage_safe_delivery", "3_stage_safe_mid", "3_stage_full"],
            {
                "default": "2_stage_full",
                "display_name": "LONGVID PIANOSEQUENZA · STAGE PROFILE",
                "tooltip": (
                    "2 STAGE FULL = LOW H3 → learned lift → HIGH H3 refine. "
                    "2 STAGE SAFE DELIVERY = LOW H3 through the full sigma schedule → learned lift to HIGH, no high-resolution H3 forward. "
                    "3 STAGE SAFE MID = LOW H3 → MID H3 → learned lift to HIGH, no final HIGH H3 forward. "
                    "3 STAGE FULL = LOW H3 → MID H3 → HIGH H3."
                ),
            },
        )
        # Append-only v2 guide-window switch. Keeping it after every historical
        # required widget prevents positional workflow migration regressions.
        required["longvid_guide_window_policy"] = (
            ["legacy_auto", "standard_positioned", "adaptive_latent_tail"],
            {
                "default": "legacy_auto",
                "display_name": "LONGVID GUIDES · WINDOW POLICY",
                "tooltip": (
                    "LEGACY AUTO preserves existing saves: the old latent-tail continuity selection enables Adaptive windows. "
                    "STANDARD POSITIONED uses ordinary H3 technical windows with positioned guides and no hidden latent-prefix carry (362f is the normal macro recipe). "
                    "ADAPTIVE LATENT TAIL enables the narrow high-resolution 209/124-style windows with the configured latent tail."
                ),
            },
        )

        # Append only: serialized Settings/Settings PRO widget indices remain stable.
        required["h3_pixel_tiled_method"] = (["cpu_lanczos", "model_tiled"], {
            "default": "cpu_lanczos", "display_name": "PIXEL SAFE · METHOD",
        })
        required["h3_pixel_tiled_model_name"] = ([""] + folder_paths.get_filename_list("upscale_models"), {
            "default": "", "display_name": "PIXEL SAFE · LOCAL UPSCALE MODEL",
        })
        required["h3_pixel_tiled_tile_size"] = ("INT", {
            "default": 512, "min": 128, "max": 2048, "step": 64, "display_name": "PIXEL SAFE · TILE SIZE",
        })
        required["h3_pixel_tiled_overlap"] = ("INT", {
            "default": 64, "min": 0, "max": 512, "step": 16, "display_name": "PIXEL SAFE · OVERLAP",
        })
        required["h3_continuation_checkpoint"] = ("STRING", {
            "default": "", "display_name": "CONTINUATION · SAVED CHECKPOINT",
        })
        required["h3_continuation_context_frames"] = (["5", "22", "39"], {
            "default": "22", "display_name": "CONTINUATION · AV CONTEXT FRAMES",
        })
        required["h3_continuation_handover_mode"] = (["terminal", "auto", "manual"], {
            "default": "terminal", "display_name": "CONTINUATION · HANDOVER",
            "tooltip": (
                "TERMINAL = continue from the actual final AV latent boundary (recommended). "
                "AUTO = use saved freeze/lock analysis. MANUAL = deliberately ignore N final source frames."
            ),
        })
        required["h3_continuation_manual_tail_frames"] = ("INT", {
            "default": 0, "min": 0, "max": 3400, "step": 1,
            "display_name": "CONTINUATION · MANUAL TAIL",
        })
        required["h3_refmod_enabled"] = ("BOOLEAN", {
            "default": False, "display_name": "REFMOD · AUTOMATIC INJECTION",
            "tooltip": "Off preserves the exact former H3 conditioning. On injects one saved provider RefMod into every selected H3 chunk before sampling.",
        })
        required["h3_refmod_name"] = ("STRING", {
            "default": "", "display_name": "REFMOD · SAVED NAME",
            "tooltip": "Relative name under models/refmods, without .safetensors. Select from the PRO library or type the provider name.",
        })
        required["h3_refmod_strength"] = ("FLOAT", {
            "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
            "display_name": "REFMOD · SOURCE STRENGTH",
        })
        required["h3_refmod_retention"] = ("FLOAT", {
            "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
            "display_name": "REFMOD · MASTER RETENTION",
        })
        required["h3_refmod_max_tokens"] = ("INT", {
            "default": 0, "min": 0, "max": 1048576, "step": 1,
            "display_name": "REFMOD · MAX REFERENCE TOKENS (0 = OFF)",
        })
        # Append only after the original Continuation/RefMod schema. These
        # switches must never shift values in workflows saved before R42/R43.
        required["h3_continuation_enabled"] = ("BOOLEAN", {
            "default": False, "display_name": "CONTINUATION · START FROM SAVED AV",
            "tooltip": "Opt-in. Only the first queued Shotboard chunk starts from the selected external AV checkpoint; later chunks keep their own selected mode.",
        })
        required["h3_continuation_save_enabled"] = ("BOOLEAN", {
            "default": False, "display_name": "CONTINUATION · SAVE TERMINAL AV",
            "tooltip": "Opt-in export contract for a terminal sampled AV latent. It does not activate loading.",
        })
        # User preference for new configurations. Existing workflow widget values
        # remain authoritative; no migration rewrites a saved sampling recipe.
        from .iamccs_h3_advisor import recipes
        import nodes as comfy_nodes
        required["turbo_lora_name"][1]["iamccs_h3_recipes"] = recipes()
        required["acceleration"][1]["iamccs_turbo_fusion_assets"] = turbo_fusion_assets(
            required["turbo_lora_name"][0], folder_paths.get_full_path,
        )
        required["acceleration"][1]["iamccs_anyflow2_assets"] = anyflow2_assets(
            required["turbo_lora_name"][0], folder_paths.get_full_path, comfy_nodes.NODE_CLASS_MAPPINGS,
        )
        required["turbo_lora_name"][1]["iamccs_sla_available"] = "H3SLAAttention" in comfy_nodes.NODE_CLASS_MAPPINGS
        extended_av_optional = {}
        for name in _H3_EXTENDED_AV_SETTINGS_NODE_FIELDS:
            source_spec = copy.deepcopy(planner_inputs[name])
            value_type = source_spec[0]
            source_options = source_spec[1] if len(source_spec) > 1 else {}
            options = dict(source_options) if isinstance(source_options, dict) else {}
            _extended_labels = {
                "extended_av_profile": "EXTENSION · PROFILE / VRAM",
                "extended_av_pin_mode": "EXTENSION · RAW AV PIN MODE",
                "extended_av_mask_profile": "EXTENSION · VIDEO HOLD PROFILE",
                "extended_av_custom_window_frames": "EXTENSION · CUSTOM WINDOW FRAMES",
                "extended_av_custom_overlap_frames": "EXTENSION · CUSTOM PRESERVED OVERLAP",
                "extended_av_handover_mode": "EXTENSION · SAME-TIME HANDOVER",
                "extended_av_level_lock_mode": "EXTENSION · LEVEL LOCK (RESERVED)",
                "extended_av_joint_refine_mode": "EXTENSION · JOINT REFINE (RESERVED)",
                "extended_av_joint_window_frames": "EXTENSION · JOINT WINDOW (RESERVED)",
                "extended_av_joint_window_overlap": "EXTENSION · JOINT OVERLAP (RESERVED)",
            }
            options["display_name"] = _extended_labels.get(name, f"EXTENSION · {name.replace('extended_av_', '').replace('_', ' ')}")
            extended_av_optional[name] = (value_type, options)

        return {"required": _h3_ui_contract_annotate(required), "optional": _h3_ui_contract_annotate({
            **face_swap_schema(),
            "h3_sla_sparsity": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 0.95, "step": 0.05,
                "tooltip": "SLA attention only: fraction of key blocks skipped. LightX2V Turbo SLA training recipe uses 0.85."}),
            "h3_sla_dense_last_steps": ("INT", {"default": 0, "min": 0, "max": 20,
                "tooltip": "SLA attention only: optional final dense steps for an explicit quality comparison."}),
            "h3_advisor_state": ("STRING", {"default": "{}", "multiline": False,
                "tooltip": "Per-mode local advisor state. Proposals apply only after acceptance."}),
            "seed_policy": (["fixed_per_generation", "random_per_generation", "fixed_per_chunk", "random_per_chunk"], {"default": "fixed_per_generation", "tooltip": "Fixed/random per generation: one seed for all chunks. Fixed per chunk: base + index × stride. Random per chunk: independent seeds derived from the randomized queue seed. Random policies choose a new base when you press Queue in Settings Pro; API clients must supply their base seed."}),
            "h3_editor_enabled": ("BOOLEAN", {"default": False,
                "display_name": "OUTPUT · VIDEO EDITOR",
                "tooltip": "OFF by default: all technical chunks are still joined into the normal final master and exported directly. ON requests the optional Shotboard Video Editor branch after master assembly."}),
            "keyframe_joint_latent_new": ("BOOLEAN", {"default": True, "tooltip": "Keyframe Joint only: experimental B1 MASKED+EXACT windows with positioned destination guides. No LatentGoAhead dependency. OFF preserves the legacy single-sample path."}),
            # R42 continuation fix fields are appended after every historical
            # required+optional widget so pre-patch workflow arrays keep their
            # exact positional meaning.
            "h3_continuation_visual_handover": ([
                "auto_safe", "latent_only", "shotboard_destination"
            ], {
                "default": "auto_safe",
                "display_name": "CONTINUATION · VISUAL HANDOVER",
                "tooltip": (
                    "AUTO SAFE: if Shotboard first/last are the same still, use it only as a Qwen identity reference and let saved AV own the temporal opening; a distinct last image remains a future destination. "
                    "LATENT ONLY: saved AV + prompt only. SHOTBOARD DESTINATION: legacy behavior, explicitly force the board endpoint."
                ),
            }),
            "h3_continuation_run_and_gun_enabled": ("BOOLEAN", {
                "default": True,
                "display_name": "CONTINUATION · RUN & GUN MASTER",
                "tooltip": (
                    "When continuing from a checkpoint with IAMCCS chain metadata, also build one cumulative A+B(+C...) master from the original segment files. Individual segment files stay available for the Video Editor."
                ),
            }),
            "h3_continuation_run_and_gun_join": (["soft_av", "direct"], {
                "default": "soft_av",
                "display_name": "CONTINUATION · RUN & GUN JOIN",
                "tooltip": (
                    "SOFT AV (recommended) uses the incoming generation's hidden, time-corresponding AV context to soften the outgoing boundary without changing latent continuation or programme duration. DIRECT preserves the exact hard join."
                ),
            }),
            "h3_continuation_soft_video_frames": ("INT", {
                "default": 4, "min": 0, "max": 16, "step": 1,
                "display_name": "CONTINUATION · SOFT VIDEO FRAMES",
                "tooltip": "Recommended: 4. Delivery-only context-aligned blend; 0 disables video blending.",
            }),
            "h3_continuation_soft_video_curve": (["smoothstep", "linear"], {
                "default": "smoothstep",
                "display_name": "CONTINUATION · SOFT VIDEO CURVE",
                "tooltip": "SMOOTHSTEP is the recommended short dissolve. LINEAR is available for a strictly uniform ramp.",
            }),
            "h3_continuation_soft_audio_ms": ("FLOAT", {
                "default": 15.0, "min": 0.0, "max": 100.0, "step": 1.0,
                "display_name": "CONTINUATION · SOFT AUDIO MS",
                "tooltip": "Recommended: 15 ms equal-power de-click against the matching hidden audio context. Keep it short for dialogue and lipsync.",
            }),
            # Append only: source-video audio is the safe/default identity-swap
            # contract. Native H3 audio must be an explicit user choice.
            "h3_faceswap_generate_new_audio": ("BOOLEAN", {
                "default": False,
                "display_name": "FACE SWAP · GENERATE NEW AUDIO",
                "tooltip": (
                    "OFF (recommended): use source_video audio as Ref2VA lip timing and preserve that exact audio in the output. "
                    "ON: ignore source audio for conditioning/output and generate a new native H3 audio stream."
                ),
            }),
            # Append-only: do not shift the persisted Settings PRO widget map.
            "h3_controlnet_use_video_audio": ("BOOLEAN", {
                "default": False,
                "display_name": "H3 FUN CONTROLNET · USE VIDEO AUDIO",
                "tooltip": (
                    "With CUSTOM AUDIO DRIVE: ON uses the source control video's audio. "
                    "OFF uses the Shotboard AudioBoard. If the video has no audio, "
                    "AudioBoard remains the fallback. Native Generated ignores both routes."
                ),
            }),
            # Append-only: keep older Settings / Settings PRO widget positions.
            "h3_controlnet_dwpose_torch_gpu": ("BOOLEAN", {
                "default": False,
                "display_name": "H3 FUN CONTROLNET · DWPOSE TORCH GPU",
                "tooltip": (
                    "ON: when Cine H3 Fun Control Input preprocesses source_video as DWPose, "
                    "use TorchScript YOLOX + DWPose on the ComfyUI CUDA device. "
                    "OFF: preserve the existing ControlNet Aux automatic route. "
                    "Already-preprocessed control_video bypasses this selection."
                ),
            }),
            "h3_controlnet_preprocess_resolution": (["node_default", "412", "512", "640", "768", "1024", "1280"], {
                "default": "node_default",
                "display_name": "H3 FUN CONTROLNET · PREPROCESS RESOLUTION",
                "tooltip": (
                    "Choose the ControlNet Aux preprocessing resolution for source_video. "
                    "NODE DEFAULT preserves the Cine H3 Fun Control Input widget for older workflows. "
                    "Already-preprocessed control_video bypasses this choice."
                ),
            }),
            # Append-only: keep older Settings / Settings PRO widget positions.
            "h3_auto_extend_mode": (["off", "motion_context_auto_chain"], {
                "default": "off",
                "display_name": "EXTENSION · LEGACY AUTO EXTEND > 15s",
                "tooltip": (
                    "When a non-LongVid H3 shot exceeds one native 17k+5 window, automatically compile it to a motion-context auto-chain so the action can continue past 15 seconds without manually switching mode."
                ),
            }),
            "h3_auto_extend_continue_audio": ("BOOLEAN", {
                "default": True,
                "display_name": "EXTENSION · LEGACY AUTO EXTEND AUDIO",
                "tooltip": (
                    "AUTO EXTEND only. ON keeps audio continuity through the motion-context chain. OFF continues visually while leaving audio on the standard route."
                ),
            }),
            "h3_fast_latent_temporal_chunk": (["AUTO", "32", "24", "16"], {
                "default": "AUTO",
                "display_name": "07 · H3 DELIVERY UPRES · FAST LATENT 3D CHUNK",
                "tooltip": (
                    "FAST LATENT 2-PASS learned 3D upscaler temporal chunk only. This does NOT control the H3 Stage-2 refine sampler."
                ),
            }),
            "h3_fast_latent_stage2_window": (["AUTO", "39", "56", "73", "107", "FULL"], {
                "default": "AUTO",
                "display_name": "07 · H3 DELIVERY UPRES · FAST LATENT STAGE2 WINDOW",
                "tooltip": (
                    "Stage-2 window. CPU-safe mode: AUTO uses the existing GPU-aware policy; FULL samples all frames at once. Native mode: AUTO starts at 107 frames; manual values and FULL are upper limits, reduced on the H3 grid to fit estimated device memory. Canvas, FPS and duration are unchanged."
                ),
            }),
            "h3_fast_latent_stage2_overlap": (["AUTO", "5", "22"], {
                "default": "AUTO",
                "display_name": "07 · H3 DELIVERY UPRES · FAST LATENT STAGE2 OVERLAP",
                "tooltip": (
                    "Overlap between Stage-2 temporal refine windows. AUTO uses 22 frames for continuity when possible; 5 reduces repeated work."
                ),
            }),
            # Phase 3 contract fix: Extended AV is genuinely append-only after
            # every historical required + optional Settings widget.
            **extended_av_optional,
            # Phase B append-only audio seam controls.  Keeping them after all
            # historical fields preserves saved Settings widget positions.
            "extended_av_soft_audio_handover_ms": ("FLOAT", {
                "default": EXTEND_SOFT_AUDIO_DEFAULT_MS, "min": 5.0, "max": 60.0, "step": 1.0,
                "display_name": "EXTEND AUDIO · SOFT AV HANDOVER MS",
                "tooltip": "Audio only. Length of the hidden-child equal-power handover at EXTEND joins. 15 ms is the proven baseline. Video is never changed.",
            }),
            "extended_av_boundary_polish_ms": ("FLOAT", {
                "default": EXTEND_BOUNDARY_POLISH_DEFAULT_MS, "min": 0.0, "max": 12.0, "step": 0.5,
                "display_name": "EXTEND AUDIO · BOUNDARY POLISH MS",
                "tooltip": "Audio only. Duration-preserving endpoint correction after the hidden Soft-AV handover. 0 disables it; 2-5 ms is the recommended tuning range.",
            }),
            "extended_av_boundary_polish_strength": ("FLOAT", {
                "default": EXTEND_BOUNDARY_POLISH_DEFAULT_STRENGTH, "min": 0.0, "max": 1.0, "step": 0.05,
                "display_name": "EXTEND AUDIO · BOUNDARY POLISH STRENGTH",
                "tooltip": "Audio only. 1.0 exactly matches the first visible child sample to the preceding handover endpoint, then the correction decays to zero. Does not alter video or duration.",
            }),
            "h3_fast_latent_stage2_guides": (["soft", "masked"], {
                "default": "soft", "display_name": "FAST H3 STAGE-2 GUIDES",
                "tooltip": "Soft preserves target-resolution guide conditioning in refinement windows. Masked additionally pins image guides to their containing video latent token; audio is unchanged. Fast Latent 2-Pass only.",
            }),
            # Append-only R42 still-image branch.  These values are consumed by
            # the SatoDive image branch and never alter the video sampler.
            "h3_reference_image_source": ([
                "auto_prompter_then_direct", "prompter_ref2v", "direct_reference"
            ], {
                "default": "auto_prompter_then_direct",
                "display_name": "H3 IMAGE · REFERENCE SOURCE",
                "tooltip": (
                    "AUTO first uses an image attached to IAMCCS Prompter, then the direct image socket. "
                    "PROMPTER REF2V requires an attached visual that is injected with the prompt. "
                    "DIRECT REFERENCE uses the dedicated Load Image socket."
                ),
            }),
            "h3_reference_image_preset": (["single_image", "character_sheet"], {
                "default": "single_image",
                "display_name": "H3 IMAGE · OUTPUT PRESET",
                "tooltip": "Single production still or one identity-consistent character sheet canvas.",
            }),
            "h3_reference_image_detail_enabled": ("BOOLEAN", {
                "default": False,
                "display_name": "H3 IMAGE · OPTIONAL SKIN / MICRO DETAIL",
                "tooltip": "OFF is the native Sato output. ON applies the selected detail model and returns to the exact native canvas.",
            }),
            "h3_reference_image_detail_model": (["None"] + folder_paths.get_filename_list("upscale_models"), {
                "default": (
                    "1x-ITF-SkinDiffDetail-Lite-v1.pth"
                    if "1x-ITF-SkinDiffDetail-Lite-v1.pth" in folder_paths.get_filename_list("upscale_models")
                    else "None"
                ),
                "display_name": "H3 IMAGE · DETAIL MODEL",
                "tooltip": "Optional local upscale/detail model. No model is downloaded and None keeps the branch unchanged.",
            }),
            "h3_reference_image_detail_strength": ("FLOAT", {
                "default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05,
                "display_name": "H3 IMAGE · DETAIL STRENGTH",
                "tooltip": "Blend of the same-size micro-detail pass. Lower values preserve the native image more strongly.",
            }),
            # R44 append-only FaceRefine policy. These are shown by Settings PRO
            # inside FACE REFINE but remain at the very end of the optional
            # widget schema so every pre-R44 positional value stays stable.
            "face_detailer_mode": (["auto_from_profile", "single", "multi_face"], {
                "default": "auto_from_profile",
                "display_name": "FACE REFINE · SUBJECT MODE",
                "tooltip": (
                    "AUTO FROM PROFILE keeps legacy behavior: profile MULTI FACE selects sequential multi-subject refinement, every other profile selects one subject. "
                    "SINGLE always refines one tracked subject. MULTI FACE refines up to the configured number of distinct tracked subjects sequentially, so VRAM peak remains close to one face pass."
                ),
            }),
            "face_detailer_max_faces": ("INT", {
                "default": 4, "min": 1, "max": 8, "step": 1,
                "display_name": "FACE REFINE · MULTI FACE MAX SUBJECTS",
                "tooltip": "Upper bound only. If the shot contains fewer distinct faces, only the detected subjects are refined; a one-face shot performs one pass.",
            }),
            "face_detailer_min_coverage": ("FLOAT", {
                "default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · MIN TRACK COVERAGE",
                "tooltip": "Multi Face only. Skip incidental tracks detected in less than this fraction of the source frames. 0.10 is a conservative crowd default.",
            }),
            "face_detailer_canvas_width": ("INT", {
                "default": 512, "min": 256, "max": 1536, "step": 32,
                "display_name": "FACE REFINE · CANVAS WIDTH",
                "tooltip": "Crop render width for the face pass. Larger canvases can recover more detail but increase VRAM and time.",
            }),
            "face_detailer_canvas_height": ("INT", {
                "default": 512, "min": 256, "max": 1536, "step": 32,
                "display_name": "FACE REFINE · CANVAS HEIGHT",
                "tooltip": "Crop render height for the face pass. Keep width and height equal unless you have a deliberate reason not to.",
            }),
            "face_detailer_crop_factor": ("FLOAT", {
                "default": 2.50, "min": 1.0, "max": 6.0, "step": 0.05,
                "display_name": "FACE REFINE · CROP FACTOR",
                "tooltip": "How much context around the face is included. Lower values make the face larger inside the crop; higher values preserve more head/background context.",
            }),
            "face_detailer_confidence": ("FLOAT", {
                "default": 0.35, "min": 0.01, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · DETECTION CONFIDENCE",
                "tooltip": "Lower values catch smaller or softer faces; higher values are stricter and can reduce false positives.",
            }),
            "face_detailer_steps": ("INT", {
                "default": 4, "min": 1, "max": 100,
                "display_name": "FACE REFINE · STEPS",
                "tooltip": "Sampling steps for each face-refine crop. Higher values can improve detail at the cost of time.",
            }),
            "face_detailer_denoise": ("FLOAT", {
                "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · DENOISE",
                "tooltip": "How freely the face pass may rebuild the crop. Higher values increase detail and change; lower values preserve the native take more strongly.",
            }),
            "face_detailer_window_frames": ("INT", {
                "default": 73, "min": 34, "max": 510,
                "display_name": "FACE REFINE · WINDOW FRAMES",
                "tooltip": "Temporal chunk size for the face pass. Larger windows can improve coherence but raise memory and time.",
            }),
            "face_detailer_window_overlap": ("INT", {
                "default": 22, "min": 0, "max": 170,
                "display_name": "FACE REFINE · WINDOW OVERLAP",
                "tooltip": "Temporal overlap between face chunks. Must stay smaller than the window size.",
            }),
            "face_detailer_strength_small_face": ("FLOAT", {
                "default": 1.00, "min": 0.0, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · SMALL FACE MULTIPLIER",
                "tooltip": "Relative denoise multiplier for smaller detected faces. Keep near 1.0 when distant faces need help.",
            }),
            "face_detailer_strength_large_face": ("FLOAT", {
                "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · LARGE FACE MULTIPLIER",
                "tooltip": "Relative denoise multiplier for larger detected faces. Lower values preserve identity more strongly on close faces.",
            }),
            "face_detailer_blend": ("FLOAT", {
                "default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01,
                "display_name": "FACE REFINE · BLEND",
                "tooltip": "How much of the refined face is pasted back. Higher values reveal more generated detail; lower values keep more of the native pixels.",
            }),
            "face_detailer_paste_region": (["face_only", "crop"], {
                "default": "face_only",
                "display_name": "FACE REFINE · PASTE REGION",
                "tooltip": "FACE ONLY pastes only the refined face area. CROP pastes the full refined crop back to the frame.",
            }),
            "face_detailer_feather": ("INT", {
                "default": 6, "min": 0, "max": 128, "step": 1,
                "display_name": "FACE REFINE · FEATHER",
                "tooltip": "Blend softness around the pasted region. Slight feathering helps avoid visible seams.",
            }),
            # Append-only R46: the public Long Keyframe engine selector MUST stay
            # behind every historical Settings PRO widget for saved workflow IDs.
            "longvid_continuous_engine": (
                ["pianosequenza_1_native_tail", "extended_av_continuous", "pianosequenza_evolving", "pianosequenza_2_drift", "pianosequenza_3_phase"],
                {"default": "pianosequenza_1_native_tail",
                 "display_name": "LONG KEYFRAME · CONTINUITY ENGINE",
                 "tooltip": "Native TimelineDirector with selectable 22/39/56 incoming-owned overlap; Extended AV uses its own masked pin/trim backend and VRAM preset; Evolving uses timed Shotboard prompt beats on native AV tail; DRIFT/PHASE experimental terminal variants. Native Delivery is recommended for validation."},
            ),
            # Append-only image-engine profile. The value is consumed by the
            # R42 prompt bridge and Sato node; video settings are untouched.
            "h3_reference_image_vram_profile": ([
                "under_8gb", "up_to_12gb_safe", "up_to_12gb_quality",
                "up_to_24gb", "over_24gb_native_4k", "custom",
            ], {
                "default": "up_to_12gb_safe",
                "display_name": "H3 IMAGE · NATIVE VRAM PROFILE",
                "tooltip": "Native sampling cap before delivery resize: <8GB 0.55MP; 8-12GB safe 1.05MP; 12GB quality 1.50MP (test for OOM); up to 24GB 4MP; over 24GB 8.5MP (native 4K). CUSTOM uses the cap on SatoDive. Actual capacity also depends on model quantization and reference count.",
            }),
            "h3_veda_enabled": ("BOOLEAN", {"default": False, "display_name": "SPEED · VEDA ATTENTION", "tooltip": "Experimental on RTX 30: kernel self-test required. Applied after LoRAs and compatible memory patches; does not change sampling steps."}),
            "h3_veda_predictor": (["auto", "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors", "minimax_h3_r2va_veda_preview_fp8.safetensors"], {"default": "auto", "display_name": "SPEED · VEDA PREDICTOR"}),
            "h3_veda_verbose": ("BOOLEAN", {"default": False, "display_name": "SPEED · VEDA TIMING LOG"}),
            **character_swap_schema(),
            "h3_upres_seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff,
                "display_name": "H3 DETAIL · REFINE SEED",
                "tooltip": "Fixed Stage-2 seed plus segment stride. -1 preserves the legacy seed/offset or SwapChar refine seed. H3 Detail preset selects 777."}),
            **vfx_edit_schema(),
            "h3_attention_backend": (["from_acceleration", "auto_3060", "h3_sage", "h3_exact", "sol_low_vram", "native"], {
                "default": "from_acceleration", "display_name": "ATTENTION & MEMORY · BACKEND",
                "tooltip": "Independent of sampling steps and Turbo LoRA. From acceleration preserves existing workflows. FastH3, SLA, Fused and Progressive manage their own attention. Sol and SLA/Fused cannot be combined with VEDA.",
            }),
            "h3_multishot_boundary_mode": (["joint", "isolated_shots"], {
                "default": "joint", "display_name": "MULTI-SHOT · CAMERA CUTS",
                "tooltip": "JOINT preserves native multi-shot sampling. ISOLATED SHOTS samples/decodes each camera separately and discards a 17-frame tail handle before exact cuts. Uses the local shot prompt when present. Custom Audio remains one master; native audio is independent per shot. More sampling executions.",
            }),
            "h3_omni_enabled": ("BOOLEAN", {"default": False,
                "display_name": "REF2VA · FASTH3 OMNI 8 STEP",
                "tooltip": "Full reference-conditioned checkpoint, not a LoRA. Select the Omni loader. Native PDD32, Euler/simple, 8 steps, shifts 12/3. Other modes keep their own model route."}),
            **continuity_guard_schema(),
            "secondary_lora_continuation_only": ("BOOLEAN", {
                "default": False, "display_name": "Second LoRA: from segment 2",
                "tooltip": "Apply the second LoRA only from segment 2 onward. A saved-AV checkpoint resume already counts as continuation. OFF preserves all-segment behavior. This controls temporal segments, not upscale passes.",
            }),
            **open_h3_refine_schema(),
            **pika_schema(folder_paths.get_filename_list("loras")),
            "extended_av_window_policy": (["max_native", "profile"], {
                "default": "max_native", "display_name": "CONTINUOUS / EVOLVING · segment length",
                "tooltip": "I2V/T2V long takes: max_native fills every technical run up to the shared AV limit (345 frames), preserving context and the hidden tail. Requires more memory than short-window presets. profile restores the selected profile/custom window. Other generation modes are unchanged.",
            }),
            "h3_fast_latent_stage2_native_windows": ("BOOLEAN", {
                "default": False, "display_name": "Native Stage-2 Windows · Experimental",
                "tooltip": "H3 2-Pass Upres only. OFF preserves IAMCCS CPU accumulation. ON uses ComfyUI native windows and device accumulation, adapting window length to available memory. Full-clip buffers are budgeted too; an unsafe estimate stops before sampling. No automatic fallback or canvas change. Memory estimates cannot guarantee against OOM; speed and visual quality require comparison.",
            }),
            **video_decoder_schema(),
            **plate_refine_schema(),
            **final_finish_schema,
            **graytracking_schema(),
            # **h3_move.schema(),  # MOVE disabled
        })}

    RETURN_TYPES = (SUPERNODE_LINX_TYPE,)
    RETURN_NAMES = ("cine_linx",)
    FUNCTION = "export"
    CATEGORY = f"{CATEGORY}/Settings"

    def export(self, **kwargs):
        # MOVE-specific validation is archived with its schema.
        # validate_settings(kwargs, task=h3_move.native_task(kwargs) if kwargs.get("task_mode")==h3_move.MODE else None)
        validate_settings(kwargs)
        settings = {
            str(name): copy.deepcopy(value)
            for name, value in kwargs.items()
            if name not in _H3_SETTINGS_NODE_EXCLUDED_FIELDS
            and name not in _H3_SETTINGS_CINELINX_OMITTED_FIELDS
            and name not in _H3_SETTINGS_SHOTBOARD_AUTHORITY_FIELDS
        }
        settings_payload = {
            "schema": _H3_SETTINGS_LINX_SCHEMA,
            "schema_version": 1,
            "settings": settings,
        }
        report = f"MiniMax H3 Settings CineLinX | {len(settings)} named settings"
        cine_linx = build_stage_linx_payload(
            None,
            stage_name="MiniMax H3 Settings",
            stage_kind="minimax_h3_settings",
            payload={"iamccs_minimax_h3_settings": settings_payload},
            report=report,
            outputs={"iamccs_minimax_h3_settings": settings_payload},
            resources={
                "iamccs_minimax_h3_settings": settings_payload,
                "cine_payload": {"iamccs_minimax_h3_settings": settings_payload},
            },
            policies={
                "minimax_h3_settings_source": "IAMCCS_ShotboardH3Settings",
                "minimax_h3_settings_priority": "external_cine_linx_over_local_snapshot",
            },
            downstream_stages=("MiniMax H3 Shotboard",),
        )
        cine_linx["mode"] = "minimax_h3_settings"
        return (cine_linx,)


class IAMCCS_LongVidV1(IAMCCS_ShotboardH3Settings):
    """Focused controls for the positioned-guides branch; Shotboard owns media and audio."""

    FIELDS = (
        "width", "height", "seed", "seed_policy", "seed_stride",
        "acceleration", "steps", "sampler_name", "scheduler", "denoise",
        "shift_video", "shift_audio", "turbo_mode", "turbo_lora_name", "turbo_strength",
        "pdd_lora_name", "pdd_strength", "text_encoder_device",
        "h3_sla_sparsity", "h3_sla_dense_last_steps",
        "h3_clipproj_profile", "h3_clipproj_load_mode", "performance_profile",
        "h3_exact_profile", "h3_exact_chunk_rows", "h3_exact_precision_mode",
        "h3_exact_qkv_streaming", "h3_exact_attention_memory", "vram_clean_before_decode",
        "motion_context_window_frames", "flf_continuity_mode", "flf_continuity_tail_frames",
        "flf_continuity_audio", "longvid_guide_window_policy", "longvid_terminal_endpoint_mode",
        "longvid_pianosequenza_2stage_enabled", "longvid_pianosequenza_stage_profile",
        "upscale_link_to_native", "upscale_link_factor",
    )

    @classmethod
    def INPUT_TYPES(cls):
        schema = IAMCCS_ShotboardH3Settings.INPUT_TYPES()
        specs = {**schema["required"], **schema.get("optional", {})}
        required = {name: copy.deepcopy(specs[name]) for name in cls.FIELDS if name in specs}
        required["seed"][1]["control_after_generate"] = True
        required["seed_policy"] = (["fixed_per_generation", "fixed_per_chunk"],
                                   {"default": "fixed_per_generation", "tooltip": "Use the seed's control-after-generate widget to randomize the next generation."})
        required["flf_continuity_mode"] = (["stable_keyframes", "longvid_latent_tail_experimental"],
                                           copy.deepcopy(required["flf_continuity_mode"][1]))
        required["acceleration"] = ([choice for choice in required["acceleration"][0]
                                     if choice != "matlowai_fused_turbo_manual_sigma"],
                                    copy.deepcopy(required["acceleration"][1]))
        defaults = {"width": 640, "height": 384, "steps": 16, "shift_video": 12.0,
                    "shift_audio": 3.0, "acceleration": "native", "sampler_name": "euler",
                    "motion_context_window_frames": 362, "longvid_guide_window_policy": "standard_positioned",
                    "longvid_pianosequenza_2stage_enabled": False}
        for name, value in defaults.items():
            if name in required:
                required[name][1]["default"] = value
        return {"required": required}

    def export(self, **kwargs):
        settings = {name: value for name, value in kwargs.items() if name in self.FIELDS}
        settings.update(task_mode="longvid_guides", upscale_enabled=False, upscale_mode="off", rife_mode="off",
                        face_detailer_enabled=False, h3_controlnet_enabled=False,
                        keyframe_joint_latent_new=False, secondary_lora_enabled=False)
        return super().export(**settings)


class IAMCCS_ShotboardH3SettingsPro(IAMCCS_ShotboardH3Settings):
    """The standard H3 Settings contract presented through the PRO UI.

    INPUT_TYPES and export deliberately delegate to the proven Settings node.
    The two nodes therefore stay identical by field name, type, option list,
    validation and CineLinX payload.  The JavaScript layer may group, mute or
    hide compatibility controls, but it never creates a second backend truth.
    """

    @classmethod
    def INPUT_TYPES(cls):
        # Keep a distinct node class only so the frontend can mount the PRO
        # layout.  The backend schema itself is a byte-for-byte deep copy of
        # the standard node, including append-only compatibility fields.
        return copy.deepcopy(super().INPUT_TYPES())

    def export(self, **kwargs):
        return super().export(**kwargs)


NODE_CLASS_MAPPINGS = {
    "IAMCCS_LongVid-v1": IAMCCS_LongVidV1,
    "IAMCCS_MiniMaxH3GGUFLoader": IAMCCS_MiniMaxH3GGUFLoader,
    "IAMCCS_MiniMaxH3ShotPlanner": IAMCCS_MiniMaxH3ShotPlanner,
    "IAMCCS_ShotboardH3Settings": IAMCCS_ShotboardH3Settings,
    "IAMCCS_ShotboardH3SettingsPro": IAMCCS_ShotboardH3SettingsPro,
    "IAMCCS_MiniMaxH3PromptRelayMap": IAMCCS_MiniMaxH3PromptRelayMap,
    "IAMCCS_MiniMaxH3LumosPrompt": IAMCCS_MiniMaxH3LumosPrompt,
    "IAMCCS_MiniMaxH3PlanFrames": IAMCCS_MiniMaxH3PlanFrames,
    "IAMCCS_MiniMaxH3Backend": IAMCCS_MiniMaxH3Backend,
    "IAMCCS_MiniMaxH3RenderBackend": IAMCCS_MiniMaxH3RenderBackend,
    "IAMCCS_MiniMaxH3BridgeLoad": IAMCCS_MiniMaxH3BridgeLoad,
    "IAMCCS_MiniMaxH3NativeCheckpointSave": IAMCCS_MiniMaxH3NativeCheckpointSave,
    "IAMCCS_MiniMaxH3NativeMasterLoad": IAMCCS_MiniMaxH3NativeMasterLoad,
    "IAMCCS_MiniMaxH3FinalMasterSave": IAMCCS_MiniMaxH3FinalMasterSave,
    "IAMCCS_MiniMaxH3SegmentQueueLoop": IAMCCS_MiniMaxH3SegmentQueueLoop,
    "IAMCCS_MiniMaxH3AudioConcat": IAMCCS_MiniMaxH3AudioConcat,
    "IAMCCS_MiniMaxH3AudioPolicy": IAMCCS_MiniMaxH3AudioPolicy,
    "IAMCCS_MiniMaxH3UpscaleRouter": IAMCCS_MiniMaxH3UpscaleRouter,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "IAMCCS_LongVid-v1": "IAMCCS_LongVid-v1 · Positioned Guides",
    "IAMCCS_MiniMaxH3GGUFLoader": "MiniMax H3 GGUF Loader + Spectrum",
    "IAMCCS_MiniMaxH3ShotPlanner": "MiniMax H3 Shotboard",
    "IAMCCS_ShotboardH3Settings": "MiniMax H3 Shotboard Settings → CineLinX",
    "IAMCCS_ShotboardH3SettingsPro": "IAMCCS H3 Settings PRO → CineLinX",
    "IAMCCS_MiniMaxH3PromptRelayMap": "MiniMax H3 Prompt Map",
    "IAMCCS_MiniMaxH3LumosPrompt": "MiniMax H3 Lumos Prompt Enhancer",
    "IAMCCS_MiniMaxH3PlanFrames": "MiniMax H3 Plan Frames",
    "IAMCCS_MiniMaxH3Backend": "MiniMax H3 Shotboard Backend",
    "IAMCCS_MiniMaxH3RenderBackend": "MiniMax H3 Render Backend (Sampler + AV Decode)",
    "IAMCCS_MiniMaxH3BridgeLoad": "MiniMax H3 Last-Frame Bridge",
    "IAMCCS_MiniMaxH3NativeCheckpointSave": "MiniMax H3 Native Checkpoint Save",
    "IAMCCS_MiniMaxH3NativeMasterLoad": "MiniMax H3 Native Master -> One-Film Upscale",
    "IAMCCS_MiniMaxH3FinalMasterSave": "MiniMax H3 Final Master Save",
    "IAMCCS_MiniMaxH3SegmentQueueLoop": "MiniMax H3 Segment Queue + Concat",
    "IAMCCS_MiniMaxH3AudioConcat": "MiniMax H3 Audio Chunk Concat",
    "IAMCCS_MiniMaxH3AudioPolicy": "MiniMax H3 Audio Policy",
    "IAMCCS_MiniMaxH3UpscaleRouter": "MiniMax H3 Optional Upscale Router",
}


# The V2 execution backend remains in its own GPL module.  Keeping registration
# here lets the existing isolated MiniMax package expose it without touching any
# V3/V4 Shotboard module or JavaScript registration.
from .iamccs_minimax_h3_atomic_backend import (
    NODE_CLASS_MAPPINGS as _ATOMIC_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _ATOMIC_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_continuity import (
    NODE_CLASS_MAPPINGS as _CONTINUITY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CONTINUITY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_cine_info import (
    NODE_CLASS_MAPPINGS as _CINE_INFO_H3_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CINE_INFO_H3_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_audio_drive import (
    NODE_CLASS_MAPPINGS as _AUDIO_DRIVE_R21_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _AUDIO_DRIVE_R21_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_audio_timeline import (
    NODE_CLASS_MAPPINGS as _AUDIO_TIMELINE_R21_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _AUDIO_TIMELINE_R21_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_cine_h3_bus import (
    NODE_CLASS_MAPPINGS as _CINE_H3_AUDIO_BUS_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CINE_H3_AUDIO_BUS_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_v2v_backend import (
    NODE_CLASS_MAPPINGS as _V2V_R22_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _V2V_R22_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_face_detailer import (
    NODE_CLASS_MAPPINGS as _FACE_DETAILER_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _FACE_DETAILER_NODE_DISPLAY_NAME_MAPPINGS,
)

from .iamccs_minimax_h3_motion_context_variant import (
    NODE_CLASS_MAPPINGS as _MOTION_CONTEXT_VARIANT_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _MOTION_CONTEXT_VARIANT_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_latent_upres_variant import (
    NODE_CLASS_MAPPINGS as _LATENT_UPRES_VARIANT_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _LATENT_UPRES_VARIANT_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_fast_latent_2pass import (
    NODE_CLASS_MAPPINGS as _FAST_LATENT_2PASS_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _FAST_LATENT_2PASS_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_universal_delivery import (
    NODE_CLASS_MAPPINGS as _UNIVERSAL_DELIVERY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _UNIVERSAL_DELIVERY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_ltx_tiled import (
    NODE_CLASS_MAPPINGS as _LTX_TILED_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _LTX_TILED_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_exact import (
    NODE_CLASS_MAPPINGS as _H3_EXACT_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _H3_EXACT_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_seed_scout_variant import (
    NODE_CLASS_MAPPINGS as _R40_SEED_SCOUT_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _R40_SEED_SCOUT_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_pixel_refine_r40 import (
    NODE_CLASS_MAPPINGS as _R40_PIXEL_REFINE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _R40_PIXEL_REFINE_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_editor_delivery import (
    NODE_CLASS_MAPPINGS as _H3_EDITOR_DELIVERY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _H3_EDITOR_DELIVERY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_progressive_spatial import (
    NODE_CLASS_MAPPINGS as _H3_PROGRESSIVE_SPATIAL_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _H3_PROGRESSIVE_SPATIAL_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_masked_loop_guided import (
    NODE_CLASS_MAPPINGS as _MASKED_LOOP_GUIDED_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _MASKED_LOOP_GUIDED_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_longervid import (
    NODE_CLASS_MAPPINGS as _LONGERVID_DIRECT_AV_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _LONGERVID_DIRECT_AV_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_asset_library import (
    NODE_CLASS_MAPPINGS as _H3_ASSET_LIBRARY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _H3_ASSET_LIBRARY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_continuous_router import (
    NODE_CLASS_MAPPINGS as _CONTINUOUS_ROUTER_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CONTINUOUS_ROUTER_NODE_DISPLAY_NAME_MAPPINGS,
)
from .iamccs_minimax_h3_viggle_bridge import (
    NODE_CLASS_MAPPINGS as _VIGGLE_BRIDGE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _VIGGLE_BRIDGE_NODE_DISPLAY_NAME_MAPPINGS,
)

from .iamccs_h3_vfx_edit import NODE_CLASS_MAPPINGS as _VFX_CLASSES, NODE_DISPLAY_NAME_MAPPINGS as _VFX_NAMES
NODE_CLASS_MAPPINGS.update(_VFX_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS.update(_VFX_NAMES)
NODE_CLASS_MAPPINGS.update(_ATOMIC_NODE_CLASS_MAPPINGS)
from .iamccs_minimax_h3_latent_go_ahead import NODE_CLASS_MAPPINGS as _LGA_CLASSES, NODE_DISPLAY_NAME_MAPPINGS as _LGA_NAMES
NODE_CLASS_MAPPINGS.update(_LGA_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS.update(_LGA_NAMES)
NODE_DISPLAY_NAME_MAPPINGS.update(_ATOMIC_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_CONTINUITY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_CONTINUITY_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_CINE_INFO_H3_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_CINE_INFO_H3_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_AUDIO_DRIVE_R21_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_AUDIO_DRIVE_R21_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_AUDIO_TIMELINE_R21_NODE_CLASS_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_FACE_DETAILER_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_AUDIO_TIMELINE_R21_NODE_DISPLAY_NAME_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_FACE_DETAILER_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_CINE_H3_AUDIO_BUS_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_CINE_H3_AUDIO_BUS_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_V2V_R22_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_V2V_R22_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_MOTION_CONTEXT_VARIANT_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_MOTION_CONTEXT_VARIANT_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_LATENT_UPRES_VARIANT_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_LATENT_UPRES_VARIANT_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_FAST_LATENT_2PASS_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_FAST_LATENT_2PASS_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_UNIVERSAL_DELIVERY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_UNIVERSAL_DELIVERY_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_LTX_TILED_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_LTX_TILED_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_H3_EXACT_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_H3_EXACT_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_R40_SEED_SCOUT_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_R40_SEED_SCOUT_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_R40_PIXEL_REFINE_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_R40_PIXEL_REFINE_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_H3_EDITOR_DELIVERY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_H3_EDITOR_DELIVERY_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_H3_PROGRESSIVE_SPATIAL_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_H3_PROGRESSIVE_SPATIAL_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_MASKED_LOOP_GUIDED_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_MASKED_LOOP_GUIDED_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_LONGERVID_DIRECT_AV_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_LONGERVID_DIRECT_AV_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_H3_ASSET_LIBRARY_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_H3_ASSET_LIBRARY_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_CONTINUOUS_ROUTER_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_CONTINUOUS_ROUTER_NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(_VIGGLE_BRIDGE_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_VIGGLE_BRIDGE_NODE_DISPLAY_NAME_MAPPINGS)

from .iamccs_minimax_h3_pixel_refine_variant import (
    NODE_CLASS_MAPPINGS as _PIXEL_REFINE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _PIXEL_REFINE_NODE_DISPLAY_NAME_MAPPINGS,
)
NODE_CLASS_MAPPINGS.update(_PIXEL_REFINE_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_PIXEL_REFINE_NODE_DISPLAY_NAME_MAPPINGS)

from .iamccs_h3_swap_video import (
    NODE_CLASS_MAPPINGS as _SWAP_VIDEO_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _SWAP_VIDEO_NODE_DISPLAY_NAME_MAPPINGS,
)
NODE_CLASS_MAPPINGS.update(_SWAP_VIDEO_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_SWAP_VIDEO_NODE_DISPLAY_NAME_MAPPINGS)
