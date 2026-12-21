# SPDX-FileCopyrightText: 2026 Carmine Cristallo Scalzi (IAMCCS)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Atomic MiniMax H3 execution backend for IAMCCS Shotboard.

This module is intentionally separate from every IAMCCS V3/V4 backend.  It
consumes the MiniMax Shotboard plan and makes task, model, conditioning,
acceleration and delivery routing agree for each chunk.
"""

from __future__ import annotations
# from . import iamccs_h3_move as h3_move  # MOVE disabled

from .iamccs_h3_pika_flex import active as pika_active, apply_adapter as apply_pika_adapter, SIGMAS as PIKA_SIGMAS, IAMCCS_MiniMaxH3PikaFlexLazyRouter
from .iamccs_h3_multitracks import IAMCCS_H3MultitrackAudioRouter

import functools
import hashlib
from .iamccs_h3_seed_policy import chunk_seed
from .iamccs_h3_veda import apply_veda
from .iamccs_h3_video_decoder import select_video_decoder
from . import iamccs_h3_omni as omni
import gc
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import comfy.utils
from comfy.nested_tensor import NestedTensor
import folder_paths
from .iamccs_h3_advisor import ANYFLOW2_NAME, ANYFLOW2_PROFILE, TURBO_FUSION_STEPS, describe_asset, validate_speed_asset


SHOTPLAN_TYPE = "IAMCCS_MINIMAX_H3_SHOTPLAN"
SUPERNODE_LINX_TYPE = "IAMCCS_SUPERNODE_LINX"
CATEGORY = "IAMCCS/MiniMax H3/Atomic Backend"
H3_FPS = 24
LOG = logging.getLogger("IAMCCS.MiniMaxH3.AtomicBackend")


def _debug_sha256_file(path_value: Any) -> str:
    """Return a stable source-file fingerprint for LongVid guide diagnostics."""
    try:
        path = Path(str(path_value or "")).expanduser()
        if not path.is_file():
            return "missing"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def _debug_image_fingerprint(image: Any) -> str:
    """Fingerprint the actual pixel tensor handed to MiniMaxH3AddGuide."""
    try:
        if not torch.is_tensor(image):
            return "not-tensor"
        normalized = (
            torch.nan_to_num(image.detach().float(), nan=0.0, posinf=1.0, neginf=0.0)
            .mul(255.0).round().clamp(0, 255).to(torch.uint8).cpu().contiguous()
        )
        digest = hashlib.sha256(normalized.numpy().tobytes()).hexdigest()
        return f"{digest}|shape={tuple(int(v) for v in image.shape)}"
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def _context_owned_fl2va_prompt(prompt: str) -> str:
    """Drop the stale opening-anchor instruction when AV context owns frame zero."""
    opening = "Picture 1 defines the complete opening frame at 0.00 seconds. "
    final = "Picture 2 defines the complete final frame"
    text = str(prompt or "")
    if text.startswith(opening):
        text = text[len(opening):]
    return text.replace(final, "The supplied final keyframe defines the complete final frame", 1)


def _is_true_4k_delivery(width: Any, height: Any) -> bool:
    try:
        target_width = max(0, int(width))
        target_height = max(0, int(height))
    except (TypeError, ValueError, OverflowError):
        return False
    return max(target_width, target_height) >= 3840 and min(target_width, target_height) >= 1600


def _ceil_multiple(value: float, multiple: int = 32) -> int:
    return max(multiple, int(math.ceil(float(value) / multiple) * multiple))


def _resolve_ltx_4k_stage(
    native_width: int,
    native_height: int,
    delivery_width: int,
    delivery_height: int,
    requested: bool,
) -> tuple[bool, int, int, str]:
    """Protect native detail while resolving the optional LTX -> RTX chain.

    The LTX workflow uses a 2x latent upsampler, so its pre-LTX input is half
    of ``stage_target``.  A blind delivery/2 rule therefore downsampled native
    H3 frames before enhancement.  This resolver guarantees that the implicit
    pre-input is never smaller than the actual native frame in either axis.
    """
    def direct_stage(reason: str) -> tuple[bool, int, int, str]:
        # LTX's latent upsampler is 2x. If delivery is below native*2, render a
        # protected processing intermediate first; DeliveryRouterV2 performs
        # the final exact-size downscale after decoding.
        direct_fraction = max(
            1.0,
            (native_width * 2.0) / max(1, delivery_width),
            (native_height * 2.0) / max(1, delivery_height),
        )
        stage_width = _ceil_multiple(delivery_width * direct_fraction, 32)
        stage_height = _ceil_multiple(delivery_height * direct_fraction, 32)
        stage_width = max(stage_width, _ceil_multiple(native_width * 2, 32))
        stage_height = max(stage_height, _ceil_multiple(native_height * 2, 32))
        protected = stage_width != delivery_width or stage_height != delivery_height
        suffix = (
            f"; protected LTX processing={stage_width}x{stage_height}, exact delivery follows"
            if protected
            else "; direct LTX processing already preserves native pixels"
        )
        return False, stage_width, stage_height, reason + suffix

    if not requested:
        return direct_stage("RTX 4K not requested")
    if not _is_true_4k_delivery(delivery_width, delivery_height):
        return direct_stage("RTX 4K rejected: delivery target is below UHD/DCI class")
    if delivery_width < native_width * 2 or delivery_height < native_height * 2:
        return direct_stage("RTX 4K bypassed: direct protected LTX preserves more native detail")

    stage_fraction = max(
        0.5,
        (native_width * 2.0) / max(1, delivery_width),
        (native_height * 2.0) / max(1, delivery_height),
    )
    if stage_fraction >= 0.999:
        return direct_stage("RTX 4K bypassed: no useful second-stage scale remains")

    stage_width = min(delivery_width, _ceil_multiple(delivery_width * stage_fraction, 32))
    stage_height = min(delivery_height, _ceil_multiple(delivery_height * stage_fraction, 32))
    stage_width = max(stage_width, _ceil_multiple(native_width * 2, 32))
    stage_height = max(stage_height, _ceil_multiple(native_height * 2, 32))
    if stage_width >= delivery_width and stage_height >= delivery_height:
        return direct_stage("RTX 4K bypassed: protected LTX stage already equals delivery")
    return (
        True,
        stage_width,
        stage_height,
        f"protected LTX stage; implicit pre-input >= {native_width}x{native_height}",
    )


def _resize_frames_exact_cpu(images: torch.Tensor, target_width: int, target_height: int):
    """Finish a protected LTX intermediate at the exact delivery canvas."""
    if not torch.is_tensor(images) or images.ndim != 4:
        return images, "exact delivery resize unavailable"
    source_height = int(images.shape[1])
    source_width = int(images.shape[2])
    if source_width == int(target_width) and source_height == int(target_height):
        return images, f"exact delivery already {source_width}x{source_height}"

    source = images.detach().to(device="cpu")
    frame_count = int(source.shape[0])
    channels = int(source.shape[-1])
    output = torch.empty(
        (frame_count, int(target_height), int(target_width), channels),
        dtype=torch.float16,
        device="cpu",
    )
    chunk_size = min(8, frame_count)
    for start in range(0, frame_count, chunk_size):
        end = min(frame_count, start + chunk_size)
        resized = F.interpolate(
            source[start:end].to(dtype=torch.float32).movedim(-1, 1),
            size=(int(target_height), int(target_width)),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).movedim(1, -1).clamp_(0.0, 1.0)
        output[start:end].copy_(resized.to(dtype=torch.float16))
        del resized
    del source
    gc.collect()
    return output, f"protected exact delivery {source_width}x{source_height}->{target_width}x{target_height}"


def _node_class(name: str):
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(
            f"MiniMax H3 backend requires node '{name}'. "
            "Install/enable the corresponding custom-node pack and restart ComfyUI."
        )
    return cls


def _resolve_shotplan(value: Any) -> dict[str, Any]:
    """Unwrap the private H3 plan carried by CineLinX; tolerate legacy plans."""
    if isinstance(value, dict) and value.get("schema") == "iamccs.minimax_h3.shotplan":
        return value
    if not isinstance(value, dict):
        raise ValueError("Invalid IAMCCS MiniMax H3 cine_linx")
    resources = value.get("resources") if isinstance(value.get("resources"), dict) else {}
    outputs = value.get("outputs") if isinstance(value.get("outputs"), dict) else {}
    payload = resources.get("cine_payload") if isinstance(resources.get("cine_payload"), dict) else {}
    for candidate in (
        resources.get("iamccs_minimax_h3_shotplan"),
        resources.get("minimax_h3_shotplan"),
        resources.get("shotplan"),
        outputs.get("shotplan"),
        payload.get("minimax_h3_shotplan"),
        payload.get("shotplan"),
    ):
        if isinstance(candidate, dict) and candidate.get("schema") == "iamccs.minimax_h3.shotplan":
            return candidate
    raise ValueError("CineLinX does not contain an IAMCCS MiniMax H3 shotplan")


def _chunk(cine_linx: dict[str, Any], segment_index: int) -> dict[str, Any]:
    shotplan = _resolve_shotplan(cine_linx)
    chunks = shotplan.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("MiniMax H3 shotplan has no chunks")
    index = int(segment_index)
    if index < 0 or index >= len(chunks):
        raise IndexError(f"segment_index={index} outside 0..{len(chunks) - 1}")
    return chunks[index]


def _audit_lipsync_audio_lock(shotplan: dict[str, Any], latent: Any, chunk_index: int) -> str:
    """Fail before sampling when an explicit LipSync plan lost its audio lock.

    Stock MiniMax H3 preserves exact source audio through the joint nested AV
    latent: video stays generative while the audio denoise mask is all zero.
    AddGuide audio alone is positional conditioning and is not this contract.
    """
    contract = shotplan.get("lipsync") if isinstance(shotplan.get("lipsync"), dict) else {}
    if not bool(contract.get("enabled", False)):
        return "not_requested"
    if str(shotplan.get("audio_mode", "") or "").strip().lower() != "h3_custom_audio_drive":
        raise RuntimeError(
            "MiniMax H3 LipSync contract is active but audio_mode is not h3_custom_audio_drive. "
            "Select 'LongVid Guided + LipSync / SAFE locked AudioBoard' in Shotboard or IAMCCS H3 Settings."
        )
    if not isinstance(latent, dict):
        raise RuntimeError("MiniMax H3 LipSync requires the locked LATENT output from IAMCCS Audio Drive.")
    samples = latent.get("samples")
    noise_mask = latent.get("noise_mask")
    if not bool(getattr(samples, "is_nested", False)) or not bool(getattr(noise_mask, "is_nested", False)):
        raise RuntimeError(
            "MiniMax H3 LipSync audio lock is missing before sampling. Connect IAMCCS Audio Drive's locked LATENT "
            "output to the Generation Backend; AddGuide conditioning alone does not guarantee lip synchronization."
        )
    sample_streams = samples.unbind()
    mask_streams = noise_mask.unbind()
    if len(sample_streams) != 2 or len(mask_streams) != 2:
        raise RuntimeError("MiniMax H3 LipSync expected exactly two nested streams: video + audio.")
    audio_samples = sample_streams[1]
    audio_mask = mask_streams[1]
    if tuple(audio_mask.shape) != tuple(audio_samples.shape):
        raise RuntimeError(
            "MiniMax H3 LipSync audio mask shape does not match its audio latent: "
            f"{tuple(audio_mask.shape)} != {tuple(audio_samples.shape)}"
        )
    unlocked = int(torch.count_nonzero(audio_mask > 0).item())
    total = int(audio_mask.numel())
    if unlocked:
        raise RuntimeError(
            "MiniMax H3 LipSync audio lock is incomplete: "
            f"{unlocked}/{total} audio latent values are still generative. Refusing a false LipSync render."
        )
    report = f"verified_zero_audio_mask:{total}_values"
    LOG.info(
        "MiniMax H3 exact LipSync audio lock verified | chunk=%d/%d | audio_latent=%s | locked=%d/%d",
        int(chunk_index) + 1,
        len(shotplan.get("chunks", [])),
        tuple(audio_samples.shape),
        total,
        total,
    )
    return report


def _task_family(task: str) -> str:
    return "ref2va" if str(task or "").lower().startswith("ref2va") else "fl2va"


def _cine_info_h3(cine_linx: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(cine_linx, dict):
        return {}, {}
    resources = cine_linx.get("resources") if isinstance(cine_linx.get("resources"), dict) else {}
    config = resources.get("iamccs_minimax_h3_cine_info")
    return (config if isinstance(config, dict) else {}), resources


def _h3_control_temporal_window(
    frames: torch.Tensor | None,
    *,
    source_fps: float,
    target_fps: float,
    start_seconds: float,
    target_frames: int,
    frame_scope: str,
    end_policy: str,
    label: str,
    prefix_frames: int = 0,
) -> torch.Tensor | None:
    """Map one source frame batch to the exact current H3 chunk clock."""
    if not torch.is_tensor(frames):
        return None
    if frames.ndim not in {3, 4} or int(frames.shape[0]) < 1:
        raise ValueError(f"H3 Fun Control {label} is not a non-empty frame batch")
    target_frames = max(1, int(target_frames))
    prefix_frames = max(0, min(int(prefix_frames), target_frames - 1))
    body_frames = target_frames - prefix_frames
    source_fps = max(0.001, float(source_fps))
    target_fps = max(0.001, float(target_fps))
    scope = str(frame_scope or "timeline_segment").lower()
    source_start = 0.0 if scope == "repeat_each_chunk" else max(0.0, float(start_seconds)) * source_fps
    positions = source_start + torch.arange(body_frames, dtype=torch.float64) * (source_fps / target_fps)
    indices = torch.floor(positions + 1e-9).to(torch.long)
    source_count = int(frames.shape[0])
    required_last = int(indices[-1]) if indices.numel() else 0
    if required_last >= source_count and str(end_policy or "strict_match").lower() == "strict_match":
        required_seconds = (required_last + 1) / source_fps
        available_seconds = source_count / source_fps
        raise ValueError(
            f"H3 Fun Control {label} is too short for this Shotboard chunk: "
            f"needs source frame {required_last + 1} ({required_seconds:.3f}s), "
            f"has {source_count} frames ({available_seconds:.3f}s). "
            "Use a matching-duration source, timeline_segment/repeat_each_chunk as intended, "
            "or explicitly select hold_last."
        )
    indices.clamp_(0, source_count - 1)
    selected = frames[indices]
    if prefix_frames:
        prefix = selected[:1].expand((prefix_frames, *selected.shape[1:]))
        selected = torch.cat((prefix, selected), dim=0)
    return selected


def _apply_h3_fun_controlnet(
    model,
    *,
    cine_linx: Any,
    shotplan: dict[str, Any],
    chunk: dict[str, Any],
    video_vae,
    target_frames: int,
    prefix_frames: int = 0,
):
    config = shotplan.get("fun_controlnet") if isinstance(shotplan.get("fun_controlnet"), dict) else {}
    if not bool(config.get("enabled", False)):
        return model, "off"

    control_name = str(config.get("control_net_name", "") or "").strip()
    if not control_name:
        raise ValueError("H3 Fun ControlNet is enabled but no control_net model is selected in IAMCCS Settings")
    # Since ComfyUI 02aa7078/d3eaf6ad, MiniMax H3 Fun Union is a
    # MODEL_PATCH, not a legacy CONTROL_NET. Prefer the official folder, while
    # retaining a non-destructive compatibility route for existing IAMCCS
    # installs that already keep the same checkpoint in models/controlnet.
    model_patch_path = folder_paths.get_full_path("model_patches", control_name)
    legacy_control_path = None
    if not model_patch_path:
        legacy_control_path = folder_paths.get_full_path("controlnet", control_name)
        if legacy_control_path:
            folder_paths.add_model_folder_path(
                "model_patches", str(Path(legacy_control_path).parent), is_default=False
            )
            model_patch_path = folder_paths.get_full_path("model_patches", control_name)
    if not model_patch_path:
        raise FileNotFoundError(
            f"H3 Fun ControlNet model patch is not available: {control_name}. "
            "Place the MiniMax H3 Fun Union checkpoint in models/model_patches "
            "(legacy models/controlnet is also accepted by IAMCCS) and refresh/restart ComfyUI."
        )

    _info, resources = _cine_info_h3(cine_linx)
    control_video = resources.get("iamccs_minimax_h3_control_video")
    control_mask = resources.get("iamccs_minimax_h3_control_mask")
    source_video = resources.get("iamccs_minimax_h3_control_source_video")
    media_meta = resources.get("iamccs_minimax_h3_control_video_meta")
    media_meta = media_meta if isinstance(media_meta, dict) else {}
    kind = str(config.get("kind", "pose_dwpose") or "pose_dwpose").lower()
    if not torch.is_tensor(control_video) and kind != "inpaint":
        raise ValueError(
            "H3 Fun ControlNet is enabled but CineLinX has no preprocessed control video. "
            "Connect IAMCCS Cine H3 Fun Control Input after CineH3Input and before the Shotboard."
        )
    if kind == "inpaint" and not torch.is_tensor(control_mask):
        raise ValueError("H3 Fun ControlNet inpaint mode requires a MASK batch from IAMCCS Cine H3 Fun Control Input")

    source_fps = max(0.001, float(media_meta.get("source_fps", H3_FPS) or H3_FPS))
    target_fps = max(1.0, float(shotplan.get("fps", H3_FPS) or H3_FPS))
    start_seconds = float(
        chunk.get("timeline_start_seconds", chunk.get("start_seconds", 0.0)) or 0.0
    )
    window_args = {
        "source_fps": source_fps,
        "target_fps": target_fps,
        "start_seconds": start_seconds,
        "target_frames": int(target_frames),
        "frame_scope": str(config.get("frame_scope", "timeline_segment")),
        "end_policy": str(config.get("end_policy", "strict_match")),
        "prefix_frames": int(prefix_frames),
    }
    control_window = _h3_control_temporal_window(control_video, label="control_video", **window_args)
    mask_window = _h3_control_temporal_window(control_mask, label="mask", **window_args)
    source_window = _h3_control_temporal_window(source_video, label="source_video", **window_args)

    from comfy_extras.nodes_minimax_h3 import MiniMaxH3FunControlNetApply
    from comfy_extras.nodes_model_patch import ModelPatchLoader

    model_patch = ModelPatchLoader().load_model_patch(control_name)[0]
    applied = MiniMaxH3FunControlNetApply.execute(
        model=model,
        model_patch=model_patch,
        vae=video_vae,
        strength=float(config.get("strength", 1.0)),
        start_percent=float(config.get("start_percent", 0.0)),
        end_percent=float(config.get("end_percent", 1.0)),
        control_video=control_window,
        mask=mask_window,
        source_video=source_window,
    )
    patched_model = applied.result[0] if hasattr(applied, "result") else applied[0]
    report = (
        f"{kind}:{control_name} | {int(target_frames)}f @ {target_fps:.3f}fps | "
        f"scope={config.get('frame_scope')} | strength={float(config.get('strength', 1.0)):.3f} | "
        f"steps={float(config.get('start_percent', 0.0)):.3f}-{float(config.get('end_percent', 1.0)):.3f} | "
        f"loader=model_patch{' (legacy folder)' if legacy_control_path else ''}"
    )
    LOG.info("MiniMax H3 Fun ControlNet applied | %s", report)
    return patched_model, report


def _apply_h3_refmod(positive, shotplan: dict[str, Any]):
    """Opt-in provider injection; the unselected path does not touch conditioning."""
    config = shotplan.get("refmod_settings") if isinstance(shotplan.get("refmod_settings"), dict) else {}
    if not config.get("enabled"):
        return positive, "off"
    name = str(config.get("name", "") or "").strip().replace("\\", "/")
    if name.lower().endswith(".safetensors"):
        name = name[:-12]
    if not name or name.startswith("/") or ".." in name.split("/"):
        raise ValueError("H3 RefMod automatic injection requires a valid saved name under models/refmods")
    strength = float(config.get("strength", 1.0))
    retention = float(config.get("retention", 1.0))
    max_tokens = int(config.get("max_tokens", 0))
    if not 0.0 <= strength <= 1.0 or not 0.0 <= retention <= 1.0 or max_tokens < 0:
        raise ValueError("H3 RefMod strength/retention/token budget is outside provider limits")
    import nodes as comfy_nodes
    loader_class = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModsLoader")
    apply_class = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModApply")
    if loader_class is None or apply_class is None:
        raise ValueError("H3 RefMod is enabled but ComfyUI-MiniMaxH3Mod Load/Apply nodes are unavailable")
    mods, _hint = loader_class().load(
        show_info=False, max_total_tokens=max_tokens, mod_1=name, strength_1=strength, copies_1=1,
    )
    if not mods:
        raise ValueError(f"H3 RefMod '{name}' loaded no reference blocks; disable injection or select a valid saved mod")
    applied = apply_class.execute(
        conditioning=positive, mods=mods, retention=retention,
        curve_direction="constant", curve_shape="linear", curve_value=1.0,
        max_total_tokens=max_tokens,
    )
    conditioned = applied.result[0] if hasattr(applied, "result") else applied[0]
    report = f"{name} | source={strength:.2f} | retention={retention:.2f} | blocks={len(mods)}"
    LOG.info("MiniMax H3 RefMod automatically injected | %s", report)
    return conditioned, report


def _effective_task(cine_linx: Any, chunk: dict[str, Any]) -> str:
    move = _resolve_shotplan(cine_linx).get("move", {})
    if move.get("enabled"):
        return move["native_task"]
    if chunk.get("multishot_joint_window", False):
        return "t2va"
    if chunk.get("reference_still"):
        return "ref2va"
    config, _ = _cine_info_h3(cine_linx)
    override = str(config.get("task_override", "from_shotboard") or "from_shotboard").lower()
    if override in {"t2va", "i2va", "fl2va", "ref2va"}:
        return override
    return str(chunk.get("task_mode", "t2va") or "t2va").lower()


def _external_continuation_active(shotplan: dict[str, Any], segment_index: int) -> bool:
    """External saved-AV continuation is an explicit first-chunk-only route."""
    settings = shotplan.get("continuation_settings")
    return bool(
        int(segment_index) == 0
        and isinstance(settings, dict)
        and settings.get("enabled", False)
        and str(settings.get("checkpoint", "") or "").strip()
    )


def _effective_shotplan(cine_linx: Any, shotplan: dict[str, Any]) -> dict[str, Any]:
    config, _ = _cine_info_h3(cine_linx)
    if not config:
        return shotplan
    result = dict(shotplan)
    for key in ("reference_roles", "reference_video_role", "reference_audio_role", "ref_image_size"):
        if key in config:
            result[key] = config[key]
    if isinstance(config.get("reference_resize"), dict):
        resize_override = dict(config["reference_resize"])
        resize_policy = str(resize_override.get("policy", "from_shotboard") or "from_shotboard").lower()
        if resize_policy not in {"from_shotboard", "inherit", "shotboard"}:
            result["reference_resize"] = resize_override
    result["reference_source"] = str(config.get("reference_source", "cine_info_h3_only"))
    if shotplan.get("reference_image", {}).get("enabled"):
        result["reference_video_role"] = "off"
        result["reference_audio_role"] = "off"
    return result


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
    candidate = Path(folder_paths.get_input_directory()) / raw
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"MiniMax H3 reference image not found: {raw}")


def _load_image(value: str) -> torch.Tensor | None:
    path = _resolve_image_path(value)
    if path is None:
        return None
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _resolve_audio_path(value: str) -> Path | None:
    """Resolve an AudioBoard file with the same portable-path rules as images."""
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
    candidate = Path(folder_paths.get_input_directory()) / raw
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"MiniMax H3 timeline audio guide not found: {raw}")


def _load_timeline_audio(value: str) -> dict[str, Any] | None:
    path = _resolve_audio_path(value)
    if path is None:
        return None
    from comfy_extras.nodes_audio import load as load_audio

    waveform, sample_rate = load_audio(str(path))
    if not torch.is_tensor(waveform) or waveform.ndim != 2:
        raise ValueError(f"MiniMax H3 timeline audio guide is not stereo/mono PCM: {path}")
    return {"waveform": waveform.unsqueeze(0), "sample_rate": int(sample_rate)}


def _flf_bridge_path(render_id: str) -> Path | None:
    safe_render_id = str(render_id or "").strip()
    if not safe_render_id:
        return None
    from .iamccs_h3_output_storage import context_file

    return context_file(Path(folder_paths.get_output_directory()) / "minimax_h3_shotboard" / "bridges"
                        / f"last_frame_{safe_render_id}.png")


def _load_flf_bridge(render_id: str) -> torch.Tensor | None:
    path = _flf_bridge_path(render_id)
    if path is None or not path.is_file():
        return None
    # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
    return _load_image(str(path))


def _black(width: int, height: int) -> torch.Tensor:
    return torch.zeros((1, max(1, int(height)), max(1, int(width)), 3), dtype=torch.float32)


def _interpolate_image(image: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    mode = str(method or "area").lower()
    if mode not in {"nearest-exact", "bilinear", "bicubic", "area"}:
        mode = "area"
    nchw = image.movedim(-1, 1)
    kwargs: dict[str, Any] = {"size": (int(height), int(width)), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
        kwargs["antialias"] = True
    return F.interpolate(nchw, **kwargs).movedim(1, -1)


def _resize_reference_image(image, shotplan: dict[str, Any], label: str):
    """Optionally pre-size an IMAGE batch before native H3 conditioning.

    Quality profiles leave this off so ComfyUI performs one Lanczos fit inside
    the native MiniMax conditioner. Explicit Low VRAM policies also cover
    timeline keyframes, bridge frames, REF2VA stills and reference-video
    batches.
    """
    if not torch.is_tensor(image) or image.ndim != 4:
        return image, f"{label}=none"
    settings = shotplan.get("reference_resize")
    if not isinstance(settings, dict):
        settings = {}
    policy = str(settings.get("policy", "off") or "off").lower()
    method = str(settings.get("filter", "area") or "area")
    multiple = max(1, int(settings.get("multiple_of", 32) or 32))
    downscale_only = bool(settings.get("downscale_only", True))
    source_h, source_w = int(image.shape[1]), int(image.shape[2])
    if policy == "off":
        return image, f"{label}={source_w}x{source_h}:off"

    if policy in {"canvas_crop", "canvas_pad"}:
        target_w = max(multiple, int(shotplan.get("width", 960)) // multiple * multiple)
        target_h = max(multiple, int(shotplan.get("height", 544)) // multiple * multiple)
        scale = max(target_w / source_w, target_h / source_h) if policy == "canvas_crop" else min(target_w / source_w, target_h / source_h)
        scaled_w = max(multiple, int(round(source_w * scale)))
        scaled_h = max(multiple, int(round(source_h * scale)))
        resized = _interpolate_image(image, scaled_w, scaled_h, method)
        if policy == "canvas_crop":
            left = max(0, (scaled_w - target_w) // 2)
            top = max(0, (scaled_h - target_h) // 2)
            resized = resized[:, top:top + min(target_h, scaled_h), left:left + min(target_w, scaled_w), :]
            if int(resized.shape[1]) != target_h or int(resized.shape[2]) != target_w:
                resized = _interpolate_image(resized, target_w, target_h, method)
        else:
            if scaled_w != target_w or scaled_h != target_h:
                canvas = torch.zeros(
                    (int(resized.shape[0]), target_h, target_w, int(resized.shape[3])),
                    dtype=resized.dtype,
                    device=resized.device,
                )
                x = max(0, (target_w - scaled_w) // 2)
                y = max(0, (target_h - scaled_h) // 2)
                copy_w, copy_h = min(target_w, scaled_w), min(target_h, scaled_h)
                canvas[:, y:y + copy_h, x:x + copy_w, :] = resized[:, :copy_h, :copy_w, :]
                resized = canvas
        return resized, f"{label}={source_w}x{source_h}->{int(resized.shape[2])}x{int(resized.shape[1])}:{policy}/{method}"

    if policy == "total_pixels":
        target_pixels = max(0.1, float(settings.get("megapixels", 0.5) or 0.5)) * 1_000_000.0
        if downscale_only and source_w * source_h <= target_pixels:
            return image, f"{label}={source_w}x{source_h}:kept"
        scale = math.sqrt(target_pixels / max(1.0, float(source_w * source_h)))
        if downscale_only:
            scale = min(1.0, scale)
        target_w = max(multiple, int(round(source_w * scale / multiple)) * multiple)
        target_h = max(multiple, int(round(source_h * scale / multiple)) * multiple)
        resized = _interpolate_image(image, target_w, target_h, method)
        return resized, f"{label}={source_w}x{source_h}->{target_w}x{target_h}:{float(settings.get('megapixels', 0.5)):.2f}MP/{method}"

    raise ValueError(f"Unknown MiniMax H3 reference resize policy: {policy}")


def _flf_aspect_safe_plan(shotplan: dict[str, Any], task: str) -> dict[str, Any]:
    """Give multi-chunk FLF keyframes an explicit aspect-safe fit.

    ``reference_resize=off`` used to leave later FLF keyframes to the upstream
    conditioner.  That path can stretch a keyframe whose source aspect differs
    from the authored canvas.  Preserve an explicit user crop/pad policy, but
    make the default FLF fit a centered crop so no chunk can be deformed.
    """
    if str(task or "").lower() != "fl2va" or len(shotplan.get("chunks", [])) <= 1:
        return shotplan
    result = dict(shotplan)
    settings = dict(result.get("reference_resize") or {})
    if str(settings.get("policy", "off") or "off").lower() == "off":
        settings.update({"policy": "canvas_crop", "filter": settings.get("filter", "area"), "multiple_of": 32})
        result["reference_resize"] = settings
    return result


def _fit_decoded_frames_to_canvas(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Conform an unexpected decoded FLF canvas without ever stretching it."""
    if not torch.is_tensor(images) or images.ndim != 4:
        return images
    source_h, source_w = int(images.shape[1]), int(images.shape[2])
    target_w, target_h = max(1, int(width)), max(1, int(height))
    if (source_w, source_h) == (target_w, target_h):
        return images
    scale = max(target_w / source_w, target_h / source_h)
    scaled_w, scaled_h = max(1, round(source_w * scale)), max(1, round(source_h * scale))
    resized = _interpolate_image(images, scaled_w, scaled_h, "bicubic")
    left, top = max(0, (scaled_w - target_w) // 2), max(0, (scaled_h - target_h) // 2)
    return resized[:, top:top + target_h, left:left + target_w, :]


def _audio_slice(audio: dict[str, Any] | None, start_seconds: float, duration_seconds: float):
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        return None
    waveform = audio["waveform"]
    if waveform.ndim != 3:
        raise ValueError("MiniMax H3 AUDIO waveform must be [B,C,S]")
    sample_rate = int(audio.get("sample_rate", 32000))
    start = max(0, int(round(float(start_seconds) * sample_rate)))
    count = max(1, int(round(float(duration_seconds) * sample_rate)))
    sliced = waveform[:1, :, start:min(waveform.shape[-1], start + count)]
    if sliced.shape[-1] < count:
        sliced = torch.nn.functional.pad(sliced, (0, count - sliced.shape[-1]))
    return {"waveform": sliced, "sample_rate": sample_rate}


def _unique_plan_image_paths(shotplan: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for path in shotplan.get("reference_image_paths", []):
        clean = str(path or "").strip()
        if clean and clean not in result:
            result.append(clean)
        if len(result) >= 4:
            return result
    for slot in shotplan.get("slots", []):
        if not isinstance(slot, dict):
            continue
        for key in ("image", "explicit_last_image"):
            path = str(slot.get(key) or "").strip()
            if path and path not in result:
                result.append(path)
            if len(result) >= 4:
                return result
    return result


def _reference_roles(shotplan: dict[str, Any]) -> list[str]:
    roles = [str(item or "subject_identity").strip().lower() for item in shotplan.get("reference_roles", [])[:4]]
    defaults = ["subject_identity", "subject_identity", "composition", "style"]
    while len(roles) < 4:
        roles.append(defaults[len(roles)])
    return roles


def _reference_header(items: list[dict[str, str]], prompt: str) -> str:
    """Add a compact routing header only when the user did not author one.

    A prompt already using the official full-reference sections owns its label
    semantics and is never rewritten by the backend.
    """
    lower = str(prompt or "").lower()
    if "subject_definitions:" in lower or not items:
        return str(prompt or "").strip()
    lines = ["Technical reference routing:"]
    for item in items:
        lines.append(f"{item['label']} supplies {item['role'].replace('_', ' ')} only.")
    lines.append("Keep these reference labels and roles stable throughout the target clip.")
    return "\n".join(lines) + "\n\n" + str(prompt or "").strip()


def _select_cpu_text_encoder(clip):
    """Return a real CPU clone of the H3 Qwen encoder, or fail explicitly."""
    from comfy_extras.nodes_multigpu import SelectCLIPDeviceNode

    cpu_clip = SelectCLIPDeviceNode.execute(clip=clip, device="cpu")[0]
    load_device = getattr(getattr(cpu_clip, "patcher", None), "load_device", None)
    if getattr(load_device, "type", str(load_device)) != "cpu":
        raise RuntimeError(
            "MiniMax H3 could not activate CPU Direct for its text encoder. "
            "Update ComfyUI and retry."
        )
    return cpu_clip


def _place_text_encoder(clip, shotplan: dict[str, Any]):
    """Select Qwen3-VL placement requested by the Shotboard.

    gpu_auto keeps the existing GPU-first path and one-time CPU fallback after
    a real CUDA OOM. cpu_direct chooses CPU before Qwen is staged on GPU.
    Old saved values stay accepted without changing widget order.
    """
    requested = str(shotplan.get("text_encoder_device", "gpu_auto") or "gpu_auto").lower()
    mode = {"auto": "gpu_auto", "cpu_safe_12gb": "cpu_direct"}.get(requested, requested)
    if mode not in {"gpu_auto", "cpu_direct"}:
        raise ValueError(f"Unsupported MiniMax H3 text encoder device mode: {requested}")
    if mode == "cpu_direct":
        LOG.info("MiniMax H3 text conditioning selected CPU Direct; skipping GPU-first Qwen allocation")
        return _select_cpu_text_encoder(clip), "cpu_direct(preselected)"
    return clip, "gpu_auto(gpu-first)"


def _text_encoder_dynamic_reserve_mb(clip, shotplan: dict[str, Any] | None = None) -> int:
    """Leave activation headroom when the 32B multimodal encoder uses a small GPU.

    ComfyUI's generic CLIP loader has no MiniMax-H3-specific activation estimate.
    With a 12 GB card it can therefore stage the complete ~9.6 GB Qwen3-VL GGUF,
    leaving too little room for the vision tower and two FL2VA image streams.  A
    temporary memory estimate makes CoreModelPatcher keep only part of the
    weights resident while the remaining layers stream from CPU.  This is still
    GPU-first execution; it is not the much slower all-CPU fallback.
    """
    patcher = getattr(clip, "patcher", None)
    device = getattr(patcher, "load_device", None)
    if getattr(device, "type", str(device)) != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    except Exception:
        return 0
    plan = shotplan if isinstance(shotplan, dict) else {}
    task_mode = str(plan.get("task_mode", "") or "").strip().lower()
    audio_mode = str(plan.get("audio_mode", "") or "").strip().lower()
    # Positioned guides, Ref2VA blocks and a pre-sampler audio latent add
    # conditioning allocations around Qwen.  On a 12 GB card a 3584 MB
    # reserve still allowed ~8.4 GB of the 9.6 GB encoder to remain resident,
    # which reproduced a CUDA OOM even for a five-second 960x544 LongVid.
    # Stream more Qwen weights from CPU in these pressure-heavy modes while
    # retaining GPU execution.  CPU Direct remains the deterministic option.
    high_pressure = (
        task_mode in {
            "longvid_guides", "longvid_guided_lipsync", "longvid_ref2vid_lipsync",
            "fl2va_extended_av", "ref2va", "ref2vid_lipsync",
        }
        or audio_mode == "h3_custom_audio_drive"
    )
    if total_gib <= 13.0:
        return 5120 if high_pressure else 4096
    if total_gib <= 17.0:
        return 2560
    return 0


def _install_text_encoder_memory_estimate(clip, reserve_mb: int):
    """Temporarily add/raise CLIP's activation estimate; return a restore callback."""
    stage = getattr(clip, "cond_stage_model", None)
    if stage is None or reserve_mb <= 0:
        return lambda: None

    instance_dict = getattr(stage, "__dict__", {})
    had_instance_value = "memory_estimation_function" in instance_dict
    previous_instance_value = instance_dict.get("memory_estimation_function")
    previous = getattr(stage, "memory_estimation_function", None)
    reserve_bytes = int(reserve_mb) * 1024 * 1024

    def estimate(tokens, device=None):
        base = 0
        if callable(previous):
            try:
                base = int(previous(tokens, device=device))
            except TypeError:
                base = int(previous(tokens))
        return max(base, reserve_bytes)

    stage.memory_estimation_function = estimate

    def restore():
        if had_instance_value:
            stage.memory_estimation_function = previous_instance_value
        else:
            try:
                delattr(stage, "memory_estimation_function")
            except AttributeError:
                pass

    return restore


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "cuda out of memory",
            "cuda error: out of memory",
            "cudamalloc",
            "cuda memory allocation",
        )
    )


def _clear_conditioning_cuda_after_oom() -> str:
    """Release the failed GPU attempt before the one allowed CPU retry."""
    notes: list[str] = []
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
        notes.append("unload_all_models")
        try:
            mm.cleanup_models()
            notes.append("cleanup_models")
        except Exception as exc:
            notes.append(f"cleanup warning: {exc}")
        mm.soft_empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        notes.append("empty CUDA cache")
    except Exception as exc:
        notes.append(f"cleanup warning: {exc}")
    gc.collect()
    return ", ".join(notes)


def _run_h3_conditioning_with_cpu_fallback(clip, shotplan: dict[str, Any], execute_fn):
    """Encode GPU-first with activation headroom; retry on CPU only after CUDA OOM."""
    active_clip, placement_report = _place_text_encoder(clip, shotplan)
    reserve_mb = _text_encoder_dynamic_reserve_mb(active_clip, shotplan)
    restore_estimate = _install_text_encoder_memory_estimate(active_clip, reserve_mb)
    if reserve_mb:
        placement_report += f"+dynamic_reserve={reserve_mb}MB"
        LOG.info(
            "MiniMax H3 low-VRAM text encode reserve active: %d MB kept for Qwen3-VL activations; weights remain GPU-first with dynamic offload",
            reserve_mb,
        )
    try:
        try:
            return execute_fn(active_clip), placement_report
        finally:
            restore_estimate()
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise

        oom_exc = exc
        cleanup_report = _clear_conditioning_cuda_after_oom()
        LOG.warning(
            "MiniMax H3 text conditioning exhausted CUDA memory; retrying once on CPU after %s",
            cleanup_report,
        )

    try:
        cpu_clip = _select_cpu_text_encoder(clip)
    except RuntimeError as cpu_exc:
        raise RuntimeError(
            "MiniMax H3 could not activate its CPU fallback after a CUDA OOM. "
            "Update ComfyUI and retry."
        ) from cpu_exc
    return execute_fn(cpu_clip), f"gpu_auto->cpu_fallback(cuda_oom; {cleanup_report})"


@functools.lru_cache(maxsize=1)
def _h3_sage_triton_compiler_status() -> tuple[bool, str]:
    """Detect whether KJ SageAttention can JIT a fresh Triton kernel."""
    try:
        from triton.runtime.build import get_cc

        return True, str(get_cc())
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _apply_h3_sage_or_exact_low_vram(model, label: str):
    available, detail = _h3_sage_triton_compiler_status()
    if not available:
        # Existing IAMCCS safe path: preserves sampler, AV shifts, prompts and
        # audio; it only omits a JIT accelerator that this host cannot run.
        return _apply_h3_low_vram_exact(model), f"{label} -> exact Low VRAM (Sage/Triton unavailable: {detail})"
    return _apply_h3_sage_low_vram(model), f"{label} (Triton compiler: {detail})"


def _apply_h3_memory_efficient_sage(model):
    sage_cls = _node_class("MiniMaxH3MemoryEfficientSageAttentionPatch")
    return sage_cls.execute(model=model)[0]


def _apply_h3_low_vram_exact(model):
    attention_cls = _node_class("MiniMaxLowVRAMAttention")
    patched = attention_cls.execute(model=model, head_chunks=4)[0]
    feed_forward_cls = _node_class("MiniMaxChunkFeedForward")
    return feed_forward_cls.execute(model=patched, chunks=2, seq_threshold=4096)[0]


def _apply_h3_sage_low_vram(model):
    return _apply_h3_low_vram_exact(_apply_h3_memory_efficient_sage(model))


def _apply_sol(model, conditioning_mode: str):
    sol_cls = _node_class("SolAttnPatch")
    return sol_cls.execute(
        model=model,
        tau=1.3,
        start_percent=0.20,
        end_percent=0.90,
        min_tokens=4096,
        int8_qk=True,
        sink_conditioning=str(conditioning_mode),
        morton=False,
        morton_curve="2d_frame",
        int8_pv=True,
        verbose=False,
        use_tma=False,
        dense_blocks="",
    )[0]


def _apply_adaptive_cache(model, preset: str):
    cache_cls = _node_class("MiniMaxH3AdaptiveCache")
    return cache_cls().patch(model=model, preset=preset, cache_device="auto")[0]


def _apply_spectrum(model, profile: str):
    spectrum_cls = _node_class("SpectrumApplyMiniMaxH3")
    profile = str(profile or "low_vram").lower()
    aggressive = profile == "aggressive"
    quality = profile in {"conservative_quality", "quality"}
    degree = 4 if quality else 1
    warmup_steps = 5 if quality else 1
    max_history = 8 if quality else 2
    return spectrum_cls().apply(
        model=model,
        enabled=True,
        blend_weight=0.75 if aggressive else 0.50,
        degree=degree,
        ridge_lambda=0.10,
        window_size=2.0,
        flex_window=3.0 if aggressive else 0.75,
        warmup_steps=warmup_steps,
        tail_actual_steps=1,
        max_history=max_history,
        debug=False,
        history_storage="system_ram",
        bootstrap_first_forecast=not quality,
    )[0]


def _turbo_settings(shotplan: dict[str, Any]) -> dict[str, Any]:
    settings = shotplan.get("turbo")
    return settings if isinstance(settings, dict) else {"mode": "off", "enabled": False}


def _pdd_settings(shotplan: dict[str, Any]) -> dict[str, Any]:
    settings = shotplan.get("pdd")
    return settings if isinstance(settings, dict) else {"requested": False, "enabled": False}


def _fasth3_settings(shotplan: dict[str, Any]) -> dict[str, Any]:
    settings = shotplan.get("fasth3")
    return settings if isinstance(settings, dict) else {"requested": False, "enabled": False}


def _fused_turbo_settings(shotplan: dict[str, Any]) -> dict[str, Any]:
    settings = shotplan.get("fused_turbo_preview")
    return settings if isinstance(settings, dict) else {"enabled": False}


def _is_fused_turbo_preview(shotplan: dict[str, Any]) -> bool:
    return bool(_fused_turbo_settings(shotplan).get("enabled")) and str(
        shotplan.get("acceleration", "") or ""
    ).lower() == "matlowai_fused_turbo_manual_sigma"


def _load_fused_turbo_preview_model(shotplan: dict[str, Any]):
    """Load the released fused model with the same Kijai loader contract.

    This is isolated from the normal MODEL sockets because the fused INT8
    checkpoint is a full trunk, not a LoRA patch for the base H3 model.
    """
    settings = _fused_turbo_settings(shotplan)
    name = str(settings.get("model_name", "") or "").strip()
    if not name or not folder_paths.get_full_path("diffusion_models", name):
        raise ValueError("Fused Fast H3 model is unavailable in diffusion_models")
    if "convrot" in name.lower():
        model = _node_class("UNETLoader")().load_unet(unet_name=name, weight_dtype="default")[0]
        return model, f"Fused Fast H3 ConvRot | native UNETLoader | {name}"
    try:
        import sageattention  # noqa: F401
        from triton.runtime.build import get_cc
        get_cc()
    except Exception as exc:
        raise RuntimeError(
            "Fused Fast H3 requires SageAttention/Triton with a visible C compiler. "
            "Restart ComfyUI from 'Start ComfyUI VENV cu130 SageAttention.bat'. "
            f"Runtime preflight: {type(exc).__name__}: {exc}"
        ) from exc
    loader = _node_class("DiffusionModelLoaderKJ")()
    model = loader.patch_and_load(
        model_name=name,
        weight_dtype="default",
        compute_dtype="default",
        patch_cublaslinear=False,
        sage_attention="auto",
        enable_fp16_accumulation=True,
    )[0]
    return model, f"Fused Fast H3 | Kijai loader | {name} | Sage auto + fp16 accumulation"


@functools.lru_cache(maxsize=32)
def _classify_h3_pdd_file(path_text: str, mtime_ns: int) -> tuple[bool, str]:
    del mtime_ns
    try:
        from safetensors import safe_open

        with safe_open(path_text, framework="pt", device="cpu") as handle:
            keys = [str(key).lower() for key in handle.keys()]
            metadata = {str(key).lower(): str(value) for key, value in (handle.metadata() or {}).items()}
    except Exception as exc:
        return False, f"unreadable safetensors header ({type(exc).__name__}: {exc})"

    has_video_bank = any("final_layer.video_out" in key and ("reshape_weight" in key or "set_weight" in key) for key in keys)
    has_audio_bank = any("final_layer.audio_out" in key and ("reshape_weight" in key or "set_weight" in key) for key in keys)
    if not has_video_bank or not has_audio_bank:
        legacy_bank = (
            any(key in {"proj_out.weight", "proj_out.bias"} for key in keys)
            and any(key in {"audio_proj_out.weight", "audio_proj_out.bias"} for key in keys)
        )
        if legacy_bank or metadata.get("format", "").startswith("minimax_h3_pdd_acc_comfyui"):
            return False, (
                "legacy aptech/Jalen pdd_acc layout detected; native ComfyUI requires a Kijai "
                "*_Acc-8Step*_comfy.safetensors LoRA in models/loras (or use the legacy companion node explicitly)"
            )
        return False, "not a converted MiniMax H3 PDD LoRA with video and audio head banks"
    if not any(".lora_" in key or ".lora_down" in key or ".lora_up" in key for key in keys):
        return False, "PDD head bank is present but the trunk LoRA is missing"
    return True, "native ComfyUI MiniMax H3 PDD LoRA"


def _apply_pdd_lora(model, shotplan: dict[str, Any]):
    settings = _pdd_settings(shotplan)
    if not bool(settings.get("requested", False)):
        return model, "off"

    lora_name = str(settings.get("lora_name", "") or "").strip()
    if not lora_name:
        raise ValueError("PDD Native 8-Step requires a converted PDD LoRA selected in IAMCCS H3 Settings")
    try:
        lora_path = folder_paths.get_full_path("loras", lora_name)
    except Exception:
        lora_path = None
    if not lora_path:
        raise ValueError(f"PDD LoRA not found in models/loras: {lora_name}")

    try:
        mtime_ns = Path(lora_path).stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    compatible, detail = _classify_h3_pdd_file(str(lora_path), int(mtime_ns))
    if not compatible:
        raise ValueError(f"Invalid PDD selection '{lora_name}': {detail}")

    try:
        import comfy.ldm.minimax.model as minimax_model
    except ImportError as exc:
        raise RuntimeError("PDD Native 8-Step requires ComfyUI commit 2504e68 or newer") from exc
    if not hasattr(minimax_model, "_pdd_head"):
        raise RuntimeError("PDD Native 8-Step requires ComfyUI commit 2504e68 or newer")

    sampling = shotplan.get("sampling") if isinstance(shotplan.get("sampling"), dict) else {}
    problems = []
    if int(sampling.get("steps", 0) or 0) != 8:
        problems.append("steps=8")
    if str(sampling.get("sampler_name", "") or "").lower() != "euler":
        problems.append("sampler=euler")
    if str(sampling.get("scheduler", "") or "").lower() != "simple":
        problems.append("scheduler=simple")
    if abs(float(sampling.get("denoise", 1.0) or 0.0) - 1.0) > 1e-6:
        problems.append("denoise=1.0")
    if abs(float(sampling.get("shift_video", 0.0) or 0.0) - 12.0) > 1e-6:
        problems.append("video shift=12")
    if abs(float(sampling.get("shift_audio", 0.0) or 0.0) - 3.0) > 1e-6:
        problems.append("audio shift=3")
    turbo = _turbo_settings(shotplan)
    if str(turbo.get("mode", "off") or "off").lower() != "off" and bool(turbo.get("enabled", True)):
        problems.append("Turbo mode=off")
    if problems:
        raise ValueError(
            "PDD Native 8-Step settings mismatch. Set the visible IAMCCS boxes to: "
            + ", ".join(problems)
        )

    strength = float(settings.get("strength", 1.0))
    if not math.isclose(strength, 1.0, abs_tol=1e-6):
        raise ValueError(
            f"PDD Native 8-Step requires pdd_strength=1.0 for its shape-changing head bank; received {strength:g}"
        )
    import nodes as comfy_nodes

    patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
        model=model,
        lora_name=lora_name,
        strength_model=strength,
    )[0]
    return patched, f"native PDD {lora_name}@{strength:.2f} (8/euler/simple, shifts 12/3)"


def _apply_fasth3_dense_lora(model, shotplan: dict[str, Any]):
    settings = _fasth3_settings(shotplan)
    if not bool(settings.get("requested", False)):
        return model, "off"

    lora_name = str(settings.get("lora_name", "") or "").strip()
    if not lora_name:
        raise ValueError(
            "FastH3 Dense 6-Step requires a converted FastH3 LoRA selected in the H3 LoRA box"
        )
    try:
        lora_path = folder_paths.get_full_path("loras", lora_name)
    except Exception:
        lora_path = None
    if not lora_path:
        raise ValueError(f"FastH3 Dense LoRA not found in ComfyUI's models/loras paths: {lora_name}")
    from .iamccs_h3_advisor import classify_fasth3_dense_file

    stat = Path(lora_path).stat()
    compatible, detail = classify_fasth3_dense_file(str(lora_path), stat.st_mtime_ns, stat.st_size)
    if not compatible:
        raise ValueError(f"Invalid FastH3 Dense selection '{lora_name}': {detail}")

    sampling = shotplan.get("sampling") if isinstance(shotplan.get("sampling"), dict) else {}
    problems = []
    if int(sampling.get("steps", 0) or 0) != 6:
        problems.append("steps=6")
    turbo = _turbo_settings(shotplan)
    if str(turbo.get("mode", "off") or "off").lower() != "off" and bool(turbo.get("enabled", True)):
        problems.append("Turbo mode=off")
    pdd = _pdd_settings(shotplan)
    if bool(pdd.get("requested", False)):
        problems.append("PDD=off")
    if problems:
        raise ValueError(
            "FastH3 Dense 6-Step settings mismatch. Set the visible IAMCCS boxes to: "
            + ", ".join(problems)
        )

    strength = float(settings.get("strength", 1.0) or 1.0)
    if not math.isclose(strength, 1.0, abs_tol=1e-6):
        raise ValueError(f"FastH3 Dense 6-Step requires LoRA strength=1.0; received {strength:g}")

    import nodes as comfy_nodes

    patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
        model=model,
        lora_name=lora_name,
        strength_model=strength,
    )[0]
    return patched, f"FastH3 Dense {lora_name}@{strength:.2f} (6-step distilled, native model-only loader)"


@functools.lru_cache(maxsize=64)
def _classify_h3_lora_file(path_text: str, mtime_ns: int) -> tuple[bool, str]:
    """Inspect only a safetensors header and reject H3 files we cannot patch.

    Native ComfyUI MiniMax H3 uses ``blocks.*`` module names.  Some community
    downloads are Diffusers adapters for ``transformer_blocks.*`` (and some are
    complete diffusion checkpoints placed in the LoRA folder).  Passing either
    through Comfy's generic loader emits hundreds of missing-key warnings and
    retains a cloned model, which is especially harmful on 12 GiB cards.
    """
    del mtime_ns  # part of the cache key; the value itself is not otherwise used
    try:
        from safetensors import safe_open

        with safe_open(path_text, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
    except Exception as exc:
        return False, f"unreadable safetensors header ({type(exc).__name__}: {exc})"

    lowered = [str(key).lower() for key in keys]
    lora_markers = (".lora_a.", ".lora_b.", ".lora_down", ".lora_up", ".dora_scale")
    lora_keys = [key for key in lowered if any(marker in key for marker in lora_markers)]
    if not lora_keys:
        return False, "full checkpoint/delta weights, not a LoRA adapter"

    native_h3 = any(
        key.startswith("blocks.")
        or key.startswith("diffusion_model.blocks.")
        or ".blocks." in key and "transformer_blocks." not in key and "refiner_blocks." not in key
        for key in lora_keys
    )
    if native_h3:
        return True, "native Comfy MiniMax H3 LoRA"
    if any("transformer_blocks." in key or "token_refiner.refiner_blocks." in key for key in lora_keys):
        return False, "Diffusers MiniMax H3 LoRA; a Comfy/native H3 conversion is required"
    return False, "LoRA module names do not match the native Comfy MiniMax H3 model"


def _h3_lora_compatibility(lora_name: Any) -> tuple[bool, str]:
    name = str(lora_name or "").strip()
    if not name:
        return False, "no LoRA selected"
    try:
        path = folder_paths.get_full_path("loras", name)
    except Exception:
        path = None
    if not path:
        return False, f"file not found: {name}"
    try:
        mtime_ns = Path(path).stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    return _classify_h3_lora_file(str(path), int(mtime_ns))


def _apply_turbo_lora(model, shotplan: dict[str, Any]):
    settings = _turbo_settings(shotplan)
    mode = str(settings.get("mode", "off") or "off").lower()
    if mode == "off" or not bool(settings.get("enabled", mode != "off")):
        return model, "off"
    lora_name = str(settings.get("lora_name", "") or "").strip()
    if not lora_name:
        raise ValueError("Turbo is enabled but no LoRA is selected. Choose a compatible adapter or a native recipe.")
    try:
        lora_path = folder_paths.get_full_path("loras", lora_name)
    except Exception:
        lora_path = None
    if not lora_path:
        raise ValueError(f"Turbo LoRA missing: {lora_name}")
    compatible, compatibility_report = _h3_lora_compatibility(lora_name)
    if not compatible:
        raise ValueError(f"Turbo LoRA incompatible: {lora_name}: {compatibility_report}")
    strength = float(settings.get("strength", 1.0))
    if strength == 0:
        return model, "off (zero strength)"

    # Generic Comfy conversions declare their loader in metadata, regardless
    # of whether the filename retains the LightX2V publisher token.
    lower_name = lora_name.lower()
    descriptor = describe_asset(lora_name, lora_path)
    fusion_steps = TURBO_FUSION_STEPS.get(shotplan.get("acceleration"))
    if fusion_steps:
        if descriptor.get("turbo_fusion_steps") != fusion_steps:
            raise ValueError(f"The selected LoRA does not match Turbo Fusion {fusion_steps}-step.")
        from safetensors import safe_open

        projection = model.model.diffusion_model.blocks[0].adaln_proj.linear
        with safe_open(lora_path, framework="pt", device="cpu") as adapter:
            dimensions = (adapter.get_slice("diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight").get_shape()[0],
                          adapter.get_slice("diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight").get_shape()[1])
        if dimensions != (projection.out_features, projection.in_features):
            raise ValueError("The Turbo Fusion LoRA shape does not match this H3 model. Choose the matching full or pruned adapter.")
    if descriptor.get("native") and (descriptor.get("metadata", {}).get("target_format") == "ComfyUI generic LoRA" or descriptor.get("metadata", {}).get("converted_layout") == "comfyui_minimax_h3"):
        import nodes as comfy_nodes

        patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
            model=model,
            lora_name=lora_name,
            strength_model=strength,
        )[0]
        return patched, f"native Lightx2v LoRA {lora_name}@{strength:.2f}"

    # drbaph's pruned conversion intentionally removes incompatible AdaLN
    # pairs and is designed for ComfyUI's native model-only loader. Larry's
    # original/full LoRA uses the custom loader, which can also re-inject the
    # full-width time-conditioning update on pruned bases.
    if "pruned" in lower_name or "drbaph" in lower_name or lower_name.endswith("minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"):
        import nodes as comfy_nodes

        patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
            model=model,
            lora_name=lora_name,
            strength_model=strength,
        )[0]
        return patched, f"native model-only LoRA {lora_name}@{strength:.2f}"

    try:
        turbo_cls = _node_class("MiniMaxH3TurboLoRA")
        performance_profile = str(shotplan.get("performance_profile", "") or "").lower()
        acceleration = str(shotplan.get("acceleration", "") or "").lower()
        low_vram_merge = (
            "low_vram" in performance_profile
            or "3060" in performance_profile
            or acceleration in {"auto_3060", "low_vram_auto", "comfy_kitchen"}
            or acceleration.startswith("iamccs_progressive_")
        )
        patched = turbo_cls().apply_lora(
            model=model,
            lora_name=lora_name,
            strength=strength,
            low_vram=low_vram_merge,
        )[0]
        route = "low-VRAM merge" if low_vram_merge else "runtime bypass"
        return patched, f"Larry Turbo LoRA {lora_name}@{strength:.2f} ({route})"
    except Exception as custom_exc:
        try:
            import nodes as comfy_nodes

            patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
                model=model,
                lora_name=lora_name,
                strength_model=strength,
            )[0]
            return patched, f"native fallback LoRA {lora_name}@{strength:.2f} (custom loader: {custom_exc})"
        except Exception:
            raise RuntimeError(
                f"Could not apply MiniMax H3 Turbo LoRA '{lora_name}'. "
                "Update ComfyUI-MiniMax-H3-Turbo and verify the selected base/LoRA pair."
            ) from custom_exc


def _secondary_lora_settings(shotplan: dict[str, Any]) -> dict[str, Any]:
    settings = shotplan.get("secondary_lora")
    return settings if isinstance(settings, dict) else {"enabled": False}


def _secondary_lora_applies_to_segment(shotplan: dict[str, Any], chunk_index: int = 0) -> bool:
    """Scope the optional slot to temporal segments, including external resumes."""
    settings = _secondary_lora_settings(shotplan)
    return (not bool(settings.get("continuation_only", False))
            or int(chunk_index) > 0
            or _external_continuation_active(shotplan, int(chunk_index)))


def _apply_secondary_lora(model, shotplan: dict[str, Any], include_vfx=False, chunk_index=0):
    """Apply an independent model-only H3 LoRA without changing sampling.

    The second slot is deliberately separate from Turbo. It never selects a
    sampler, changes steps, or alters H3 audio/video shifts. Older plans have
    no secondary_lora block and therefore remain byte-for-byte on the old path.
    """
    from .iamccs_h3_character_swap_lora import apply_loras
    model = apply_loras(model, shotplan)
    if include_vfx and shotplan.get("task_mode") == "ref2va_vfx_edit":
        from .iamccs_h3_vfx_edit import apply_lora
        model = apply_lora(model, shotplan)
    settings = _secondary_lora_settings(shotplan)
    if not bool(settings.get("enabled", False)):
        if bool(settings.get("duplicate_of_turbo", False)):
            return model, "off (same file as active Turbo LoRA)"
        if bool(settings.get("requested", False)) and not bool(settings.get("available", False)):
            missing = str(settings.get("lora_name", "") or "not selected")
            return model, f"off (optional H3 LoRA unavailable: {missing})"
        return model, "off"

    if not _secondary_lora_applies_to_segment(shotplan, chunk_index):
        return model, "off (segment 1; second LoRA starts at segment 2)"
    lora_name = str(settings.get("lora_name", "") or "").strip()
    strength = float(settings.get("strength", 0.0) or 0.0)
    if not lora_name or abs(strength) <= 1e-8:
        return model, "off"
    try:
        lora_path = folder_paths.get_full_path("loras", lora_name)
    except Exception:
        lora_path = None
    if not lora_path:
        return model, f"off (optional H3 LoRA unavailable: {lora_name})"
    compatible, compatibility_report = _h3_lora_compatibility(lora_name)
    if not compatible:
        return model, f"off ({lora_name}: {compatibility_report})"

    try:
        import nodes as comfy_nodes

        patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
            model=model,
            lora_name=lora_name,
            strength_model=strength,
        )[0]
    except Exception as exc:
        raise RuntimeError(
            f"Could not apply secondary MiniMax H3 LoRA '{lora_name}'. "
            "Verify that it is compatible with the selected FL2VA/REF2VA base model."
        ) from exc
    scope = "continuation-only" if settings.get("continuation_only", False) else "all-segments"
    return patched, f"native model-only H3 LoRA {lora_name}@{strength:.2f} ({scope}, segment {int(chunk_index) + 1})"


def _turbo_sampler(shotplan: dict[str, Any]):
    settings = _turbo_settings(shotplan)
    mode = str(settings.get("sampler_mode", "audio_fixed") or "audio_fixed").lower()
    if mode != "audio_fixed":
        return None, "stock"
    sampler_cls = _node_class("MiniMaxH3TurboSampler")
    sampler = sampler_cls().get_sampler()[0]
    return sampler, "MiniMaxH3TurboSampler(audio-fixed AV schedules)"


def _attention_mode(shotplan: dict[str, Any]) -> str:
    mode = str(shotplan.get("acceleration", "native") or "native").lower()
    selected = str(shotplan.get("attention_backend", "from_acceleration") or "from_acceleration")
    if selected not in {"from_acceleration", "auto_3060", "h3_sage", "h3_exact", "sol_low_vram", "native"}:
        raise ValueError(f"Unknown H3 attention backend: {selected}")
    integrated = mode in {
        "fasth3_dense_6step", "h3_sla", "matlowai_fused_turbo_manual_sigma",
        "iamccs_progressive_2stage", "iamccs_progressive_3stage", "iamccs_progressive_pdd_2stage",
    } or (mode == "pdd_native_8step" and bool(shotplan.get("pianosequenza_2stage_enabled", False)))
    return mode if selected == "from_acceleration" or integrated else selected


def _accelerate(model, shotplan: dict[str, Any]):
    mode = _attention_mode(shotplan)
    if (shotplan.get("veda") or {}).get("enabled") and mode in {
        "sage_sol", "sol_low_vram", "sol_adaptive_safe", "sol_adaptive_balanced",
        "h3_sla", "matlowai_fused_turbo_manual_sigma",
    }:
        raise ValueError("VEDA cannot be combined with Sol, SLA or Fused attention. Disable VEDA or select Sage / Auto Low VRAM.")
    if mode == "matlowai_fused_turbo_manual_sigma":
        # Kijai's loader already applies the released model's Sage policy.
        # Do not stack IAMCCS attention patches, cache approximations or LoRAs.
        return model, "Fused Fast H3 | Kijai Sage auto (isolated; no LoRA/cache stacking)"
    if mode == ANYFLOW2_PROFILE:
        return _apply_h3_sage_or_exact_low_vram(model, "NVIDIA AnyFlow 2.0 / exact memory policy")
    if mode in TURBO_FUSION_STEPS:
        return _apply_h3_sage_or_exact_low_vram(model, "LightX2V Turbo Fusion / exact memory policy")
    if mode == "pika_h3_flex_6step":
        return _apply_h3_sage_or_exact_low_vram(model, "Pika Flex six-NFE / exact memory policy")
    if mode == "fasth3_dense_6step":
        # The converter's measured 8 GB reference path explicitly uses Sage
        # attention plus chunked feed-forward. FastH3 reduces denoising steps,
        # but it does not reduce first-forward activation memory; leaving this
        # branch on stock attention can saturate a 12 GB card before step 1.
        # Reuse IAMCCS' established H3 Sage + exact-chunk route. The helper
        # falls back to exact low-VRAM attention/FFN when Sage/Triton is not
        # available. No Spectrum/EasyCache approximation is stacked here.
        patched, memory_report = _apply_h3_sage_or_exact_low_vram(
            model,
            "FastH3 Dense + H3 Sage attention / chunked feed-forward",
        )
        return patched, f"FastH3 Dense 6-step + {memory_report} (no cache approximation)"
    if mode == "pdd_native_8step":
        # Pianosequenza 2 Stage may combine the native ComfyUI PDD 8-step
        # LoRA/head bank with the progressive spatial schedule.  The LoRA
        # itself is already applied before _accelerate(); here we only add the
        # same exact low-VRAM attention/FFN policy used by IAMCCS progressive
        # spatial modes so the two full-resolution terminal NFEs do not fall
        # back to stock SDPA on 8-12 GB cards.  Ordinary one-stage PDD stays
        # byte-for-byte on its historical acceleration path.
        if bool(shotplan.get("pianosequenza_2stage_enabled", False)):
            try:
                patched = _apply_h3_low_vram_exact(model)
                return patched, "PDD native 8-step LoRA + Pianosequenza 2 Stage + exact low-VRAM attention/FFN"
            except Exception as exact_exc:
                try:
                    patched = _apply_h3_memory_efficient_sage(model)
                    return patched, (
                        "PDD native 8-step LoRA + Pianosequenza 2 Stage + H3 memory-efficient attention "
                        f"(exact unavailable: {exact_exc})"
                    )
                except Exception as sage_exc:
                    raise RuntimeError(
                        "PDD + Pianosequenza 2 Stage requires a working low-VRAM H3 attention path. "
                        "Neither IAMCCS exact low-VRAM attention/FFN nor memory-efficient H3 attention could be applied."
                    ) from sage_exc
        return model, "PDD native core head-bank integration"
    if mode in {
        "iamccs_progressive_2stage",
        "iamccs_progressive_3stage",
        "iamccs_progressive_pdd_2stage",
    }:
        # Progressive Spatial changes the sampling geometry, but a reduced
        # early latent does not make the final full-resolution attention step
        # safe by itself.  Compose the IAMCCS exact low-VRAM block/attention
        # policy here so a saved Progressive preset cannot silently fall back
        # to stock PyTorch SDPA at the full H3 canvas (the former 12 GB OOM).
        # This remains isolated to explicitly selected Progressive profiles;
        # Native/PDD/Sage workflows are unchanged.
        try:
            patched = _apply_h3_low_vram_exact(model)
            memory_route = " + exact low-VRAM attention/FFN"
        except Exception as exact_exc:
            try:
                patched = _apply_h3_memory_efficient_sage(model)
                memory_route = f" + H3 memory-efficient attention (exact unavailable: {exact_exc})"
            except Exception as sage_exc:
                raise RuntimeError(
                    "IAMCCS Progressive Spatial requires a working low-VRAM H3 attention path. "
                    "Neither H3 exact memory optimization nor H3 memory-efficient attention could be applied; "
                    "refusing to start a stock-SDPA pass that is likely to OOM."
                ) from sage_exc
        suffix = " + PDD native head bank" if mode.endswith("pdd_2stage") else ""
        return patched, f"IAMCCS Progressive Spatial sampler{suffix}{memory_route}"
    if mode == "h3_exact":
        # Opt-in production path backed by H3-Optimizations.  Existing
        # acceleration modes are deliberately left untouched: old workflows
        # never enter this branch unless the new dropdown value is selected.
        exact = shotplan.get("h3_exact_optimization")
        exact = exact if isinstance(exact, dict) else {}
        try:
            from h3_optimizations.memory_migration_node import H3MemoryOptimization
        except Exception as exc:
            raise RuntimeError(
                "H3 Exact requires custom_nodes/H3-Optimizations. "
                "The historical IAMCCS acceleration paths remain available."
            ) from exc

        precision_mode = str(exact.get("precision_mode", "Preserve native") or "Preserve native")
        qkv_streaming = str(exact.get("qkv_streaming", "Auto") or "Auto")
        attention_memory = str(exact.get("attention_memory", "Standard") or "Standard")
        chunk_rows = max(256, min(65536, int(exact.get("chunk_rows", 2048) or 2048)))
        result = H3MemoryOptimization.execute(
            model=model,
            chunk_rows=chunk_rows,
            preserve_precision=True,
            precision_mode=precision_mode,
            qkv_streaming_mode=qkv_streaming,
            kitchen_v_memory_mode=attention_memory,
        )
        patched = result.result[0]
        return patched, (
            "H3 Memory Optimization exact "
            f"(precision={precision_mode}, qkv={qkv_streaming}, "
            f"chunk_rows={chunk_rows}, attention_memory={attention_memory})"
        )
    if mode in {"auto_3060", "low_vram_auto"}:
        triton_ready, triton_detail = _h3_sage_triton_compiler_status()
        if not triton_ready:
            try:
                return _apply_h3_low_vram_exact(model), f"Low VRAM Auto -> exact Low VRAM (Sage/Triton unavailable: {triton_detail})"
            except Exception as low_vram_exc:
                raise RuntimeError("Low VRAM Auto could not apply its required memory protection. Select an available H3 memory backend.") from low_vram_exc
        try:
            return _apply_h3_sage_low_vram(model), f"Low VRAM Auto -> H3 Sage + exact attention/FFN chunks (Triton compiler: {triton_detail})"
        except Exception as h3_exc:
            try:
                return _apply_h3_memory_efficient_sage(model), f"Low VRAM Auto -> H3 Sage (exact chunks unavailable: {h3_exc})"
            except Exception as sage_exc:
                raise RuntimeError(f"Low VRAM Auto memory backends failed: {h3_exc}; {sage_exc}") from sage_exc
    if mode == "comfy_kitchen":
        # ComfyKitchen is selected by ComfyUI's quantized ops at model-load
        # time.  It is not an attention patch and must not be stacked with Sol.
        return model, "ComfyKitchen native quantized ops (no extra attention patch)"
    if mode == "native":
        return model, "native"
    if mode == "h3_sla":
        available, detail = _h3_sage_triton_compiler_status()
        if not available:
            raise RuntimeError(f"H3 SLA requires a working CUDA/Triton compiler: {detail}")
        config = shotplan.get("h3_sla", {})
        patched = _node_class("MiniMaxChunkFeedForward").execute(model=model, chunks=2, seq_threshold=4096)[0]
        result = _node_class("H3SLAAttention").execute(model=patched,
            sparsity_ratio=float(config.get("sparsity", 0.85)), block_size="32", protect_audio=True,
            dense_last_steps=int(config.get("dense_last_steps", 0)), dense_steps="", dense_backend="sage:auto")
        if result[0] is patched:
            raise RuntimeError("SLA patch failed; refusing to label an unchanged dense model as SLA.")
        return result[0], f"H3 SLA sparsity={config.get('sparsity', 0.85)}; audio protected; chunked FFN"
    if mode in {"sage", "h3_sage"}:
        return _apply_h3_sage_or_exact_low_vram(model, "MiniMax H3 Sage + exact attention/FFN chunks")
    if mode in {"sage_sol", "sol_low_vram"}:
        patched = _apply_h3_low_vram_exact(model)
        triton_ready, triton_detail = _h3_sage_triton_compiler_status()
        if not triton_ready:
            return patched, f"Sol skipped -> exact Low VRAM (Triton/C compiler unavailable: {triton_detail})"
        patched = _apply_sol(patched, str(shotplan.get("sol_conditioning", "exact_kv")))
        return patched, f"Sol({shotplan.get('sol_conditioning', 'exact_kv')}) + exact Low VRAM chunks"
    if mode in {"adaptive_safe", "sol_adaptive_safe", "sol_adaptive_balanced"}:
        patched = _apply_h3_low_vram_exact(model)
        if mode.startswith("sol_"):
            triton_ready, triton_detail = _h3_sage_triton_compiler_status()
            if triton_ready:
                patched = _apply_sol(patched, str(shotplan.get("sol_conditioning", "exact_kv_and_rows")))
            else:
                LOG.warning("MiniMax H3 Sol skipped before patching: %s", triton_detail)
        preset = "balanced" if mode.endswith("balanced") else "safe"
        patched = _apply_adaptive_cache(patched, preset)
        prefix = "Sol + " if mode.startswith("sol_") and triton_ready else ("Sol skipped + " if mode.startswith("sol_") else "")
        return patched, f"{prefix}Adaptive Cache {preset} + exact Low VRAM chunks"
    if mode == "spectrum":
        profile = str(shotplan.get("spectrum_profile", "low_vram"))
        return _apply_spectrum(model, profile), f"Spectrum({profile},system_ram)"
    if mode == "sage_spectrum":
        profile = str(shotplan.get("spectrum_profile", "low_vram"))
        sage_model, sage_report = _apply_h3_sage_or_exact_low_vram(model, "SageAttention")
        return _apply_spectrum(sage_model, profile), f"{sage_report} + Spectrum({profile},system_ram)"
    raise ValueError(f"Unknown MiniMax H3 acceleration mode: {mode}")


def _clean_vram_before_decode() -> str:
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
        try:
            mm.cleanup_models()
        except Exception:
            pass
        mm.soft_empty_cache()
        gc.collect()
        return "diffusion/text models unloaded; CUDA cache cleared"
    except Exception as exc:
        LOG.warning("MiniMax H3 pre-decode VRAM cleanup warning: %s", exc)
        gc.collect()
        return f"cleanup warning: {exc}"


def _release_conditioning_models(shotplan: dict[str, Any], effective_task: str = "") -> str:
    """Strict barrier after conditioning and immediately before H3 sampling.

    Positive conditioning and the AV latent are already materialized when the
    generation node runs. Qwen3-VL (and any conditioning-time VAE residency)
    can therefore be unloaded before the H3 model is requested.

    Fun ControlNet exception (both first/last and reference model families):
    ComfyUI's MiniMax H3 Fun ControlNet wrapper builds its control latent lazily
    on first diffusion forward and restores the model patchers that were active
    around that VAE encode. Unloading them here can leave a dead/None patcher
    in the restore list. Preserve residency whenever this lazy control is active.
    """
    fun_controlnet = (
        shotplan.get("fun_controlnet")
        if isinstance(shotplan.get("fun_controlnet"), dict)
        else {}
    )
    preserve_fun_controlnet = bool(fun_controlnet.get("enabled", False))

    try:
        import comfy.model_management as mm

        if preserve_fun_controlnet:
            # Surgical local fix: do NOT invalidate model patchers needed later
            # by MiniMaxH3FunControlNetApply.prepare_control_latent().
            mm.soft_empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            mm.unload_all_models()
            try:
                mm.cleanup_models()
            except Exception:
                pass
            mm.soft_empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception as exc:
        LOG.warning("MiniMax H3 pre-sampler conditioning cleanup warning: %s", exc)
        return f"conditioning cleanup warning: {exc}"

    gc.collect()
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(handle)
            report = (
                "FunControlNet model patchers preserved; CUDA cache cleared; Windows working set trimmed"
                if preserve_fun_controlnet
                else "conditioning models unloaded; CUDA cache cleared; Windows working set trimmed"
            )
            LOG.info("MiniMax H3 pre-sampler barrier: %s", report)
            return report
        except Exception as exc:
            LOG.warning("MiniMax H3 working-set trim warning: %s", exc)
    report = (
        "FunControlNet model patchers preserved; CUDA cache cleared"
        if preserve_fun_controlnet
        else "conditioning models unloaded; CUDA cache cleared"
    )
    LOG.info("MiniMax H3 pre-sampler barrier: %s", report)
    return report


class IAMCCS_MiniMaxH3AtomicModelRouter:
    """Lazy model switch: only the branch required by the active H3 task loads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
            },
            "optional": {
                "fl2va_model": ("MODEL", {"lazy": True}),
                "ref2va_model": ("MODEL", {"lazy": True}),
                "omni_model": ("MODEL", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING", "STRING")
    RETURN_NAMES = ("model", "model_family", "report")
    FUNCTION = "select"
    CATEGORY = CATEGORY

    @staticmethod
    def _input_name(cine_linx, segment_index):
        shotplan = _resolve_shotplan(cine_linx)
        if omni.enabled(shotplan):
            return "omni_model"
        if _external_continuation_active(shotplan, int(segment_index)):
            return "fl2va_model"
        if _is_fused_turbo_preview(shotplan):
            return "fused_turbo_model"
        chunk = _chunk(cine_linx, segment_index)
        task = _effective_task(cine_linx, chunk)
        return "ref2va_model" if _task_family(task) == "ref2va" else "fl2va_model"

    def check_lazy_status(self, cine_linx, segment_index, fl2va_model=None, ref2va_model=None, **kwargs):
        selected = self._input_name(cine_linx, segment_index)
        if selected == "omni_model":
            return ["omni_model"] if kwargs.get("omni_model") is None else []
        if selected == "fused_turbo_model":
            return []
        if selected == "ref2va_model" and ref2va_model is None:
            return ["ref2va_model"]
        if selected == "fl2va_model" and fl2va_model is None:
            return ["fl2va_model"]
        return []

    def select(self, cine_linx, segment_index, fl2va_model=None, ref2va_model=None, omni_model=None):
        shotplan = _resolve_shotplan(cine_linx)
        if omni.enabled(shotplan):
            if omni_model is None:
                raise ValueError("Connect the FastH3 Omni diffusion loader to Atomic Model Router.omni_model.")
            omni.validate_model(omni_model)
            return omni_model, "ref2va", "FastH3 Omni | native PDD32 | 8 forwards | joint AV target"
        external_continuation = _external_continuation_active(shotplan, int(segment_index))
        if _is_fused_turbo_preview(shotplan) and not external_continuation:
            chunk = _chunk(shotplan, segment_index)
            task = _effective_task(shotplan, chunk)
            fused_task = str(task).lower()
            supported = {"t2va", "i2va", "fl2va", "ref2va"} if "convrot" in str(_fused_turbo_settings(shotplan).get("model_name", "")).lower() else {"t2va"}
            if fused_task not in supported:
                raise ValueError(
                    "The selected fused checkpoint does not support this task; "
                    f"the resolved chunk requested {fused_task}."
                )
            model, report = _load_fused_turbo_preview_model(shotplan)
            return model, f"fused_turbo_{fused_task}", f"{report} | task={fused_task}"
        chunk = _chunk(cine_linx, segment_index)
        task = _effective_task(cine_linx, chunk)
        if external_continuation and _task_family(task) == "ref2va":
            raise ValueError(
                "External saved-AV continuation uses the FL2VA model family and cannot be combined with "
                "REF2VA/Ref2Vid LipSync. Use FL2VA, I2VA, T2VA or a LongVid FL2VA-family mode."
            )
        selected = self._input_name(cine_linx, segment_index)
        family = "fl2va" if external_continuation else ("ref2va" if selected == "ref2va_model" else _task_family(task))
        model = ref2va_model if family == "ref2va" else fl2va_model
        if model is None:
            raise ValueError(
                f"Atomic H3 mode selected {family}, but its MODEL input is not connected. "
                f"Connect the {family}_model branch."
            )
        # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
        return model, family, f"Atomic model route | task={task} | selected={family} | lazy_branch=yes"


class IAMCCS_MiniMaxH3AtomicConditioningBackend:
    """Build matching T2VA/I2VA/FL2VA/REF2VA conditioning and AV latent."""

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
                "bridge_frame": ("IMAGE",),
                "render_id": ("STRING", {"default": ""}),
                "first_frame_override": ("IMAGE",),
                "last_frame_override": ("IMAGE",),
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "ref_video": ("IMAGE",),
                "ref_video_audio": ("AUDIO",),
                "ref_audio": ("AUDIO",),
                "prompt_override": ("STRING", {"default": "", "multiline": True}),
                # Opt-in only.  Normal Shotboard FL2VA keeps the authored
                # shared A->B / B->C timeline-keyframe contract.
                "motion_context": ("IAMCCS_H3_MOTION_CONTEXT",),
            },
            "hidden": {"execution_prompt": "PROMPT"},
        }

    RETURN_TYPES = (
        "MODEL", "CONDITIONING", "LATENT", "IMAGE", "IMAGE", "STRING",
        "STRING", "INT", "INT", "INT", "STRING", "IAMCCS_H3_MOTION_CONTEXT",
    )
    RETURN_NAMES = (
        "model", "positive", "latent", "first_frame", "planned_last_frame",
        "reference_manifest_json", "prompt", "current_segment", "total_segments",
        "trim_head_frames", "report", "motion_state",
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
        bridge_frame=None,
        render_id="",
        first_frame_override=None,
        last_frame_override=None,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_video=None,
        ref_video_audio=None,
        ref_audio=None,
        prompt_override="",
        motion_context=None,
        execution_prompt=None,
        extended_conditioning_only=False,
    ):
        from comfy_extras.nodes_minimax_h3 import (
            MiniMaxH3AddGuide,
            MiniMaxH3ImageToVideo,
            MiniMaxH3ReferenceToVideo,
        )

        shotplan = _effective_shotplan(cine_linx, _resolve_shotplan(cine_linx))
        # MOVE disabled:
        # if shotplan.get("move", {}).get("enabled") and not shotplan["move"].get("_native_prepared"):
        #     return h3_move.prepare(self.prepare, model, clip, video_vae, audio_vae, cine_linx,
        #                            segment_index, render_id, prompt_override, execution_prompt, reference_image=ref_image_1)
        if shotplan.get("task_mode") == "longvid_multishot_hardcut" and len(shotplan.get("chunks", [])) > 1 and isinstance(execution_prompt, dict):
            for checkpoint in execution_prompt.values():
                if checkpoint.get("class_type") != "IAMCCS_MiniMaxH3NativeCheckpointSave":
                    continue
                checkpoint_inputs = checkpoint.get("inputs", {})
                if not checkpoint_inputs.get("queue_next_segment", True):
                    continue
                if not isinstance(checkpoint_inputs.get("sampled_latent"), list):
                    raise ValueError(
                        "Long Multi-Shot requires sampled_latent -> Native Checkpoint for multi-window AV continuation. "
                        "Connect Generation Backend's sampled_latent output before sampling."
                    )
        if shotplan.get("task_mode") == "ref2va_vfx_edit":
            from .iamccs_h3_vfx_edit import prepare
            return prepare(model, clip, video_vae, audio_vae, cine_linx, segment_index, prompt_override)
        if shotplan.get("task_mode") == "v2va_face_swap":
            from .iamccs_h3_face_swap import prepare_face_swap
            return prepare_face_swap(model, clip, video_vae, audio_vae, cine_linx, segment_index, prompt_override)
        if shotplan.get("task_mode") == "v2va_object_swap" and "iamccs_minimax_h3_v2v_config" in cine_linx.get("resources", {}):
            from .iamccs_minimax_h3_v2v_backend import IAMCCS_MiniMaxH3V2VConditioningR22
            prepared = IAMCCS_MiniMaxH3V2VConditioningR22().prepare(
                model, clip, video_vae, audio_vae, cine_linx, segment_index, prompt_override)
            return (prepared[0], prepared[1], prepared[2], prepared[3][:1], prepared[3][-1:],
                    prepared[5], prepared[6], prepared[7], prepared[8], 0, prepared[12], None)
        chunk = _chunk(shotplan, segment_index)
        external_continuation = _external_continuation_active(shotplan, int(segment_index))
        authored_task = _effective_task(cine_linx, chunk)
        if external_continuation and _task_family(authored_task) == "ref2va":
            raise ValueError(
                "External saved-AV continuation is incompatible with the REF2VA model family. "
                "Disable START FROM SAVED AV or choose an FL2VA-family Shotboard mode."
            )
        task = "fl2va" if external_continuation else authored_task
        # FL2VA Extended AV is not an I2V-per-chunk mode.  The root image is
        # an authored guide on the root take; continuation takes must start
        # from a fresh T2VA target latent whose only opening authority is the
        # masked RAW AV before-pin.  Ignore CineInfo task_override here so a
        # stale i2va override cannot silently re-inject ref_image_1 on child
        # chunks and reset the motion back to Picture 1.
        if str(shotplan.get("task_mode", "") or "").strip().lower() == "fl2va_extended_av":
            # Phase B AUTO EXTEND may originate from REF2VA.  Only the root
            # keeps that authored model-family task; every continuation child
            # is a fresh T2VA target whose opening authority is the masked RAW
            # AV prefix.  I2V/FL2V roots remain the proven T2VA+Picture guide.
            task = str(chunk.get("task_mode", "t2va") or "t2va").strip().lower() if int(segment_index) == 0 else "t2va"
            if task not in {"t2va", "ref2va"}:
                task = "t2va"
        width = int(shotplan.get("width", 960))
        height = int(shotplan.get("height", 544))
        adaptive_guide_window = bool(chunk.get("latent_tail_adaptive_window", False))
        timeline_director_native = bool(chunk.get("timeline_director_native", False))
        extended_cfg = (
            shotplan.get("extended_av")
            if isinstance(shotplan.get("extended_av"), dict)
            else {}
        )
        extended_mode = str(shotplan.get("task_mode", "") or "").strip().lower() == "fl2va_extended_av"
        extended_requested = bool(extended_mode and extended_cfg.get("enabled", False))
        extended_active = bool(extended_requested and int(segment_index) > 0)
        extended_context_frames = 0
        if extended_active:
            pinned_overlap = int(extended_cfg.get("overlap_frames", 0) or 0)
            preroll = int(chunk.get("extended_av_phase_preroll_frames", 0) or 0)
            extended_context_frames = max(0, int(chunk.get("extended_av_context_prefix_frames", 0) or 0))
            if extended_context_frames != pinned_overlap + preroll or (preroll and not extended_cfg.get("align_evolving_pin")):
                raise ValueError(
                    "FL2VA Extended AV planner/runtime overlap mismatch: "
                    f"prefix={extended_context_frames}f pin={pinned_overlap}f pre-roll={preroll}f"
                )
            if str(chunk.get("extended_av_role", "") or "") != "extend":
                raise ValueError("FL2VA Extended AV continuation chunk lost its masked-extend role contract.")
            if bool(chunk.get("extended_av_retain_overlap", False)):
                raise ValueError("FL2VA Extended AV v2 must trim masked scaffolding, not retain decoded overlap.")
        hd_context_prefix_frames = max(0, int(chunk.get("pianosequenza_hd_context_prefix_frames", 0) or 0))
        hd_hidden_context_window = bool(
            str(shotplan.get("terminal_endpoint_mode", "") or "").strip().lower() == "pianosequenza_hd"
            and hd_context_prefix_frames > 0
        )
        if extended_requested:
            # Dedicated EXTEND-style geometry: ``frames`` is the RAW technical
            # run seen by H3; ``visible_frames`` is the delivered take after
            # the hidden before-pin/padding are removed.  Never let LongVid's
            # historical assumption (visible == raw run) leak into EXTEND.
            visible_frames = max(1, int(chunk.get("unique_frames", 0) or 0))
            frames = max(5, int(chunk.get("frame_count", 0) or 0))
            if frames % 17 != 5:
                raise ValueError(f"FL2VA Extended AV planner emitted non-H3-grid RAW run {frames}f")
            prefix = max(0, int(chunk.get("extended_av_context_prefix_frames", 0) or 0))
            padding = max(0, int(chunk.get("extended_av_padding_frames", 0) or 0))
            if (
                "extended_av_boundary_runway_frames" in chunk
                or "extended_av_grid_padding_frames" in chunk
            ):
                runway = max(0, int(chunk.get("extended_av_boundary_runway_frames", 0) or 0))
                grid_padding = max(0, int(chunk.get("extended_av_grid_padding_frames", 0) or 0))
                if runway + grid_padding != padding:
                    raise ValueError(
                        "FL2VA Extended AV split technical-tail geometry mismatch: "
                        f"runway={runway} grid_pad={grid_padding} pad={padding}."
                    )
            else:
                # Load-compatible pre-R47 plans: their single padding field is
                # pure H3-grid padding and they carry no boundary runway.
                runway = 0
                grid_padding = padding
            if prefix + visible_frames + runway + grid_padding != frames:
                raise ValueError(
                    "FL2VA Extended AV RAW/delivered geometry mismatch: "
                    f"prefix={prefix} visible={visible_frames} runway={runway} "
                    f"grid_pad={grid_padding} raw={frames}."
                )
        elif timeline_director_native:
            visible_frames = max(1, int(chunk.get("unique_frames", 0) or 0))
            frames = max(5, int(chunk.get("frame_count", 0) or 0))
            if frames % 17 != 5:
                raise ValueError("TimelineDirector received a non-H3-grid sample")
        elif adaptive_guide_window or hd_hidden_context_window:
            # Planner owns the legal H3 technical window.  The visible editorial
            # suffix can be non-grid because an inherited latent tail occupies
            # the hidden prefix on continuation chunks.
            visible_frames = max(1, int(chunk.get("unique_frames", chunk.get("requested_frame_count", 0)) or 0))
            frames = max(5, int(chunk.get("frame_count", 0) or 0))
            if frames % 17 != 5:
                label = "Adaptive Guide Window" if adaptive_guide_window else "PIANOSEQUENZA_HD"
                raise ValueError(f"IAMCCS {label} emitted non-H3-grid sample length {frames}f")
        else:
            visible_frames = max(5, int(chunk.get("frame_count", 124)))
            while visible_frames % 17 != 5:
                visible_frames += 1
            frames = visible_frames
        latent_tail_cfg = (
            shotplan.get("longvid_latent_tail")
            if isinstance(shotplan.get("longvid_latent_tail"), dict)
            else {}
        )
        latent_tail_requested = bool(latent_tail_cfg.get("enabled", False))
        LOG.info(
            "MiniMax H3 Latent Tail A/B plan | chunk=%d/%d | enabled=%s | tail=%df",
            int(segment_index) + 1,
            len(shotplan.get("chunks", [])),
            latent_tail_requested,
            int(latent_tail_cfg.get("tail_frames", 22) or 22),
        )
        latent_tail_active = bool(
            latent_tail_requested and int(segment_index) > 0
            and not chunk.get("isolated_shot_start", False)
        )
        latent_tail_context_frames = 0
        if latent_tail_active:
            latent_tail_context_frames = max(
                5, int(latent_tail_cfg.get("tail_frames", 22) or 22)
            )
            while latent_tail_context_frames > 5 and latent_tail_context_frames % 17 != 5:
                latent_tail_context_frames -= 1
            if adaptive_guide_window:
                planned_prefix = max(0, int(chunk.get("latent_tail_context_prefix_frames", 0) or 0))
                if planned_prefix != latent_tail_context_frames:
                    raise ValueError(
                        "IAMCCS Adaptive Guide Window context mismatch: "
                        f"planner={planned_prefix}f runtime={latent_tail_context_frames}f"
                    )
                if frames < latent_tail_context_frames + visible_frames:
                    raise ValueError(
                        "IAMCCS Adaptive Guide Window sample is shorter than context + visible suffix: "
                        f"sample={frames}f context={latent_tail_context_frames}f visible={visible_frames}f"
                    )
            elif not timeline_director_native:
                frames = visible_frames + latent_tail_context_frames
                while frames % 17 != 5:
                    frames += 1
            if frames > 362:
                raise ValueError(
                    "LONGVID LATENT TAIL needs "
                    f"{frames} H3 sample frames ({visible_frames} visible + "
                    f"{latent_tail_context_frames} context/padding), above H3's 362f limit."
                )
            if int(segment_index) <= 0:
                raise ValueError(
                    "LONGVID LATENT TAIL continuation was requested for the first chunk."
                )
        native_av_context = None
        try:
            from .iamccs_minimax_h3_continuity import (
                native_av_context_from_shotplan,
                prepare_native_av_context,
            )
            # A connected configuration node still works for old experimental
            # graphs.  New Shotboard FL2VA projects carry the same opt-in
            # contract in CineLinX, so the motion handoff belongs to the
            # Shotboard/backend rather than a third-party wrapper.
            if motion_context is None:
                motion_context = native_av_context_from_shotplan(shotplan)
            native_av_context = prepare_native_av_context(
                motion_context,
                render_id=str(render_id or ""),
                segment_index=int(segment_index),
                visible_frames=visible_frames,
            )
        except Exception as exc:
            # A selected native AV mode must never silently degrade to a
            # one-frame bridge or a new independent FL2VA clip.
            raise RuntimeError(str(exc)) from exc
        if isinstance(native_av_context, dict):
            frames = int(native_av_context["sample_frames"])
        if external_continuation and isinstance(native_av_context, dict):
            raise ValueError(
                "External saved-AV continuation and Shotboard native Motion Context cannot both own chunk 1. "
                "Disable one continuation system."
            )
        motion_state = {
            "active": False,
            "trim_frames": 0,
            "export_frames": visible_frames,
            "sample_frames": frames,
            "segment_index": int(segment_index),
            "method": (
                "native_av_context"
                if native_av_context
                else (
                    # R47.1: Extended AV owns DELIVERY on the root too.  The
                    # root has no incoming pin, but its hidden boundary runway
                    # must still be cropped before checkpoint/R38B delivery.
                    "fl2va_extended_av"
                    if extended_requested
                    else (
                        "longvid_latent_tail_experimental"
                        if latent_tail_active
                        else "planned_fl2va_keyframes"
                    )
                )
            ),
            "render_id": str(render_id or ""),
            "carry": None,
            # Native Checkpoint receives this state in current FL2VA graphs.
            # Segment 1 is not yet active, but it must still save its decoded
            # AV cache when the Shotboard requested an internal handoff.
            "config": motion_context if isinstance(motion_context, dict) else None,
        }
        if isinstance(native_av_context, dict):
            motion_state.update({
                "active": True,
                "trim_frames": 0,
                "export_frames": int(native_av_context["export_frames"]),
                "sample_frames": int(native_av_context["sample_frames"]),
                "context_frames": int(native_av_context["context_frames"]),
                "previous_tail_trim": 0,
            })
        elif extended_requested:
            # R47.1 ROOT + CHILD delivery contract.
            #
            # Child chunks have a masked incoming prefix which is trimmed at the
            # head.  The root has no prefix, but it DOES have the same hidden
            # boundary runway at the tail.  Mark both as active Extended AV so
            # the common post-decode delivery slice keeps exactly
            # [trim_head : trim_head + unique_frames].  Without this, the root
            # leaked its 34f runway to R38B as 192 decoded frames while the plan
            # correctly declared only 158 editorial frames.
            _extended_delivery_prefix = int(extended_context_frames) if extended_active else 0
            motion_state.update({
                "active": True,
                "trim_frames": (
                    int(chunk.get("extended_av_trim_head_frames", _extended_delivery_prefix) or 0)
                    if extended_active else 0
                ),
                "export_frames": int(chunk.get("unique_frames", visible_frames) or visible_frames),
                "sample_frames": int(frames),
                "context_frames": int(_extended_delivery_prefix),
                "junction_overlap_frames": int(_extended_delivery_prefix),
                "previous_tail_trim": 0,
                "experimental": True,
                "adaptive_guide_window": False,
                "retain_overlap_for_seam": False,
                "pinned_same_time_context": bool(extended_active),
                "decoded_overlap": False,
                # IMPORTANT: do not expose Extended AV as Motion Context
                # config. Native Checkpoint would otherwise save decoded
                # reference carry-over and create a second authority.
                "config": None,
                "extended_av_contract": dict(extended_cfg),
                "extended_av_role": "extend" if extended_active else "root",
            })
        elif latent_tail_active:
            motion_state.update({
                "active": True,
                "trim_frames": int(latent_tail_context_frames),
                "export_frames": int(visible_frames),
                "sample_frames": int(frames),
                "context_frames": int(latent_tail_context_frames),
                "junction_overlap_frames": int(latent_tail_context_frames),
                "previous_tail_trim": 0,
                "experimental": True,
                "adaptive_guide_window": bool(adaptive_guide_window),
            })
        elif hd_hidden_context_window:
            motion_state.update({
                "active": True,
                "method": "pianosequenza_hd",
                "trim_frames": int(hd_context_prefix_frames),
                "export_frames": int(visible_frames),
                "sample_frames": int(frames),
                "context_frames": int(hd_context_prefix_frames),
                "junction_overlap_frames": int(hd_context_prefix_frames),
                "previous_tail_trim": 0,
                "pianosequenza_hd": True,
                "adaptive_guide_window": False,
            })
        # By Carmine Cristallo Scalzi AI research (IAMCCS) - patreon.com/IAMCCS - carminecristalloscalzi.com
        # Prompter changes are already baked into the chunk before execution.
        prompt = str(chunk.get("prompt", "")).strip() or str(prompt_override or "").strip()
        if isinstance(native_av_context, dict):
            prompt = (
                "[NATIVE AV CONTINUITY]\n"
                "The opening is a pinned sequence of real frames from the immediately preceding "
                "render. Continue its existing camera direction, screen-space scale and subject "
                "velocity without re-establishing, resetting, or reversing that movement. "
                "The supplied final keyframe remains the exact destination.\n\n"
                + _context_owned_fl2va_prompt(prompt)
            )
        planned_first = _load_image(str(chunk.get("first_image", "")))
        planned_last = _load_image(str(chunk.get("last_image", "")))

        positioned_bridge = bool(
            chunk.get("uses_bridge_first_frame")
            and str(shotplan.get("task_mode", "") or "").strip().lower() == "longvid_guides"
            and int(segment_index) > 0
        )
        if positioned_bridge and (timeline_director_native or (planned_first is None and not torch.is_tensor(first_frame_override))):
            # R46 native sampled-tail continuation must use the ACTUAL previous
            # last decoded frame for the one RGB bridge, even if an authored
            # image happens to start at this technical chunk boundary. Such a
            # guide remains positioned AddGuide data, not a replacement for
            # the predecessor's motion/bridge state.
            if torch.is_tensor(bridge_frame):
                planned_first = bridge_frame[:1]
                bridge_source = "socket"
            else:
                planned_first = _load_flf_bridge(str(render_id or ""))
                bridge_source = "saved_last_frame"
            if planned_first is None:
                raise RuntimeError(
                    "LongVid Positioned Guides V2 needs the immediately preceding generated bridge frame "
                    f"for continuation chunk {int(segment_index) + 1}, but none was found. "
                    "Start from chunk 1 and keep the Native Checkpoint queue/render_id path intact."
                )
            LOG.info(
                "MiniMax H3 Positioned Guides V2 bridge opening | segment=%d/%d | source=%s | render=%s",
                int(segment_index) + 1,
                len(shotplan.get("chunks", [])),
                bridge_source,
                str(render_id or "") or "none",
            )

        # FL2VA keeps the timeline's explicit shared boundary authoritative:
        # A->B is followed by B->C.  Older plans may still carry
        # ``uses_bridge_first_frame=true`` from the short-lived legacy parity
        # experiment; deliberately ignore it here.  A sampled previous tail is
        # not the same object as the user-authored B keyframe and replacing B
        # made later chunks lose their designed first/last-frame contract.
        legacy_actual_output_bridge = bool(chunk.get("uses_bridge_first_frame")) and task == "fl2va"
        if legacy_actual_output_bridge:
            LOG.warning(
                "MiniMax H3 FLF stable mode ignored legacy actual-output bridge for segment %d; "
                "using the planned shared timeline keyframe instead.",
                int(segment_index) + 1,
            )
        # Native AV continuity owns the opening with real decoded frames
        # from the previous render.  Supplying the planned middle keyframe as
        # a second independent opening condition is exactly what caused the
        # previous fake-bridge/reverse-zoom behaviour.
        first = None if isinstance(native_av_context, dict) else planned_first
        if first is None and torch.is_tensor(first_frame_override):
            first = first_frame_override[:1]
        last = planned_last if planned_last is not None else (last_frame_override[:1] if torch.is_tensor(last_frame_override) else None)
        h3_info, h3_resources = _cine_info_h3(cine_linx)
        socket_images = [ref_image_1, ref_image_2, ref_image_3, ref_image_4]
        resource_images = [h3_resources.get(f"iamccs_minimax_h3_ref_image_{index}") for index in range(1, 5)]
        external_images = [
            socket if torch.is_tensor(socket) else resource
            for socket, resource in zip(socket_images, resource_images)
        ]
        if not torch.is_tensor(ref_video):
            ref_video = h3_resources.get("iamccs_minimax_h3_ref_video")
        if not isinstance(ref_video_audio, dict):
            ref_video_audio = h3_resources.get("iamccs_minimax_h3_ref_video_audio")
        if not isinstance(ref_audio, dict):
            ref_audio = h3_resources.get("iamccs_minimax_h3_ref_audio")
        if shotplan.get("task_mode") == "v2va_face_swap_lora":
            from .iamccs_h3_character_swap_lora import reference_media
            swap_images, ref_video, ref_video_audio = reference_media(cine_linx, shotplan, chunk, segment_index, frames)
            external_images = swap_images
            shotplan = {**shotplan, "reference_video_role": "motion", "reference_roles": [
                "subject_identity", "composition" if torch.is_tensor(swap_images[1]) else "disabled", "disabled", "disabled"]}

        if first is None and task in {"i2va", "fl2va"} and not isinstance(native_av_context, dict) and torch.is_tensor(ref_image_1):
            first = ref_image_1[:1]
        if last is None and task == "fl2va" and torch.is_tensor(ref_image_2):
            last = ref_image_2[:1]

        resize_reports: list[str] = []
        reference_shotplan = _flf_aspect_safe_plan(shotplan, task)
        if torch.is_tensor(first):
            first, resized = _resize_reference_image(first[:1], reference_shotplan, "first")
            resize_reports.append(resized)
        if torch.is_tensor(last):
            last, resized = _resize_reference_image(last[:1], reference_shotplan, "last")
            resize_reports.append(resized)
        resized_external_images = []
        for index, image in enumerate(external_images, start=1):
            if torch.is_tensor(image):
                image, resized = _resize_reference_image(image[:1], reference_shotplan, f"ref{index}")
                resize_reports.append(resized)
            resized_external_images.append(image)
        external_images = resized_external_images

        manifest: list[dict[str, str]] = []
        if external_continuation:
            from .iamccs_minimax_h3_asset_library import (
                IAMCCS_MiniMaxH3ContinuationContinue,
                IAMCCS_MiniMaxH3ContinuationLoad,
            )

            visible_continuation_frames = int(frames)
            continuation_settings = (
                shotplan.get("continuation_settings")
                if isinstance(shotplan.get("continuation_settings"), dict)
                else {}
            )
            visual_handover = str(
                continuation_settings.get("visual_handover", "auto_safe") or "auto_safe"
            ).strip().lower()
            if visual_handover not in {"auto_safe", "latent_only", "shotboard_destination"}:
                visual_handover = "auto_safe"

            first_path = str(chunk.get("first_image", "") or "").strip()
            last_path = str(chunk.get("last_image", "") or "").strip()
            same_authored_still = bool(
                first_path and last_path
                and os.path.normcase(os.path.normpath(first_path))
                == os.path.normcase(os.path.normpath(last_path))
            )
            continuation_target = None
            continuation_reference = next(
                (image for image in external_images if torch.is_tensor(image)), None
            )
            visual_report = visual_handover

            if visual_handover == "shotboard_destination":
                continuation_target = last if torch.is_tensor(last) else first
                visual_report = "shotboard_destination(explicit)"
            elif visual_handover == "auto_safe":
                if torch.is_tensor(last) and not same_authored_still:
                    # A distinct FLF/end image is genuinely in the future of the
                    # new continuation window and is safe to keep as endpoint.
                    continuation_target = last
                    visual_report = "auto_safe:distinct_future_destination"
                elif same_authored_still and continuation_reference is None and torch.is_tensor(planned_first):
                    # Critical R42 fix: one-image I2V boards describe the source
                    # shot, not the future end state.  Keep that still Qwen-only
                    # for identity/style and never inject it as a DiT endpoint.
                    continuation_reference = planned_first[:1]
                    visual_report = "auto_safe:same_still_qwen_identity_only"
                else:
                    visual_report = "auto_safe:latent_owned"
            else:
                visual_report = "latent_only"

            def build_external(active_clip):
                previous_latent, resolved_path, latent_info, handover = (
                    IAMCCS_MiniMaxH3ContinuationLoad().load("", 0, cine_linx)
                )
                builder = IAMCCS_MiniMaxH3ContinuationContinue()
                probe = builder.build(
                    active_clip, video_vae, previous_latent, prompt, width, height,
                    visible_continuation_frames / H3_FPS,
                    last_frame=continuation_target,
                    reference_image=continuation_reference,
                    handover=handover,
                    cine_linx=cine_linx,
                )
                context = max(1, int(probe[2]))
                requested_total = visible_continuation_frames + context
                sample_frames = max(5, ((requested_total - 5 + 16) // 17) * 17 + 5)
                if sample_frames > 362:
                    raise ValueError(
                        "External AV continuation exceeds H3's 362-frame sample limit: "
                        f"{visible_continuation_frames} visible + {context} context -> {sample_frames} sample frames. "
                        "Shorten the first new Shotboard slot."
                    )
                built = builder.build(
                    active_clip, video_vae, previous_latent, prompt, width, height,
                    sample_frames / H3_FPS,
                    last_frame=continuation_target,
                    reference_image=continuation_reference,
                    handover=handover,
                    cine_linx=cine_linx,
                )
                actual_context = max(1, int(built[2]))
                if actual_context != context:
                    sample_frames = max(
                        5,
                        ((visible_continuation_frames + actual_context - 5 + 16) // 17) * 17 + 5,
                    )
                    if sample_frames > 362:
                        raise ValueError("External AV continuation phase extension leaves no legal H3 window")
                    built = builder.build(
                        active_clip, video_vae, previous_latent, prompt, width, height,
                        sample_frames / H3_FPS,
                        last_frame=continuation_target,
                        reference_image=continuation_reference,
                        handover=handover,
                        cine_linx=cine_linx,
                    )
                    actual_context = max(1, int(built[2]))
                return built, sample_frames, actual_context, resolved_path, latent_info

            continuation_bundle, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                clip, shotplan, build_external,
            )
            built, frames, continuation_context, continuation_path, continuation_info = continuation_bundle
            result = (built[0], built[1])
            motion_state.update({
                "active": True,
                "method": "external_saved_av_continuation",
                "trim_frames": int(continuation_context),
                "context_frames": int(continuation_context),
                "export_frames": int(visible_continuation_frames),
                "sample_frames": int(frames),
                "checkpoint": str(continuation_path),
                # Delivery-only seam controls. They never alter conditioning,
                # the sampled AV latent, or the visible continuation frames.
                "run_and_gun_join": str(
                    continuation_settings.get("run_and_gun_join", "soft_av") or "soft_av"
                ).strip().lower(),
                "soft_video_frames": max(
                    0, min(16, int(continuation_settings.get("soft_video_frames", 4) or 0))
                ),
                "soft_video_curve": str(
                    continuation_settings.get("soft_video_curve", "smoothstep") or "smoothstep"
                ).strip().lower(),
                "soft_audio_ms": max(
                    0.0, min(100.0, float(continuation_settings.get("soft_audio_ms", 15.0) or 0.0))
                ),
            })
            manifest.append({"label": "<Saved AV Context>", "role": "hidden_external_continuation"})
            if torch.is_tensor(continuation_target):
                manifest.append({"label": "<Continuation Destination>", "role": "new_timeline_destination"})
            elif torch.is_tensor(continuation_reference):
                manifest.append({"label": "<Picture 1>", "role": "qwen_identity_reference_only"})
            LOG.info(
                "MiniMax H3 external AV continuation | checkpoint=%s | visible=%df | context=%df | sample=%df | handover=%s | visual=%s | %s",
                continuation_path, visible_continuation_frames, continuation_context, frames,
                str(continuation_settings.get("handover_mode", "terminal") or "terminal"), visual_report, continuation_info,
            )
        elif task == "t2va" and chunk.get("multishot_joint_window", False):
            from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize

            semantic_images = []
            for visual_slot in chunk.get("multishot_visual_slots", []):
                image = _load_image(str(visual_slot.get("source_path", "")))
                if not torch.is_tensor(image):
                    raise ValueError(f"Multishot semantic image is missing: {visual_slot.get('source_path', '')}")
                semantic_images.append(_resize(image[:1], width, height, "center"))
                manifest.append({"label": f"<Picture {len(semantic_images)}>", "role": "timed_shot_composition"})

            def build_multishot(active_clip):
                av_latent, _ = _empty_av_latent(width, height, frames)
                tokens = active_clip.tokenize(prompt, images=semantic_images)
                conditioning = active_clip.encode_from_tokens_scheduled(tokens)
                return conditioning, av_latent

            result, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                clip, shotplan, build_multishot,
            )
            LOG.info(
                "MiniMax H3 Multi-Shot semantic images | window=%d/%d | pictures=%d | source=authored_slot_intersections",
                int(segment_index) + 1, len(shotplan["chunks"]), len(semantic_images),
            )
        elif task == "t2va":
            result, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                clip,
                shotplan,
                lambda active_clip: MiniMaxH3ImageToVideo.execute(
                    clip=active_clip, vae=video_vae, prompt=prompt,
                    width=width, height=height, length=frames,
                    first_frame=None, last_frame=None,
                ),
            )
        elif task == "i2va":
            if first is None:
                raise ValueError("I2VA requires one opening image in the Shotboard or ref_image_1")
            result, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                clip,
                shotplan,
                lambda active_clip: MiniMaxH3ImageToVideo.execute(
                    clip=active_clip, vae=video_vae, prompt=prompt,
                    width=width, height=height, length=frames,
                    first_frame=first, last_frame=None,
                ),
            )
            manifest.append({"label": "<Picture 1>", "role": "opening_keyframe"})
        elif task == "fl2va":
            external_motion_head = bool(
                shotplan.get("task_mode") == "longvid_continuous_guided"
                and int(segment_index) > 0
                and isinstance(shotplan.get("motion_context_auto_chain"), dict)
                and shotplan["motion_context_auto_chain"].get("enabled")
            )
            if last is None or (
                first is None
                and not isinstance(native_av_context, dict)
                and not external_motion_head
            ):
                raise ValueError("FL2VA requires both opening and final images; connect ref_image_1/ref_image_2 or place two adjacent Shotboard keyframes")
            else:
                result, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                    clip,
                    shotplan,
                    lambda active_clip: MiniMaxH3ImageToVideo.execute(
                        clip=active_clip, vae=video_vae, prompt=prompt,
                        width=width, height=height, length=frames,
                        first_frame=first, last_frame=last,
                    ),
                )
                if isinstance(native_av_context, dict):
                    manifest.extend([
                        {"label": "<Previous AV tail>", "role": "pinned_opening_motion_context"},
                        {"label": "<Picture 2>", "role": "final_keyframe"},
                    ])
                elif external_motion_head:
                    # The downstream upstream-compatible Motion Context node
                    # injects the saved predecessor AV tail after this L2VA
                    # conditioning step.  With no first-frame image, the sole
                    # encoded picture is correctly labelled Picture 1 and is
                    # the destination at the end of this continuation scene.
                    manifest.extend([
                        {"label": "<Previous AV tail>", "role": "downstream_pinned_opening_motion_context"},
                        {"label": "<Picture 1>", "role": "final_keyframe"},
                    ])
                else:
                    manifest.extend([
                        {"label": "<Picture 1>", "role": "opening_keyframe"},
                        {"label": "<Picture 2>", "role": "final_keyframe"},
                    ])
        elif task.startswith("ref2va"):
            shotboard_ref_mode = str(shotplan.get("task_mode", "")).strip().lower()
            slot_lipsync_mode = shotboard_ref_mode in {"ref2vid_lipsync", "lipsync_ref2vid"}
            longvid_lipsync_mode = shotboard_ref_mode == "longvid_ref2vid_lipsync"
            lipsync_mode = slot_lipsync_mode or longvid_lipsync_mode
            roles = _reference_roles(shotplan)
            # In Ref2Vid LipSync an external CineInfoH3 image remains the
            # first-priority reference. A main Shotboard image on the current
            # performance slot is the fallback, even when an older CineInfo
            # node still says `cine_info_h3_only`.
            prompter_paths = shotplan.get("reference_image", {}).get("prompter_paths")
            if (omni.enabled(shotplan) or pika_active(shotplan)):
                omni_images = h3_resources.get("iamccs_h3_omni_image_files", [])
                if omni_images:
                    prompter_paths = [item["path"] for item in omni_images if isinstance(item, dict) and item.get("path")]
            if shotboard_ref_mode == "v2va_face_swap_lora":
                plan_paths = []
            elif isinstance(prompter_paths, list):
                plan_paths = prompter_paths
                external_images = [None] * (9 if (omni.enabled(shotplan) or pika_active(shotplan)) else 4)
                roles = ["subject_identity"] * len(external_images)
            elif slot_lipsync_mode:
                plan_paths = []
                slot_image = str(chunk.get("first_image", "") or "").strip()
                if slot_image:
                    plan_paths.append(slot_image)
            elif longvid_lipsync_mode:
                # External CineInfoH3 ref_image_1 wins; a timeline image guide
                # is only the safe identity fallback.
                plan_paths = _unique_plan_image_paths(shotplan)
            else:
                plan_paths = [] if str(h3_info.get("reference_source", "")) == "cine_info_h3_only" else _unique_plan_image_paths(shotplan)
            refs: dict[str, torch.Tensor] = {}
            omni_media = h3_resources.get("iamccs_h3_omni_media", {}) if (omni.enabled(shotplan) or pika_active(shotplan)) else {}
            if (omni.enabled(shotplan) or pika_active(shotplan)) and len(external_images) == 4:
                external_images += [omni_media.get(f"reference_image_{i}") for i in range(5, 10)]
                roles += ["subject_identity"] * 5
            for index in range(len(external_images)):
                role = roles[index]
                if role == "disabled":
                    continue
                image = external_images[index]
                if not torch.is_tensor(image) and index < len(plan_paths):
                    image = _load_image(plan_paths[index])
                    if isinstance(prompter_paths, list) and not torch.is_tensor(image):
                        raise ValueError(f"IMG Generator: Picture {index + 1} could not be loaded: {plan_paths[index]}")
                    if torch.is_tensor(image):
                        image, resized = _resize_reference_image(image[:1], reference_shotplan, f"ref{index + 1}")
                        resize_reports.append(resized)
                if not torch.is_tensor(image):
                    continue
                ordinal = len(refs) + 1
                refs[f"ref_image_{ordinal}"] = image[:1]
                manifest.append({"label": f"<Picture {ordinal}>", "role": role})

            video_role = str(shotplan.get("reference_video_role", "off") or "off").lower()
            audio_role = str(shotplan.get("reference_audio_role", "off") or "off").lower()
            ref_videos = None
            ref_video_audios = None
            if torch.is_tensor(ref_video) and video_role != "off":
                ref_video, resized = _resize_reference_image(ref_video, reference_shotplan, "ref_video")
                resize_reports.append(resized)
                ref_videos = {"ref_video_1": ref_video}
                if isinstance(ref_video_audio, dict) and not slot_lipsync_mode:
                    ref_video_audios = {"ref_video_audio_1": ref_video_audio}
                    manifest.append({"label": "<Audio 1>", "role": "synchronized_video_audio"})
                elif isinstance(ref_video_audio, dict) and slot_lipsync_mode:
                    LOG.info(
                        "MiniMax H3 Ref2Vid LipSync ignored reference-video soundtrack so the AudioBoard performance remains <Audio 1>"
                    )
                manifest.append({"label": "<Video 1>", "role": video_role})

            ref_audios = None
            active_audio = ref_audio
            voice_pairing_note = ""
            if slot_lipsync_mode:
                lipsync_audio = chunk.get("lipsync_audio")
                if not isinstance(lipsync_audio, dict):
                    raise ValueError("Ref2Vid LipSync chunk has no AudioBoard performance source")
                # v20 parity: the *same* already mixed/rebased AudioBoard
                # object feeds ReferenceToVideo.ref_audio_0 and the later
                # VAEEncodeAudio -> zero-mask -> AV-concat lock. Re-reading a
                # path here could lose lane mixes, trims, gain and silence.
                timeline_chunk_audio = h3_resources.get("iamccs_minimax_h3_chunk_audio")
                timeline_chunk_meta = timeline_chunk_audio.get("_iamccs") if isinstance(timeline_chunk_audio, dict) else None
                if (
                    isinstance(timeline_chunk_audio, dict)
                    and torch.is_tensor(timeline_chunk_audio.get("waveform"))
                    and bool(timeline_chunk_audio.get("iamccs_pre_sliced", False))
                    and isinstance(timeline_chunk_meta, dict)
                    and int(timeline_chunk_meta.get("chunk_index", -1)) == int(segment_index)
                ):
                    active_audio = timeline_chunk_audio
                    LOG.info(
                        "MiniMax H3 REF2VA LipSync uses shared AudioBoard chunk | segment=%d/%d | source=iamccs_minimax_h3_chunk_audio",
                        int(segment_index) + 1,
                        len(shotplan.get("chunks", [])),
                    )
                else:
                    source_path = str(lipsync_audio.get("source_path", "") or "").strip()
                    active_audio = _load_timeline_audio(source_path)
                    if active_audio is None:
                        raise ValueError(f"Ref2Vid LipSync AudioBoard source not found: {source_path or 'empty path'}")
                    active_audio = _audio_slice(
                        active_audio,
                        max(0.0, float(lipsync_audio.get("source_offset_frames", 0)) / H3_FPS),
                        max(1.0 / H3_FPS, float(lipsync_audio.get("duration_frames", frames)) / H3_FPS),
                    )
                    LOG.warning(
                        "MiniMax H3 REF2VA LipSync shared chunk resource was unavailable; using the timeline-file compatibility fallback"
                    )
            if active_audio is None and isinstance(ref_video_audio, dict) and video_role == "off":
                active_audio = ref_video_audio
            if isinstance(active_audio, dict) and (
                slot_lipsync_mode or audio_role != "off" or str(shotplan.get("audio_mode", "")) == "h3_ref2va_audio"
                or ((omni.enabled(shotplan) or pika_active(shotplan)) and h3_resources.get("iamccs_h3_omni_voice_bindings"))
            ):
                # A timeline source was already trimmed to this performance
                # slot above. CineInfoH3 reference audio remains a longer
                # clip and is sliced on the planned global time as before.
                sliced = active_audio if slot_lipsync_mode or (omni.enabled(shotplan) or pika_active(shotplan)) else _audio_slice(
                    active_audio,
                    float(chunk.get("timeline_start_seconds", 0.0)),
                    float(chunk.get("duration_seconds", frames / H3_FPS)),
                )
                ref_audios = {"ref_audio_1": sliced}
                audio_ordinal = 2 if ref_video_audios else 1
                audio_label = f"<Audio {audio_ordinal}>"
                manifest.append({
                    "label": audio_label,
                    "role": "lipsync_timing_source" if slot_lipsync_mode else (audio_role if audio_role != "off" else "driven_audio"),
                })
                voice_picture_index = int(shotplan.get("voice_reference_picture_index", 0) or 0)
                if (omni.enabled(shotplan) or pika_active(shotplan)) and h3_resources.get("iamccs_h3_omni_voice_bindings"):
                    voice_picture_index = 0
                if voice_picture_index > 0:
                    voice_picture_label = f"<Picture {voice_picture_index}>"
                    if any(item["label"] == voice_picture_label for item in manifest):
                        manifest.append({"label": audio_label, "role": f"voice_timbre_for_{voice_picture_label}"})
                        voice_pairing_note = (
                            f"The voice in {audio_label} is the timbre reference for the character shown in "
                            f"{voice_picture_label}; keep that character's dialogue in this voice."
                        )
                    else:
                        LOG.warning(
                            "MiniMax H3 voice cloning: voice_reference_picture_index=%d has no matching %s in this segment",
                            voice_picture_index,
                            voice_picture_label,
                        )
                        voice_pairing_note = ""
                else:
                    voice_pairing_note = ""

            if (omni.enabled(shotplan) or pika_active(shotplan)):
                ref_videos = dict(ref_videos or {})
                ref_video_audios = dict(ref_video_audios or {})
                ref_audios = dict(ref_audios or {})
                for i in range(2, 4):
                    video = omni_media.get(f"reference_video_{i}")
                    if torch.is_tensor(video):
                        ordinal = len(ref_videos) + 1
                        video, resized = _resize_reference_image(video, reference_shotplan, f"ref_video_{ordinal}")
                        ref_videos[f"ref_video_{ordinal}"] = video
                        manifest.append({"label": f"<Video {ordinal}>", "role": "reference_video"})
                        audio = omni_media.get(f"reference_video_audio_{i}")
                        if isinstance(audio, dict):
                            ref_video_audios[f"ref_video_audio_{ordinal}"] = audio
                    audio = omni_media.get(f"reference_audio_{i}")
                    if isinstance(audio, dict):
                        ordinal = len(ref_audios) + len(ref_video_audios) + 1
                        ref_audios[f"ref_audio_{i}"] = audio
                        manifest.append({"label": f"<Audio {ordinal}>", "role": "voice_reference"})
                ref_videos = ref_videos or None
                ref_video_audios = ref_video_audios or None
                for i, item in enumerate(h3_resources.get("iamccs_h3_omni_audio_files", []), 1):
                    if isinstance(item, dict) and item.get("path"):
                        audio = _load_timeline_audio(item["path"])
                        if audio is None:
                            raise ValueError(f"Omni voice file cannot be loaded: {item['path']}")
                        ref_audios[f"ref_audio_{i}"] = audio
                ref_audios = dict(sorted(ref_audios.items())) or None
                manifest = omni.reference_manifest(refs, ref_videos, ref_video_audios, ref_audios)
                labels = {entry["label"] for entry in manifest}
                for binding in h3_resources.get("iamccs_h3_omni_voice_bindings", []):
                    for kind, key in (("Picture", "picture"), ("Audio", "audio")):
                        label = f"<{kind} {int(binding[key])}>"
                        if label not in labels:
                            raise ValueError(f"Omni voice binding needs {label}; connect that reference or disable the binding.")
            multitracks = h3_resources.get("iamccs_h3_multitracks", {})
            if multitracks.get("family") == "ref2va":
                ref_audios = {f"ref_audio_{i}": audio for i, audio in enumerate(multitracks["tracks"], 1)}
                ref_video_audios = None
                manifest = omni.reference_manifest(refs, ref_videos, ref_video_audios, ref_audios)

            if not refs and not ref_videos and not ref_audios and not chunk.get("reference_still"):
                raise ValueError("REF2VA requires at least one enabled image, video, or audio reference")
            prompt = _reference_header(manifest, prompt)
            if voice_pairing_note:
                prompt = f"{prompt}\n\n{voice_pairing_note}"
            result, text_encoder_report = _run_h3_conditioning_with_cpu_fallback(
                clip,
                shotplan,
                lambda active_clip: MiniMaxH3ReferenceToVideo.execute(
                    clip=active_clip,
                    vae=video_vae,
                    audio_vae=audio_vae,
                    prompt=prompt,
                    width=width,
                    height=height,
                    length=frames,
                    ref_image_size=str(shotplan.get("ref_image_size", "match")),
                    ref_images=refs or None,
                    ref_videos=ref_videos,
                    ref_video_audios=ref_video_audios,
                    ref_audios=ref_audios,
                ),
            )
        else:
            raise ValueError(f"Unsupported atomic H3 task: {task}")

        positive, latent = result[0], result[1]
        if external_continuation:
            latent = dict(latent)
            latent["iamccs_external_continuation"] = {
                "context_frames": int(motion_state.get("context_frames", 0) or 0),
                "visible_frames": int(motion_state.get("export_frames", visible_frames) or visible_frames),
                "sample_frames": int(motion_state.get("sample_frames", frames) or frames),
                "preserve_native_audio_prefix": True,
            }
        if extended_active and not extended_conditioning_only:
            if not str(render_id or "").strip():
                raise RuntimeError(
                    "FL2VA Extended AV continuation has no render_id. Start from chunk 1 "
                    "and let Native Checkpoint queue the continuation chunks."
                )
            from . import iamccs_minimax_h3_extended_av as _extended_av
            previous_extended = _extended_av.load_sidecar(
                str(render_id or ""), int(segment_index) - 1
            )
            if previous_extended is None:
                raise RuntimeError(
                    "FL2VA Extended AV could not load the previous RAW AV sidecar. "
                    "Start the render from chunk 1; continuation chunks must not be run independently."
                )
            latent, positive, extended_details = _extended_av.apply_prefix(
                latent, positive, previous_extended, contract=extended_cfg
            )
            if int(extended_details["trim_head_frames"]) != int(motion_state["trim_frames"]):
                raise ValueError("Extended AV parent phase does not match the planned delivery trim. Restart this take from its first segment.")
            motion_state["extended_av_details"] = extended_details
            LOG.info(
                "FL2VA Extended AV masked BEFORE pin applied | chunk=%d/%d | overlap=%df | "
                "video_tokens=%d | audio_ticks=%d | role=extend | pin=masked | mask=%s | "
                "audio_release=%dt | trim_head=%df | decoded_overlap=off",
                int(segment_index) + 1,
                len(shotplan.get("chunks", [])),
                int(extended_details["overlap_frames"]),
                int(extended_details["video_tokens"]),
                int(extended_details["audio_ticks"]),
                str(extended_cfg.get("mask_profile", "exact")),
                int(extended_details.get("audio_release_ticks", 0) or 0),
                int(extended_details.get("trim_head_frames", 0) or 0),
            )
        if latent_tail_active:
            if not str(render_id or "").strip():
                raise RuntimeError(
                    "LONGVID LATENT TAIL Phase 2 continuation chunk has no render_id. "
                    "Start from chunk 1 and let Native Checkpoint queue chunk 2."
                )
            from .iamccs_minimax_h3_continuity import (
                apply_longvid_sampled_latent_tail,
                load_longvid_sampled_latent_tail,
            )
            previous_tail = load_longvid_sampled_latent_tail(
                str(render_id or ""),
                int(segment_index) - 1,
            )
            if previous_tail is None:
                raise RuntimeError(
                    "LONGVID LATENT TAIL Phase 2 could not load the previous sampled latent tail. "
                    "Start the render from chunk 1; do not run continuation chunks manually."
                )
            latent, latent_tail_details = apply_longvid_sampled_latent_tail(
                latent,
                previous_tail,
                tail_frames=latent_tail_context_frames,
            )
            motion_state["latent_tail_details"] = latent_tail_details
            if omni.enabled(shotplan):
                # Omni's distilled student needs the complete inherited video
                # prefix pinned; keep LongVid's audio protect/release policy.
                video_mask, audio_mask = latent["noise_mask"].unbind()
                video_mask = video_mask.clone()
                video_mask[:, :, :int(latent_tail_details["video_tokens"]), :, :] = 0.0
                latent["noise_mask"] = NestedTensor((video_mask, audio_mask))
                latent_tail_details.update(mask_end=0.0, video_mask_end=0.0, omni_video_pin="exact")
                motion_state.update(omni_soft_av=True, run_and_gun_join="soft_av",
                                    soft_video_frames=shotplan["fasth3_omni"]["soft_video_frames"],
                                    soft_audio_ms=shotplan["fasth3_omni"]["soft_audio_ms"])
            LOG.info(
                "MiniMax H3 Latent Tail A/B applied | chunk=%d/%d | tail=%df | "
                "video_tokens=%d | taper=%.2f->%.2f | RGB bridge preserved=yes",
                int(segment_index) + 1,
                len(shotplan.get("chunks", [])),
                int(latent_tail_details["frames"]),
                int(latent_tail_details["video_tokens"]),
                float(latent_tail_details["mask_start"]),
                float(latent_tail_details["mask_end"]),
            )
        if task.startswith("ref2va"):
            meta = positive[0][1] if (
                isinstance(positive, (list, tuple)) and positive and isinstance(positive[0], (list, tuple))
                and len(positive[0]) > 1 and isinstance(positive[0][1], dict)
            ) else {}
            refs = meta.get("minimax_refs") if isinstance(meta, dict) else None
            if not isinstance(refs, list) or not refs:
                raise RuntimeError("REF2VA conditioning did not materialize minimax_refs. Check CineInfoH3 ref_image_1 or the LongVid image guide; refusing an unconditioned fallback.")
            audio_ref_blocks = [item for item in refs if isinstance(item, dict) and str(item.get("kind", "")).lower() in {"audio", "video_audio"}]
            if slot_lipsync_mode and not audio_ref_blocks:
                raise RuntimeError(
                    "Ref2Vid LipSync did not materialize <Audio 1> inside MiniMaxH3ReferenceToVideo. "
                    "The same AudioBoard chunk must condition REF2VA and feed the locked audio latent."
                )
            LOG.info("MiniMax H3 REF2VA references materialized | segment=%d/%d | blocks=%d | audio_blocks=%d | longvid_lipsync=%s",
                     int(segment_index) + 1, len(shotplan.get("chunks", [])), len(refs), len(audio_ref_blocks), longvid_lipsync_mode)
        motion_report = "planned_fl2va_keyframes"
        if isinstance(native_av_context, dict):
            from .iamccs_minimax_h3_continuity import apply_native_av_context
            positive, context_trim, previous_tail_trim, motion_report = apply_native_av_context(
                positive,
                latent,
                video_vae=video_vae,
                audio_vae=audio_vae,
                prepared=native_av_context,
            )
            motion_state.update({
                "active": True,
                "trim_frames": int(context_trim),
                "previous_tail_trim": int(previous_tail_trim),
                "export_frames": int(native_av_context["export_frames"]),
                "sample_frames": int(native_av_context["sample_frames"]),
            })
        # R31 LongVid is a separate, deliberately opt-in execution path.  Its
        # planner has already converted main Shotboard visual/audio slots from
        # the global 24fps timeline into local positions for this legal H3
        # chunk.  Using ComfyUI's stock AddGuide node here keeps the exact H3
        # latent encoding, resizing and audio-crop semantics in one place.
        shotboard_task = str(shotplan.get("task_mode", "") or "").lower()
        guide_events = chunk.get("guides") if shotboard_task in {
            "longvid_guides", "longvid_ref2vid_lipsync", "fl2va_extended_av", "longvid_multishot_hardcut"
        } else []
        applied_guides: list[str] = []
        if isinstance(guide_events, list):
            native_context_frames = (
                int(native_av_context.get("context_frames", 0))
                if isinstance(native_av_context, dict)
                else (
                    int(motion_state.get("context_frames", 0) or 0)
                    if external_continuation
                    else (
                        int(extended_context_frames)
                        if extended_active
                        else (
                            int(latent_tail_context_frames)
                            if latent_tail_active
                            else int(hd_context_prefix_frames)
                        )
                    )
                )
            )
            positioned_bridge_head = (
                max(0, int(chunk.get("trim_head_frames", 0) or 0))
                if shotboard_task in {"longvid_guides", "fl2va_extended_av"} and bool(chunk.get("uses_bridge_first_frame"))
                else 0
            )
            seen_debug_image_hashes: dict[str, str] = {}
            for guide_index, guide in enumerate(guide_events):
                if not isinstance(guide, dict):
                    continue
                kind = str(guide.get("kind", "")).strip().lower()
                source_path = str(guide.get("source_path", "")).strip()
                authored_local_frame = max(0, int(guide.get("local_frame", 0)))
                local_frame = authored_local_frame + native_context_frames + positioned_bridge_head
                guide_id = str(guide.get("id", "guide")).strip() or "guide"
                if kind == "image":
                    image = _load_image(source_path)
                    if image is None:
                        raise ValueError(f"LongVid image guide '{guide_id}' has no source image")
                    LOG.info(
                        "MiniMax H3 GUIDE CANVAS | id=%s | source=%dx%d | target=%dx%d | resize=center_crop | frame=%d",
                        guide_id, int(image.shape[2]), int(image.shape[1]),
                        int(width), int(height), local_frame,
                    )
                    raw_global_frame = guide.get("global_frame", -1)
                    global_frame = int(-1 if raw_global_frame is None else raw_global_frame)
                    chunk_start = int(chunk.get("timeline_start_frame", 0) or 0)
                    expected_authored_local = global_frame - chunk_start if global_frame >= 0 else authored_local_frame
                    mapping_status = "OK" if expected_authored_local == authored_local_frame else "MISMATCH"
                    file_sha256 = _debug_sha256_file(source_path)
                    tensor_fingerprint = _debug_image_fingerprint(image)
                    duplicate_of = seen_debug_image_hashes.get(file_sha256, "") if file_sha256 not in {"", "missing"} else ""
                    if file_sha256 not in {"", "missing"}:
                        seen_debug_image_hashes.setdefault(file_sha256, guide_id)
                    LOG.info(
                        "MiniMax H3 GUIDE DEBUG | chunk=%d/%d | guide_order=%d | id=%s | source=%s | "
                        "file_sha256=%s | pixel_sha256=%s | global_frame=%d | chunk_start=%d | "
                        "authored_local=%d | expected_local=%d | effective_local=%d | native_context=%d | "
                        "bridge_head=%d | terminal_reanchor=%s | continued=%s | map=%s%s",
                        int(segment_index) + 1,
                        len(shotplan.get("chunks", [])),
                        int(guide_index),
                        guide_id,
                        source_path or "<empty>",
                        file_sha256,
                        tensor_fingerprint,
                        global_frame,
                        chunk_start,
                        authored_local_frame,
                        expected_authored_local,
                        local_frame,
                        native_context_frames,
                        positioned_bridge_head,
                        bool(guide.get("terminal_reanchor", False)),
                        bool(guide.get("continued_from_previous_chunk", False)),
                        mapping_status,
                        f" | duplicate_source_of={duplicate_of}" if duplicate_of and duplicate_of != guide_id else "",
                    )
                    if mapping_status != "OK":
                        LOG.warning(
                            "MiniMax H3 GUIDE DEBUG mapping mismatch | id=%s | global=%d | chunk_start=%d | "
                            "planner_local=%d | expected=%d",
                            guide_id, global_frame, chunk_start, authored_local_frame, expected_authored_local,
                        )
                    if local_frame < 0 or local_frame >= int(frames):
                        LOG.warning(
                            "MiniMax H3 GUIDE DEBUG effective frame outside sample | id=%s | effective_local=%d | sample_frames=%d",
                            guide_id, local_frame, int(frames),
                        )
                    if shotboard_task in {"longvid_guides", "fl2va_extended_av"} and bool(guide.get("terminal_reanchor")):
                        # IAMCCS_LONGVID_PIANOSEQUENZA_V2_UPSTREAM_PARITY
                        endpoint_mode = str(
                            shotplan.get("terminal_endpoint_mode", guide.get("terminal_endpoint_mode", "hard_image"))
                            or "hard_image"
                        ).strip().lower()
                        if endpoint_mode == "latent_free":
                            endpoint_mode = "latent_free_closure"
                        if endpoint_mode == "latent_free_closure":
                            from .iamccs_minimax_h3_terminal_closure import attach_terminal_closure
                            latent = attach_terminal_closure(
                                latent, source_path=source_path, frame_idx=local_frame, guide_id=guide_id,
                                chunk_index=int(segment_index), total_chunks=len(shotplan.get("chunks", [])),
                            )
                            applied_guides.append(f"terminal-latent-closure:{guide_id}@{local_frame}")
                            continue
                        # HARD IMAGE and every PIANOSEQUENZA v2 mode deliberately
                        # fall through to stock MiniMaxH3AddGuide.  Pianosequenza
                        # owns the final chunk's *incoming latent transport*, not
                        # the authored terminal image keyframe.
                    positive = MiniMaxH3AddGuide.execute(
                        positive=positive,
                        latent=latent,
                        frame_idx=local_frame,
                        vae=video_vae,
                        image=image,
                    )[0]
                    applied_guides.append(f"image:{guide_id}@{local_frame}")
                    LOG.info(
                        "MiniMax H3 GUIDE DEBUG applied | chunk=%d/%d | id=%s | effective_local=%d | source_sha256=%s",
                        int(segment_index) + 1, len(shotplan.get("chunks", [])), guide_id, local_frame, file_sha256,
                    )
                elif kind == "audio":
                    if shotboard_task in {"longvid_guides", "fl2va_extended_av"} and str(shotplan.get("audio_mode", "")) == "h3_custom_audio_drive":
                        # v20 forced-audio parity: T2VA/I2VA receive source
                        # audio only through VAEEncodeAudio -> zero noise mask
                        # -> AV concat. Audio AddGuide is a different
                        # conditioning mechanism and must not be doubled.
                        applied_guides.append(f"audio-lock-only:{guide_id}@{local_frame}")
                        continue
                    audio = _load_timeline_audio(source_path)
                    if audio is None:
                        raise ValueError(f"LongVid audio guide '{guide_id}' has no source audio")
                    source_offset_seconds = max(0.0, float(guide.get("source_offset_frames", 0)) / H3_FPS)
                    duration_seconds = max(1.0 / H3_FPS, float(guide.get("duration_frames", 1)) / H3_FPS)
                    audio = _audio_slice(audio, source_offset_seconds, duration_seconds)
                    positive = MiniMaxH3AddGuide.execute(
                        positive=positive,
                        latent=latent,
                        frame_idx=local_frame,
                        audio_vae=audio_vae,
                        audio=audio,
                    )[0]
                    applied_guides.append(f"audio:{guide_id}@{local_frame}")
                else:
                    raise ValueError(f"Unsupported LongVid guide kind '{kind}' for '{guide_id}'")
            if applied_guides:
                motion_report += f"; r31_positioned_guides={len(applied_guides)}"
                LOG.info(
                    "MiniMax H3 LongVid AddGuide applied | chunk=%d/%d | %s",
                    int(segment_index) + 1,
                    len(shotplan.get("chunks", [])),
                    ", ".join(applied_guides),
                )
        control_prefix_frames = (
            int(native_av_context.get("context_frames", 0))
            if isinstance(native_av_context, dict)
            else (
                int(motion_state.get("context_frames", 0) or 0)
                if (external_continuation or extended_active) else 0
            )
        )
        model, controlnet_report = _apply_h3_fun_controlnet(
            model,
            cine_linx=cine_linx,
            shotplan=shotplan,
            chunk=chunk,
            video_vae=video_vae,
            target_frames=frames,
            prefix_frames=control_prefix_frames,
        )
        positive, refmod_report = _apply_h3_refmod(positive, shotplan)
        guard_config = shotplan.get("continuity_guard", {})
        if guard_config.get("mode", "off") == "monitor" and shotboard_task == "fl2va_extended_av":
            from .iamccs_h3_continuity_guard import conditioning_identity
            guard_id = conditioning_identity(render_id, segment_index)
            motion_state["continuity_guard_render_id"] = guard_id
        if legacy_actual_output_bridge:
            motion_report += "; legacy_actual_output_bridge_ignored"
        if motion_state["active"] and motion_state.get("strategy") == "reference_motion_carry":
            motion_tail = int(motion_state["carry"]["ref_video"].shape[0])
            motion_report = f"decoded_frame_reference_motion_carry motion_tail={motion_tail}f"
        execution_task = task
        if shotboard_task == "fl2va_extended_av" and task in {"t2va", "i2va"}:
            execution_task = (
                "t2va (EXTEND-style masked EXTEND root)"
                if int(segment_index) == 0
                else "t2va (EXTEND-style masked EXTEND continuation)"
            )
        elif shotboard_task == "longvid_guides" and task in {"t2va", "i2va"}:
            if task == "i2va" and positioned_bridge:
                execution_task = "i2va (LongVid Positioned Guides V2 + generated bridge opening)"
            else:
                execution_task = (
                    "t2va (LongVid positioned guides + locked AudioBoard AV)"
                    if str(shotplan.get("audio_mode", "")) == "h3_custom_audio_drive"
                    else "t2va (LongVid Positioned Guides V2)"
                )
        elif shotboard_task == "longvid_ref2vid_lipsync" and task.startswith("ref2va"):
            execution_task = "ref2va (LongVid positioned guides + locked AudioBoard LipSync)"
        LOG.info(
            "MiniMax H3 conditioning complete | task=%s | shotboard_mode=%s | text_encoder=%s | pre-sampler unload barrier is next",
            execution_task,
            shotboard_task or task,
            text_encoder_report,
        )
        report = (
            f"Atomic H3 conditioning | segment={int(segment_index) + 1}/{len(shotplan['chunks'])} | "
            f"task={task} | frames={frames} | first={'yes' if first is not None else 'no'} | "
            f"last={'yes' if last is not None else 'no'} | refs={len(manifest)} | "
            f"guides={','.join(applied_guides) if applied_guides else 'none'} | "
            f"ref_size={shotplan.get('ref_image_size', 'match')} | "
            f"ref_source={shotplan.get('reference_source', 'backend_sockets_or_legacy_timeline')} | "
            f"pre_resize={';'.join(resize_reports) if resize_reports else 'none'} | "
            f"text_encoder={text_encoder_report} | motion_context={motion_report} | controlnet={controlnet_report} | refmod={refmod_report}"
        )
        return (
            model,
            positive,
            latent,
            first if first is not None else _black(width, height),
            last if last is not None else _black(width, height),
            json.dumps({"task": task, "items": manifest}, ensure_ascii=False, indent=2),
            prompt,
            int(segment_index),
            int(len(shotplan["chunks"])),
            # The Generator removes the native AV-pinned prefix before the
            # checkpoint/concat node sees frames.  Do not make the ordinary
            # FLF cut/overlap path trim it a second time.
            0 if isinstance(native_av_context, dict) else int(chunk.get("trim_head_frames", 0)),
            report,
            motion_state,
        )


class IAMCCS_MiniMaxH3DirectorFLFParityModelRouter(IAMCCS_MiniMaxH3AtomicModelRouter):
    """Stable FL2VA router retained for legacy parity workflows."""


class IAMCCS_MiniMaxH3DirectorFLFParityConditioning(IAMCCS_MiniMaxH3AtomicConditioningBackend):
    """Stable shared-keyframe FL2VA conditioning for legacy parity workflows."""


class IAMCCS_MiniMaxH3GenerationBackendV2:
    """Sigma shift, selected acceleration, sampling, VRAM clean and AV decode."""

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        samplers = list(comfy.samplers.SAMPLER_NAMES)
        schedulers = list(comfy.samplers.SCHEDULER_NAMES)
        if "res_multistep" in samplers:
            samplers.remove("res_multistep")
            samplers.insert(0, "res_multistep")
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
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "chunk_index": ("INT", {"forceInput": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "seed_stride": ("INT", {"default": 1, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100, "step": 1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            },
            "optional": {"motion_state": ("IAMCCS_H3_MOTION_CONTEXT",)},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "LATENT", "INT", "STRING")
    RETURN_NAMES = ("native_frames", "native_audio", "bridge_last_frame", "sampled_latent", "native_fps", "report")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(
        self,
        model,
        positive,
        latent,
        video_vae,
        audio_vae,
        cine_linx,
        chunk_index,
        seed,
        seed_stride,
        steps,
        sampler_name,
        scheduler,
        denoise,
        shift_video,
        shift_audio,
        motion_state=None,
        pika_sampler=None,
        pika_sigmas=None,
    ):
        import nodes as comfy_nodes
        from comfy_extras.nodes_audio import VAEDecodeAudio
        from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, ManualSigmas, RandomNoise, SamplerCustomAdvanced
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

        shotplan = _resolve_shotplan(cine_linx)
        if str(shotplan.get("task_mode", "") or "").strip().lower() == "longvid_masked_loop_guided":
            raise ValueError(
                "MASKED LOOP GUIDED requires IAMCCS_MiniMaxH3MaskedLoopGuidedSampler. "
                "The stable Generation V2 backend will not sample the full long latent directly. "
                "Use the dedicated experimental workflow/branch."
            )
        chunk = _chunk(shotplan, chunk_index)
        lipsync_lock_report = _audit_lipsync_audio_lock(shotplan, latent, int(chunk_index))
        sampling = shotplan.get("sampling") if isinstance(shotplan.get("sampling"), dict) else {}
        # Shotboard schema v3 owns the sampling contract.  The node widgets are
        # retained only so older workflow JSON files remain executable.
        seed = int(sampling.get("seed", seed))
        seed_stride = int(sampling.get("seed_stride", seed_stride))
        steps = int(sampling.get("steps", steps))
        sampler_name = str(sampling.get("sampler_name", sampler_name))
        scheduler = str(sampling.get("scheduler", scheduler))
        denoise = float(sampling.get("denoise", denoise))
        shift_video = float(sampling.get("shift_video", shift_video))
        shift_audio = float(sampling.get("shift_audio", shift_audio))
        sampling_source = str(sampling.get("source", "backend_legacy_fallback"))
        fused_turbo = _fused_turbo_settings(shotplan)
        fused_turbo_active = _is_fused_turbo_preview(shotplan)
        fused_convrot = fused_turbo_active and "convrot" in str(fused_turbo.get("model_name", "")).lower()
        if fused_turbo_active:
            if str(sampler_name).lower() != ("res_multistep" if fused_convrot else "euler") or float(denoise) != 1.0:
                raise ValueError(f"Fused Fast H3 requires {'res_multistep' if fused_convrot else 'Euler'} and denoise 1.0")
            if abs(float(shift_video) - 12.0) > 1e-6 or abs(float(shift_audio) - 3.0) > 1e-6:
                raise ValueError("Fused Fast H3 requires the visible profile shifts: video 12.0 and audio 3.0")
        actual_seed = chunk_seed(sampling, chunk_index, seed, seed_stride)
        seed_contract = sampling.get("seed_policy", "fixed_per_generation")
        conditioning_cleanup = _release_conditioning_models(shotplan, _effective_task(cine_linx, chunk))

        turbo = _turbo_settings(shotplan)
        turbo_requested = str(turbo.get("mode", "off") or "off").lower() != "off" and bool(turbo.get("enabled", True))
        turbo_lora_name = str(turbo.get("lora_name", "") or "").strip()
        try:
            turbo_file_available = bool(turbo_lora_name and folder_paths.get_full_path("loras", turbo_lora_name))
        except Exception:
            turbo_file_available = False
        turbo_compatible, turbo_compatibility_report = _h3_lora_compatibility(turbo_lora_name)
        turbo_enabled = turbo_requested and turbo_file_available and turbo_compatible
        if turbo_requested and not turbo_enabled:
            raise ValueError(f"Turbo cannot run: {turbo_lora_name or 'no LoRA selected'}: {turbo_compatibility_report}. Select a compatible adapter or explicitly apply a native model recipe.")
        if turbo_enabled:
            validate_speed_asset(describe_asset(turbo_lora_name, folder_paths.get_full_path("loras", turbo_lora_name)),
                                 _effective_task(cine_linx, chunk))
        if turbo_enabled and shotplan.get("acceleration") not in TURBO_FUSION_STEPS:
            turbo_mode = str(turbo.get("mode", "off") or "off").lower()
            minimum_steps = 6 if turbo_mode == "ckpt500_6_8" else 8
            if int(steps) < minimum_steps:
                LOG.warning(
                    "MiniMax H3 Turbo %s is normally used at %d or more steps; retaining authored %d (%s)",
                    turbo_mode,
                    minimum_steps,
                    int(steps),
                    turbo_lora_name,
                )
        for speed_settings, role in ((_pdd_settings(shotplan), "pdd"), (_fasth3_settings(shotplan), "fasth3")):
            if speed_settings.get("requested"):
                speed_name = speed_settings.get("lora_name", "")
                speed_path = folder_paths.get_full_path("loras", speed_name) if speed_name else None
                if not speed_path:
                    raise ValueError(f"H3 {role}: missing adapter '{speed_name}'.")
                validate_speed_asset(describe_asset(speed_name, speed_path), _effective_task(cine_linx, chunk), role)
        anyflow = shotplan.get("anyflow2") if shotplan.get("acceleration") == ANYFLOW2_PROFILE else None
        if shotplan.get("acceleration") == ANYFLOW2_PROFILE:
            task = _effective_task(cine_linx, chunk)
            name = str((anyflow or {}).get("lora_name", ""))
            match = ANYFLOW2_NAME.search(name)
            if not match or match[1].lower() != task or (anyflow or {}).get("task") != task:
                raise ValueError("AnyFlow 2.0 needs the corresponding T2VA or Ref2VA LoRA and interval schedule.")
            if not folder_paths.get_full_path("loras", name):
                raise ValueError(f"AnyFlow 2.0 LoRA missing: {name}")
            model = _node_class("AnyFlow2LoraLoader")().load(model, name, 1.0)[0]
        model, pika_report = apply_pika_adapter(model, shotplan, _effective_task(cine_linx, chunk))
        turbo_model, turbo_report = _apply_turbo_lora(model, shotplan)
        fasth3_model, fasth3_report = _apply_fasth3_dense_lora(turbo_model, shotplan)
        pdd_model, pdd_report = _apply_pdd_lora(fasth3_model, shotplan)
        lora_model, secondary_lora_report = _apply_secondary_lora(pdd_model, shotplan, include_vfx=True, chunk_index=chunk_index)
        if turbo_enabled:
            # Apply the selected Turbo LoRA without silently replacing any
            # authored sampler, scheduler or AV shift.  Presets populate those
            # settings for convenience, but the visible Settings values remain
            # the execution truth after a user changes them.
            accelerated, acceleration_report = _accelerate(lora_model, shotplan)
            turbo_sampler_mode = str(turbo.get("sampler_mode", "audio_fixed") or "audio_fixed").lower()
            LOG.info(
                "MiniMax H3 Turbo active | profile=%s | authored sampler=%s+%s | authored shifts=%.3f/%.3f",
                turbo_sampler_mode,
                sampler_name,
                scheduler,
                float(shift_video),
                float(shift_audio),
            )
            active_model = MiniMaxH3SigmaShift.execute(
                model=accelerated,
                shift_video=float(shift_video),
                shift_audio=float(shift_audio),
            )[0]
        else:
            shifted = MiniMaxH3SigmaShift.execute(
                model=lora_model,
                shift_video=float(shift_video),
                shift_audio=float(shift_audio),
            )[0]
            active_model, acceleration_report = _accelerate(shifted, shotplan)

        LOG.info(
            "MiniMax H3 runtime profile | acceleration=%s | fasth3=%s | pdd=%s | turbo=%s",
            acceleration_report,
            fasth3_report,
            pdd_report,
            turbo_report,
        )

        active_model = apply_veda(active_model, shotplan, _effective_task(cine_linx, chunk))
        noise = RandomNoise.execute(noise_seed=actual_seed)[0]
        guider = BasicGuider.execute(model=active_model, conditioning=positive)[0]
        sampler_report = str(sampler_name)
        if anyflow:
            sampler = KSamplerSelect.execute(sampler_name="euler")[0]
            sigmas = _node_class("AnyFlow2Sigmas")().sigmas(4, anyflow["task"])[0]
            sampler_report = f"NVIDIA AnyFlow 2.0 {anyflow['task'].upper()} | Euler · 4 intervals · {anyflow['lora_name']}"
        elif pika_active(shotplan):
            sampler = pika_sampler if pika_sampler is not None else KSamplerSelect.execute(sampler_name="lcm")[0]
            sigmas = pika_sigmas if pika_sigmas is not None else ManualSigmas.execute(sigmas=PIKA_SIGMAS)[0]
            sampler_report = pika_report
            LOG.info("MiniMax H3 Pika sampling | chunk=%d | %s", int(chunk_index) + 1, pika_report)
        elif fused_turbo_active and not fused_convrot:
            sigma_map = {
                "4_step": "0.9999166, 0.9728326, 0.9230769, 0.8, 0.0",
                "6_step": "0.9999166, 0.9868421, 0.9638554, 0.9230769, 0.8695652, 0.8, 0.0",
                "8_step": "1.0, 0.9882352941, 0.9729729730, 0.9523809524, 0.9230769231, 0.8780487805, 0.8, 0.6315789474, 0.0",
            }
            preset = str(fused_turbo.get("sigma_preset", "4_step") or "4_step").lower()
            if preset not in sigma_map:
                raise ValueError(f"Unknown Fused Fast H3 sigma preset: {preset}")
            sampler = KSamplerSelect.execute(sampler_name="euler")[0]
            sigmas = ManualSigmas.execute(sigmas=sigma_map[preset])[0]
            sampler_report = f"Euler + MATLOWAI manual sigmas ({preset})"
        elif turbo_enabled and str(turbo.get("sampler_mode", "audio_fixed")).lower() == "audio_fixed":
            sampler, sampler_report = _turbo_sampler(shotplan)
            sigmas = BasicScheduler.execute(
                model=active_model,
                scheduler=str(scheduler),
                steps=int(steps),
                denoise=float(denoise),
            )[0]
        else:
            sampler = KSamplerSelect.execute(sampler_name=str(sampler_name))[0]
            sigmas = BasicScheduler.execute(
                model=active_model,
                scheduler=str(scheduler),
                steps=int(steps),
                denoise=float(denoise),
            )[0]
        # IAMCCS_LONGVID_PIANOSEQUENZA_V2_UPSTREAM_PARITY
        pianosequenza_report = "off"
        endpoint_mode = str(shotplan.get("terminal_endpoint_mode", "hard_image") or "hard_image").strip().lower()
        two_stage_enabled = bool(shotplan.get("pianosequenza_2stage_enabled", False))
        hd_enabled = bool(endpoint_mode == "pianosequenza_hd")
        if endpoint_mode == "latent_free":
            endpoint_mode = "latent_free_closure"
        if endpoint_mode == "pianosequenza_2stage":
            # Legacy enum migration only. The explicit Settings/PRO boolean is
            # authoritative from v1.9 onward: OFF must always mean one-stage.
            endpoint_mode = "pianosequenza_drift"
            LOG.info(
                "Pianosequenza legacy endpoint migrated to DRIFT | multi_stage_toggle=%s | "
                "explicit boolean remains authoritative",
                bool(two_stage_enabled),
            )
        if endpoint_mode in {
            "pianosequenza_linear", "pianosequenza_drift", "pianosequenza_native",
            "pianosequenza_phase", "pianosequenza_frozen", "pianosequenza_hd",
        } or bool(two_stage_enabled):
            from .iamccs_minimax_h3_terminal_strategies import prepare_pianosequenza_before_sample
            terminal_prepare_mode = endpoint_mode
            positive, latent, active_model, pianosequenza_report = prepare_pianosequenza_before_sample(
                mode=terminal_prepare_mode,
                positive=positive,
                target_latent=latent,
                model=active_model,
                sigmas=sigmas,
                shotplan=shotplan,
                chunk_index=int(chunk_index),
                render_id=(
                    str(motion_state.get("render_id", "") or "")
                    if isinstance(motion_state, dict) else ""
                ),
            )
            guider = BasicGuider.execute(model=active_model, conditioning=positive)[0]
            LOG.info(
                "MiniMax H3 Pianosequenza v2 PRE-SAMPLE | chunk=%d/%d | %s",
                int(chunk_index) + 1, len(shotplan.get("chunks", [])), pianosequenza_report,
            )
        acceleration_mode = str(shotplan.get("acceleration", "native") or "native").lower()
        if bool(hd_enabled):
            if bool(two_stage_enabled):
                LOG.info("PIANOSEQUENZA_HD owns its two-stage contract; separate Multi-Stage Spatial toggle is ignored")
            if acceleration_mode.startswith("iamccs_progressive_"):
                raise RuntimeError(
                    "PIANOSEQUENZA_HD already owns progressive spatial sampling; "
                    "select Native/FastH3/PDD/Sage/low-VRAM acceleration instead of stacking IAMCCS Progressive."
                )
            if acceleration_mode == "matlowai_fused_turbo_manual_sigma":
                raise RuntimeError(
                    "PIANOSEQUENZA_HD has not been validated with the fused full-checkpoint Turbo route; "
                    "use Native/FastH3/PDD-8Step/Sage/low-VRAM."
                )
            from .iamccs_minimax_h3_pianosequenza_2stage import sample_pianosequenza_hd
            import comfy.utils
            sampled, hd_report = sample_pianosequenza_hd(
                model=active_model,
                conditioning=positive,
                sigmas=sigmas,
                latent=latent,
                seed=actual_seed,
                shotplan=shotplan,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
            )
            sampler_report = hd_report
        elif bool(two_stage_enabled):
            if acceleration_mode.startswith("iamccs_progressive_"):
                raise RuntimeError(
                    "Pianosequenza 2 Stage already owns progressive spatial sampling; "
                    "select Native/FastH3/Sage/low-VRAM acceleration instead of stacking IAMCCS Progressive."
                )
            if acceleration_mode == "matlowai_fused_turbo_manual_sigma":
                raise RuntimeError(
                    "Pianosequenza 2 Stage has not been validated with the fused full-checkpoint Turbo route; "
                    "use Native/FastH3/PDD-8Step/Sage/low-VRAM for this mode."
                )
            if acceleration_mode.startswith("pdd"):
                sampling_contract = shotplan.get("sampling") if isinstance(shotplan.get("sampling"), dict) else {}
                total_steps = int(sampling_contract.get("steps", 0) or 0)
                stage_settings = shotplan.get("pianosequenza_2stage_settings") if isinstance(shotplan.get("pianosequenza_2stage_settings"), dict) else {}
                LOG.info(
                    "Pianosequenza 2 Stage PDD-capable route | schedule=%s | stage_count=%s | split_mode=%s | profile=%s | same patched H3 model reused across spatial stages",
                    total_steps,
                    str(stage_settings.get("stage_count", "2_stage")),
                    str(stage_settings.get("split_mode", "auto")),
                    str(stage_settings.get("auto_profile", "balanced")),
                )
            from .iamccs_minimax_h3_pianosequenza_2stage import sample_pianosequenza_2stage
            import comfy.utils
            sampled, two_stage_report = sample_pianosequenza_2stage(
                model=active_model,
                conditioning=positive,
                sigmas=sigmas,
                latent=latent,
                seed=actual_seed,
                shotplan=shotplan,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
            )
            sampler_report = two_stage_report
        elif acceleration_mode.startswith("iamccs_progressive_"):
            from .iamccs_minimax_h3_progressive_spatial import sample_progressive_spatial
            import comfy.utils

            sampled_payload, progressive_report = sample_progressive_spatial(
                noise=noise,
                guider=guider,
                sigmas=sigmas,
                latent=latent,
                acceleration_mode=acceleration_mode,
                seed=actual_seed,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
            )
            sampled = sampled_payload["samples"]
            sampler_report = progressive_report
        else:
            # sampler, sampler_report = h3_move.apply_sampler_override(shotplan, sampler, sampler_report)  # MOVE disabled
            sampled = SamplerCustomAdvanced.execute(
                noise=noise,
                guider=guider,
                sampler=sampler,
                sigmas=sigmas,
                latent_image=latent,
            )[0]

        terminal_closure_report = "off"
        endpoint_mode = str(shotplan.get("terminal_endpoint_mode", "hard_image") or "hard_image").strip().lower()
        if endpoint_mode == "latent_free":
            endpoint_mode = "latent_free_closure"
        from .iamccs_minimax_h3_terminal_closure import (
            build_terminal_closure_latent,
            finalize_terminal_closure,
            get_terminal_closure_contract,
        )
        terminal_closure = get_terminal_closure_contract(latent)
        if terminal_closure is not None and endpoint_mode == "latent_free_closure":
            # IAMCCS_TERMINAL_LATENT_CLOSURE_V1
            # Refine the SAME sampled final-chunk AV latent. There is no new
            # technical chunk and no task-mode transition to T2V/I2V/FL2VA.
            if str(shotplan.get("task_mode", "") or "").strip().lower() != "longvid_guides":
                raise RuntimeError("Terminal Latent Closure is restricted to LongVid Positioned Guides.")
            if int(chunk_index) != len(shotplan.get("chunks", [])) - 1:
                raise RuntimeError("Terminal Latent Closure was attached outside the final technical chunk.")
            if acceleration_mode.startswith("iamccs_progressive_"):
                raise RuntimeError(
                    "Terminal Latent Closure v1 does not compose with Progressive Spatial sampling yet; "
                    "refusing an unvalidated terminal sampling path."
                )

            from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide

            target_image = _load_image(str(terminal_closure.get("source_path", "") or ""))
            if target_image is None:
                raise RuntimeError("Terminal Latent Closure could not reload the authored final image.")
            closure_positive = MiniMaxH3AddGuide.execute(
                positive=positive,
                latent=sampled,
                frame_idx=int(terminal_closure["frame_idx"]),
                vae=video_vae,
                image=target_image,
            )[0]
            closure_latent, closure_guard = build_terminal_closure_latent(sampled, terminal_closure)
            closure_seed = (int(actual_seed) + 0x54434C31) & 0xFFFFFFFFFFFFFFFF
            closure_noise = RandomNoise.execute(noise_seed=closure_seed)[0]
            closure_guider = BasicGuider.execute(model=active_model, conditioning=closure_positive)[0]
            closure_sampler = KSamplerSelect.execute(sampler_name="euler")[0]
            closure_sigmas = BasicScheduler.execute(
                model=active_model,
                scheduler="simple",
                steps=int(terminal_closure.get("steps", 6)),
                denoise=float(terminal_closure.get("denoise", 0.30)),
            )[0]
            closure_sampled = SamplerCustomAdvanced.execute(
                noise=closure_noise,
                guider=closure_guider,
                sampler=closure_sampler,
                sigmas=closure_sigmas,
                latent_image=closure_latent,
            )[0]
            sampled, closure_audit = finalize_terminal_closure(
                sampled,
                closure_sampled,
                closure_guard,
            )
            terminal_closure_report = (
                f"on[{closure_audit}; denoise={float(terminal_closure.get('denoise', 0.30)):.2f}; "
                f"steps={int(terminal_closure.get('steps', 6))}; seed={closure_seed}]"
            )
            LOG.info(
                "MiniMax H3 Terminal Latent Closure v1 | chunk=%d/%d | %s",
                int(chunk_index) + 1,
                len(shotplan.get("chunks", [])),
                terminal_closure_report,
            )
            del (
                target_image,
                closure_positive,
                closure_latent,
                closure_guard,
                closure_noise,
                closure_guider,
                closure_sampler,
                closure_sigmas,
                closure_sampled,
            )

        # IAMCCS_LONGVID_PIANOSEQUENZA_V2_UPSTREAM_PARITY cache-only handoff.
        if endpoint_mode in {
            "pianosequenza_linear", "pianosequenza_drift", "pianosequenza_native",
            "pianosequenza_phase", "pianosequenza_frozen", "pianosequenza_2stage",
        }:
            from .iamccs_minimax_h3_terminal_strategies import cache_penultimate
            _pz_cache_report = cache_penultimate(sampled, shotplan, int(chunk_index))
            if _pz_cache_report not in {"off", "not-penultimate"}:
                LOG.info("MiniMax H3 Pianosequenza v2 cache | %s", _pz_cache_report)
        cleanup_report = "disabled"
        if bool(shotplan.get("vram_clean_before_decode", True)):
            del noise, guider, sampler, sigmas
            cleanup_report = _clean_vram_before_decode()

        decode_vae = select_video_decoder(video_vae, shotplan)
        native_frames = comfy_nodes.VAEDecode().decode(vae=decode_vae, samples=sampled)[0]
        del decode_vae
        guard_report = {"status": "off"}
        guard_config = shotplan.get("continuity_guard", {})
        if guard_config.get("mode", "off") == "monitor" and shotplan.get("task_mode") == "fl2va_extended_av":
            from .iamccs_h3_continuity_guard import process as process_guard, storage as guard_storage
            guard_directory = guard_storage(folder_paths.get_output_directory(), motion_state["continuity_guard_render_id"])
            sampled, native_frames, guard_report = process_guard(
                guard_config, sampled, native_frames, directory=guard_directory, index=int(chunk_index),
                head_frames=int(motion_state.get("trim_frames", 0)),
                visible_frames=int(motion_state["export_frames"]))
            LOG.info("IAMCCS Continuity Guard | chunk=%d | %s | report=%s", int(chunk_index)+1, guard_report["status"], guard_directory)
        native_audio = VAEDecodeAudio.execute(vae=audio_vae, samples=sampled)[0]
        if (
            isinstance(sampled, dict)
            and isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and (str(motion_state.get("method")) == "external_saved_av_continuation" or motion_state.get("omni_soft_av"))
            and str(motion_state.get("run_and_gun_join", "soft_av")) == "soft_av"
        ):
            # Preserve only the small, time-corresponding end of B's hidden AV
            # head. NativeCheckpoint uses it to soften A's outgoing tail while
            # keeping every visible A/B frame and the sampled latent untouched.
            head = max(1, int(motion_state.get("context_frames", 0) or 0))
            requested_video = max(0, min(16, int(motion_state.get("soft_video_frames", 4) or 0)))
            requested_audio_ms = max(0.0, min(100.0, float(motion_state.get("soft_audio_ms", 15.0) or 0.0)))
            requested_audio_frames = int(math.ceil(requested_audio_ms / 1000.0 * H3_FPS))
            requested = max(requested_video, requested_audio_frames)
            kept = min(requested, head, int(native_frames.shape[0]))
            if kept > 0:
                context_images = (
                    native_frames[head - kept:head, ..., :3]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .nan_to_num(nan=0.0, posinf=1.0, neginf=0.0)
                    .clamp_(0.0, 1.0)
                    .mul_(255.0)
                    .round_()
                    .to(dtype=torch.uint8)
                    .contiguous()
                )
                context_audio = None
                if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                    sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                    context_end = max(1, int(round(head * sample_rate / H3_FPS)))
                    context_start = max(0, int(round((head - kept) * sample_rate / H3_FPS)))
                    waveform = native_audio["waveform"][..., context_start:context_end]
                    context_audio = {
                        "waveform": waveform.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                        "sample_rate": sample_rate,
                    }
                sampled["_iamccs_continuation_soft_av"] = {
                    "images_rgb8": context_images,
                    "audio": context_audio,
                    "fps": float(H3_FPS),
                    "frames": int(kept),
                }
        if (
            isinstance(sampled, dict)
            and isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "fl2va_extended_av"
            and isinstance(native_audio, dict)
            and torch.is_tensor(native_audio.get("waveform"))
        ):
            # Phase 9.2 EXTEND Soft-AV AUDIO bridge.  The child raw decode still
            # contains the hidden MASKED head immediately before the visible
            # suffix. Preserve only the FINAL milliseconds of that hidden head:
            # they are the time-corresponding audio state that Run & Gun Soft AV
            # uses to let the outgoing parent converge into the child's own
            # sonic hand before the editorial cut. Video is never touched here.
            _trim_head = max(0, int(motion_state.get("trim_frames", 0) or 0))
            _contract = motion_state.get("extended_av_contract") if isinstance(motion_state.get("extended_av_contract"), dict) else {}
            _soft_ms = max(0.0, min(100.0, float(_contract.get("soft_audio_handover_ms", 15.0) or 0.0)))
            _sr = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
            _head_end = max(0, int(round(_trim_head * _sr / H3_FPS)))
            _soft_samples = max(0, int(round(_soft_ms / 1000.0 * _sr)))
            _head_start = max(0, _head_end - _soft_samples)
            _wave = native_audio["waveform"]
            _head_end = min(_head_end, int(_wave.shape[-1]))
            _head_start = min(_head_start, _head_end)
            if _head_end > _head_start:
                sampled["_iamccs_extended_soft_audio"] = {
                    "waveform": _wave[..., _head_start:_head_end].detach().to(device="cpu", dtype=torch.float32).contiguous(),
                    "sample_rate": int(_sr),
                    "duration_ms": float((_head_end - _head_start) / _sr * 1000.0),
                    "trim_head_frames": int(_trim_head),
                    "policy": "hidden_context_soft_av",
                }
                LOG.info(
                    "FL2VA Extended AV hidden Soft-AV audio context captured | chunk=%d/%d | samples=%d | rate=%d | ms=%.3f",
                    int(chunk_index) + 1, len(shotplan.get("chunks", [])),
                    int(_head_end - _head_start), int(_sr),
                    float((_head_end - _head_start) / _sr * 1000.0),
                )

        if (
            isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "fl2va_extended_av"
        ):
            prefix_frames = max(0, int(motion_state.get("junction_overlap_frames", 0) or 0))
            trim_head = max(0, int(motion_state.get("trim_frames", prefix_frames) or 0))
            export_frames = max(1, int(motion_state.get("export_frames", 0) or 0))
            padding = max(0, int(chunk.get("extended_av_padding_frames", 0) or 0))
            runway = max(0, int(chunk.get("extended_av_boundary_runway_frames", 0) or 0))
            grid_padding = max(0, int(chunk.get("extended_av_grid_padding_frames", max(0, padding - runway)) or 0))
            need = trim_head + export_frames
            if not torch.is_tensor(native_frames) or native_frames.ndim != 4 or int(native_frames.shape[0]) < need:
                raise RuntimeError(
                    "FL2VA Extended AV decoded too few frames for masked-pin trim: "
                    f"decoded={int(native_frames.shape[0]) if torch.is_tensor(native_frames) else 0} "
                    f"need={need} ({trim_head} pinned head + {export_frames} delivered)."
                )
            # EXTEND pinned-head trim semantics: the hard/held prefix is scaffolding,
            # not overlap for the final movie. Deliver only the generated suffix.
            native_frames = native_frames[trim_head:trim_head + export_frames, ...]
            if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                native_audio = dict(native_audio)
                sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                start_sample = max(0, int(round(trim_head * sample_rate / H3_FPS)))
                sample_count = max(1, int(round(export_frames * sample_rate / H3_FPS)))
                native_audio["waveform"] = native_audio["waveform"][..., start_sample:start_sample + sample_count]
            LOG.info(
                "FL2VA Extended AV masked delivery | chunk=%d/%d | sample=%df | pinned_head_trimmed=%df | "
                "delivered=%df | boundary_runway_removed=%df | grid_padding_removed=%df | "
                "padding_removed=%df | decoded_overlap_for_master=0f",
                int(chunk_index) + 1, len(shotplan.get("chunks", [])),
                int(chunk.get("frame_count", 0) or 0), trim_head, export_frames,
                runway, grid_padding, padding,
            )
        elif (
            isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "longvid_latent_tail_experimental"
        ):
            overlap_frames = max(0, int(motion_state.get("junction_overlap_frames", 0) or 0))
            export_frames = max(1, int(motion_state.get("export_frames", 0) or 0))
            if not torch.is_tensor(native_frames) or native_frames.ndim != 4:
                raise RuntimeError("IAMCCS latent-tail junction decoded no usable frames.")
            if bool(motion_state.get("adaptive_guide_window", False)):
                # The previous native AV tail is hidden sampling context.  Remove
                # it before delivery, then keep exactly the new editorial suffix.
                head = overlap_frames
                stop = head + export_frames
                if int(native_frames.shape[0]) < stop:
                    raise RuntimeError(
                        "IAMCCS Adaptive Guide Window decoded too few frames: "
                        f"decoded={int(native_frames.shape[0])} need={stop} "
                        f"({head} context + {export_frames} visible)."
                    )
                native_frames = native_frames[head:stop, ...]
                if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                    native_audio = dict(native_audio)
                    sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                    start_sample = max(0, int(round(head * sample_rate / H3_FPS)))
                    visible_samples = max(1, int(round(export_frames * sample_rate / H3_FPS)))
                    native_audio["waveform"] = native_audio["waveform"][..., start_sample:start_sample + visible_samples]
                LOG.info(
                    "MiniMax H3 ADAPTIVE GUIDE WINDOW delivery | chunk=%d/%d | sample=%df | context_head=%df | visible=%df | padding=%df",
                    int(chunk_index) + 1,
                    len(shotplan.get("chunks", [])),
                    int(chunk.get("frame_count", 0) or 0),
                    head,
                    export_frames,
                    max(0, int(chunk.get("latent_tail_padding_frames", 0) or 0)),
                )
            else:
                if int(native_frames.shape[0]) < export_frames:
                    raise RuntimeError("IAMCCS latent-tail junction decoded too few frames.")
                keep_frames = min(int(native_frames.shape[0]), export_frames + overlap_frames + (1 if timeline_director_native else 0))
                native_frames = native_frames[:keep_frames, ...]
                if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                    native_audio = dict(native_audio)
                    sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                    target_samples = max(1, int(round(keep_frames * sample_rate / H3_FPS)))
                    native_audio["waveform"] = native_audio["waveform"][..., :target_samples]
                LOG.info(
                    "MiniMax H3 latent-tail junction preserved visible overlap | overlap=%df | visible=%df | kept=%df",
                    overlap_frames,
                    export_frames,
                    keep_frames,
                )
        elif (
            isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "pianosequenza_hd"
        ):
            # PIANOSEQUENZA_HD carries the previous native HIGH tail only as
            # hidden denoising context.  Its editorial frames have already been
            # delivered by the preceding chunk, so remove the prefix exactly
            # once and export only the new Shotboard suffix.
            head = max(0, int(motion_state.get("context_frames", 0) or 0))
            export_frames = max(1, int(motion_state.get("export_frames", 0) or 0))
            stop = head + export_frames
            if not torch.is_tensor(native_frames) or native_frames.ndim != 4 or int(native_frames.shape[0]) < stop:
                raise RuntimeError(
                    "PIANOSEQUENZA_HD decoded too few frames for hidden-context delivery: "
                    f"decoded={int(native_frames.shape[0]) if torch.is_tensor(native_frames) else 0} "
                    f"need={stop} ({head} context + {export_frames} visible)."
                )
            native_frames = native_frames[head:stop, ...]
            if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                native_audio = dict(native_audio)
                sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                start_sample = max(0, int(round(head * sample_rate / H3_FPS)))
                visible_samples = max(1, int(round(export_frames * sample_rate / H3_FPS)))
                native_audio["waveform"] = native_audio["waveform"][..., start_sample:start_sample + visible_samples]
            LOG.info(
                "MiniMax H3 PIANOSEQUENZA_HD delivery | chunk=%d/%d | sample=%df | hidden_context=%df | visible=%df",
                int(chunk_index) + 1,
                len(shotplan.get("chunks", [])),
                int(chunk.get("frame_count", 0) or 0),
                head,
                export_frames,
            )
        elif (
            isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "external_saved_av_continuation"
        ):
            head = max(1, int(motion_state.get("context_frames", 0) or 0))
            export_frames = max(1, int(motion_state.get("export_frames", 0) or 0))
            stop = head + export_frames
            if not torch.is_tensor(native_frames) or native_frames.ndim != 4 or int(native_frames.shape[0]) < stop:
                raise RuntimeError(
                    "External AV continuation decoded too few frames for its hidden-context contract: "
                    f"decoded={int(native_frames.shape[0]) if torch.is_tensor(native_frames) else 0}, "
                    f"need={stop} ({head} context + {export_frames} visible)."
                )
            native_frames = native_frames[head:stop, ...]
            if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                native_audio = dict(native_audio)
                sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                start_sample = max(0, int(round(head * sample_rate / H3_FPS)))
                visible_samples = max(1, int(round(export_frames * sample_rate / H3_FPS)))
                native_audio["waveform"] = native_audio["waveform"][..., start_sample:start_sample + visible_samples]
            LOG.info(
                "MiniMax H3 external AV continuation delivery | hidden_context=%df | visible=%df | sample=%df",
                head, export_frames, int(motion_state.get("sample_frames", 0) or 0),
            )
        elif (
            isinstance(motion_state, dict)
            and bool(motion_state.get("active"))
            and str(motion_state.get("method")) == "native_av_context"
        ):
            trim_frames = max(0, int(motion_state.get("trim_frames", 0)))
            export_frames = max(5, int(motion_state.get("export_frames", 0)))
            if not torch.is_tensor(native_frames) or native_frames.ndim != 4 or int(native_frames.shape[0]) <= trim_frames:
                raise RuntimeError("IAMCCS native AV continuity decoded too few frames to remove its pinned context.")
            native_frames = native_frames[trim_frames:trim_frames + export_frames, ...]
            if int(native_frames.shape[0]) != export_frames:
                raise RuntimeError(
                    "IAMCCS native AV continuity could not deliver the planned visible frame count "
                    f"({int(native_frames.shape[0])}/{export_frames})."
                )
            if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                native_audio = dict(native_audio)
                sample_rate = max(1, int(native_audio.get("sample_rate", 32000)))
                start = int(round(trim_frames * sample_rate / H3_FPS))
                length = int(round(export_frames * sample_rate / H3_FPS))
                native_audio["waveform"] = native_audio["waveform"][..., start:start + length]
            LOG.info(
                "MiniMax H3 IAMCCS native AV continuity delivered %df after trimming %df pinned context.",
                export_frames,
                trim_frames,
            )
        if isinstance(native_audio, dict):
            native_audio = dict(native_audio)
            native_audio["iamccs_flf_locked_audio_handles"] = bool(
                str(shotplan.get("continuation_mode", "")) == "flf_image_center_bridges"
                and str(shotplan.get("audio_mode", "")) == "h3_custom_audio_drive"
            )
        if shotplan.get("task_mode") == "v2va_face_swap":
            from .iamccs_h3_face_swap import restore_face_swap, FACE_SWAP_LATENT
            native_frames, native_audio = restore_face_swap(native_frames, native_audio, latent)
            sampled = {key: value for key, value in sampled.items() if key != FACE_SWAP_LATENT}
        if shotplan.get("task_mode") == "v2va_face_swap_lora":
            from .iamccs_h3_character_swap_lora import restore_source_audio
            native_frames, native_audio = restore_source_audio(native_frames, native_audio, cine_linx, shotplan, chunk, chunk_index)
        if shotplan.get("task_mode") == "ref2va_vfx_edit":
            from .iamccs_h3_vfx_edit import restore_audio
            native_frames, native_audio = restore_audio(native_frames, native_audio, cine_linx, chunk)
        if not torch.is_tensor(native_frames) or native_frames.ndim != 4 or native_frames.shape[0] < 1:
            raise RuntimeError("MiniMax H3 video VAE returned no frames")
        if (str(shotplan.get("task_mode", "") or "").strip().lower() == "longvid_multishot_hardcut"
                or omni.enabled(shotplan)):
            visible_frames = max(
                1,
                int(chunk.get("visible_frame_count", chunk.get("requested_frame_count", chunk.get("frame_count", 1))) or 1),
            )
            decoded_frames = int(native_frames.shape[0])
            if decoded_frames < visible_frames:
                raise RuntimeError(
                    "Long Multi-Shot decoded fewer frames than its authored hard-cut interval "
                    f"({decoded_frames}/{visible_frames})."
                )
            if decoded_frames > visible_frames:
                native_frames = native_frames[:visible_frames, ...]
                if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                    native_audio = dict(native_audio)
                    sample_rate = max(1, int(native_audio.get("sample_rate", 32000) or 32000))
                    target_samples = max(1, int(round(visible_frames * sample_rate / H3_FPS)))
                    native_audio["waveform"] = native_audio["waveform"][..., :target_samples]
                LOG.info(
                    "MiniMax H3 Long Multi-Shot editorial crop | chunk=%d/%d | decoded=%df -> visible=%df",
                    int(chunk_index) + 1,
                    len(shotplan.get("chunks", [])),
                    decoded_frames,
                    visible_frames,
                )
        if (
            str(shotplan.get("task_mode", "") or "").strip().lower() == "longvid_guides"
            and isinstance(chunk.get("positioned_guides_v2"), dict)
            and bool(chunk["positioned_guides_v2"].get("enabled"))
        ):
            visible_frames = max(1, int(chunk.get("unique_frames", 0) or 0))
            head_frames = max(0, int(chunk.get("trim_head_frames", 0) or 0))
            hidden_context_frames = 0
            if int(chunk_index) > 0 and bool(chunk.get("latent_tail_adaptive_window", False)):
                hidden_context_frames = max(
                    0, int(chunk.get("latent_tail_context_prefix_frames", 0) or 0)
                )
            elif int(chunk_index) > 0 and bool(chunk.get("pianosequenza_hd_hidden_context", False)):
                hidden_context_frames = max(
                    0, int(chunk.get("pianosequenza_hd_context_prefix_frames", 0) or 0)
                )
            latent_tail_cfg = shotplan.get("longvid_latent_tail")
            latent_tail_overlap = 0
            if (
                int(chunk_index) > 0
                and isinstance(latent_tail_cfg, dict)
                and bool(latent_tail_cfg.get("enabled", False))
                and not bool(chunk.get("latent_tail_adaptive_window", False))
            ):
                latent_tail_overlap = max(
                    0, int(latent_tail_cfg.get("tail_frames", 0) or 0)
                )
            decoded_before_crop = int(native_frames.shape[0])
            if hidden_context_frames:
                # The dedicated Adaptive/HD delivery stage above has already
                # removed the inherited prefix. Do not apply the generic
                # bridge-head crop a second time: the old path expected
                # visible+1 frames after it had already produced exactly the
                # visible suffix, causing 187/188 failures on chunk 2.
                if decoded_before_crop < visible_frames:
                    raise RuntimeError(
                        "LongVid Positioned Guides hidden-context delivery lost visible frames "
                        f"({decoded_before_crop}/{visible_frames})."
                    )
                if decoded_before_crop > visible_frames:
                    native_frames = native_frames[:visible_frames, ...]
                    if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                        native_audio = dict(native_audio)
                        sample_rate = max(1, int(native_audio.get("sample_rate", 32000)))
                        target_samples = max(1, int(round(visible_frames * sample_rate / H3_FPS)))
                        native_audio["waveform"] = native_audio["waveform"][..., :target_samples]
                LOG.info(
                    "MiniMax H3 Positioned Guides post-context contract | chunk=%d/%d | "
                    "delivered=%df | inherited_prefix_already_removed=%df | guide_clock=authored_exact",
                    int(chunk_index) + 1,
                    len(shotplan.get("chunks", [])),
                    visible_frames,
                    hidden_context_frames,
                )
            else:
                # Legacy positioned-guide windows may carry a single decoded
                # bridge head or an explicitly delivered incoming overlap.
                planned_decoded_frames = visible_frames + head_frames + latent_tail_overlap
                if decoded_before_crop < planned_decoded_frames:
                    raise RuntimeError(
                        "LongVid Positioned Guides decoded fewer frames than its Shotboard-visible contract "
                        f"({decoded_before_crop}/{planned_decoded_frames})."
                    )
                if decoded_before_crop > planned_decoded_frames:
                    native_frames = native_frames[:planned_decoded_frames, ...]
                    if isinstance(native_audio, dict) and torch.is_tensor(native_audio.get("waveform")):
                        native_audio = dict(native_audio)
                        sample_rate = max(1, int(native_audio.get("sample_rate", 32000)))
                        target_samples = max(1, int(round(planned_decoded_frames * sample_rate / H3_FPS)))
                        native_audio["waveform"] = native_audio["waveform"][..., :target_samples]
                    LOG.info(
                        "MiniMax H3 Positioned Guides V3 editorial crop | chunk=%d/%d | decoded=%df -> planned=%df "
                        "(visible=%df + bridge_head=%df)",
                        int(chunk_index) + 1,
                        len(shotplan.get("chunks", [])),
                        decoded_before_crop,
                        planned_decoded_frames,
                        visible_frames,
                        head_frames,
                    )
        expected_width = max(1, int(shotplan.get("width", native_frames.shape[2]) or native_frames.shape[2]))
        expected_height = max(1, int(shotplan.get("height", native_frames.shape[1]) or native_frames.shape[1]))
        decoded_width = int(native_frames.shape[2])
        decoded_height = int(native_frames.shape[1])
        resolution_contract = f"requested={expected_width}x{expected_height};decoded={decoded_width}x{decoded_height}"
        if decoded_width != expected_width or decoded_height != expected_height:
            flf_chain = str(task or "").lower() == "fl2va" and len(shotplan.get("chunks", [])) > 1
            if flf_chain:
                native_frames = _fit_decoded_frames_to_canvas(native_frames, expected_width, expected_height)
                resolution_contract += ";aspect_safe_canvas_crop_applied"
                LOG.warning(
                    "MiniMax H3 FLF canvas mismatch | requested=%dx%d | decoded=%dx%d | applied centered aspect-safe crop; never stretched",
                    expected_width, expected_height, decoded_width, decoded_height,
                )
            else:
                LOG.warning(
                    "MiniMax H3 native resolution mismatch | requested=%dx%d | decoded=%dx%d | no implicit IAMCCS resize was applied",
                    expected_width, expected_height, decoded_width, decoded_height,
                )
        else:
            delivery_enabled = bool(shotplan.get("upscale_enabled", False))
            delivery_route = str(shotplan.get("upscale_mode", "off") or "off") if delivery_enabled else "off"
            LOG.info(
                "MiniMax H3 native resolution verified | requested=%dx%d | decoded=%dx%d | native stage preserved | delivery=%s",
                expected_width,
                expected_height,
                decoded_width,
                decoded_height,
                delivery_route,
            )
        bridge_last_frame = native_frames[-1:].detach().clone()

        report = (
            f"Atomic H3 generation | chunk={int(chunk_index) + 1}/{len(shotplan['chunks'])} | "
            f"task={chunk.get('task_mode')} | seed={actual_seed} ({seed_contract}) | {steps} steps | "
            f"{sampler_report}+{scheduler} | turbo={turbo_report} | fasth3={fasth3_report} | pdd={pdd_report} | secondary_lora={secondary_lora_report} | acceleration={acceleration_report} | "
            f"controls={sampling_source} | shifts={shift_video:.2f}/{shift_audio:.2f} | denoise={denoise:.2f} | "
            f"lipsync_lock={lipsync_lock_report} | "
            f"pre_sample_cleanup={conditioning_cleanup} | "
            f"terminal_closure={terminal_closure_report} | "
            f"continuity_guard={guard_report['status']} | "
            f"pre_decode_cleanup={cleanup_report} | native_last_frame=captured | "
            f"resolution={resolution_contract} | "
            f"pianosequenza={pianosequenza_report} | "
            f"motion_context={'on' if isinstance(motion_state, dict) and motion_state.get('active') else 'off'}"
        )
        # return h3_move.finalize((native_frames, native_audio, bridge_last_frame, sampled, H3_FPS, report), motion_state)
        return native_frames, native_audio, bridge_last_frame, sampled, H3_FPS, report


class IAMCCS_MiniMaxH3SequentialLTXLoaderV2:
    """Load the LTX stack only after native H3 frames exist.

    ComfyUI is free to execute independent model loaders ahead of the sampler.
    In a combined H3 -> LTX graph that can make the LTX UNET/CLIP/VAE occupy
    RAM while MiniMax is still sampling.  The IMAGE dependency is an explicit
    execution barrier: H3 must finish its native decode before any LTX file is
    opened.  We also evict the H3 model immediately before the LTX load.
    """

    @staticmethod
    def _input_spec(node_name: str, input_name: str, preferred: str | None = None):
        groups = _node_class(node_name).INPUT_TYPES()
        spec = groups.get("required", {}).get(input_name) or groups.get("optional", {}).get(input_name)
        if spec is None:
            raise RuntimeError(f"Node '{node_name}' has no input '{input_name}'")
        values = spec[0]
        metadata = dict(spec[1]) if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if preferred and isinstance(values, (list, tuple)) and preferred in values:
            metadata["default"] = preferred
        return (values, metadata) if metadata else (values,)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trigger_frames": ("IMAGE",),
                "unet_name": cls._input_spec(
                    "UnetLoaderGGUFAdvanced", "unet_name", "ltx-2.3-22b-dev-Q4_K_S.gguf"
                ),
                "text_encoder_name": cls._input_spec(
                    "DualCLIPLoader", "clip_name1", "gemma_3_12B_it_fp8_e4m3fn.safetensors"
                ),
                "text_projection_name": cls._input_spec(
                    "DualCLIPLoader", "clip_name2", "ltx-2.3_text_projection_bf16.safetensors"
                ),
                "video_vae_name": cls._input_spec(
                    "VAELoaderKJ", "vae_name", "ltx-2.3-22b-dev_video_vae.safetensors"
                ),
                "audio_vae_name": cls._input_spec(
                    "VAELoaderKJ", "vae_name", "ltx-2.3-22b-dev_audio_vae.safetensors"
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE", "STRING")
    RETURN_NAMES = ("model", "clip", "video_vae", "audio_vae", "report")
    FUNCTION = "load_after_h3"
    CATEGORY = CATEGORY

    def load_after_h3(
        self,
        trigger_frames,
        unet_name,
        text_encoder_name,
        text_projection_name,
        video_vae_name,
        audio_vae_name,
        clip_device="cpu",
        video_vae_device="main_device",
        video_vae_dtype="bf16",
        audio_vae_device="cpu",
        audio_vae_dtype="bf16",
    ):
        if not torch.is_tensor(trigger_frames) or trigger_frames.ndim != 4 or trigger_frames.shape[0] < 1:
            raise ValueError("Sequential LTX loader requires decoded native H3 frames")

        import comfy.model_management as model_management

        LOG.info(
            "H3 native decode complete (%d frames); unloading H3 before LTX 2.3 load",
            int(trigger_frames.shape[0]),
        )
        model_management.unload_all_models()
        gc.collect()
        model_management.soft_empty_cache()

        model = _node_class("UnetLoaderGGUFAdvanced")().load_unet(
            unet_name,
            dequant_dtype="default",
            patch_dtype="default",
            patch_on_device=False,
        )[0]
        clip = _node_class("DualCLIPLoader")().load_clip(
            text_encoder_name,
            text_projection_name,
            "ltxv",
            clip_device,
        )[0]
        vae_loader = _node_class("VAELoaderKJ")()
        video_vae = vae_loader.load_vae(video_vae_name, video_vae_device, video_vae_dtype)[0]
        audio_vae = vae_loader.load_vae(audio_vae_name, audio_vae_device, audio_vae_dtype)[0]
        report = (
            f"Sequential LTX load | barrier=after {int(trigger_frames.shape[0])} native H3 frames | "
            f"H3 evicted=yes | unet={unet_name} | clip_device={clip_device} | "
            f"video_vae={video_vae_device}/{video_vae_dtype} | "
            f"audio_vae={audio_vae_device}/{audio_vae_dtype}"
        )
        return model, clip, video_vae, audio_vae, report


def _materialize_conditioning_on_cpu(value):
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _materialize_conditioning_on_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_materialize_conditioning_on_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_materialize_conditioning_on_cpu(item) for item in value)
    return value


def _release_ltx_text_stage() -> str:
    import comfy.model_management as model_management

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model_management.unload_all_models()
    try:
        model_management.cleanup_models()
    except Exception:
        pass
    model_management.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(handle)
            return "unload_all_models + cleanup_models + CUDA cache + Windows working-set trim"
        except Exception as exc:
            LOG.warning("LTX text-stage working-set trim warning: %s", exc)
    return "unload_all_models + cleanup_models + CUDA cache"


class IAMCCS_MiniMaxH3LTXConditioningStageV3:
    """Materialize LTX text conditioning, then destroy Gemma and projection."""

    @classmethod
    def INPUT_TYPES(cls):
        input_spec = IAMCCS_MiniMaxH3SequentialLTXLoaderV2._input_spec
        return {
            "required": {
                "trigger_frames": ("IMAGE",),
                "positive_text": ("STRING", {"default": "high quality 4k", "multiline": True}),
                "negative_text": (
                    "STRING",
                    {
                        "default": "pc game, console game, video game, cartoon, childish, ugly",
                        "multiline": True,
                    },
                ),
                "text_encoder_name": input_spec(
                    "DualCLIPLoader", "clip_name1", "gemma_3_12B_it_fp8_e4m3fn.safetensors"
                ),
                "text_projection_name": input_spec(
                    "DualCLIPLoader", "clip_name2", "ltx-2.3_text_projection_bf16.safetensors"
                ),
                "text_encoder_device": (["default", "cpu"], {"default": "default"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "negative", "report")
    FUNCTION = "encode_and_release"
    CATEGORY = CATEGORY

    def encode_and_release(
        self,
        trigger_frames,
        positive_text,
        negative_text,
        text_encoder_name,
        text_projection_name,
        text_encoder_device="default",
    ):
        if not torch.is_tensor(trigger_frames) or trigger_frames.ndim != 4 or trigger_frames.shape[0] < 1:
            raise ValueError("LTX conditioning stage requires decoded native H3 frames")

        _release_ltx_text_stage()
        LOG.info(
            "LTX phase A start | native_frames=%d | Gemma/projection only | device=%s",
            int(trigger_frames.shape[0]),
            text_encoder_device,
        )
        clip = _node_class("DualCLIPLoader")().load_clip(
            text_encoder_name,
            text_projection_name,
            "ltxv",
            text_encoder_device,
        )[0]
        encoder = _node_class("CLIPTextEncode")()
        try:
            positive = encoder.encode(clip=clip, text=str(positive_text or ""))[0]
            negative = encoder.encode(clip=clip, text=str(negative_text or ""))[0]
            positive = _materialize_conditioning_on_cpu(positive)
            negative = _materialize_conditioning_on_cpu(negative)
        finally:
            del encoder, clip
            cleanup_report = _release_ltx_text_stage()

        report = (
            f"LTX phase A complete | conditioning=materialized on CPU | "
            f"Gemma/projection destroyed=yes | {cleanup_report}"
        )
        LOG.info(report)
        return positive, negative, report


class IAMCCS_MiniMaxH3LTXDenoiseStackLoaderV3:
    """Load LTXAV, VAEs and latent upsampler after Phase A has released text models."""

    @classmethod
    def INPUT_TYPES(cls):
        input_spec = IAMCCS_MiniMaxH3SequentialLTXLoaderV2._input_spec
        upscale_models = folder_paths.get_filename_list("latent_upscale_models")
        upscale_meta = {}
        preferred_upscaler = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
        if preferred_upscaler in upscale_models:
            upscale_meta["default"] = preferred_upscaler
        upscale_spec = (upscale_models, upscale_meta) if upscale_meta else (upscale_models,)
        return {
            "required": {
                "conditioning_ready": ("CONDITIONING",),
                "trigger_frames": ("IMAGE",),
                "unet_name": input_spec(
                    "UnetLoaderGGUFAdvanced", "unet_name", "ltx-2.3-22b-dev-Q4_K_S.gguf"
                ),
                "video_vae_name": input_spec(
                    "VAELoaderKJ", "vae_name", "ltx-2.3-22b-dev_video_vae.safetensors"
                ),
                "audio_vae_name": input_spec(
                    "VAELoaderKJ", "vae_name", "ltx-2.3-22b-dev_audio_vae.safetensors"
                ),
                "upscale_model_name": upscale_spec,
            }
        }

    RETURN_TYPES = ("MODEL", "VAE", "VAE", "LATENT_UPSCALE_MODEL", "STRING")
    RETURN_NAMES = ("model", "video_vae", "audio_vae", "upscale_model", "report")
    FUNCTION = "load_after_conditioning"
    CATEGORY = CATEGORY

    def load_after_conditioning(
        self,
        conditioning_ready,
        trigger_frames,
        unet_name,
        video_vae_name,
        audio_vae_name,
        upscale_model_name,
        video_vae_device="main_device",
        video_vae_dtype="bf16",
        audio_vae_device="cpu",
        audio_vae_dtype="bf16",
    ):
        if not isinstance(conditioning_ready, list) or not conditioning_ready:
            raise ValueError("LTX denoise stage requires materialized conditioning from Phase A")
        if not torch.is_tensor(trigger_frames) or trigger_frames.ndim != 4 or trigger_frames.shape[0] < 1:
            raise ValueError("LTX denoise stage requires decoded native H3 frames")

        cleanup_report = _release_ltx_text_stage()
        LOG.info("LTX phase B start | Gemma/projection absent | loading denoise stack")
        model = _node_class("UnetLoaderGGUFAdvanced")().load_unet(
            unet_name,
            dequant_dtype="default",
            patch_dtype="default",
            patch_on_device=False,
        )[0]
        vae_loader = _node_class("VAELoaderKJ")()
        video_vae = vae_loader.load_vae(video_vae_name, video_vae_device, video_vae_dtype)[0]
        audio_vae = vae_loader.load_vae(audio_vae_name, audio_vae_device, audio_vae_dtype)[0]
        upscale_model = _node_class("LatentUpscaleModelLoader").execute(upscale_model_name)[0]
        report = (
            f"LTX phase B ready | text models absent=yes | unet={unet_name} | "
            f"video_vae={video_vae_name} | audio_vae={audio_vae_name} | "
            f"upscaler={upscale_model_name} | pre_load_cleanup={cleanup_report}"
        )
        LOG.info(report)
        return model, video_vae, audio_vae, upscale_model, report


class IAMCCS_MiniMaxH3OptionalLTXDetailerLoRA:
    """Apply one user-selected LTX finishing LoRA without hardcoded filenames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": False}),
                "lora_name": ("STRING", {"default": ""}),
                "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(self, model, enabled=False, lora_name="", strength=0.6):
        name = str(lora_name or "").strip()
        strength = min(2.0, max(0.0, float(strength or 0.0)))
        if not bool(enabled) or not name or strength == 0.0:
            return model, "LTX detailer LoRA off"
        try:
            path = folder_paths.get_full_path("loras", name)
        except Exception:
            path = None
        if not path:
            LOG.warning("Optional LTX detailer LoRA is unavailable: %s", name)
            return model, f"LTX detailer unavailable ({name}); base LTX path retained"

        import nodes as comfy_nodes

        patched = comfy_nodes.LoraLoaderModelOnly().load_lora_model_only(
            model=model,
            lora_name=name,
            strength_model=strength,
        )[0]
        compatibility_note = ""
        if "ic-lora-detailer" in name.lower():
            compatibility_note = (
                " | compatibility load only: the official IC Detailer reaches its full effect "
                "with the LTX IC conditioning/guiding-latent workflow"
            )
            LOG.warning(
                "LTX IC Detailer %s was loaded as a model-only finishing LoRA; "
                "use the dedicated IC-guided LTX pipeline for its full behavior",
                name,
            )
        return patched, f"LTX detailer LoRA {name}@{strength:.2f}{compatibility_note}"


class IAMCCS_MiniMaxH3RTX4KPost:
    """Optional final RTX VSR pass, requested lazily by the delivery router."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "cine_linx": (SUPERNODE_LINX_TYPE,),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images_4k", "report")
    FUNCTION = "upscale"
    CATEGORY = CATEGORY

    def upscale(self, images, cine_linx):
        if not torch.is_tensor(images) or images.ndim != 4 or images.shape[0] < 1:
            raise ValueError("RTX 4K post expects an IMAGE frame batch")
        shotplan = _resolve_shotplan(cine_linx)
        settings = shotplan.get("upscale_settings") if isinstance(shotplan.get("upscale_settings"), dict) else {}
        target_width = max(256, int(settings.get("target_width", 3840) or 3840))
        target_height = max(256, int(settings.get("target_height", 2160) or 2160))
        if not bool(settings.get("ltx_4k_enabled", False)) or not _is_true_4k_delivery(target_width, target_height):
            return images, "RTX VSR 4K off"

        quality = str(settings.get("ltx_4k_quality", "ULTRA") or "ULTRA").upper()
        if quality not in {"ULTRA", "HIGH", "MEDIUM", "LOW"}:
            quality = "ULTRA"
        source_height = int(images.shape[1])
        source_width = int(images.shape[2])
        scale = max(target_width / max(1, source_width), target_height / max(1, source_height))
        if not 1.0 <= scale <= 4.0:
            raise ValueError(
                f"RTX VSR scale {scale:.3f} is outside the installed node's 1x-4x range "
                f"({source_width}x{source_height} -> {target_width}x{target_height})"
            )

        # NVIDIA Video Effects accepts RGB float32 frames only.  Never convert
        # the full video at once: a 241-frame 1080p input plus its 4K float32
        # output can exceed 28 GiB before LTX caches are counted.  Feed small
        # batches to NvVFX and retain the completed 4K video as CPU float16.
        source_device = str(images.device)
        source_dtype = str(images.dtype)
        if int(images.shape[-1]) < 3:
            raise ValueError(
                f"RTX 4K post expects at least three RGB channels, got shape {tuple(images.shape)}"
            )

        import comfy.model_management as model_management

        model_management.unload_all_models()
        try:
            model_management.cleanup_models()
        except Exception:
            pass
        model_management.soft_empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        source = images[..., :3].detach().to(device="cpu")
        frame_count = int(source.shape[0])
        chunk_size = min(8, frame_count)
        upscaled = torch.empty(
            (frame_count, target_height, target_width, 3),
            device="cpu",
            dtype=torch.float16,
        )
        LOG.info(
            "MiniMax H3 RTX VSR chunked start | %s/%s -> cpu/float16 4K | frames=%d | chunk=%d",
            source_device,
            source_dtype,
            frame_count,
            chunk_size,
        )
        rtx_cls = _node_class("RTXVideoSuperResolution")
        progress = comfy.utils.ProgressBar(frame_count)
        for start in range(0, frame_count, chunk_size):
            end = min(frame_count, start + chunk_size)
            rtx_input = source[start:end].to(dtype=torch.float32).contiguous()
            rtx_input = torch.nan_to_num(
                rtx_input,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp_(0.0, 1.0)
            chunk_output = rtx_cls.execute(
                images=rtx_input,
                scale=float(scale),
                quality=quality,
            )[0]
            if int(chunk_output.shape[2]) != target_width or int(chunk_output.shape[1]) != target_height:
                chunk_output = F.interpolate(
                    chunk_output.permute(0, 3, 1, 2),
                    size=(target_height, target_width),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
            upscaled[start:end].copy_(chunk_output.to(device="cpu", dtype=torch.float16))
            del rtx_input, chunk_output
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            progress.update_absolute(end, frame_count)
            LOG.info("MiniMax H3 RTX VSR progress | %d/%d frames", end, frame_count)
        del source
        gc.collect()
        return (
            upscaled,
            f"RTX VSR {quality} | {source_width}x{source_height} -> {target_width}x{target_height} | "
            f"scale={scale:.3f} | chunk={chunk_size} | output=cpu/float16",
        )


class IAMCCS_MiniMaxH3PostUpscaleControlV2:
    """Resolve the selected post-upscale branch from the Shotboard CineLinX.

    The node deliberately does not load LTX or Wan itself.  It provides the
    chunk-aware values used by the real workflow branches so ComfyUI's lazy
    delivery router can avoid loading either model while upscale is disabled.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "native_frames": ("IMAGE",),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
            },
            "optional": {
                # True preserves every existing per-chunk workflow.  The new
                # master-first graph connects the explicit readiness output.
                "master_ready": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = (
        "IMAGE", "STRING", "INT", "INT", "FLOAT", "INT", "BOOLEAN", "FLOAT", "STRING", "STRING",
        "BOOLEAN", "STRING", "FLOAT", "BOOLEAN", "STRING", "BOOLEAN",
        "INT", "INT", "INT", "INT", "INT",
        "INT", "INT", "FLOAT", "FLOAT", "FLOAT", "INT", "INT", "INT",
        "BOOLEAN",
    )
    RETURN_NAMES = (
        "native_frames",
        "upscale_prompt",
        "stage_target_width",
        "stage_target_height",
        "duration_seconds",
        "upscale_seed",
        "sage_enabled",
        "wan_denoise",
        "selected_mode",
        "report",
        "ltx_detailer_enabled",
        "ltx_detailer_lora_name",
        "ltx_detailer_strength",
        "ltx_4k_enabled",
        "ltx_4k_quality",
        "ltx_seam_safe",
        "ltx_encode_temporal_size",
        "ltx_encode_temporal_overlap",
        "ltx_decode_temporal_size",
        "ltx_decode_temporal_overlap",
        "ltx_decode_spatial_overlap",
        "ltx_looper_temporal_tile_size",
        "ltx_looper_temporal_overlap",
        "ltx_looper_guiding_strength",
        "ltx_looper_overlap_strength",
        "ltx_looper_cond_image_strength",
        "ltx_looper_horizontal_tiles",
        "ltx_looper_vertical_tiles",
        "ltx_looper_spatial_overlap",
        "ltx_looper_available",
    )
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, cine_linx, native_frames, segment_index=0, master_ready=True):
        if not torch.is_tensor(native_frames) or native_frames.ndim != 4:
            raise ValueError("MiniMax H3 post-upscale expects native IMAGE frames")
        shotplan = _resolve_shotplan(cine_linx)
        chunks = shotplan.get("chunks") if isinstance(shotplan.get("chunks"), list) else []
        index = int(segment_index)
        if chunks and not 0 <= index < len(chunks):
            raise IndexError(f"segment_index={index} outside 0..{len(chunks) - 1}")
        chunk = chunks[index] if chunks else {}
        settings = shotplan.get("upscale_settings")
        if not isinstance(settings, dict):
            settings = {}

        raw_mode = str(shotplan.get("upscale_mode", "off") or "off").lower()
        per_chunk_ltx = raw_mode == "ltx23_per_chunk"
        enabled = bool(shotplan.get("upscale_enabled", False)) and bool(master_ready)
        # The physical LTX graph still receives its established `ltx23`
        # selector.  `ltx23_per_chunk` changes source, save and queue policy,
        # not the actual LTX model contract.
        selected_mode = "ltx23" if enabled and per_chunk_ltx else (raw_mode if enabled else "off")
        if selected_mode not in {"off", "ltx23", "wan22_5b"}:
            raise ValueError(f"Unknown MiniMax H3 post-upscale mode: {selected_mode}")

        native_width = int(shotplan.get("width", int(native_frames.shape[2])) or int(native_frames.shape[2]))
        native_height = int(shotplan.get("height", int(native_frames.shape[1])) or int(native_frames.shape[1]))
        delivery_target_width = max(256, int(settings.get("target_width", native_width * 2) or native_width * 2))
        delivery_target_height = max(256, int(settings.get("target_height", native_height * 2) or native_height * 2))
        ltx_4k_requested = bool(settings.get("ltx_4k_enabled", False)) and selected_mode == "ltx23"
        if selected_mode == "ltx23":
            ltx_4k_enabled, stage_target_width, stage_target_height, ltx_4k_resolution_report = _resolve_ltx_4k_stage(
                native_width,
                native_height,
                delivery_target_width,
                delivery_target_height,
                ltx_4k_requested,
            )
        else:
            ltx_4k_enabled = False
            stage_target_width = delivery_target_width
            stage_target_height = delivery_target_height
            ltx_4k_resolution_report = "LTX path not selected"
        prompt_source = (
            settings.get("prompt")
            or (chunk.get("prompt") if per_chunk_ltx else (shotplan.get("global_prompt") if bool(master_ready) else chunk.get("prompt")))
            or shotplan.get("global_prompt")
            or "high quality cinematic video"
        )
        prompt = str(prompt_source).strip()
        native_duration_seconds = max(1, int(native_frames.shape[0])) / H3_FPS
        duration_seconds = (
            native_duration_seconds
            if per_chunk_ltx or bool(master_ready)
            else float(chunk.get("duration_seconds") or native_duration_seconds)
        )
        sampling = shotplan.get("sampling") if isinstance(shotplan.get("sampling"), dict) else {}
        base_seed = int(sampling.get("seed", 0) or 0)
        seed_stride = int(sampling.get("seed_stride", 1) or 1)
        seed_offset = int(settings.get("seed_offset", 10000) or 0)
        upscale_seed = (
            base_seed + (0 if bool(master_ready) and not per_chunk_ltx else index * seed_stride) + seed_offset
        ) & 0xFFFFFFFFFFFFFFFF
        sage_enabled = bool(settings.get("sage", True))
        wan_denoise = min(1.0, max(0.0, float(settings.get("wan_denoise", 0.2) or 0.0)))
        ltx_detailer_enabled = bool(settings.get("ltx_detailer_enabled", False))
        ltx_detailer_lora_name = str(settings.get("ltx_detailer_lora_name", "") or "").strip()
        ltx_detailer_strength = min(2.0, max(0.0, float(settings.get("ltx_detailer_strength", 0.6) or 0.0)))
        ltx_4k_quality = str(settings.get("ltx_4k_quality", "ULTRA") or "ULTRA").upper()
        if ltx_4k_quality not in {"ULTRA", "HIGH", "MEDIUM", "LOW"}:
            ltx_4k_quality = "ULTRA"
        ltx_seam_safe = bool(settings.get("ltx_seam_safe", True))
        encode_temporal_size = int(settings.get("ltx_vae_encode_temporal_size", 500 if ltx_seam_safe else 64))
        encode_temporal_overlap = int(settings.get("ltx_vae_encode_temporal_overlap", 4 if ltx_seam_safe else 8))
        decode_temporal_size = int(settings.get("ltx_vae_decode_temporal_size", 64 if ltx_seam_safe else 16))
        decode_temporal_overlap = int(settings.get("ltx_vae_decode_temporal_overlap", 4 if ltx_seam_safe else 1))
        decode_spatial_overlap = int(settings.get("ltx_vae_decode_spatial_overlap", 4 if ltx_seam_safe else 1))
        looper = settings.get("ltx_looper") if isinstance(settings.get("ltx_looper"), dict) else {}
        looper_tile_size = max(24, min(1000, int(looper.get("temporal_tile_size", 80) or 80)))
        looper_overlap = max(16, min(80, int(looper.get("temporal_overlap", 24) or 24)))
        looper_overlap = min(looper_overlap, max(16, looper_tile_size - 8))
        looper_guiding_strength = min(1.0, max(0.0, float(looper.get("guiding_strength", 1.0) or 0.0)))
        looper_overlap_strength = min(1.0, max(0.0, float(looper.get("overlap_strength", 0.5) or 0.0)))
        looper_cond_image_strength = min(1.0, max(0.0, float(looper.get("cond_image_strength", 1.0) or 0.0)))
        looper_horizontal_tiles = max(1, min(6, int(looper.get("horizontal_tiles", 1) or 1)))
        looper_vertical_tiles = max(1, min(6, int(looper.get("vertical_tiles", 1) or 1)))
        looper_spatial_overlap = max(1, min(8, int(looper.get("spatial_overlap", 1) or 1)))
        # Keep the legacy video-only looper selector false in saved workflows.
        # The queue adapter upgrades the standard AV branch to our tiled sampler.
        looper_available = False
        report = (
            f"H3 post-upscale control | selected={selected_mode} | "
            f"source={'native_full_master' if bool(master_ready) and not per_chunk_ltx else f'chunk_{index + 1}'} | "
            f"native={native_width}x{native_height} -> LTX stage={stage_target_width}x{stage_target_height} "
            f"-> delivery={delivery_target_width}x{delivery_target_height} | "
            f"duration={duration_seconds:.3f}s | seed={upscale_seed} | sage={'on' if sage_enabled else 'off'} | "
            f"detailer={'on' if ltx_detailer_enabled else 'off'}:{ltx_detailer_lora_name or 'none'}@{ltx_detailer_strength:.2f} | "
            f"seam_safe={'on' if ltx_seam_safe else 'off'} | rtx_4k={'on' if ltx_4k_enabled else 'off'}:{ltx_4k_quality} "
            f"| sampler=IAMCCS_LTX_tiled_AV "
            f"{looper_tile_size}/{looper_overlap}@{looper_overlap_strength:.2f} "
            f"({ltx_4k_resolution_report}) | "
            f"wan_denoise={wan_denoise:.2f} | lazy=yes"
        )
        LOG.info(report)
        return (
            native_frames,
            prompt,
            stage_target_width,
            stage_target_height,
            duration_seconds,
            upscale_seed,
            sage_enabled,
            wan_denoise,
            selected_mode,
            report,
            ltx_detailer_enabled,
            ltx_detailer_lora_name,
            ltx_detailer_strength,
            ltx_4k_enabled,
            ltx_4k_quality,
            ltx_seam_safe,
            encode_temporal_size,
            encode_temporal_overlap,
            decode_temporal_size,
            decode_temporal_overlap,
            decode_spatial_overlap,
            looper_tile_size,
            looper_overlap,
            looper_guiding_strength,
            looper_overlap_strength,
            looper_cond_image_strength,
            looper_horizontal_tiles,
            looper_vertical_tiles,
            looper_spatial_overlap,
            looper_available,
        )


class IAMCCS_MiniMaxH3DeliveryRouterV2:
    """Lazy upscale selection plus optional RIFE, preserving the native bridge."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cine_linx": (SUPERNODE_LINX_TYPE,),
                "native_frames": ("IMAGE",),
                "native_audio": ("AUDIO",),
                "bridge_last_frame": ("IMAGE",),
            },
            "optional": {
                "master_ready": ("BOOLEAN", {"default": True}),
                "ltx23_upscaled_frames": ("IMAGE", {"lazy": True}),
                "ltx23_4k_frames": ("IMAGE", {"lazy": True}),
                "wan22_upscaled_frames": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "INT", "STRING", "STRING")
    RETURN_NAMES = ("delivery_frames", "audio", "bridge_last_frame", "delivery_fps", "upscale_applied", "report")
    FUNCTION = "route"
    CATEGORY = CATEGORY

    @staticmethod
    def _selected_upscale_input(cine_linx, master_ready=True, native_frames=None):
        if not bool(master_ready):
            return None
        shotplan = _resolve_shotplan(cine_linx)
        if not bool(shotplan.get("upscale_enabled", False)):
            return None
        mode = str(shotplan.get("upscale_mode", "off") or "off").lower()
        if mode == "ltx23":
            settings = shotplan.get("upscale_settings") if isinstance(shotplan.get("upscale_settings"), dict) else {}
            target_width = max(256, int(settings.get("target_width", 0) or 0))
            target_height = max(256, int(settings.get("target_height", 0) or 0))
            native_width = int(shotplan.get("width", 0) or 0)
            native_height = int(shotplan.get("height", 0) or 0)
            if torch.is_tensor(native_frames) and native_frames.ndim == 4:
                native_width = int(native_frames.shape[2])
                native_height = int(native_frames.shape[1])
            native_width = max(1, native_width)
            native_height = max(1, native_height)
            effective_4k, _, _, _ = _resolve_ltx_4k_stage(
                native_width,
                native_height,
                target_width,
                target_height,
                bool(settings.get("ltx_4k_enabled", False)),
            )
            if effective_4k:
                return "ltx23_4k_frames"
            return "ltx23_upscaled_frames"
        if mode == "wan22_5b":
            return "wan22_upscaled_frames"
        return None

    def check_lazy_status(
        self,
        cine_linx,
        native_frames,
        native_audio,
        bridge_last_frame,
        master_ready=True,
        ltx23_upscaled_frames=None,
        ltx23_4k_frames=None,
        wan22_upscaled_frames=None,
        **kwargs,
    ):
        selected = self._selected_upscale_input(cine_linx, master_ready, native_frames)
        if selected == "ltx23_upscaled_frames" and ltx23_upscaled_frames is None:
            return [selected]
        if selected == "ltx23_4k_frames" and ltx23_4k_frames is None:
            return [selected]
        if selected == "wan22_upscaled_frames" and wan22_upscaled_frames is None:
            return [selected]
        return []

    @staticmethod
    def _rife(frames: torch.Tensor, mode: str):
        if mode == "off":
            return frames, H3_FPS, "RIFE off"
        rife_cls = _node_class("RIFE VFI")
        if mode == "rife_48fps":
            output = rife_cls().vfi(
                ckpt_name="rife49.pth",
                frames=frames,
                clear_cache_after_n_frames=5,
                multiplier=2,
                fast_mode=True,
                ensemble=True,
                scale_factor=1.0,
            )[0]
            return output, 48, "RIFE 2x -> 48 fps"
        if mode == "rife_60fps":
            dense = rife_cls().vfi(
                ckpt_name="rife49.pth",
                frames=frames,
                clear_cache_after_n_frames=5,
                multiplier=5,
                fast_mode=True,
                ensemble=True,
                scale_factor=1.0,
            )[0]
            # RIFE creates the exact 120 fps temporal lattice. Taking every
            # second frame produces a true 60 fps lattice without changing the
            # H3 generation clock or the native last-frame bridge.
            output = dense[::2]
            if (int(dense.shape[0]) - 1) % 2:
                output = torch.cat([output, dense[-1:]], dim=0)
            return output, 60, "RIFE 5x lattice -> 60 fps decimation"
        raise ValueError(f"Unknown RIFE mode: {mode}")

    def route(
        self,
        cine_linx,
        native_frames,
        native_audio,
        bridge_last_frame,
        master_ready=True,
        ltx23_upscaled_frames=None,
        ltx23_4k_frames=None,
        wan22_upscaled_frames=None,
    ):
        shotplan = _resolve_shotplan(cine_linx)
        selected = self._selected_upscale_input(shotplan, master_ready, native_frames)
        settings = shotplan.get("upscale_settings") if isinstance(shotplan.get("upscale_settings"), dict) else {}
        delivery_target_width = max(256, int(settings.get("target_width", int(native_frames.shape[2])) or int(native_frames.shape[2])))
        delivery_target_height = max(256, int(settings.get("target_height", int(native_frames.shape[1])) or int(native_frames.shape[1])))
        exact_delivery_report = "not required"
        if selected == "ltx23_upscaled_frames":
            if not torch.is_tensor(ltx23_upscaled_frames):
                raise ValueError("Shotboard enabled LTX 2.3 upscale, but the lazy LTX output is not connected")
            delivery, exact_delivery_report = _resize_frames_exact_cpu(
                ltx23_upscaled_frames,
                delivery_target_width,
                delivery_target_height,
            )
            upscale_report = "LTX 2.3"
        elif selected == "ltx23_4k_frames":
            if not torch.is_tensor(ltx23_4k_frames):
                raise ValueError("Shotboard enabled RTX VSR 4K after LTX, but the lazy 4K output is not connected")
            delivery, exact_delivery_report = _resize_frames_exact_cpu(
                ltx23_4k_frames,
                delivery_target_width,
                delivery_target_height,
            )
            upscale_report = "LTX 2.3 + RTX VSR 4K"
        elif selected == "wan22_upscaled_frames":
            if not torch.is_tensor(wan22_upscaled_frames):
                raise ValueError("Shotboard enabled Wan 2.2 5B upscale, but the lazy Wan output is not connected")
            delivery = wan22_upscaled_frames
            upscale_report = "Wan 2.2 5B"
        else:
            delivery = native_frames
            upscale_report = "off/native"

        post_upscale_cleanup = "not required"
        if upscale_report != "off/native":
            # Cleanup belongs here, after the lazy branch has actually been
            # selected and decoded.  An OUTPUT_NODE inside an LTX/Wan
            # subgraph is not lazy in ComfyUI and would force that entire
            # branch to execute even when Shotboard upscale is disabled.
            import comfy.model_management as model_management

            model_management.unload_all_models()
            gc.collect()
            model_management.soft_empty_cache()
            post_upscale_cleanup = "models unloaded after selected upscale"

        rife_mode = str(shotplan.get("rife_mode", "off") or "off").lower()
        delivery, delivery_fps, rife_report = self._rife(delivery, rife_mode)
        report = (
            f"H3 delivery route | upscale={upscale_report} | {rife_report} | "
            f"bridge=last native H3 frame before upscale/RIFE | exact={exact_delivery_report} | "
            f"lazy_upscale=yes | {post_upscale_cleanup}"
        )
        return delivery, native_audio, bridge_last_frame, int(delivery_fps), upscale_report, report



class IAMCCS_MiniMaxH3PikaFlexGeneration(IAMCCS_MiniMaxH3GenerationBackendV2):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema["required"]["pika_sampler"] = ("SAMPLER",)
        schema["required"]["pika_sigmas"] = ("SIGMAS",)
        return schema


NODE_CLASS_MAPPINGS = {
    "IAMCCS_H3MultitrackAudioRouter": IAMCCS_H3MultitrackAudioRouter,
    "IAMCCS_MiniMaxH3PikaFlexGeneration": IAMCCS_MiniMaxH3PikaFlexGeneration,
    "IAMCCS_MiniMaxH3PikaFlexLazyRouter": IAMCCS_MiniMaxH3PikaFlexLazyRouter,
    "IAMCCS_MiniMaxH3AtomicModelRouter": IAMCCS_MiniMaxH3AtomicModelRouter,
    "IAMCCS_MiniMaxH3AtomicConditioningBackend": IAMCCS_MiniMaxH3AtomicConditioningBackend,
    "IAMCCS_MiniMaxH3DirectorFLFParityModelRouter": IAMCCS_MiniMaxH3DirectorFLFParityModelRouter,
    "IAMCCS_MiniMaxH3DirectorFLFParityConditioning": IAMCCS_MiniMaxH3DirectorFLFParityConditioning,
    "IAMCCS_MiniMaxH3GenerationBackendV2": IAMCCS_MiniMaxH3GenerationBackendV2,
    "IAMCCS_MiniMaxH3SequentialLTXLoaderV2": IAMCCS_MiniMaxH3SequentialLTXLoaderV2,
    "IAMCCS_MiniMaxH3LTXConditioningStageV3": IAMCCS_MiniMaxH3LTXConditioningStageV3,
    "IAMCCS_MiniMaxH3LTXDenoiseStackLoaderV3": IAMCCS_MiniMaxH3LTXDenoiseStackLoaderV3,
    "IAMCCS_MiniMaxH3OptionalLTXDetailerLoRA": IAMCCS_MiniMaxH3OptionalLTXDetailerLoRA,
    "IAMCCS_MiniMaxH3RTX4KPost": IAMCCS_MiniMaxH3RTX4KPost,
    "IAMCCS_MiniMaxH3PostUpscaleControlV2": IAMCCS_MiniMaxH3PostUpscaleControlV2,
    "IAMCCS_MiniMaxH3DeliveryRouterV2": IAMCCS_MiniMaxH3DeliveryRouterV2,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "IAMCCS_MiniMaxH3AtomicModelRouter": "MiniMax H3 Atomic FL2VA / REF2VA Model Router",
    "IAMCCS_MiniMaxH3AtomicConditioningBackend": "MiniMax H3 Atomic Shotboard Conditioning",
    "IAMCCS_MiniMaxH3DirectorFLFParityModelRouter": "MiniMax H3 FLF Legacy Parity Router",
    "IAMCCS_MiniMaxH3DirectorFLFParityConditioning": "MiniMax H3 FLF Legacy Parity Conditioning",
    "IAMCCS_MiniMaxH3GenerationBackendV2": "MiniMax H3 Generation V2 (Acceleration + Clean Decode)",
    "IAMCCS_MiniMaxH3SequentialLTXLoaderV2": "MiniMax H3 -> LTX Sequential Loader V2",
    "IAMCCS_MiniMaxH3LTXConditioningStageV3": "MiniMax H3 -> LTX Phase A - Gemma Conditioning + Destroy",
    "IAMCCS_MiniMaxH3LTXDenoiseStackLoaderV3": "MiniMax H3 -> LTX Phase B - Denoise Stack After Barrier",
    "IAMCCS_MiniMaxH3OptionalLTXDetailerLoRA": "MiniMax H3 Optional LTX Detailer LoRA",
    "IAMCCS_MiniMaxH3RTX4KPost": "MiniMax H3 RTX VSR 4K Post",
    "IAMCCS_MiniMaxH3PostUpscaleControlV2": "MiniMax H3 Post-Upscale Control V2 (LTX / Wan)",
    "IAMCCS_MiniMaxH3DeliveryRouterV2": "MiniMax H3 Delivery V2 (Lazy Upscale + RIFE)",
}
