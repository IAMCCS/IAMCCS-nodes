# SPDX-License-Identifier: GPL-3.0-or-later
"""Detach inactive R49 dependencies before ComfyUI validates a queued prompt."""

from .iamccs_h3_pika_flex import PROFILE as PIKA_PROFILE
from .iamccs_h3_swap_video import _input_link_id


_PLANNER = "IAMCCS_MiniMaxH3ShotPlanner"
_SETTINGS = "IAMCCS_ShotboardH3SettingsPro"
_INPUT = "IAMCCS_CineH3Input"
_PIKA_ROUTER = "IAMCCS_MiniMaxH3PikaFlexLazyRouter"
_MEDIA_STAGES = {
    "IAMCCS_H3VFXInput", "IAMCCS_MiniMaxH3AudioTimelineMixR21",
    "IAMCCS_CineH3AudioBus", "IAMCCS_CineInfoH3V2V",
    "IAMCCS_CineInfoH3", "IAMCCS_H3FaceSwapInput",
}
_FL2VA = {"t2va", "t2va_continuous", "i2va", "fl2va", "fl2va_stable",
          "fl2va_continuous", "fl2va_extended_av"}
_REF2VA = {"ref2va", "ref2va_vfx_edit", "ref2vid_lipsync",
           "v2va_face_swap", "v2va_face_swap_lora", "v2va_object_swap"}
_EXPLICIT_MODES = _FL2VA | _REF2VA | {
    "v2va_controlnet", "longvid_multishot_hardcut", "longvid_keyframe_continuous",
    "pianosequenza_true_long", "keyframe_joint_native", "latent_go_ahead",
    "longvid_motion_context", "longvid_continuous_guided", "longvid_masked_loop_guided",
    "guided_av_loop_experimental", "reference_image",
}
_CONTINUITY_INPUT = {
    "longvid_keyframe_continuous": "continuous",
    "pianosequenza_true_long": "continuous",
    "longvid_masked_loop_guided": "continuous",
    "guided_av_loop_experimental": "guided",
    "latent_go_ahead": "latentgoahead",
}
_REFERENCE_MEDIA = {"reference_video", "reference_video_audio", "reference_audio"} | {
    f"reference_image_{index}" for index in range(1, 10)
} | {
    f"reference_{kind}_{index}" for kind in ("video", "video_audio", "audio") for index in (2, 3)
}
_DELIVERY_INPUT = {
    "off": "native_or_windowed_path", "h3_pixel_refine": "native_or_windowed_path",
    "rtx_final": "rtx_final_path", "pixel_tiled_low_vram": "rtx_final_path",
    "h3_fast_latent_2pass": "fast_path", "h3_ultimate_tiled": "fast_path",
    "ltx23": "master_path", "ltx23_per_chunk": "master_path",
}


def _settings_for(prompt, node):
    """Resolve Settings through this router's own CineLinX and Shotboard."""
    seen = set()
    link = node["inputs"].get("cine_linx")
    override = None
    while (key := _input_link_id(link)) in prompt and key not in seen and link[1] == 0:
        seen.add(key)
        source = prompt[key]
        kind, inputs = source.get("class_type"), source["inputs"]
        if kind == _PLANNER:
            bridge = prompt.get(_input_link_id(inputs.get("cine_linx")), {})
            if bridge.get("class_type") == _INPUT:
                settings_id = _input_link_id(bridge["inputs"].get("iamccs_h3_settings"))
                if prompt.get(settings_id, {}).get("class_type") == _SETTINGS:
                    return key, settings_id, override
            break
        if kind not in _MEDIA_STAGES:
            break
        if kind == "IAMCCS_CineInfoH3":
            override = inputs.get("task_override", "from_shotboard")
        link = inputs.get("cine_linx")
    return None


def _model_family(mode, settings, board, override):
    # Automatic, mixed, and external-continuation takes may use more than one
    # model across their chunks. Keep every potentially requested family.
    if mode == "ref2va" and settings.get("h3_omni_enabled") is True:
        return "omni"
    if settings.get("h3_continuation_enabled") is True:
        return None
    if settings.get("acceleration") == "matlowai_fused_turbo_manual_sigma":
        return "fused"
    if override in ("t2va", "i2va", "fl2va", "ref2va") and mode in _FL2VA | _REF2VA:
        return "ref2va" if override == "ref2va" else "fl2va"
    if override not in (None, "from_shotboard"):
        return None
    if mode == "ref2va":
        duration = settings.get("duration_seconds", board.get("duration_seconds"))
        if not isinstance(duration, (int, float)) or duration > 15:
            return None
    if mode in _FL2VA and board.get("audio_mode") == "h3_ref2va_audio":
        # The audio route can compile reference-conditioned chunks even if
        # the public generation mode belongs to the FL2VA family.
        return None
    if mode in _FL2VA or mode == "v2va_controlnet":
        return "fl2va"
    if mode in _REF2VA:
        return "ref2va"
    return None


def _inactive_assets(mode, route, settings, family):
    acceleration = settings.get("acceleration")
    acceleration = acceleration if isinstance(acceleration, str) else None
    inactive = set()
    groups = (
        (settings.get("h3_open_refine_enabled") is False, {
            "h3_open_refine_lora_name", "h3_open_refine_distill_lora_name", "h3_open_refine_model_name",
        }),
        (route in _DELIVERY_INPUT and route not in {"h3_fast_latent_2pass", "h3_ultimate_tiled", "h3_pixel_refine"},
         {"h3_upres_model_name"}),
        (route in _DELIVERY_INPUT and route != "pixel_tiled_low_vram", {"h3_pixel_tiled_model_name"}),
        (settings.get("ltx_detailer_enabled") is False or
         (route in _DELIVERY_INPUT and not route.startswith("ltx23")), {"ltx_detailer_lora_name"}),
        (mode in _EXPLICIT_MODES and mode != "v2va_face_swap", {"h3_faceswap_birefnet_model"}),
        (mode in _EXPLICIT_MODES and mode != "v2va_face_swap_lora", {"h3_swap_lora_name", "h3_swap_realism_lora_name"}),
        (mode in _EXPLICIT_MODES and mode != "ref2va_vfx_edit", {"h3_vfx_lora_name"}),
        (isinstance(acceleration, str) and acceleration != "matlowai_fused_turbo_manual_sigma", {"fused_turbo_model_name"}),
        (settings.get("turbo_mode") == "off" and acceleration not in {"fasth3_dense_6step", "h3_sla"},
         {"turbo_lora_name"}),
        (acceleration in {"native", PIKA_PROFILE, "matlowai_fused_turbo_manual_sigma"}, {"pdd_lora_name"}),
        (settings.get("secondary_lora_enabled") is False, {"secondary_lora_name"}),
        (mode in _EXPLICIT_MODES - {"v2va_controlnet"} and settings.get("h3_controlnet_enabled") is False,
         {"h3_controlnet_name"}),
        (acceleration == PIKA_PROFILE and family == "fl2va", {"pika_flex_ref2va_lora"}),
        (acceleration == PIKA_PROFILE and family == "ref2va", {"pika_flex_fl2va_lora"}),
        (isinstance(acceleration, str) and acceleration != PIKA_PROFILE,
         {"pika_flex_fl2va_lora", "pika_flex_ref2va_lora"}),
    )
    for disabled, fields in groups:
        if disabled:
            inactive.update(fields)
    return inactive


def _ancestors(prompt, roots):
    seen = set()
    pending = list(roots)
    while pending:
        key = pending.pop()
        if key in seen or key not in prompt:
            continue
        seen.add(key)
        pending.extend(map(_input_link_id, prompt[key]["inputs"].values()))
    return seen


def prepare_r49_prompt(data, *, node_classes=None):
    """Compile a request-local graph. The workflow in extra_data stays reusable."""
    prompt = data.get("prompt")
    if not isinstance(prompt, dict) or not all(
        isinstance(node, dict) and isinstance(node.get("inputs"), dict)
        for node in prompt.values()
    ):
        return data
    # Leave partial execution explicit. A selected branch preview can be the
    # intended output even when Settings PRO points to another delivery route.
    if data.get("partial_execution_targets"):
        return data
    routers = [node for node in prompt.values() if node.get("class_type") == _PIKA_ROUTER]
    if len(routers) != 1 or (context := _settings_for(prompt, routers[0])) is None:
        return data
    if node_classes is None:
        import nodes
        node_classes = nodes.NODE_CLASS_MAPPINGS
    roots = {
        key for key, node in prompt.items()
        if getattr(node_classes.get(node.get("class_type")), "OUTPUT_NODE", False)
    }
    if not roots:
        return data

    prompt = {key: {**node, "inputs": dict(node["inputs"])} for key, node in prompt.items()}
    board_id, settings_id, override = context
    board = prompt[board_id]["inputs"]
    settings = prompt[settings_id]["inputs"]
    mode = settings.get("task_mode", board.get("task_mode"))
    mode = mode if isinstance(mode, str) else None
    upscale = settings.get("upscale_enabled", board.get("upscale_enabled"))
    route = settings.get("upscale_mode", board.get("upscale_mode")) if upscale is True else None
    if upscale is False:
        route = "off"
    route = route if isinstance(route, str) else None
    family = _model_family(mode, settings, board, override)
    continuity = _CONTINUITY_INPUT.get(mode)
    if mode in _EXPLICIT_MODES - {"fl2va_continuous", "longvid_continuous_guided", "reference_image"}:
        continuity = continuity or "r42"
    bypass = {}

    def detach(inputs, names):
        for name in names:
            inputs.pop(name, None)

    for key, node in prompt.items():
        kind, inputs = node.get("class_type"), node["inputs"]
        if kind == "ComfySwitchNode":
            switch = inputs.get("switch")
            control = prompt.get(_input_link_id(switch), {})
            if (control.get("class_type") == "IAMCCS_MiniMaxH3OpenRefineControl"
                    and switch[1] == 0 and settings.get("h3_open_refine_enabled") is False
                    and _settings_for(prompt, control) == context):
                bypass[key] = inputs.get("on_false")
            continue
        if (kind == "IAMCCS_CineH3FunControlInput" and _input_link_id(inputs.get("cine_linx")) == settings_id
                and mode in _EXPLICIT_MODES - {"v2va_controlnet"} and settings.get("h3_controlnet_enabled") is False):
            detach(inputs, {"source_video", "control_video"})
        node_context = _settings_for(prompt, node)
        if node_context is None or node_context[:2] != context[:2]:
            continue
        if kind == "IAMCCS_MiniMaxH3UniversalPathRouterEditorR42" and route in _DELIVERY_INPUT:
            detach(inputs, set(_DELIVERY_INPUT.values()) - {_DELIVERY_INPUT[route]})
        elif kind == "IAMCCS_MiniMaxH3EditorOptionalFinalR45":
            if settings.get("h3_editor_enabled") is False:
                detach(inputs, {"editor_video_path"})
            elif settings.get("h3_editor_enabled") is True:
                detach(inputs, {"direct_video_path"})
        elif kind == "IAMCCS_MiniMaxH3AtomicModelRouter" and family:
            detach(inputs, {"fl2va_model", "ref2va_model", "omni_model"} - {f"{family}_model"})
        elif kind == "IAMCCS_MiniMaxH3ExactClipProjLoader" and settings.get("h3_clipproj_profile") in ("4b_v3.1", "8b_v3.1"):
            detach(inputs, {"fallback_clip"})
        elif kind == _PIKA_ROUTER and isinstance(settings.get("acceleration"), str):
            inactive = "legacy_" if settings["acceleration"] == PIKA_PROFILE else "variant_"
            detach(inputs, [name for name in inputs if name.startswith(inactive)])
        elif kind == "IAMCCS_MiniMaxH3ContinuousBackendLazyRouterR42" and continuity:
            inactive = tuple(f"{prefix}_" for prefix in ("r42", "continuous", "guided", "latentgoahead") if prefix != continuity)
            detach(inputs, [name for name in inputs if name.startswith(inactive)])
        elif kind == "IAMCCS_MiniMaxH3UniversalDeliverySourceR49" and continuity:
            inactive = "selected_" if mode in {"longvid_keyframe_continuous", "pianosequenza_true_long"} else "continuous_"
            detach(inputs, [name for name in inputs if name.startswith(inactive)])
        elif kind == "IAMCCS_MiniMaxH3ScoutDeliveryLazyRouterR43" and settings.get("h3_r40_seed_scout_enabled") is False:
            detach(inputs, [name for name in inputs if name.startswith("scout_")])
        elif kind == "IAMCCS_MiniMaxH3FaceDeliveryR38B" and (
            settings.get("face_detailer_enabled") is False or settings.get("face_detailer_use_sam_mask") is False
        ):
            detach(inputs, {"sam_model"})
        elif kind == "IAMCCS_CineInfoH3V2V" and mode in _EXPLICIT_MODES - {"v2va_object_swap"} and inputs.get("active_mode_only") is True:
            bypass[key] = inputs["cine_linx"]
        elif kind == "IAMCCS_H3FaceSwapInput" and mode in _EXPLICIT_MODES - {"v2va_face_swap", "v2va_face_swap_lora"}:
            detach(inputs, set(inputs) - {"cine_linx", "source_fps"})
        elif (kind == "IAMCCS_CineInfoH3" and mode in _FL2VA and inputs.get("active_mode_only") is True
              and board.get("audio_mode") != "h3_ref2va_audio"
              and override in (None, "from_shotboard", "t2va", "i2va", "fl2va")):
            detach(inputs, _REFERENCE_MEDIA)
            if board.get("audio_mode") == "h3_native_generated":
                detach(inputs, {"custom_audio"})

    for key, replacement in bypass.items():
        if _input_link_id(replacement) not in prompt:
            continue
        for node in prompt.values():
            for name, value in node["inputs"].items():
                if _input_link_id(value) == key and value[1] == 0:
                    node["inputs"][name] = replacement

    for inputs in (settings, board):
        for name in _inactive_assets(mode, route, settings, family) & inputs.keys():
            if isinstance(inputs[name], str):
                inputs[name] = ""
    if (mode in _EXPLICIT_MODES - {"reference_image"} or settings.get("h3_reference_image_detail_enabled") is False):
        if isinstance(settings.get("h3_reference_image_detail_model"), str):
            settings["h3_reference_image_detail_model"] = "None"

    # ComfyUI checks class registration even for disconnected nodes.
    # Retain exactly the upstream graph of the registered output nodes.
    live = _ancestors(prompt, roots)
    data["prompt"] = {key: node for key, node in prompt.items() if key in live}
    return data
