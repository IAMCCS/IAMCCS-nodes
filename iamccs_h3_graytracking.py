"""Optional SAM 2.1 / GrayTracker preparation for the shared R49 media bus."""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import folder_paths
from comfy_api.latest import io, ui
from .iamccs_graytracker import IAMCCS_GrayTracker, prepare_graytracker


PREFIX = "h3_graytracking_"
MODES = {"ref2va", "ref2vid_lipsync", "v2va_face_swap_lora"}
REFERENCE_VIDEO = "iamccs_minimax_h3_ref_video"
SWAP_SOURCE = "iamccs_h3_face_swap_source"
LINX = io.Custom("IAMCCS_SUPERNODE_LINX")


def installed_sam_models():
    directory = Path(folder_paths.models_dir) / "sam2"
    return sorted(p.name for p in directory.glob("sam2.1_*.safetensors"))


def settings_schema():
    models = installed_sam_models()
    preferred = next((name for name in models if "base_plus" in name), models[0] if models else "None")
    schema = {
        PREFIX + "enabled": ("BOOLEAN", {"default": False, "display_name": "Prepare SAM motion guide",
            "tooltip": "REF2VA / CharSwap: isolate the actor before H3. OFF preserves the original source video."}),
        PREFIX + "markers": ("BOOLEAN", {"default": True, "display_name": "GrayTracker markers ON / OFF",
            "tooltip": "OFF keeps SAM segmentation and neutral gray, removing only the tracking markers."}),
        PREFIX + "sam_model": (models or ["None"], {"default": preferred, "display_name": "Installed SAM 2.1 model"}),
        PREFIX + "device": (["auto", "cpu", "cuda", "mps"], {"default": "auto"}),
        PREFIX + "positive_points": ("STRING", {"default": "[[0.5, 0.5]]", "multiline": True,
            "display_name": "SAM foreground points · normalized XY", "tooltip": "Points on the actor in frame 0. JSON [[x,y],...], coordinates 0–1. Adjust for off-center subjects."}),
        PREFIX + "negative_points": ("STRING", {"default": "[]", "multiline": True,
            "display_name": "SAM background points · normalized XY"}),
        PREFIX + "export_video": ("BOOLEAN", {"default": True, "display_name": "Export guide + preview",
            "tooltip": "Save the actual guide before sampling, including source audio when present. Audio conditioning remains unchanged."}),
        PREFIX + "filename_prefix": ("STRING", {"default": "IAMCCS/GrayTracker/guide"}),
    }
    for name, spec in IAMCCS_GrayTracker.INPUT_TYPES()["required"].items():
        if name not in {"images", "foreground_masks", "mode"}:
            schema[PREFIX + name] = copy.deepcopy(spec)
    return schema


def configuration(named):
    return {name[len(PREFIX):]: copy.deepcopy(named.get(name, spec[1].get("default")
            if len(spec) > 1 else spec[0][0])) for name, spec in settings_schema().items()}


def _points(value, width, height, required=False):
    points = np.asarray(json.loads(value), dtype=np.float32)
    if not points.size and not required:
        return points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all() or points.min() < 0 or points.max() > 1:
        raise ValueError("SAM points must be JSON [[x,y],...] normalized to 0–1; place a foreground point on the actor in frame 0.")
    return points * np.array([width - 1, height - 1], np.float32)


def segment_actor(images, config):
    import nodes
    import comfy.model_management as mm
    from comfy.utils import ProgressBar

    loader_class = nodes.NODE_CLASS_MAPPINGS.get("DownloadAndLoadSAM2Model")
    if loader_class is None:
        raise RuntimeError("GrayTracking requires the installed ComfyUI-segment-anything-2 nodes, or a connected foreground mask.")
    model_name = config["sam_model"]
    if model_name not in installed_sam_models():
        raise ValueError("Select an installed SAM 2.1 checkpoint in Settings PRO. GrayTracking does not download models.")
    device = mm.get_torch_device() if config["device"] == "auto" else torch.device(config["device"])
    precision = "fp32" if device.type == "cpu" else "fp16"
    loader_name = model_name.replace("-fp16.safetensors", ".safetensors") if precision != "fp32" else model_name
    resolved_name = loader_name.replace(".safetensors", "-fp16.safetensors") if precision != "fp32" else loader_name
    if not (Path(folder_paths.models_dir) / "sam2" / resolved_name).is_file():
        raise ValueError(f"Installed SAM checkpoint does not support the selected precision: {resolved_name}")
    count, height, width, _ = images.shape
    positive = _points(config["positive_points"], width, height, True)
    negative = _points(config["negative_points"], width, height)
    coordinates = np.concatenate([positive, negative])
    labels = np.concatenate([np.ones(len(positive), np.int32), np.zeros(len(negative), np.int32)])
    mm.unload_all_models()
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    loaded = model = None
    inputs = state = None
    masks = np.zeros((count, height, width), np.uint8)
    progress = ProgressBar(count)
    try:
        loaded = loader_class().loadmodel(loader_name, "video", device.type, precision)[0]
        model = loaded["model"]
        inputs = torch.empty((count, 3, model.image_size, model.image_size), dtype=loaded["dtype"], device="cpu")
        for start in range(0, count, 8):
            mm.throw_exception_if_processing_interrupted()
            batch = images[start:start+8].detach().cpu().movedim(-1, 1)
            inputs[start:start+8] = F.interpolate(batch, (model.image_size, model.image_size), mode="bilinear", align_corners=False)
        with torch.autocast(device_type=device.type, dtype=loaded["dtype"], enabled=device.type == "cuda"):
            state = model.init_state(inputs, height, width, device=device, offload_video_to_cpu=True, offload_state_to_cpu=True)
            model.add_new_points(state, frame_idx=0, obj_id=1, points=coordinates, labels=labels)
            for index, _, logits in model.propagate_in_video(state):
                mm.throw_exception_if_processing_interrupted()
                masks[index] = (logits[0, 0] > 0).detach().cpu().numpy()
                progress.update_absolute(index + 1, count)
        if np.any(masks.reshape(count, -1).sum(axis=1) == 0):
            raise ValueError("SAM lost the foreground in one or more frames. Adjust foreground/background points and inspect the guide before generating.")
        return masks
    finally:
        if state is not None:
            model.reset_state(state)
        if model is not None:
            model.to(mm.unet_offload_device())
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        del loaded, model, inputs, state
        gc.collect()
        mm.soft_empty_cache()


def prepare_frames(images, masks, config, depth_images=None):
    import comfy.model_management as mm
    from comfy.utils import ProgressBar

    if masks is None:
        masks = segment_actor(images, config)
    elif torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    progress = ProgressBar(len(images))
    def update(done, total):
        mm.throw_exception_if_processing_interrupted()
        progress.update_absolute(done, total)
    processor = {name: config[name] for name in IAMCCS_GrayTracker.INPUT_TYPES()["required"]
                 if name not in {"images", "foreground_masks", "mode"}}
    processor["mode"] = "tracked_markers" if config["markers"] else "gray_only"
    raw = (images.detach().cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
    depth = depth_images.detach().cpu().numpy() if depth_images is not None else None
    guide, tracks, report = prepare_graytracker(raw, masks, depth_images=depth, progress=update, **processor)
    return torch.from_numpy(guide).float().div_(255), tracks, report


def replace_guide(cine_linx, guide, mode, report):
    out = dict(cine_linx)
    resources = dict(out.get("resources", {}))
    if mode == "v2va_face_swap_lora":
        source = dict(resources[SWAP_SOURCE])
        source["video"] = guide
        resources[SWAP_SOURCE] = source
    else:
        resources[REFERENCE_VIDEO] = guide
    resources["iamccs_h3_graytracking_report"] = report
    out["resources"] = resources
    return out


class IAMCCS_H3GrayTrackingReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="IAMCCS_H3GrayTrackingReference", display_name="IAMCCS H3 · SAM / GrayTracker Guide + Preview",
            category="IAMCCS/MiniMax H3/Reference", is_output_node=True,
            inputs=[LINX.Input("cine_linx"), io.Float.Input("reference_fps", default=24, min=.01, max=1000),
                    io.Mask.Input("foreground_masks", optional=True, lazy=True),
                    io.Image.Input("depth_images", optional=True, lazy=True)],
            outputs=[LINX.Output(display_name="cine_linx"), io.String.Output(display_name="guide_report")])

    @classmethod
    def check_lazy_status(cls, cine_linx, **kwargs):
        from .iamccs_minimax_h3_atomic_backend import _resolve_shotplan
        plan = _resolve_shotplan(cine_linx)
        config = plan.get("graytracking", {})
        if not config.get("enabled") or plan.get("task_mode") not in MODES:
            return []
        return [name for name in ("foreground_masks", "depth_images") if name in kwargs and kwargs[name] is None
                and (name != "depth_images" or config.get("depth_mode") == "external_depth")]

    @classmethod
    def execute(cls, cine_linx, reference_fps=24, foreground_masks=None, depth_images=None):
        import nodes
        from .iamccs_minimax_h3_atomic_backend import _resolve_shotplan
        plan = _resolve_shotplan(cine_linx)
        config = plan.get("graytracking", {})
        mode = plan.get("task_mode")
        if not config.get("enabled") or mode not in MODES:
            return io.NodeOutput(cine_linx, "SAM / GrayTracker guide bypassed", ui={"images": [], "animated": (True,)})
        resources = cine_linx.get("resources", {})
        source = resources.get(SWAP_SOURCE, {}) if mode == "v2va_face_swap_lora" else {}
        images = source.get("video") if source else resources.get(REFERENCE_VIDEO)
        audio = source.get("audio") if source else resources.get("iamccs_minimax_h3_ref_video_audio")
        fps = float(source.get("fps", reference_fps))
        if not torch.is_tensor(images) or images.ndim != 4 or not len(images):
            raise ValueError("SAM / GrayTracker needs an active Reference video or CharSwap source video.")
        guide, tracks, report = prepare_frames(images, foreground_masks, config, depth_images)
        report.update({"fps": fps, "source_audio_preserved": audio is not None})
        preview = None
        if config.get("export_video"):
            combine = nodes.NODE_CLASS_MAPPINGS.get("VHS_VideoCombine")
            if combine is None:
                raise RuntimeError("Export guide + preview requires VideoHelperSuite.")
            saved = combine().combine_video(images=guide, frame_rate=fps, loop_count=0,
                filename_prefix=config["filename_prefix"], format="video/h264-mp4", pingpong=False,
                save_output=True, audio=audio, crf=16, pix_fmt="yuv420p")
            item = saved["ui"]["gifs"][0]
            preview = ui.PreviewVideo([ui.SavedResult(item["filename"], item.get("subfolder", ""), io.FolderType.output)])
            report["export"] = {key: item[key] for key in ("filename", "subfolder", "type") if key in item}
            target = Path(saved["result"][0][1][-1])
            target.with_suffix(".graytracker.json").write_text(json.dumps({"report": report, "tracks": tracks,
                "settings": config}, indent=2), encoding="utf-8")
        return io.NodeOutput(replace_guide(cine_linx, guide, mode, report), json.dumps(report, indent=2), ui=preview)


NODE_CLASS_MAPPINGS = {"IAMCCS_H3GrayTrackingReference": IAMCCS_H3GrayTrackingReference}
NODE_DISPLAY_NAME_MAPPINGS = {"IAMCCS_H3GrayTrackingReference": "IAMCCS H3 · SAM / GrayTracker Guide + Preview"}
