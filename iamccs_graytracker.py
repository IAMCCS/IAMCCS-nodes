"""Replace a video's background with neutral gray and tracked visual motion cues."""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch


STYLES = ("cross", "dot", "ring", "square")
DEPTH_MODES = ("off", "external_depth", "vertical_perspective")


def _depth_sequence(depth_images, count, height, width, invert):
    if depth_images is None:
        raise ValueError("External depth requires depth_images. Use grayscale 0=far, 1=near.")
    depth = np.asarray(depth_images, dtype=np.float32)
    if depth.ndim == 4 and depth.shape[-1] in (1, 3):
        if depth.shape[-1] == 3 and np.any(depth.max(axis=-1) - depth.min(axis=-1) > .02):
            raise ValueError("Depth IMAGE must be grayscale; colorized depth previews are not relative depth maps.")
        depth = depth.mean(axis=-1)
    if depth.ndim != 3 or depth.shape[1:] != (height, width) or len(depth) not in (1, count):
        raise ValueError("Depth must match the video resolution and contain one map or one map per frame.")
    if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
        raise ValueError("Depth must contain finite values in [0, 1]; normalize upstream across the whole clip.")
    return 1.0 - depth if invert else depth


def _draw_marker(layer, center, style, size, stroke, value):
    color = (value,) * 3
    radius = max(1, size // 2)
    if style == "cross":
        cv2.drawMarker(layer, center, color, cv2.MARKER_CROSS, size, stroke, cv2.LINE_AA)
    elif style == "dot":
        cv2.circle(layer, center, radius, color, -1, cv2.LINE_AA)
    elif style == "ring":
        cv2.circle(layer, center, radius, color, stroke, cv2.LINE_AA)
    elif style == "square":
        x, y = center
        cv2.rectangle(layer, (x-radius, y-radius), (x+radius, y+radius), color, stroke, cv2.LINE_AA)


def prepare_graytracker(frames, foreground_masks, *, mode="tracked_markers", marker_style="cross",
                        background_gray=127, marker_contrast=90, marker_opacity=1.0,
                        max_markers=34, min_distance=70, marker_size=17, stroke_width=2,
                        mask_margin=12, feather_sigma=.65, max_fb_error=1.5, fade_in_frames=5,
                        depth_mode="off", depth_strength=1.0, far_scale=.6, near_scale=1.5,
                        invert_depth=False, depth_images=None, progress=None):
    """Process RGB uint8 frames on CPU; masks are white foreground, depth is relative near-ness."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not len(frames):
        raise ValueError("Expected a nonempty RGB uint8 batch [frames, height, width, 3].")
    if foreground_masks.shape != frames.shape[:3]:
        raise ValueError("Provide one foreground mask per frame at exactly the video resolution.")
    if not np.isfinite(foreground_masks).all():
        raise ValueError("Foreground masks contain non-finite values.")
    if mode not in ("tracked_markers", "gray_only") or marker_style not in STYLES:
        raise ValueError("Unknown guide mode or marker style.")
    if depth_mode not in DEPTH_MODES:
        raise ValueError("Unknown depth mode.")
    if not 0 <= background_gray <= 255 or not -255 <= marker_contrast <= 255:
        raise ValueError("Gray must be 0-255 and contrast must be -255 to 255.")
    if not 0 <= marker_opacity <= 1 or not 0 <= depth_strength <= 1:
        raise ValueError("Opacity and depth strength must be 0-1.")
    if (max_markers < 1 or min_distance < 1 or marker_size < 3 or stroke_width < 1
            or mask_margin < 0 or feather_sigma < 0 or max_fb_error <= 0
            or fade_in_frames < 0 or min(far_scale, near_scale) <= 0):
        raise ValueError("Marker size/count, tracking and depth scale settings are invalid.")
    count, height, width, _ = frames.shape
    depth = (_depth_sequence(depth_images, count, height, width, invert_depth)
             if depth_mode == "external_depth" else None)
    output = np.empty_like(frames)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*mask_margin+1, 2*mask_margin+1))
    replenish_below = max(1, int(max_markers * .65))
    border = max(2, marker_size//2 + 3)
    tracks, history, counts = [], [], []
    previous = None
    next_id = 0
    for index, frame in enumerate(frames):
        if progress is not None:
            progress(index, count)
        mask = (foreground_masks[index] > .5).astype(np.uint8)
        forbidden = cv2.dilate(mask, kernel)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if mode == "tracked_markers":
            if previous is not None and tracks:
                points = np.array([t["point"] for t in tracks], np.float32).reshape(-1, 1, 2)
                forward, valid, error = cv2.calcOpticalFlowPyrLK(previous, gray, points, None,
                    winSize=(25, 25), maxLevel=4,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
                backward, reverse_valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None,
                    winSize=(25, 25), maxLevel=4)
                kept = []
                for j, track in enumerate(tracks):
                    x, y = forward[j, 0]
                    if not np.isfinite([x, y]).all():
                        continue
                    xi, yi = int(round(x)), int(round(y))
                    fb = float(np.linalg.norm(backward[j, 0] - points[j, 0]))
                    if (valid[j, 0] and reverse_valid[j, 0] and error[j, 0] < 30
                            and fb < max_fb_error and border <= xi < width-border
                            and border <= yi < height-border and not forbidden[yi, xi]):
                        track.update(point=[float(x), float(y)], age=track["age"]+1, fb_error=fb)
                        kept.append(track)
                tracks = kept
            if len(tracks) < replenish_below:
                available = ((1-forbidden)*255).astype(np.uint8)
                available[:border] = 0
                available[-border:] = 0
                available[:, :border] = 0
                available[:, -border:] = 0
                for track in tracks:
                    cv2.circle(available, tuple(np.round(track["point"]).astype(int)),
                               max(1, min_distance-5), 0, -1)
                additions = cv2.goodFeaturesToTrack(gray, maxCorners=max_markers-len(tracks),
                    qualityLevel=.015, minDistance=min_distance, mask=available, blockSize=7)
                if additions is not None:
                    for point in additions[:, 0]:
                        tracks.append({"id": next_id, "point": point.tolist(), "age": 0, "fb_error": 0.0})
                        next_id += 1
        background = np.full_like(frame, background_gray)
        visible_tracks = []
        for track in tracks:
            x, y = track["point"]
            xi, yi = int(round(x)), int(round(y))
            if depth_mode == "external_depth":
                near = float(depth[0 if len(depth) == 1 else index, yi, xi])
            elif depth_mode == "vertical_perspective":
                near = y / max(1, height-1)
                if invert_depth:
                    near = 1.0-near
            else:
                near = .5
            # Depth only styles existing trajectories; it never invents camera displacement.
            smooth_near = near if "depth" not in track else .7*track["depth"] + .3*near
            track["depth"] = smooth_near
            scale = (1-depth_strength) + depth_strength*(far_scale+(near_scale-far_scale)*smooth_near)
            if depth_mode == "off":
                scale = 1.0
            size = max(3, int(round(marker_size*scale)))
            fade = min(1.0, (track["age"]+1)/fade_in_frames) if fade_in_frames else 1.0
            intensity = int(np.clip(background_gray + marker_contrast*marker_opacity*fade, 0, 255))
            _draw_marker(background, (xi, yi), marker_style, size,
                         max(1, min(stroke_width, size)), intensity)
            visible_tracks.append({"id": track["id"], "x": x, "y": y, "age": track["age"],
                "fb_error": track["fb_error"], "relative_nearness": smooth_near, "marker_size": size})
        alpha = mask.astype(np.float32)
        if feather_sigma > 0:
            alpha = cv2.GaussianBlur(alpha, (3, 3), feather_sigma)
        alpha = alpha[..., None]
        output[index] = np.clip(frame*alpha + background*(1-alpha), 0, 255).astype(np.uint8)
        history.append(visible_tracks)
        counts.append(len(visible_tracks))
        previous = gray
    if progress is not None:
        progress(count, count)
    empty = sum(n == 0 for n in counts)
    warnings = []
    if mode == "tracked_markers" and empty:
        warnings.append(f"No reliable background points on {empty}/{count} frames; those frames remain gray.")
    if mode == "tracked_markers" and (marker_opacity == 0 or marker_contrast == 0):
        warnings.append("Markers are invisible with the selected opacity/contrast.")
    report = {"frames": count, "width": width, "height": height, "mode": mode,
        "marker_style": marker_style, "depth_mode": depth_mode, "processing_device": "cpu",
        "marker_count_min": min(counts), "marker_count_max": max(counts),
        "frames_without_tracks": empty, "warnings": warnings,
        "depth_semantics": "Relative depth changes marker size only; vertical perspective is a visual proxy.",
        "limitation": "2D visual motion cues; no metric depth, camera reconstruction or guaranteed video-model adherence."}
    return output, history, report


class IAMCCS_GrayTracker:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Original video frames, in chronological order. Keep the original background for tracking."}),
            "foreground_masks": ("MASK", {"tooltip": "SAM foreground masks: white=actor. One matching mask per frame."}),
            "mode": (["tracked_markers", "gray_only"],),
            "marker_style": (list(STYLES),),
            "background_gray": ("INT", {"default": 127, "min": 0, "max": 255}),
            "marker_contrast": ("INT", {"default": 90, "min": -255, "max": 255, "tooltip": "Positive=lighter markers, negative=darker markers."}),
            "marker_opacity": ("FLOAT", {"default": 1.0, "min": 0, "max": 1, "step": .05}),
            "max_markers": ("INT", {"default": 34, "min": 1, "max": 512}),
            "min_distance": ("INT", {"default": 70, "min": 1, "max": 2048, "tooltip": "Minimum spacing in video pixels."}),
            "marker_size": ("INT", {"default": 17, "min": 3, "max": 129}),
            "stroke_width": ("INT", {"default": 2, "min": 1, "max": 16}),
            "mask_margin": ("INT", {"default": 12, "min": 0, "max": 256, "tooltip": "Exclude background tracks this many pixels around the actor."}),
            "feather_sigma": ("FLOAT", {"default": .65, "min": 0, "max": 3, "step": .05}),
            "max_fb_error": ("FLOAT", {"default": 1.5, "min": .1, "max": 20, "step": .1, "tooltip": "Maximum forward/backward tracking discrepancy in pixels."}),
            "fade_in_frames": ("INT", {"default": 5, "min": 0, "max": 120}),
            "depth_mode": (list(DEPTH_MODES),),
            "depth_strength": ("FLOAT", {"default": 1.0, "min": 0, "max": 1, "step": .05}),
            "far_scale": ("FLOAT", {"default": .6, "min": .1, "max": 4, "step": .05}),
            "near_scale": ("FLOAT", {"default": 1.5, "min": .1, "max": 4, "step": .05}),
            "invert_depth": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "depth_images": ("IMAGE", {"tooltip": "Optional grayscale relative depth, normalized 0=far, 1=near. One map reused or one per frame; matching resolution required. Use invert_depth for opposite conventions."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("guide_images", "tracks_json", "report")
    FUNCTION = "prepare"
    CATEGORY = "IAMCCS/Video/Motion"
    DESCRIPTION = "Keep actor pixels and replace the original environment with gray plus tracked background markers."

    def prepare(self, images, foreground_masks, depth_images=None, **settings):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Expected an RGB IMAGE batch.")
        if not torch.isfinite(images).all():
            raise ValueError("Video images contain non-finite values.")
        progress = ProgressBar(len(images))
        def update(done, total):
            mm.throw_exception_if_processing_interrupted()
            progress.update_absolute(done, total)
        frames = (images.detach().cpu().numpy().clip(0, 1)*255).round().astype(np.uint8)
        masks = foreground_masks.detach().cpu().numpy()
        depth = depth_images.detach().cpu().numpy() if depth_images is not None else None
        output, tracks, report = prepare_graytracker(frames, masks, depth_images=depth,
                                                    progress=update, **settings)
        return (torch.from_numpy(output).float().div_(255), json.dumps(tracks), json.dumps(report, indent=2))


NODE_CLASS_MAPPINGS = {"IAMCCS_GrayTracker": IAMCCS_GrayTracker}
NODE_DISPLAY_NAME_MAPPINGS = {"IAMCCS_GrayTracker": "IAMCCS_GrayTracker"}
