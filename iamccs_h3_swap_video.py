"""SwapChar adapter for VHS sources with an optional audio stream."""
from collections.abc import Mapping
import logging


def optional_video_audio(audio):
    if audio is None or isinstance(audio, dict):
        return audio
    if isinstance(audio, Mapping):
        # VHS returns a lazy Mapping even for files without any audio stream.
        # Resolve it before ComfyUI's cache traversal attempts to iterate it.
        import av
        with av.open(audio.file) as container:
            if not container.streams.audio:
                return None
        return dict(audio)
    raise TypeError("The SwapChar video loader returned an invalid audio output")


class IAMCCS_H3SwapVideoLoader:
    ORIGINAL = "VHS_LoadVideo"
    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("IMAGE", "frame_count", "audio", "video_info")
    FUNCTION = "load_video"
    CATEGORY = "IAMCCS/MiniMax H3/Internal"

    @classmethod
    def original(cls):
        import nodes
        return nodes.NODE_CLASS_MAPPINGS[cls.ORIGINAL]

    @classmethod
    def INPUT_TYPES(cls):
        original = cls.original()
        cls.RETURN_TYPES = original.RETURN_TYPES
        return original.INPUT_TYPES()

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return cls.original().IS_CHANGED(**kwargs)

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        return cls.original().VALIDATE_INPUTS(video)

    def load_video(self, **kwargs):
        frames, count, audio, info = self.original()().load_video(**kwargs)
        audio = optional_video_audio(audio)
        logging.getLogger(__name__).info("H3 SwapChar video loaded | frames=%d | source audio=%s", count, "present" if audio is not None else "absent (silent video)")
        return frames, count, audio, info


class IAMCCS_H3SwapVideoPathLoader(IAMCCS_H3SwapVideoLoader):
    ORIGINAL = "VHS_LoadVideoPath"


LOADERS = {"VHS_LoadVideo": "IAMCCS_H3SwapVideoLoader", "VHS_LoadVideoPath": "IAMCCS_H3SwapVideoPathLoader"}
NODE_CLASS_MAPPINGS = {
    "IAMCCS_H3SwapVideoLoader": IAMCCS_H3SwapVideoLoader,
    "IAMCCS_H3SwapVideoPathLoader": IAMCCS_H3SwapVideoPathLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IAMCCS_H3SwapVideoLoader": "H3 SwapChar · Video + Optional Audio",
    "IAMCCS_H3SwapVideoPathLoader": "H3 SwapChar · Video Path + Optional Audio",
}



_EMPTY_LOADER_FIELDS = {
    "VHS_LoadVideoPath": "video",
    "VHS_LoadImagePath": "image",
    "LoadImage": "image",
}
_REFERENCE_IMAGES = {f"reference_image_{index}" for index in range(1, 5)}
_OPTIONAL_MEDIA_INPUTS = {
    "IAMCCS_H3FaceSwapInput": {"source_video", "source_audio", "reference_face", "reference_face_2", "environment_image"},
    "IAMCCS_CineH3FunControlInput": {"source_video", "control_video"},
    "IAMCCS_CineInfoH3": _REFERENCE_IMAGES | {"reference_video", "reference_video_audio", "reference_audio", "custom_audio"},
    "IAMCCS_CineInfoH3V2V": _REFERENCE_IMAGES | {"source_audio", "depth_guide", "pose_guide"},
}
_KNOWN_NON_V2V_MODES = {"t2va", "t2va_continuous", "i2va", "fl2va", "fl2va_stable", "fl2va_continuous", "fl2va_extended_av"}


def _input_link_id(value):
    return str(value[0]) if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int) else None


def _v2v_stage_is_inactive(prompt, link):
    seen = set()
    key = _input_link_id(link)
    while key is not None and key not in seen:
        seen.add(key)
        node = prompt.get(key, {})
        inputs = node.get("inputs", {})
        if node.get("class_type") == "IAMCCS_MiniMaxH3ShotPlanner":
            mode = inputs.get("task_mode")
            return isinstance(mode, str) and mode in _KNOWN_NON_V2V_MODES
        if node.get("class_type") not in {"IAMCCS_CineInfoH3", "IAMCCS_H3FaceSwapInput"}:
            return False
        key = _input_link_id(inputs.get("cine_linx"))
    return False


def prepare_h3_optional_media_prompt(data):
    """Remove empty optional dependencies before ComfyUI validates the queued graph."""
    prompt = data.get("prompt")
    if not isinstance(prompt, dict):
        return data
    targets = {str(key) for key in data.get("partial_execution_targets") or ()}
    empty_loaders = set()
    for key, node in prompt.items():
        field = _EMPTY_LOADER_FIELDS.get(node.get("class_type"))
        value = node.get("inputs", {}).get(field)
        if field and isinstance(value, str) and not value.strip():
            empty_loaders.add(key)
    if not empty_loaders:
        return data

    detached = set()
    bypass = {}
    for key, node in prompt.items():
        node_type = node.get("class_type")
        inputs = node.get("inputs", {})
        source = _input_link_id(inputs.get("source_video"))
        if (node_type == "IAMCCS_CineInfoH3V2V" and key not in targets and source in empty_loaders
                and inputs.get("active_mode_only") is True and _v2v_stage_is_inactive(prompt, inputs.get("cine_linx"))):
            bypass[key] = inputs["cine_linx"]
            detached.update(link for value in inputs.values()
                            if (link := _input_link_id(value)) in empty_loaders)
            continue
        for name in _OPTIONAL_MEDIA_INPUTS.get(node_type, ()):
            loader = _input_link_id(inputs.get(name))
            if loader in empty_loaders:
                inputs.pop(name)
                detached.add(loader)

    for key, node in prompt.items():
        if key in bypass:
            continue
        inputs = node.get("inputs", {})
        for name, value in inputs.items():
            source = _input_link_id(value)
            if source in bypass and value[1] == 0:
                inputs[name] = bypass[source]
    referenced = {_input_link_id(value) for key, node in prompt.items() if key not in bypass
                  for value in node.get("inputs", {}).values()}
    for key in (detached | set(bypass)) - referenced - targets:
        prompt.pop(key, None)
    return data

def upgrade_swap_video_prompt(data):
    prompt = data.get("prompt", {})
    if not any(item.get("inputs", {}).get("task_mode") == "v2va_face_swap_lora"
               for item in prompt.values() if isinstance(item, dict)):
        return data
    sources = set()

    def visit(link, seen):
        if not isinstance(link, list) or len(link) != 2:
            return
        key = str(link[0])
        if key in seen:
            return
        seen.add(key)
        item = prompt.get(key, {})
        if item.get("class_type") in LOADERS:
            sources.add(key)
            return
        for value in item.get("inputs", {}).values():
            visit(value, seen)

    for item in prompt.values():
        if isinstance(item, dict) and item.get("class_type") == "IAMCCS_H3FaceSwapInput":
            visit(item.get("inputs", {}).get("source_video"), set())
    for key in sources:
        prompt[key]["class_type"] = LOADERS[prompt[key]["class_type"]]
    if sources:
        logging.getLogger(__name__).info("H3 SwapChar source loader upgraded | optional audio supported | loaders=%d", len(sources))
    return data
