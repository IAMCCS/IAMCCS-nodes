"""IAMCCS FrameDesigner Easy V3. Requires ComfyUI with native Ideogram 4.6 support."""
from pathlib import Path
import hashlib

import folder_paths
import nodes

def source_path(name):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = Path(folder_paths.get_annotated_filepath(name)).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("Choose one PNG, JPEG or WebP from ComfyUI input.")
    return path


def native(name, **kwargs):
    node = nodes.NODE_CLASS_MAPPINGS.get(name)
    if not hasattr(node, "execute"):
        raise RuntimeError(f"Native {name} is unavailable. Check your ComfyUI version.")
    return node.execute(**kwargs)


class Easy:
    CATEGORY = "IAMCCS/FrameDesigner Easy"
    FUNCTION = "prepare"
    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "INT", "IAMCCS_EASY_SOURCE")
    RETURN_NAMES = ("positive", "latent", "width", "height", "source")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",), "vae": ("VAE",),
            "mode": (["Create", "Edit"],),
            "prompt": ("STRING", {"default": "", "dynamicPrompts": False}),
            "magic": ("BOOLEAN", {"default": False}),
            "width": ("INT", {"default": 1536, "step": 32, "min": 256, "max": 8192}),
            "height": ("INT", {"default": 1024, "step": 32, "min": 256, "max": 8192}),
            "image": ("STRING", {"default": "", "dynamicPrompts": False}),
        }, "optional": {"magic_clip": ("CLIP", {"lazy": True})}}

    def check_lazy_status(self, magic, magic_clip=None, **kwargs):
        return ["magic_clip"] if magic and magic_clip is None else []

    @classmethod
    def IS_CHANGED(cls, mode, image, **kwargs):
        if mode == "Create":
            return "Create"
        with source_path(image).open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest()

    def prepare(self, clip, vae, mode, prompt, magic, width, height, image, magic_clip=None):
        if mode not in ("Create", "Edit") or not prompt.strip():
            raise ValueError("Choose Create or Edit and write a prompt.")
        source = None
        if mode == "Edit":
            from comfy_extras.nodes_post_processing import scale_to_multiple_stretch
            source_path(image)
            source = nodes.LoadImage().load_image(image)[0]
            if source.ndim != 4 or source.shape[0] != 1 or min(source.shape[1:3]) < 32:
                raise ValueError("Choose one still image at least 32 pixels on each side.")
            source = source[..., :3]
            aligned = scale_to_multiple_stretch(source, 32, "lanczos")
            height, width = aligned.shape[1:3]
        elif width % 32 or height % 32:
            raise ValueError("Use dimensions in multiples of 32.")
        if magic:
            if magic_clip is None or magic_clip is clip:
                raise ValueError("Connect the Magic Prompt LoRA output to magic_clip.")
            prompt = native("Ideogram46MagicPrompt", clip=magic_clip, prompt=prompt,
                            seed=42, width=width, height=height, max_length=8192,
                            images={} if source is None else {"image1": source})[0]
        positive = nodes.CLIPTextEncode().encode(clip, prompt)[0]
        if source is None:
            latent = native("EmptyFlux2LatentImage", width=width, height=height, batch_size=1)[0]
        else:
            refs = native("ReferenceMultiLatent", positive=positive, vae=vae,
                          resolution={"resolution": "keep resolution"}, images={"image1": aligned})
            positive, latent = refs[0], refs[2]
        return positive, latent, width, height, {"image": source}


class EasyOutput:
    CATEGORY = Easy.CATEGORY
    FUNCTION = "finish"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "source": ("IAMCCS_EASY_SOURCE",)}}

    def finish(self, image, source):
        reference = source["image"]
        if reference is not None:
            image = native("Ideogram46Snapback", image=image, reference=reference,
                           change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True)[0]
        return (image,)


NODE_CLASS_MAPPINGS = {"IAMCCS_FrameDesignerEasyV3": Easy, "IAMCCS_EasyOutputV3": EasyOutput}
NODE_DISPLAY_NAME_MAPPINGS = {"IAMCCS_FrameDesignerEasyV3": "FrameDesigner Easy V3",
                              "IAMCCS_EasyOutputV3": "Easy V3 / Finish Edit"}
