# FrameDesigner Easy V3 for Ideogram 4.6

## Setup

Update IAMCCS-nodes to 1.5.10 or later. This includes `IAMCCS_FrameDesignerEasyV3` and `IAMCCS_EasyOutputV3`. You only need one copy of Easy. If switching from the standalone package, close ComfyUI and move the separate `IAMCCS-FrameDesigner-Easy-V3` folder outside `custom_nodes` first. Keep your saved workflows.

Use a ComfyUI build with native Ideogram46MagicPrompt, Ideogram46Snapback, ReferenceMultiLatent and the alpha input on Ideogram4Scheduler. Install [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) for the workflow labels. Restart the server and refresh the browser.

## Model files

Sign in to Hugging Face and check the [Ideogram model terms and access](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy). Download the four files separately.

[Ideogram 4.6 INT8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/diffusion_models/ideogram_4.6_int8_convrot.safetensors) → `ComfyUI/models/diffusion_models/`

[Qwen3-VL 8B INT8](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors) → `ComfyUI/models/text_encoders/`

[FLUX.2 VAE](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) → `ComfyUI/models/vae/`

[Magic Prompt LoRA](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors) → `ComfyUI/models/loras/`

Open the [starter workflow](../example_workflows/FrameDesigner%20Easy%20V3.json) from the installed example_workflows folder. Select the local filenames on the four loaders. The LoRA is applied to the caption writer only. Its filename must be valid while that loader is connected, even when Magic Prompt is off.

## Make your first image

Zoom in on FrameDesigner Easy V3. Choose **Create**, select a resolution and write one sentence. Try “A woman in a yellow raincoat waits outside a small cinema in the rain.” Turn **Magic Prompt** on if you want a fuller description. Click **Generate** for a new seed.

For **Edit**, use **Load image** and describe the change. Try “Change the coat to red. Keep the face, pose and background unchanged.” The source determines the working resolution. The finish node uses Snapback to preserve unchanged areas.

## Troubleshooting

- If both Easy nodes are red, check the installed version, restart the server and refresh the page. Search for FrameDesigner Easy V3 in the node library. Check the startup log for any IAMCCS import error.
- If only Label (rgthree) is missing, install rgthree-comfy and restart.
- If the editor looks empty, zoom in. For missing model errors, select the exact filenames available on your machine.
- Use the supplied workflow for the Generate button. It identifies the seed and save nodes using workflow properties.
