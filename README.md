<p align="center">
  <img src="assets/iamccs-logo.png" alt="IAMCCS — audio-video innovation and workflows" width="360" />
</p>

# IAMCCS Nodes

**Version 1.5.11 — AnyFlow 2.0 and Turbo Fusion in H3 Settings Pro**

**ComfyUI tools for AI cinema, image generation, video, audio and editorial continuity.**

Shotboards, model controls and production utilities for directing generative media with a filmmaker's approach.

[Patreon](https://www.patreon.com/IAMCCS) · [Website](https://carminecristalloscalzi.com/) · [Gumroad](https://iamccs.gumroad.com/) · [Buy Me a Coffee](https://www.buymeacoffee.com/iamccs)

## H3 Settings Pro accelerators

- **NVIDIA AnyFlow 2.0 · 4 steps · T2VA and Ref2VA.** Install the [AnyFlow 2.0 ComfyUI nodes](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui) and put the matching [T2VA or Ref2VA adapter](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) in `models/loras`.
- **LightX2V Turbo Fusion · 4 or 8 steps · Ref2VA.** Put the matching [ComfyUI adapter](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion) in `models/loras`. Select the Full or Lite r32 variant that matches your H3 checkpoint. Use one fusion adapter per take.

Restart ComfyUI and refresh the browser after installation. Choose the task and recipe in **Mode Assistant**, then open **Settings Pro → Speed** to select the matching LoRA.

## FrameDesigner Easy V3

Write one sentence in **Create** or load a still in **Edit** and describe just the change. **Magic Prompt** is optional. Generate picks a fresh seed for each take.

1. Update IAMCCS-nodes and use a ComfyUI build with native Ideogram 4.6 support. Install [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) for the title labels.
2. Keep one Easy installation. If you already have the standalone Easy folder, move it outside custom_nodes with ComfyUI closed before switching to this version.
3. Restart the server, refresh the browser and open the [Easy starter workflow](example_workflows/FrameDesigner%20Easy%20V3.json). Zoom in on the central editor and choose your files in the four loaders.
4. See the [installation guide and model links](docs/FrameDesigner_Easy_V3.md) before generating.

## New in 1.5.9: IAMCCS_GrayTracker

Preserves the visible performer while replacing the source background with neutral gray and optional moving markers. Background tracking supplies visual motion cues for reference-based generation and environment replacement.

<table>
  <tr>
    <td width="32%" valign="top">
      <a href="assets/graytracker-node.png"><img src="assets/graytracker-node.png" alt="IAMCCS GrayTracker marker and depth controls" width="310" /></a><br />
      <strong>IAMCCS_GrayTracker</strong><br />
      Configurable markers, gray guides and relative-depth styling.
    </td>
    <td width="68%" valign="top">
      <a href="assets/graytracker-subject-picker.png"><img src="assets/graytracker-subject-picker.png" alt="GrayTracker visual SAM subject selection" /></a><br />
      <strong>Visual subject selection</strong><br />
      Foreground and exclusion points for SAM segmentation.
    </td>
  </tr>
</table>

- **Guide styles:** tracked crosses, dots, rings, squares or plain gray.
- **Visual controls:** size, spacing, contrast, opacity, mask edges and relative-depth sizing.
- **Production integration:** standalone node, R49 Settings PRO, guide preview and export.
- **Motion evidence:** CPU background tracking with diagnostic outputs; 2D cues interpreted by the generation model.

### IAMCCS H3 Prompter

A visual authoring desk for natural-language requests, reference images and structured H3 direction. Keeps character appearance, environment, performance and camera intent organised before generation.

<a href="assets/h3-prompter-graytracking.png"><img src="assets/h3-prompter-graytracking.png" alt="IAMCCS H3 Prompter with references and GrayTracking Reference mode" width="960" /></a>

- **GrayTracking Reference:** direction for marked guides or plain-gray backgrounds.
- **AI-assisted writing:** local Qwen support and editable structured prompts.
- **Shotboard integration:** reference roles, timed direction and prompt injection.

## Production systems

### MiniMax H3 Shotboard

Sequence planning with global and local prompts, reference media, shot timing, audio and continuity.

- First/last-frame and reference-led generation.
- Multi-shot planning, native AV and repeatable seed policies.

### IAMCCS H3 Settings PRO

A central control surface for the H3 production pipeline.

- Generation modes, dimensions, frame rate, duration and model profiles.
- Continuity, SAM / GrayTracker preparation, previews and delivery settings.

### LTX Shotboard and video toolkit

Timed image plans and long-video utilities for compatible LTX workflows.

- LTX 2.5 Shotboard and optional bounding-box direction.
- Validators, frame-rate sync, latent continuation, overlap and extension tools.

### WAN Animate LoRA system

LoRA remapping, stacking and native model injection for compatible WAN Animate pipelines.

- Direct model-to-model stacks, schedules and runtime bridges.
- WanImageMotion and WanImageMotionPro with optional first/last-frame end-lock.

### Audio, editorial and finishing

Production tools around the generated shot.

- **AudioBoard and Video Editor:** dialogue, timeline mixing and master-audio export.
- **Finishing:** CinePost looks, PostCorrect, tiled decode and supported upscale routes.
- **Workflow organisation:** AutoLink routing and CineLinX project data.
- **Memory utilities:** decode-to-disk, VRAM cleanup and model-management helpers.

## Node previews

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/lora%20stack.png"><img src="assets/lora%20stack.png" alt="LoRA Stack for WAN" /></a><br />
      <strong>LoRA Stack (WAN-style remap)</strong><br />
      Combines WAN, Flow and compatible LoRAs before native model injection.
    </td>
    <td width="50%" valign="top">
      <a href="assets/lora_stack_model_I_O.png"><img src="assets/lora_stack_model_I_O.png" alt="Model In to Out WAN LoRA Stack" /></a><br />
      <strong>LoRA Stack (Model In to Out) WAN</strong><br />
      A direct model-to-model variant for concise WAN Animate graphs.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/extension.png"><img src="assets/extension.png" alt="LTX 2 Extension Module" /></a><br />
      <strong>LTX-2 Extension Module</strong><br />
      Builds a controlled extension plan with overlap, source handling and seam-related options.
    </td>
    <td width="50%" valign="top">
      <a href="assets/validator.png"><img src="assets/validator.png" alt="LTX 2 Validator" /></a><br />
      <strong>LTX-2 Validator</strong><br />
      Keeps resolution, duration and frame-count requirements visible before sampling.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/wanimagemotionpro.png"><img src="assets/wanimagemotionpro.png" alt="WanImageMotionPro" /></a><br />
      <strong>WanImageMotionPro</strong><br />
      Motion control with optional FLF end-lock, reference latents and safety controls.
    </td>
    <td width="50%" valign="top">
      <a href="assets/gguf.png"><img src="assets/gguf.png" alt="GGUF Accelerator" /></a><br />
      <strong>GGUF Accelerator</strong><br />
      Helps manage patch placement and VRAM reserve in GGUF-based pipelines.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/autolink.png"><img src="assets/autolink.png" alt="AutoLink" /></a><br />
      <strong>AutoLink</strong><br />
      Converts direct links into organised Set/Get routes and can restore them when needed.
    </td>
    <td width="50%" valign="top">
      <a href="assets/stage.png"><img src="assets/stage.png" alt="LTX LoRA staging" /></a><br />
      <strong>LTX-2 staged LoRA workflow</strong><br />
      Supports multi-stage LoRA application for more deliberate LTX setups.
    </td>
  </tr>
</table>

## Proprietary IAMCCS applications

Separate local-first creative applications, with their own editions and licences. Model support and available features depend on the selected edition and installed backend.

### GoyAIinfluencer — build I23

**goyAI Influencer Lab** brings casting, character development and image production into one workspace. An approved identity can carry through photographic direction, reference-sheet development and editorial scene briefs.

<a href="assets/goyai-influencer-i23-studio.webp"><img src="assets/goyai-influencer-i23-studio.webp" alt="GoyAI Influencer Lab build I23 — Studio Mode" width="960" /></a>

- **Studio Mode:** casting presets, photographic styles, wardrobe, poses and expressions.
- **Identity Mode:** reference sheets, direction sets and character variations.
- **Creator Desk:** shared release identity, editable scene briefs and image collections.
- **Creative control:** editable prompts, local projects and galleries for reviewing takes.

[I23 introduction](https://www.patreon.com/iamccs/posts/goyai-influencer-176141790) · [Gumroad](https://iamccs.gumroad.com/l/goyAInfluencerLAB) · [Website](https://carminecristalloscalzi.com/ai.html)

### goyAIcanvas-advanced — build G71

**goyAIcanvas Advanced** is a local image-generation, editing and composition studio built around ComfyUI. G71 combines direct canvas work, scene direction and image continuation in a unified creative surface.

<a href="assets/goyaicanvas-advanced-g71-workspace.webp"><img src="assets/goyaicanvas-advanced-g71-workspace.webp" alt="goyAIcanvas Advanced build G71 — canvas, layers and image editing" width="960" /></a>

- **Moss Studio:** scene descriptions and editable regions for composition.
- **Full Canva:** a larger image workspace with floating controls and inspectors.
- **Evolve:** image continuation with editable extension prompts and candidate review.
- **Production tools:** layers, references, gallery, saved projects and supported live previews.

[G71 feature overview and editions](https://www.patreon.com/iamccs/posts/goyaicanvas-g71-173498533) · [Gumroad perpetual licence](https://iamccs.gumroad.com/l/goyAIcanvas-advanced?layout=profile) · [Website](https://carminecristalloscalzi.com/)

The public [goyAIcanvas EASY repository](https://github.com/IAMCCS/IAMCCS_goyAIcanvas-easy) is a separate entry point. Compatible local workflows can also use this package's Goya canvas integration.

### Coming soon — PIANOSEQUENZA Build P15

A filmmaking workspace connecting shot planning, references, generative production and editing around the sequence.

**Cinematic direction · shot continuity · audiovisual production · editorial workflow**

[Follow development on Patreon](https://www.patreon.com/IAMCCS) · [IAMCCS website](https://carminecristalloscalzi.com/)

## Research: when cinema thinks through form

**“When Cinema Thinks Through Form – Anamorphic, Optical Imperfection and Filmic Language in Generative Cinema”** — Carmine Cristallo Scalzi.

Research on anamorphic optics, optical imperfection and intentional image-form as cinematic language in generative cinema.

[Read the Patreon post](https://www.patreon.com/iamccs/posts/when-cinema-form-146780358) · [Open paper on Zenodo — DOI: 10.5281/zenodo.18069441](https://doi.org/10.5281/zenodo.18069441)

## Installation and documentation

Available through **ComfyUI Manager** or this repository. Model weights and workflow-specific dependencies are installed separately and retain their own requirements and licences.

[Release notes](CHANGELOG.md) · [SuperNodes requirements](SUPERNODES_REQUIREMENTS.md) · [Workflows and guides on Patreon](https://www.patreon.com/IAMCCS)

## Licence

This repository is released under the [GNU GPL v3.0](LICENSE). Preserve the included licence and attribution notices when redistributing or modifying the package. Proprietary IAMCCS applications are distributed separately under their own licences.

---

Created by **IAMCCS / Carmine Cristallo Scalzi** · [Patreon](https://www.patreon.com/IAMCCS) · [Website](https://carminecristalloscalzi.com/) · [Gumroad](https://iamccs.gumroad.com/)
