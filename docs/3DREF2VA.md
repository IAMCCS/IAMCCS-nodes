# IAMCCS Nodes v1.5.12 — 3DREF2VA

**Release candidate: model-free authoring and native REF2VA routing. GPU generation still needs validation.**

The new **3DREF2VA** translation mode in IAMCCS H3 Prompter combines three filmmaking methods, each with a separate writer instruction and an editable example. It is an authoring mode, not a new H3 model or native sampler task.

| Method family | Profile | Guide authority | Picture authority |
|---|---|---|---|
| Spatial | Blocks & Primitives | Layout, size, camera, choreography, depth | Identity and final look |
| Spatial | Clay & untextured | Pose, silhouette, geometry, contact | Photographic materials, identity, style |
| Spatial | Textured 3D | Geometry, movement, explicitly retained surface details | Declared appearance transfer |
| Facial | GNM Single | One fitted face track | One identity Picture |
| Facial | GNM Dual | Two fitted face tracks in verified track order | Exactly two identity Pictures |
| Hybrid (experimental) | Spatial + facial | One aligned composite guide | Identity, costume and final look |

Existing 3DREF2VA JSONs are migrated to **Spatial / existing guide**, retaining their six original fields. New fields and method drafts are isolated from the ordinary REF2VA prompt fields. Selecting another profile does not reinterpret or discard the previous draft.

## Start with R49

1. Open a native R49 **REF2VA** workflow, not FL2VA, reference-image generation or subject swap.
2. Connect Prompter → Shotboard → CineInfo H3 → existing atomic H3 backend through CineLinX. Use the existing REF2VA reference sockets.
3. Choose 3DREF2VA and one profile. Add the prepared reference guide using the Prompter upload or choose Backend and connect video to CineInfo. For an uploaded guide the existing loader uses the native 24 fps path and requires VHS. Confirm the guide duration, alignment and trim. Guide audio is off by default; enable it deliberately.
4. Add up to four ordered pictures for the spatial profiles, with the appropriate identity / composition / style roles. For GNM Single use exactly one active identity picture; for Dual use exactly two, ordered to match the verified tracks.
5. Write the actual scene request in words. Use the profile-specific AI writer or edit fields manually. Load Example produces an original editable scenario for the selected method; adjust to the actual media. The editor does not infer a 3D scene, run a mesh tracker or inspect the guide automatically.
6. In Settings PRO choose **REF2VA**, video role **motion_camera** and the intended picture roles. Press **INJECT SHOTBOARD**. Check visible GLOBAL prompt, duration, and clear any obsolete local shot instructions. No sampler, resolution, checkpoint or LoRA change is made automatically.
7. For facial guides, generate or export a compatible GNM track separately. Load a matching Face Motion adapter through the existing model/LoRA route. Single and Dual require a compatible adapter and preparation settings; use the adapter's documentation/model card for exact settings. Inspect the actual first frame and track ordering. Do not equate GNM face-tracking output with exact lip sync or clone identity guarantees.

## Two caption contracts

Spatial and experimental Hybrid use the native REF2VA six fields. Define the guide as Video 1; specify what is retained and what is transferred in retention_analysis. A one-take example can describe a traveller passing through a courtyard, using the guide as layout, depth and camera authority and Picture 1 as identity.

GNM Single and Dual use the Face Motion trigger and six logical lines (four editable fields). Example dual:

```text
face_motion:
subject_definitions:
<Subject 1> is the woman from <Picture 1>, initially screen left. <Subject 2> is the man from <Picture 2>, initially screen right.
detailed_description: Restrained live-action two-shot inside an empty railway café. [Shot 1] <Subject 1> glances at <Subject 2> and then lowers her gaze. <Subject 2> turns toward her, holds the look and slowly relaxes his jaw.
overall_soundscape: Distant railway ambience and room tone.
non_diegetic_music: N/A
```

If explicit speech is required, enter one verified utterance per line in Verified dialogue, then write the precise corresponding tag, for example `<Subject 2> (S2) says: <d>[Italian] Aspetta qui.</d>`. Do not invent a transcript from face motion. The compiler checks the trigger, single shot, Picture assignment and exact utterances. No technical rendering vocabulary appears in the Face Motion caption.

**Hybrid is not a two-video conditioning feature.** Native REF2VA receives one guide. Combine aligned evidence into one guide experimentally, or use separate spatial and facial passes with independent comparison. No performance guarantee is implied.

## Compatibility and rollback

- Existing R49 authoring JSONs can retain their original section values and be recomposed as native REF2VA.
- Existing regular modes are not routed through 3DREF2VA. No GNM model download or dependency is installed automatically.
- Automated checks: model-free compiler/routing and browser-side draft/caption tests. Existing prompt-only tests can run with GPU modules stubbed; actual model inference, transfer quality, video decoding and GPU memory use require a ComfyUI/H3 installation.
- Previous version: 1.5.11, commit `aa9cd15544d1e090f35fecd3fba53dcee6a759a8`. Keep workflows separately and restart ComfyUI after changing node versions.

GNM: [project](https://google.github.io/GNM/body/index.html) · [model](https://huggingface.co/google/gnm-v4) · [ComfyUI-MFM](https://github.com/alisson-anjos/ComfyUI-MFM).
