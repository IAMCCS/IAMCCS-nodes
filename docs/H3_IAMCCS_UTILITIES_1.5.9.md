# IAMCCS Nodes 1.5.9 — GrayTracker and H3 Prompter

**IAMCCS_GrayTracker added + bugs fixed**

GrayTracker is a guide-preparation tool. It keeps the visible performer, removes the original environment and optionally carries selected background trajectories as moving marks over neutral gray. H3 interprets that guide alongside character and environment references to generate a replacement take.

## 1. Prepare the source and dependencies

Load the source video at the intended offset, duration and frame rate. Keep its original background in the frames supplied to GrayTracker: that is where the tracker finds movement evidence. Use the same dimensions and frame sequence for the source images and performer masks.

- The standalone `IAMCCS_GrayTracker` accepts `IMAGE` frames and per-frame `MASK` inputs. White means foreground performer. A compatible upstream segmentation node can supply these masks.
- The integrated R49 route uses installed **SAM 2.1** checkpoints through **ComfyUI-segment-anything-2**. Select the model in Settings PRO. GrayTracker does not download the checkpoint.
- **OpenCV** performs CPU optical-flow tracking; **NumPy** handles arrays and **PyTorch** supplies the ComfyUI tensor boundary. SAM and H3 have separate hardware and memory requirements.
- **VideoHelperSuite** supplies the optional guide-video export interface; FFmpeg supports media encoding. H3 receives the prepared in-memory frames rather than a reloaded encoded guide.
- Local Qwen assistance uses the configured **ComfyUI-ClipProj** tools and a compatible installed writer model. Model weights and external custom nodes retain their own requirements and licences.

## 2. Select the performer

On the standalone node, click **SELECT SAM SUBJECT / visual points**. In R49 open **H3 Settings PRO → OPEN EDITOR → SAM / GRAYTRACKER** and use its visual subject selector.

Choose the intended source video. The displayed image is the first loaded frame at the chosen offset. Add **Keep subject · green** points inside the performer. Add **Exclude background · red** points where an unwanted region could be selected. Use **Undo**, **Remove point** or **Clear points** to correct your selection. Apply the points to the workflow.

These points initialise segmentation. They are not the moving background markers. Inspect the mask or exported guide: selecting points is not proof that SAM has tracked the intended person throughout the clip.

![SAM subject selection](../assets/graytracker-subject-picker.png)

## 3. Choose plain gray or tracked markers

With `tracked_markers`, GrayTracker selects features outside the performer mask and follows them using Lucas–Kanade optical flow. Forward/backward checking rejects unreliable tracks. Lost tracks may be replenished from available background features. Their trajectories are drawn over gray while the performer pixels are retained.

Choose cross, dot, ring or square. Adjust marker count, spacing, size, stroke, contrast and opacity to suit the shot. Use mask margin to keep tracking points away from the performer; feathering controls the mask edge. Fade-in softens newly introduced marks.

Select `gray_only` on the standalone node, or turn **GrayTracker markers OFF** in Settings PRO, to retain SAM isolation without moving marks. Turning off markers is separate from disabling guide preparation.

Optional `external_depth` uses a matching grayscale relative-depth sequence (0 = far, 1 = near; invert when needed). `vertical_perspective` is an image-height proxy. These controls change marker size along existing tracks. They do not generate camera trajectories, metric depth or a 3D scene.

![GrayTracker controls](../assets/graytracker-node.png)

## 4. Inspect the guide before sampling

In R49 enable **Prepare SAM motion guide**, select SAM and set the marker toggle. Use **PREPARE GUIDE / PREVIEW ONLY** before running the expensive H3 generation. The **IAMCCS H3 · SAM / GrayTracker Guide + Preview** backend node makes the preparation visible in the graph. The optional export includes source audio when present; audio conditioning remains a separate part of the generation setup.

Check that the performer, hands and feet remain visible; the unwanted location is removed; marks follow the background rather than the actor; and source timing is preserved. Adjust SAM points before trying to repair a wrong mask with a stronger prompt.

Standalone outputs are `guide_images`, `tracks_json` and `report`. The JSON describes 2D tracks and diagnostics; it is not a calibrated camera-control format.

## 5. Direct the replacement with H3 Prompter

Open **IAMCCS Prompter**, choose **GrayTracking Reference**, and select REF2VA or CharSwap according to the intended generation route. This is an authoring mode, not a new H3 model architecture.

Assign clear reference roles in your natural-language request:

- **Picture 1:** the one character's appearance, face, clothing and materials.
- **Picture 2:** the complete replacement environment throughout the take.
- **Video 1:** performance sequence, timing, framing, subject scale and camera movement.

Describe what must remain and what must change. Include foot contact for a full-body performance. Ask the model to replace gray and marks with the target environment, maintaining coherent perspective and parallax. Avoid giving an unrelated walk cycle or a new camera move when the source performance is the intended action.

For a plain-gray guide, omit marker references. Set the preparation and marker toggles to match the actual guide; turn preparation off for an already prepared input. Regenerate and review the prompt when these choices change.

For the tested local writer setup, install `qwen3vl_4b_int8.safetensors` in ComfyUI's `models/text_encoders`. In the Prompter choose **Qwen / native CLIP → READ QWEN MODELS**, then select the compatible **Prompt writer model**. This writing model is separate from the generation encoder and its Dynamic configuration.

Use **REQUEST → GLOBAL**, inspect and edit the structured sections, then **INJECT → SHOTBOARD**. GrayTracking direction uses `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape` and `non_diegetic_music`. The final wording should describe the actual shot rather than a fixed soldier, forest or example duration.

![Prompter GrayTracking Reference mode](../assets/h3-prompter-graytracking.png)

## 6. Generate, compare and accept

Pass the guide and references to the selected compatible H3 branch. The integrated preparation route supports REF2VA, REF2VID lipsync and CharSwap inputs; each branch retains its own model, conditioning and audio requirements. Begin with a short test at the workflow's intended dimensions and inspect the finished take.

GrayTracker provides visual motion evidence. It does not force frame-exact reproduction, solve lip-sync, guarantee reference identity or turn a generative model into a deterministic compositor. Evaluate the generated face, body motion, foot contact, camera response and environment continuity separately.

## Version and update scope

The package version is **1.5.9** in `pyproject.toml` and `version.json`. R49/R51 names identify backend generations, not the package semantic version. The [README](../README.md) contains the visual overview, app links and anamorphic paper; [CHANGELOG](../CHANGELOG.md) lists the release changes. Historical release documentation retains its original version labels.
