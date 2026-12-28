// SPDX-License-Identifier: GPL-3.0-or-later

import { THREE_D_MODE, THREE_D_LEGACY, THREE_D_METHODS, FACE_COUNTS, threeDMethod, isFaceMotion, threeDFields, normalizeThreeD, switchThreeD, composeThreeD, validateThreeD, threeDExample } from "./iamccs_3dref2va_prompt.js";
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { beginAiBusy, createModeHelper } from "./iamccs_h3_authoring_helpers.js";
import { H3_REFERENCE_DEMOS } from "./iamccs_h3_reference_demos.js";
import { createPrompterWorkspace } from "./iamccs_h3_prompter_workspace.js";
import { createPrompterInspector } from "./iamccs_h3_prompter_inspector.js";
import { H3_EMOTION_PRESETS } from "./iamccs_h3_emotion_presets.js";

const NODE_TYPE = "IAMCCS_Prompter";

const EMPTY_CHARACTER_SHEET_CONTRACT = `GOAL: create one photorealistic character reference sheet from <Picture 1>.

Use the vision observations to replace <CHARACTER> with a concise subject label grounded only in <Picture 1>; never assume a specific person, gender, costume or identity.

subject_definitions:
<CHARACTER> character from <Picture 1> META for composition.

summary:
[reference generation] static image of a highly realistic photorealistic character reference sheet. Keep the exact same character identity, facial features, hairstyle, body proportions, clothing, colors and overall visual characteristics of <Picture 1>. Transform only the presentation into a realistic photographic character sheet while preserving the character's exact appearance.

retention_analysis:
<CHARACTER>: fully_preserved.

detailed_description:
The target is one static, highly realistic photorealistic character reference sheet showing <CHARACTER> from multiple angles with detailed facial and material references. Every element is cleanly separated by generous white space and does not overlap.

The character looks like a real human photographed in a professional studio: realistic skin pores and subtle imperfections, natural facial anatomy, individual hair strands, realistic eyes, lips and ears, physically accurate lighting, realistic fabric and authentic material textures. The exact identity from <Picture 1> remains consistent in every view, including facial structure, eye shape, nose, lips, jawline, hairstyle, skin tone and distinctive features.

The face remains highly detailed and recognizable in full-body and distant views; it never becomes blurry, generic, simplified, distorted or featureless.

[Shot 1] static image. <CHARACTER> on a clean pure-white studio background as one professional photorealistic character sheet:
1. LEFT: one realistic head-and-chest portrait close-up with highly detailed face, pores, fine facial hair, eyelashes, eye reflections, eyebrows, lips, subtle imperfections and individual hair strands.
2. CENTER: three clearly separated full-body photorealistic views side by side: straight front, straight side profile and straight back. Preserve realistic anatomy, natural proportions, clothing construction, fabric texture, stitching, folds and seams. Keep the face sharp and recognizable at full-body scale.
3. RIGHT: six realistic circular macro details in a narrow 2x3 grid: one eye; mouth and lips; ear; hair color and strands; skin texture and natural color; outfit fabric, stitching and material.

Overall quality: ultra-realistic studio photography, sharp focus, high micro-detail, consistent identity, accurate colors, physically accurate materials, clean white background and non-overlapping elements. Avoid cartoon or painterly styling, plastic skin, artificial smoothing and distorted facial features.`;

const SWAPCHAR_REQUEST = "Replace the main person in Video 1 with the character in Picture 1, retaining performance, framing and original audio.";
const SWAPCHAR_PROMPT = "r34l1sm\nReplace the main person in <Video 1> with the single character in <Picture 1>, preserving that character's face, hair, proportions, clothing and materials. Match the source person's position, scale, pose, gaze, expressions, mouth movements and motion. Preserve the source camera, environment and original audio. Render one continuous scene in the source framing.";
const VFX_EDIT_PROMPT = "vfx_edit: Animate clearly visible translucent fog drifting from left to right between the forest trees behind the knight, while preserving the knight's identity, armor, expressions, performance, camera motion, framing and forest layout.";
const isEditMode = mode => ["v2va_face_swap_lora","ref2va_vfx_edit"].includes(mode);
const swapcharSignature = (project, files) => JSON.stringify([project.request||"",project.swapchar_variant||"identity",project.edit_video||null,project.edit_backend_video||null,project.edit_backend_images||[],project.edit_video_source||"auto",files.slice(0,2).map(f=>[f.path||"",f.file?.size||f.size||0,f.file?.lastModified||f.last_modified||0])]);

const MODE_META = {
    "3dref2va": {label:"3DREF2VA",subtitle:"PLASMA / 3D spatial, facial and hybrid motion guides · native REF2VA",sections:threeDFields({})},
    graytracking_reference: {
        label: "GrayTracking Reference", subtitle: "SAM gray guide · optional moving markers · REF2VA / CharSwap",
        sections: [
            ["subject_definitions", "subject_definitions", "Bind only supplied pictures to appearance and the target environment; Video 1 owns the timed performance and camera."],
            ["summary", "summary", "The requested continuous shot, with the actual subjects, setting and duration from REQUEST."],
            ["retention_analysis", "retention_analysis", "Preserve identity from pictures, exact performance and framing from Video 1; interpret only the enabled guide cues."],
            ["detailed_description", "detailed_description", "Transfer source poses, expression, articulation, timing, scale and camera. Rebuild the target environment throughout, with ground contact when visible."],
            ["overall_soundscape", "overall_soundscape", "Follow the user's sound policy; retain original source audio and supplied words when requested."],
            ["non_diegetic_music", "non_diegetic_music", "Only the music requested by the user."],
        ],
    },
    ref2va_vfx_edit: {label:"VFX Edit",subtitle:"Ref2VA · aligned source-video AddGuide · visual effects",
        sections:[["vfx_prompt","VFX EDIT PROMPT","One concise English edit sentence beginning with vfx_edit:; preserve unrelated source elements."]]},
    v2va_face_swap_lora: {
        label: "SwapChar",
        subtitle: "Character identity from Picture 1 · source Video 1 and original audio",
        sections: [["swap_prompt", "CHARACTER SWAP PROMPT", "Reference identity replaces the source person; camera, performance and original audio stay with Video 1."]],
    },
    reference_image: {
        label: "IMG GENERATOR",
        subtitle: "One reference image / combined reference sheet · H3 REF2VA still",
        sections: [
            ["subject_definitions", "subject_definitions", "Define each character and prop; cite the supplied Picture slots."],
            ["summary", "summary", "Describe the single image or combined reference sheet requested."],
            ["retention_analysis", "retention_analysis", "Specify which visible attributes to preserve from each source."],
            ["detailed_description", "detailed_description", "One fixed composition; sheet panels occupy the same canvas, not separate shots."],
            ["overall_soundscape", "overall_soundscape", "N/A for a still image."],
            ["non_diegetic_music", "non_diegetic_music", "N/A for a still image."],
        ],
    },
    t2va: {
        label: "T2VA",
        subtitle: "Text → video + native audio",
        sections: [
            ["scene", "Scene", "Where, when, atmosphere, subjects and the dramatic situation."],
            ["shot_list", "Timed shot list", "Write a chronological beat list. One primary camera idea is usually stronger than many moves."],
            ["acting", "Acting & motion", "Order visible reactions and body mechanics; describe restrained, filmable behavior."],
            ["dialogue", "Dialogue", "Use <Subject N> (S1) and <d>[English] exact spoken line</d> when speech is required."],
            ["light_and_image", "Light & image", "Lighting direction, exposure, palette, texture, depth and realism."],
            ["camera", "Camera", "Framing, camera height, lens feeling and one coherent physical movement."],
            ["production_sound", "Production sound", "Chronological ambience, dialogue, contact sounds, effects and perspective."],
            ["non_diegetic_music", "Non-diegetic music", "Audience-only score. Keep it distinct from sound that exists inside the scene."],
        ],
    },
    i2va: {
        label: "I2VA",
        subtitle: "Opening image → video + native audio",
        sections: [
            ["reference_use", "Reference use", "State that <Picture 1> is the complete opening-frame authority, not a loose inspiration."],
            ["identity_continuity_locks", "Identity / continuity locks", "List the visual facts that cannot change: face, clothes, props, geography, light and screen side."],
            ["scene", "Scene", "Describe what becomes active beyond the still opening image."],
            ["shot_list", "Timed shot list", "Chronological beats from the supplied frame to the final moment."],
            ["acting", "Acting & motion", "Natural sequencing of gaze, breath, hands, weight shift and interaction."],
            ["dialogue", "Dialogue", "Exact words and speaker labels only when needed."],
            ["light_and_image", "Light & image", "Preserve the source image unless a motivated lighting change is part of the action."],
            ["camera", "Camera", "Animate from the source perspective with one physically plausible move."],
            ["production_sound", "Production sound", "Sound events tied to visible actions, space and camera distance."],
            ["non_diegetic_music", "Non-diegetic music", "Optional audience-only score and its entrance or exit."],
        ],
    },
    fl2va: {
        label: "FL2VA",
        subtitle: "First + last frame → video + native audio",
        sections: [
            ["boundary_frames", "Boundary frames", "Define <Picture 1> as the opening and <Picture 2> as the ending composition. The Shotboard supplies the exact final timestamp."],
            ["reference_use", "Reference use", "Explain which visual facts come from each boundary image."],
            ["identity_continuity_locks", "Identity / continuity locks", "Lock subject identity, wardrobe, props, geography, lighting logic and screen direction across the bridge."],
            ["action", "Connecting action", "Describe the physical transformation that plausibly connects the two frames."],
            ["shot_list", "Timed shot list", "Order the intermediate action; reach the final framing only near the end."],
            ["acting", "Acting & motion", "Performance beats and body mechanics through the transition."],
            ["dialogue", "Dialogue", "Exact spoken lines with subject labels; keep timing compatible with the chunk."],
            ["light_and_image", "Light & image", "Preserve or motivate changes between both boundary frames."],
            ["camera", "Camera", "One continuous camera path connecting the start and final composition."],
            ["production_sound", "Production sound", "Chronological ambience, movement, effects and speech over the whole bridge."],
            ["non_diegetic_music", "Non-diegetic music", "Optional score, separated from the diegetic soundscape."],
        ],
    },
    ref2va: {
        label: "REF2VA",
        subtitle: "Multi-reference image / video / audio",
        sections: [
            ["subject_definitions", "subject_definitions", "Define every persistent <Subject N> and the references that establish identity, objects or environment."],
            ["summary", "summary", "A concise intent statement: who, where, what changes and what the finished moment should feel like."],
            ["retention_analysis", "retention_analysis", "Assign what must be retained from each <Picture N>, <Video N> and <Audio N>; separate identity, motion, composition, style and sound roles."],
            ["detailed_description", "detailed_description", "Write the chronological audiovisual event with subject labels, actions, framing, continuity and exact dialogue."],
            ["overall_soundscape", "overall_soundscape", "All audible in-world layers, their timing, perspective, space, dialogue and effects."],
            ["non_diegetic_music", "non_diegetic_music", "Only audience-facing music; say none when no score is wanted."],
        ],
    },
    v2va_object_swap: {
        label: "V2VA OBJECT SWAP",
        subtitle: "Picture-defined replacement inside source Video 1",
        sections: [
            ["v2va_subject_definitions", "Subject definitions", "Map each connected <Picture N> to a stable replacement <Subject N>, and identify the source subject in <Video 1>."],
            ["v2va_source_video_authority", "Source Video 1 authority", "State that <Video 1> governs source duration, action timing, camera, framing, occlusion order, environment and edit rhythm."],
            ["v2va_replacement_retention", "Replacement / retention analysis", "Separate exactly what is replaced from the source subjects, environment, interactions, contacts and light response that remain."],
            ["v2va_interval_edits", "Interval edit instructions", "Use source-video time ranges only when different intervals need different visible changes."],
            ["v2va_sound_policy", "Sound policy", "Choose whether connected source audio is retained, replaced, muted or supplemented. Name <Audio 1> only when it is connected."],
            ["v2va_exclusions", "Continuity authority", "State the stable subject count, source environment, source camera, occlusion order and explicitly connected control signals in affirmative terms."],
        ],
    },
    audio_driven: {
        label: "AUDIO DRIVE",
        subtitle: "Custom audio → synchronized H3 performance",
        sections: [
            ["audio_drive_contract", "Audio drive contract", "Declare that connected custom audio owns timing, pauses, breaths and spoken order."],
            ["audio_subject_map", "Subject / speaker map", "Map each visible <Subject N> to a stable speaker label such as (S1)."],
            ["audio_scene_intent", "Scene intent", "Location, time, dramatic purpose and the visible starting situation. Keep the authored story and connected audio as the narrative authority."],
            ["audio_timed_performance", "Timed performance", "Map phrases, pauses and breaths to chronological facial, gaze, gesture and body action."],
            ["audio_dialogue_map", "Dialogue map", "Use <Subject 1> (S1): <d>[Language] ...</d>; transcript wording must match the user's audio."],
            ["audio_visual_sync", "Visible sync cues", "Mouth articulation, breath, contact or musical actions that must visibly follow the soundtrack."],
            ["audio_camera_sync", "Camera", "Keep the speaker readable with one coherent shot design; avoid hiding the mouth during required sync."],
            ["audio_environment", "Environment sound", "Describe ambience and contact layers that complement the custom-audio authority."],
            ["audio_continuity_locks", "Continuity safeguards", "Identity, wardrobe, anatomy, props, geography, eyeline and lip visibility that cannot drift."],
        ],
    },
    multi_shot_lipsync: {
        label: "LONG MULTI-SHOT",
        subtitle: "Guided editorial cuts + one continuous AudioBoard lip-sync track",
        sections: [
            ["multishot_audio_contract", "Continuous audio contract", "The connected AudioBoard track owns exact words, timing, pauses and breaths across every guided shot."],
            ["multishot_subject_map", "Subject / speaker map", "Assign stable <Subject N> and (SN) labels to every visible speaker."],
            ["multishot_global_direction", "Global film direction", "Define the shared location, dramatic purpose, visual language and geography of the complete sequence."],
            ["multishot_shot_plan", "Guided shot cuts", "Describe each Shotboard image as a distinct [Shot N] opening guide. These are editorial cuts, not FLF interpolation targets."],
            ["multishot_dialogue_map", "Dialogue map", "Keep the transcript identical to the connected audio and use <Subject N> (SN): <d>[Language] ...</d>."],
            ["multishot_lip_sync", "Visible lip sync", "Specify active speaker, readable mouth, synchronized breath/expression and silent listener behavior for each shot."],
            ["multishot_cut_policy", "Editorial cut policy", "State where hard cuts occur and prevent morphing or blending between different guide images."],
            ["multishot_chunk_handoff", "Technical chunk handoff", "Motion Context may bridge hidden H3 chunks inside a shot, but must never erase an authored Shotboard cut."],
            ["multishot_continuity_locks", "Continuity safeguards", "Lock identity, wardrobe, props, location, screen direction and eyelines across the sequence."],
            ["multishot_environment", "Production sound", "Keep one coherent acoustic bed beneath the continuous dialogue and add only visibly motivated contacts."],
        ],
    },
};

const MODE_ALIASES = {
    swapchar: "v2va_face_swap_lora",
    v2v_object_swap: "v2va_object_swap",
    v2va: "v2va_object_swap",
    object_swap: "v2va_object_swap",
    longvid_motion_context: "multi_shot_lipsync",
    longvid_lipsync: "multi_shot_lipsync",
    multishot_lipsync: "multi_shot_lipsync",
};

function canonicalMode(value) {
    const raw = String(value || "t2va").trim().toLowerCase();
    const resolved = MODE_ALIASES[raw] || raw;
    return MODE_META[resolved] ? resolved : "t2va";
}

const EXAMPLES = {
    t2va: {
        scene: "Night inside a nearly empty glasshouse café. <Subject 1>, a botanist in a dark green apron, notices one fern moving although every window is closed.",
        shot_list: "0.00-2.00s: medium-wide stillness around the counter. 2.00-4.50s: the fern bends toward <Subject 1> and droplets fall. 4.50s-end: <Subject 1> approaches by one step and raises a hand without touching it.",
        acting: "The reaction begins in the eyes, then the breath stops, then one cautious step. Keep hands anatomically stable and movement understated.",
        dialogue: "<Subject 1> (S1): <d>[English] You heard it too.</d>",
        light_and_image: "Moon-blue glass reflections, one warm counter practical, damp leaves with realistic specular detail, restrained contrast and shallow atmospheric depth.",
        camera: "One slow slider move from right to left at counter height, using foreground leaves for natural parallax; no cut.",
        production_sound: "Low refrigerator hum, soft rain on glass, one ceramic cup settling, leaf droplets, close quiet dialogue with greenhouse reflections.",
        non_diegetic_music: "One distant bowed-glass tone begins after the fern moves, very low beneath the location sound.",
        negatives: "No extra people, no face drift, no plant morphing, no sudden zoom, no jump cut, no text, no logo, no exaggerated horror expression.",
    },
    i2va: {
        reference_use: "Use <Picture 1> as the exact opening-frame authority for <Subject 1>, wardrobe, environment, lens perspective and daylight. Continue from it without redesign.",
        identity_continuity_locks: "Keep <Subject 1>'s face, wardrobe, held objects, screen position and the complete opening environment unchanged.",
        scene: "The still opening frame becomes active through restrained subject movement and environmental motion that already belongs to the supplied image.",
        shot_list: "0.00-1.50s: preserve the supplied composition. 1.50-4.00s: <Subject 1> begins the requested primary action. 4.00s-end: continue that action naturally while the environment responds with subtle secondary motion.",
        acting: "Begin with gaze and breath, then a clear weight shift and one physically coherent primary action. Keep hands and contacts stable.",
        dialogue: "",
        light_and_image: "Retain the source illumination, palette and material response; any moving reflection remains physically tied to visible subjects and surfaces.",
        camera: "Begin from the source perspective, then perform one smooth parallel tracking move with mild background parallax.",
        production_sound: "Generate only sounds motivated by visible actions and the supplied environment, with perspective following the camera.",
        non_diegetic_music: "No score.",
        negatives: "No wardrobe change, added props, altered environment, duplicate subject, speed ramp, cut, captions or source-frame redesign.",
    },
    fl2va: {
        boundary_frames: "Open exactly on <Picture 1> and arrive naturally at <Picture 2> as the final composition. Treat both as complete boundary frames; do not dissolve or morph between them.",
        reference_use: "<Picture 1> fixes the wide workshop layout and opening pose. <Picture 2> fixes the close final framing, finished clay vessel and hand placement.",
        identity_continuity_locks: "Preserve <Subject 1>'s face, linen shirt, apron, wheel, clay color, window direction and left-hand screen position throughout.",
        action: "<Subject 1> leans into the wheel, narrows the vessel neck with both hands and lifts the gaze as the camera approaches the final close framing.",
        shot_list: "Opening third: hold the wide spatial relationship. Middle: travel forward while the hands shape the spinning neck. Final third: slow the move, complete the vessel and settle exactly into <Picture 2> near the end.",
        acting: "Focused breathing, small finger pressure changes, stable wrists and one calm glance upward after the shape is complete.",
        dialogue: "",
        light_and_image: "Warm side window, fine clay dust, realistic wet clay highlights; preserve exposure and color continuity between both references.",
        camera: "One continuous gentle dolly-in with a slight lowering of camera height; arrive at the final lens perspective only during the last beat.",
        production_sound: "Steady wheel motor, wet clay friction, apron movement, a distant workshop door, breathing close to the final camera position.",
        non_diegetic_music: "No score; let the wheel rhythm carry the scene.",
        negatives: "No dissolve, no object morph, no hand duplication, no face drift, no sudden lens change, no early arrival at the final frame, no text.",
    },
    ref2va: {
        subject_definitions: "<Subject 1>: the street drummer established by <Picture 1>; retain face, shaved hair, indigo jacket and silver wrist tape.\n<Subject 2>: the compact red drum kit established by <Picture 2>; retain shell color, hardware layout and scale.",
        summary: "At dusk beneath an overpass, <Subject 1> builds a restrained rhythm on <Subject 2> while the camera makes one low circular move and nearby pedestrians gradually notice.",
        retention_analysis: "Use <Picture 1> for <Subject 1> identity and wardrobe. Use <Picture 2> for <Subject 2> construction and color. If <Video 1> is connected, retain only its hand rhythm and camera cadence, not its performer identity or background. If <Audio 1> is connected, retain drum timbre and tempo, not unrelated ambience.",
        detailed_description: "Begin low and close to <Subject 2> as <Subject 1> taps a sparse pattern with brushes. Continue in one clockwise move, revealing the performer and concrete columns. The rhythm grows through one controlled fill, then stops on a precise final hit as <Subject 1> looks toward an off-camera listener. Preserve subject labels and the spatial side of every drum throughout.",
        overall_soundscape: "Dry brush hits expand into a compact stereo kit, with traffic wash above, shoe movement on concrete and short overpass reflections. Keep the drum transients synchronized to visible contacts and reduce traffic as the camera closes in.",
        non_diegetic_music: "None. Every musical element is performed visibly by <Subject 1> on <Subject 2>.",
    },
    v2va_object_swap: {
        v2va_subject_definitions: "<Picture 1> defines the replacement <Subject 1>: [write only visible identity, body, wardrobe, material or object facts that must be preserved].\n<Video 1> contains source <Subject 2>: [identify exactly what is being replaced]. Each additional <Picture N> may define only its named <Subject N> or continuity attribute.",
        v2va_source_video_authority: "<Video 1> is the temporal source authority for duration, action timing, body or object motion, camera path, framing, occlusion order, environment and edit rhythm. Preserve those relationships unless an interval instruction explicitly changes one.",
        v2va_replacement_retention: "Replace source <Subject 2> from <Video 1> with replacement <Subject 1> from <Picture 1>. Retain [list source environment, secondary subjects, interactions, contact points, lighting response and camera behavior]. Change only [list requested identity, object, clothing or appearance attributes].",
        v2va_interval_edits: "[Define source-time intervals from <Video 1>, for example 00:00.00-00:02.50, and state the visible replacement action or retained event in each interval. Leave this field untimed when the edit applies uniformly to the complete source video.]",
        v2va_sound_policy: "[State whether connected source-video audio is retained, replaced, muted or supplemented. Name <Audio 1> only when an audio reference is actually connected. Keep dialogue wording, lip timing, contact sounds and ambience consistent with the chosen policy.]",
        v2va_exclusions: "Do not change unselected subjects, source environment, camera trajectory, duration, occlusion order or interactions. No identity blending between <Subject 1> and <Subject 2>, duplicate replacement, geometry drift, temporal jump, subtitle, logo or invented reference.",
    },
    audio_driven: {
        audio_drive_contract: "Treat the connected custom audio as the timing authority. Preserve its order, pauses, breaths and duration; do not invent, remove or reorder speech.",
        audio_subject_map: "<Subject 1> (S1): [describe the visible speaker and the identity/reference facts that must remain stable].",
        audio_scene_intent: "[Describe location, time, dramatic purpose and the visible starting situation.]",
        audio_timed_performance: "[Map audible phrases, pauses and breaths to chronological facial expression, gaze, gesture and body action.]",
        audio_dialogue_map: "<Subject 1> (S1): <d>[Language] ...</d>",
        audio_visual_sync: "[Describe visible mouth articulation, breath, contact or musical actions that must synchronize with the connected audio.]",
        audio_camera_sync: "[Describe one coherent framing and camera move that supports the timed performance without hiding the speaker.]",
        audio_environment: "[Describe only environmental ambience and contact sounds not already fixed by the custom audio.]",
        audio_continuity_locks: "[List identity, wardrobe, anatomy, prop, geography, eyeline and lip-visibility facts that cannot drift.]",
    },
    multi_shot_lipsync: {
        multishot_audio_contract: "Treat the connected AudioBoard track as one continuous, immutable timing authority across every guided shot. Preserve its exact words, order, pauses, breaths and duration.",
        multishot_subject_map: "<Subject 1> (S1): the first visible speaker and identity authority.\n<Subject 2> (S2): the second visible speaker and identity authority.",
        multishot_global_direction: "A tense cinematic field-and-reverse-field dialogue in one coherent location. Each Shotboard image starts a distinct editorial shot while the connected dialogue remains continuous across the cuts.",
        multishot_shot_plan: "[Shot 1] Begin on <Picture 1> with <Subject 1> speaking and <Subject 2> listening. [Shot 2] Hard cut to <Picture 2> for the reply. [Shot 3] Hard cut to <Picture 3> for the final reaction. Do not morph between guide images.",
        multishot_dialogue_map: "<Subject 1> (S1): <d>[English] We cannot stay here.</d>\n<Subject 2> (S2): <d>[English] Then stop looking back.</d>",
        multishot_lip_sync: "Keep the active speaker's mouth clearly visible and synchronize articulation, breath, expression and head motion to the connected custom audio. The listener remains silent unless their own line is audible.",
        multishot_cut_policy: "Use intentional hard editorial cuts at Shotboard image boundaries. A new guide image begins a new shot; it is not a request to interpolate or visually blend the two compositions.",
        multishot_chunk_handoff: "Motion Context may bridge hidden technical H3 chunks inside one shot, but it must not erase an authored Shotboard cut. Keep speech clear of independent technical handoff beats where required.",
        multishot_continuity_locks: "Preserve subject identity, wardrobe, props, location, screen direction and eyelines across every shot. No identity blending, duplicate speaker, guide-image mosaic, morph or unmotivated scene change.",
        multishot_environment: "Maintain one coherent room tone and acoustic perspective beneath the continuous dialogue. Add only contact sounds visibly motivated by each shot; do not replace or reorder the connected voice track.",
    },
};

const T2V_PROJECTS = [
    {
        id: "glasshouse_signal",
        name: "Glasshouse Signal",
        sections: EXAMPLES.t2va,
    },
    {
        id: "railway_blue_hour",
        name: "Railway Blue Hour",
        sections: {
            scene: "Before sunrise on a rain-polished railway platform, <Subject 1>, a tired courier in a charcoal coat, waits beside a silver case as an empty train approaches through blue mist.",
            shot_list: "0.00-1.50s: hold a medium-wide profile and establish the empty platform. 1.50-3.70s: the train enters and moving reflections cross <Subject 1>. 3.70s-end: <Subject 1> turns toward camera and grips the case.",
            acting: "Tension begins in the shoulders, then the eyes react, then one deliberate turn. Preserve natural blinking, breathing and restrained hand movement.",
            dialogue: "<Subject 1> (S1): <d>[English] Not this train.</d>",
            light_and_image: "Cool predawn ambience, practical sodium lamps, wet reflections, realistic skin texture, restrained contrast and cinematic depth without artificial glow.",
            camera: "One slow lateral tracking move at chest height with mild foreground parallax; maintain one lens language and do not cut.",
            production_sound: "Distant rail vibration, light rain on the metal roof, one approaching brake squeal, coat movement and close dialogue with platform reflections.",
            non_diegetic_music: "A sparse low cello pulse enters only after the train becomes visible, beneath the physical scene sound.",
            negatives: "No identity drift, duplicate people, wardrobe change, warped hands, sudden zoom, jump cut, subtitles, text or logo.",
        },
    },
    {
        id: "desert_convoy",
        name: "Desert Convoy",
        sections: {
            scene: "Late afternoon on a vast salt desert. <Subject 1>, a mechanic in a faded red scarf, stands beside a stalled solar rover while a distant dust column approaches.",
            shot_list: "0.00-1.20s: wide stillness around the rover. 1.20-3.40s: <Subject 1> notices the dust and closes the engine panel. 3.40s-end: the rover powers on as the approaching convoy resolves in the heat haze.",
            acting: "A small glance triggers a practical sequence: close the panel, secure the latch, rise and shield the eyes. Keep weight and hand contacts physically grounded.",
            dialogue: "<Subject 1> (S1): <d>[English] Right on time.</d>",
            light_and_image: "Hard amber side light, pale salt reflections, fine airborne dust, sun-worn fabric and realistic metallic heat shimmer.",
            camera: "Begin low beside the rover wheel and perform one measured crane rise into a wider reveal; no cut.",
            production_sound: "Dry wind, cooling metal ticks, latch contact, electric motor startup and a distant layered engine rumble.",
            non_diegetic_music: "One restrained analog bass note appears with the convoy silhouette, then holds.",
            negatives: "No extra vehicles appearing suddenly, no rover deformation, no floating dust indoors, no face drift, no speed ramp, no text or logo.",
        },
    },
    {
        id: "noir_diner",
        name: "Noir Diner Dialogue",
        sections: {
            scene: "Midnight inside a nearly empty roadside diner. <Subject 1>, a private investigator with a damp wool coat, sits opposite <Subject 2>, an exhausted night waitress, beneath a flickering sign.",
            shot_list: "0.00-1.40s: hold both subjects across the booth. 1.40-3.30s: <Subject 2> slides a sealed envelope across the table. 3.30s-end: <Subject 1> stops it with two fingers and looks up.",
            acting: "Use quiet micro-performance: guarded eye contact, one controlled breath and precise hand contact with the envelope. Both subjects remain seated.",
            dialogue: "<Subject 2> (S2): <d>[English] You were never here.</d> <Subject 1> answers only with a small nod.",
            light_and_image: "Green-blue window spill, warm tungsten practicals, rain traces on glass, natural skin exposure and subtle film grain.",
            camera: "One slow push across table height, maintaining the two-shot until the final emphasis on <Subject 1>; no reverse angle and no cut.",
            production_sound: "Rain against glass, refrigerator hum, distant tire wash, ceramic cup resonance, paper sliding and intimate booth dialogue.",
            non_diegetic_music: "No score until the envelope stops; then one almost inaudible brushed-cymbal swell.",
            negatives: "No lip-sync drift, no duplicated hands, no changing envelope, no added customers, no neon color shift, no jump cut, no captions.",
        },
    },
    {
        id: "orbital_rescue",
        name: "Orbital Rescue",
        sections: {
            scene: "In low orbit above a blue planet, <Subject 1>, an astronaut in a practical white EVA suit, is tethered outside a damaged research station while a loose equipment case drifts away.",
            shot_list: "0.00-1.30s: establish the astronaut, station hull and drifting case. 1.30-3.40s: <Subject 1> fires one short maneuvering burst and reaches along the tether. 3.40s-end: the glove catches the case handle and rotation settles.",
            acting: "Movement is slow and inertial. The torso reacts after each thruster burst, the tether stays under tension and the catch transfers momentum through the arm.",
            dialogue: "<Subject 1> (S1): <d>[English] Payload secured.</d>",
            light_and_image: "Unfiltered orbital sunlight, deep black space, controlled visor reflections, detailed suit fabric and physically plausible Earth bounce light.",
            camera: "One stabilized exterior tracking move parallel to the hull with subtle orbital drift; preserve orientation and never cut.",
            production_sound: "Inside-suit breathing, radio compression, short thruster impulses, tether vibration and muted glove contact; exterior space remains silent.",
            non_diegetic_music: "A restrained high string harmonic enters during the reach and resolves on the catch.",
            negatives: "No gravity-like falling, no flapping cloth, no changing station geometry, no extra limbs, no visor face drift, no lens flare overload, no text.",
        },
    },
    {
        id: "multi_shot_character_bible",
        name: "Multi-Shot Character Bible",
        sections: {
            scene: `[CHARACTER BIBLE · EDIT BEFORE USE]
<Subject 1> (S1): [name, age range, face geometry, hair, body scale, wardrobe, signature materials and colors].
<Subject 2> (S2): [name, age range, face geometry, hair, body scale, wardrobe, signature materials and colors].
<Subject 3> (S3, optional): [name, identity and wardrobe anchors].
<Prop 1> (P1): [shape, scale, material, color, wear and current owner].
Environment anchor: [location geometry, period, weather, practical light sources and fixed spatial landmarks].
Visual style anchor: [camera format, lens family, palette, contrast, texture and finishing language].

Treat this Bible as shared global continuity for every Shotboard slot. The local prompt is the authority for that shot's immediate action, camera and timing; it must not silently replace these identity anchors.`,
            shot_list: `[CONTINUITY LEDGER]
Initial state: [positions, wardrobe state, prop ownership, injuries, wetness, dirt and time of day].
Persistent change after Shot [N]: [describe the change once, then preserve it verbatim in every later shot].
Persistent change after Shot [N]: [describe the next state change].

For each local shot, specify only: visible action, participating Subject IDs, screen direction, framing, camera movement and timing. Preserve all current Bible and ledger facts unless the local shot explicitly changes one.`,
            acting: "Preserve each subject's facial structure, body scale, age, wardrobe fit and movement signature across cuts. Use restrained, motivated micro-performance. Do not merge identities, exchange costumes or transfer gestures between subjects.",
            dialogue: `<Subject 1> (S1): <d>[Language] [exact line, if any]</d>
<Subject 2> (S2): <d>[Language] [exact line, if any]</d>
<Subject 3> (S3): <d>[Language] [exact line, if any]</d>
Only the named speaker moves their lips for each line. Keep speaker IDs stable in every local prompt; delete unused dialogue rows.`,
            light_and_image: "Apply the Visual style anchor and Environment anchor consistently across every shot. Preserve skin tone, wardrobe color, prop material response, light direction, weather and time-of-day continuity while allowing shot-specific exposure changes that are physically motivated.",
            camera: "The Shotboard local prompt defines the shot-specific framing, lens and movement. Preserve screen direction, eyelines, subject handedness and spatial geography across cuts. Do not invent an unrequested zoom, reverse angle or transition.",
            production_sound: "Maintain coherent room tone, acoustic perspective and prop sound identity across the sequence. Tie dialogue to stable Speaker IDs and add only sounds motivated by visible actions in the active local shot.",
            non_diegetic_music: "Keep one continuous score language across shots unless a local prompt explicitly requests a motivated cue change. Do not let music replace production sound or dialogue.",
            negatives: "No identity drift, face blending, body-scale drift, wardrobe reset, unexplained costume change, prop disappearance, prop-owner swap, continuity rollback, environment replacement, duplicate subject, speaker swap, lip-sync drift, guide-sheet mosaic, captions, watermark or logo.",
        },
    },
];

function widget(node, name) {
    return node?.widgets?.find((item) => item.name === name);
}

function setWidget(node, name, value) {
    const target = widget(node, name);
    if (!target) return;
    target.value = value;
    try { target.callback?.(value); } catch {}
}

function hideWidget(target) {
    if (!target) return;
    if (target._iamccsPrompterHidden) {
        target.type = "hidden";
        target.hidden = true;
        target.computeSize = () => [0, 0];
        target.draw = () => {};
        return;
    }
    target.origType = target.origType || target.type;
    target._iamccsPrompterOrigCompute = target.computeSize;
    target._iamccsPrompterOrigDraw = target.draw;
    target.type = "hidden";
    target.hidden = true;
    target.computeSize = () => [0, 0];
    target.draw = () => {};
    target.serializeValue = target.serializeValue || (() => target.value);
    target._iamccsPrompterHidden = true;
}

function safeProject(raw) {
    let parsed = {};
    try { parsed = JSON.parse(String(raw || "{}")); } catch {}
    const sections = parsed.sections && typeof parsed.sections === "object" ? { ...parsed.sections } : {};
    let evolvingTimeline = String(parsed.evolving_timeline || "");
    const authoredTimedLines = extractTimedEvolvingLines(sections.action || sections.shot_list || "");
    // Never migrate a stock demo into authored prompt truth. Keep a real
    // authored schedule; otherwise remove the legacy demo completely.
    if (normalizeEvolvingText(evolvingTimeline) === normalizeEvolvingText(LEGACY_UMBRELLA_DEMO)) {
        evolvingTimeline = authoredTimedLines
            && normalizeEvolvingText(authoredTimedLines) !== normalizeEvolvingText(LEGACY_UMBRELLA_DEMO)
            ? authoredTimedLines
            : "";
        sections.action = evolvingTimeline;
        sections.shot_list = evolvingTimeline;
    }
    // Remove only byte-equivalent stock Army values saved by older builds.
    // User-authored Army scenes remain untouched; this targets the known demo
    // strings that previously leaked into unrelated projects.
    const stockArmy = [
        armyExampleSections(EXTENDED_ARMY_DEMO, { evolving:true }),
        armyExampleSections(CONTINUOUS_ARMY_ACTION),
    ];
    Object.keys(sections).forEach((key) => {
        const value = normalizeEvolvingText(sections[key]);
        if (value && stockArmy.some((preset) => value === normalizeEvolvingText(preset[key]))) sections[key] = "";
    });
    if ([EXTENDED_ARMY_DEMO, CONTINUOUS_ARMY_ACTION].some((value) => normalizeEvolvingText(evolvingTimeline) === normalizeEvolvingText(value))) evolvingTimeline = "";
    const stockProjectName = /^(?:Army Extended|Army Continuous)$/i.test(String(parsed.project_name || "").trim());
    if (stockProjectName) {
        Object.keys(sections).forEach((key) => { sections[key] = ""; });
        evolvingTimeline = "";
    }
    const cleanRequest = stockProjectName || [EXTENDED_ARMY_REQUEST, CONTINUOUS_ARMY_REQUEST].some((value) => normalizeEvolvingText(parsed.request) === normalizeEvolvingText(value)) ? "" : String(parsed.request || "");
    const cleanName = stockProjectName ? "Untitled H3 Prompt" : String(parsed.project_name || "Untitled H3 Prompt");
    const sourceVersion = Number(parsed.schema_version || 0);
    const savedPolicy = String(parsed.extended_conditioning_policy || "").toLowerCase();
    const conditioningPolicy = savedPolicy === "evolving" ? "evolving"
        : savedPolicy === "continuous" && (sourceVersion >= 7 || parsed.conditioning_mode_explicit === true) ? "continuous"
        : "default";
    return normalizeThreeD({
        schema: "iamccs.minimax_h3.prompter_project",
        schema_version: 7,
        project_name: cleanName,
        task_mode: canonicalMode(parsed.task_mode),
        image_preset: parsed.image_preset === "reference_sheet" ? "reference_sheet" : "single_image",
        injection_target: ["global", "local_auto", "local_1", "local_2", "local_3"].includes(parsed.injection_target) ? parsed.injection_target : "global",
        writing_mode: ["manual", "guided", "assistant_fill"].includes(parsed.writing_mode) ? parsed.writing_mode : "guided",
        merge_policy: ["replace", "append"].includes(parsed.merge_policy) ? parsed.merge_policy : "replace",
        extended_conditioning_policy: conditioningPolicy,
        conditioning_mode_explicit: sourceVersion >= 7 || parsed.conditioning_mode_explicit === true,
        evolving_timeline: evolvingTimeline,
        ai_direction: String(parsed.ai_direction || ""),
        ai_scope: String(parsed.ai_scope || "active_field"),
        ai_visual_roles: parsed.ai_visual_roles && typeof parsed.ai_visual_roles === "object" ? { ...parsed.ai_visual_roles } : {},
        ai_visual_files: Array.isArray(parsed.ai_visual_files) ? parsed.ai_visual_files.slice(0, 9).map((item) => ({
            name: String(item?.name || ""), path: String(item?.path || ""), mime_type: String(item?.mime_type || "image/png"),
            size: Number(item?.size || 0), last_modified: Number(item?.last_modified || 0),
        })).filter((item) => item.name && item.path) : [],
        omni_preset: parsed.omni_preset === true,
        graytracking_engine: parsed.graytracking_engine === "charswap" ? "charswap" : "ref2va",
        graytracking_markers: parsed.graytracking_markers !== false,
        omni_audio_files: Array.isArray(parsed.omni_audio_files) ? parsed.omni_audio_files.slice(0,3) : [],
        omni_voice_bindings: Array.isArray(parsed.omni_voice_bindings) ? parsed.omni_voice_bindings.map(row => ({...row})) : [],
        swapchar_variant: parsed.task_mode === "ref2va_vfx_edit" ? "vfx" : (parsed.swapchar_variant === "environment" ? "environment" : "identity"),
        edit_video: parsed.edit_video && typeof parsed.edit_video === "object" ? {...parsed.edit_video} : null,
        edit_video_source: ["auto","prompter","backend"].includes(parsed.edit_video_source) ? parsed.edit_video_source : "auto",
        edit_backend_video: parsed.edit_backend_video || null,
        visual_story_relationship: String(parsed.visual_story_relationship || ""),
        visual_story_plan: parsed.visual_story_plan && typeof parsed.visual_story_plan === "object" ? { ...parsed.visual_story_plan } : {},
        request: canonicalMode(parsed.task_mode) === "v2va_face_swap_lora" ? (cleanRequest || SWAPCHAR_REQUEST) : cleanRequest,
        swapchar_ai_signature: String(parsed.swapchar_ai_signature || ""),
        final_prompt_override_enabled: parsed.final_prompt_override_enabled === true,
        final_prompt_override: String(parsed.final_prompt_override || ""),
        final_local_prompt_override_enabled: parsed.final_local_prompt_override_enabled === true,
        final_local_prompt_override: String(parsed.final_local_prompt_override || ""),
        audio_transcript: String(parsed.audio_transcript || ""),
        audio_dialogue_tag: String(parsed.audio_dialogue_tag || ""),
        local_prompts: stockProjectName ? [] : (Array.isArray(parsed.local_prompts) ? parsed.local_prompts.map(row => ({...row})) : []),
        authority_map: parsed.authority_map && typeof parsed.authority_map === "object" ? { ...parsed.authority_map } : {},
        sections,
    }, parsed);
}

const LEGACY_UMBRELLA_DEMO = `0-5 seconds: the woman walks steadily through the city, looking ahead.
At 5 seconds she notices a red umbrella and slows down while turning her gaze toward it.
At 10 seconds she stops beside the umbrella, reaches for it, and smiles.
At 15 seconds she opens the umbrella and continues walking as the camera gently follows.`;

const EXTENDED_ARMY_DEMO = `0-8 seconds: the commander remains still, holds the camera's gaze and takes one controlled breath while the formation remains ready behind her.
At 8 seconds she raises her right hand and the soldiers tighten their formation while the banners continue moving in the same wind.
At 16 seconds she lowers her hand and begins a steady forward march; the formation advances with her while the camera tracks backward at matching speed.
At 24 seconds, without stopping the march, she draws her sword and the soldiers raise their shields while preserving direction, momentum and camera trajectory.`;

const EXTENDED_ARMY_REQUEST = `Create one continuous 30-second shot from the supplied opening image. From 0 to 8 seconds the commander remains still, looks into the camera and takes one controlled breath. At 8 seconds she raises her right hand and the soldiers tighten their formation. At 16 seconds she lowers her hand and begins a steady forward march while the camera tracks backward. At 24 seconds she draws her sword without stopping and the soldiers raise their shields. Preserve the commander, armor, soldiers, banners, weapons, daylight, geography, wind and camera axis. Do not perform later actions early.`;

const CONTINUOUS_ARMY_REQUEST = `Create one uninterrupted 30-second shot from the supplied opening image. The commander leads the formation in one steady forward march for the complete take while the camera tracks backward at matching speed. Keep her sword sheathed and preserve the same pace, formation, banners, wind, daylight, geography and camera axis without introducing a new action phase.`;

const CONTINUOUS_ARMY_ACTION = `For the complete take, the commander leads the soldiers in one steady forward march while the camera tracks backward at matching speed. Her sword remains sheathed. Preserve a single continuous action, pace and direction without a timed change, cut or reset.`;

function armyExampleSections(action, { evolving = false } = {}) {
    return {
        boundary_frames:"Use <Picture 1> as the exact opening-frame authority for the complete take.",
        reference_use:"<Picture 1> defines the commander, soldiers, armor, banners, weapons, landscape, daylight, formation and opening camera axis.",
        identity_continuity_locks:"Preserve the commander, armor, soldiers, banners, weapons, daylight, geography, wind and camera axis.",
        action,
        shot_list:action,
        acting:evolving
            ? "Restrained command performance with readable, sequential gestures; every later gesture begins only at its authored second."
            : "One controlled, steady marching performance with consistent posture, pace and formation response for the complete take.",
        dialogue:"",
        light_and_image:"Preserve the source daylight, armor reflections, banner colors, terrain and atmospheric depth without redesign.",
        camera:evolving
            ? "One smooth backward tracking move; no cut, reset or early change of trajectory."
            : "One uninterrupted backward tracking move at the formation's constant marching speed; no cut or reset.",
        production_sound:evolving
            ? "Wind, armor movement, formation ambience and footsteps in chronological perspective."
            : "Continuous wind, armor movement, formation ambience and synchronized marching footsteps.",
        non_diegetic_music:"No score.",
        negatives:evolving
            ? "No early action, added props, cut, reset, identity drift, duplicated soldiers, disappearing weapons, altered heraldry or camera jump."
            : "No action-phase change, raised hand, drawn sword, added props, cut, reset, identity drift, duplicated soldiers, disappearing weapons, altered heraldry or camera jump.",
    };
}

function normalizeEvolvingText(value) {
    return String(value || "").replace(/\s+/g, " ").trim().toLowerCase();
}

function extractTimedEvolvingLines(value) {
    const second = "\\d+(?::\\d+(?:[.,]\\d+)?)?|\\d+(?:[.,]\\d+)?";
    const range = new RegExp(`^(?:[-*•]\\s*)?(?:(?:from|da)\\s+)?${second}\\s*(?:sec(?:ond(?:s|i)?)?|s)?\\s*(?:-|–|—|to|a|fino\\s+a)`, "i");
    const point = new RegExp(`^(?:[-*•]\\s*)?(?:at|a|from|da|dal\\s+secondo)\\s+${second}\\s*(?:sec(?:ond(?:s|i)?)?|s)\\b`, "i");
    return String(value || "").split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => range.test(line) || point.test(line))
        .join("\n");
}

function extractTimedEvolvingRequest(value) {
    const second = "\\d+(?::\\d+(?:[.,]\\d+)?)?|\\d+(?:[.,]\\d+)?";
    const separated = String(value || "")
        .replace(new RegExp(`\\s+(?=(?:at|from|da|dal\\s+secondo)\\s+${second}\\s*(?:sec|second|seconds|secondi|s|to|a|fino\\s+a)\\b)`, "gi"), "\n")
        .trim();
    return extractTimedEvolvingLines(separated);
}

function canonicalEvolvingTagText(value) {
    return String(value || "")
        .replace(/\[ONSET(?:_|\s+)ONCE\]/gi, "[ONSET ONCE]")
        .replace(/\[RESOLVED(?:_|\s+)STATE\]/gi, "[RESOLVED STATE]")
        .replace(/\[(?:THEN(?:_|\s+))?SUSTAIN\]/gi, "[THEN SUSTAIN]");
}

function evolvingGerund(verb) {
    const word = String(verb || "").trim().toLowerCase();
    if (!word) return "";
    if (word.endsWith("ie")) return `${word.slice(0, -2)}ying`;
    if (word.endsWith("e") && !word.endsWith("ee")) return `${word.slice(0, -1)}ing`;
    if (/^(run|sit|stop|swim)$/.test(word)) return `${word}${word.slice(-1)}ing`;
    return `${word}ing`;
}

function positiveEvolvingSustain(value) {
    let text = String(value || "").trim();
    const patterns = [
        /^after\s+[^,.;:]+?\s+(?:has|have)\s+finished[,;:\-]*\s*/i,
        /^once\s+[^,.;:]+?\s+(?:ends?|finishes?)[,;:\-]*\s*/i,
        /\bwithout\s+repeating\s+[^,.;:]+(?:\s+before\s+\d+(?:[.,]\d+)?\s*seconds?)?/gi,
        /\bdo\s+not\s+repeat\s+[^,.;:]+/gi,
        /\bno\s+more\s+[^,.;:]+/gi,
        /\bbefore\s+\d+(?:[.,]\d+)?\s*seconds?\b/gi,
    ];
    patterns.forEach((pattern) => { text = text.replace(pattern, " "); });
    return text.replace(/\s{2,}/g, " ").replace(/\s+([.,;:!?])/g, "$1").replace(/^[,;:\-\s]+|[,;:\-\s]+$/g, "").trim();
}

function autoStructureEvolvingAction(value) {
    const action = String(value || "").trim();
    if (!action || /\[(?:ONSET ONCE|RESOLVED STATE|THEN SUSTAIN)\]/i.test(action)) return action;
    let match = action.match(/^(.+?)\s+(takes?\s+(?:one|a)\s+(?:deep\s+)?breath)\s+and\s+(.+)$/i);
    if (match) {
        const subject = match[1].trim();
        return `[ONSET ONCE] ${subject} ${match[2].trim()}; [THEN SUSTAIN] ${subject} ${match[3].trim()}`;
    }
    match = action.match(/^(.+?)\s+(stops?(?:\s+(?:advancing|walking|moving|marching))?)\s+and\s+(?:then\s+)?starts?\s+to\s+([a-z]+)([\s\S]*)$/i);
    if (match) {
        const subject = match[1].trim();
        const onset = `${subject} ${match[2].trim()}`;
        let rest = String(match[4] || "");
        rest = rest.replace(/\bstarts?\s+to\s+([a-z]+)/gi, (_all, verb) => `continues ${evolvingGerund(verb)}`);
        const sustain = `${subject} continues ${evolvingGerund(match[3])}${rest}`.replace(/\s{2,}/g, " ").trim();
        return `[ONSET ONCE] ${onset}; [THEN SUSTAIN] ${sustain}`;
    }
    return action;
}

function canonicalizeEvolvingAction(value) {
    let action = canonicalEvolvingTagText(value).replace(/\s{2,}/g, " ").trim();
    action = autoStructureEvolvingAction(action);
    const tag = /\[(ONSET ONCE|RESOLVED STATE|THEN SUSTAIN)\]/gi;
    const matches = [...action.matchAll(tag)];
    if (!matches.length) return action;
    const values = { onset:"", resolved:"", sustain:"" };
    const prefix = action.slice(0, matches[0].index).trim().replace(/^[;,:\-\s]+|[;,:\-\s]+$/g, "");
    matches.forEach((match, index) => {
        const end = index + 1 < matches.length ? matches[index + 1].index : action.length;
        const body = action.slice(match.index + match[0].length, end).trim().replace(/^[;,:\-\s]+|[;,:\-\s]+$/g, "");
        const kind = match[1].toUpperCase() === "ONSET ONCE" ? "onset" : match[1].toUpperCase() === "RESOLVED STATE" ? "resolved" : "sustain";
        if (body) values[kind] = body;
    });
    if (prefix && !values.sustain) values.sustain = prefix;
    values.resolved = positiveEvolvingSustain(values.resolved);
    values.sustain = positiveEvolvingSustain(values.sustain);
    const out = [];
    if (values.onset) out.push(`[ONSET ONCE] ${values.onset}`);
    if (values.resolved) out.push(`[RESOLVED STATE] ${values.resolved}`);
    if (values.sustain) out.push(`[THEN SUSTAIN] ${values.sustain}`);
    return out.join("; ") || action;
}

function canonicalizeEvolvingTimeline(value) {
    const number = "(?:\\d+(?::\\d+)?(?:[.,]\\d+)?)";
    const unit = "(?:sec(?:ond(?:s|i)?)?|s)";
    const rangeText = `${number}\\s*${unit}?\\s*(?:-|–|—|to|a|fino\\s+a)\\s*${number}\\s*${unit}\\s*:`;
    const pointText = `(?:at|a|from|da|dal\\s+secondo)\\s+${number}\\s*${unit}\\s*:`;
    let text = canonicalEvolvingTagText(value).replace(/\r?\n/g, " ").replace(/\s{2,}/g, " ").trim();
    const tagBeforeRange = new RegExp(`(\\[(?:ONSET ONCE|RESOLVED STATE|THEN SUSTAIN)\\])\\s*(${rangeText})`, "gi");
    text = text.replace(tagBeforeRange, "$2 $1 ");
    text = text.replace(new RegExp(`\\s+(?=${rangeText})`, "gi"), "\n");
    text = text.replace(new RegExp(`\\s+(?=${pointText})`, "gi"), "\n");
    const range = new RegExp(`^\\s*(${number})\\s*${unit}?\\s*(?:-|–|—|to|a|fino\\s+a)\\s*(${number})\\s*${unit}\\s*:\\s*(.+)$`, "i");
    const point = new RegExp(`^\\s*((?:at|a|from|da|dal\\s+secondo)\\s+${number}\\s*${unit})\\s*:\\s*(.+)$`, "i");
    return text.split(/\n+/).map((raw) => raw.trim()).filter(Boolean).map((line) => {
        const ranged = line.match(range);
        if (ranged) return `${ranged[1]}-${ranged[2]} seconds: ${canonicalizeEvolvingAction(ranged[3])}`;
        const pointed = line.match(point);
        if (pointed) return `${pointed[1]}: ${canonicalizeEvolvingAction(pointed[2])}`;
        return line;
    }).join("\n");
}

function validateCanonicalEvolvingTimeline(value, durationSeconds = null) {
    const text = canonicalizeEvolvingTimeline(value);
    const beats = parseEvolvingTimeline(text, durationSeconds);
    if (!beats.length) throw new Error("Evolving needs at least one timed phase.");
    for (const beat of beats) {
        const action = String(beat.action || "");
        if (/\[ONSET_once\]|\[SUSTAIN\]|\[RESOLVED_state\]/i.test(action)) throw new Error(`Evolving phase at ${beat.start_seconds}s still uses non-canonical tags.`);
        const onset = /\[ONSET ONCE\]/i.test(action);
        const sustain = /\[THEN SUSTAIN\]/i.test(action);
        if (onset && !sustain) throw new Error(`Evolving phase at ${beat.start_seconds}s has ONSET ONCE but no positive THEN SUSTAIN state.`);
        const carriedParts = action.split(/\[(?:ONSET ONCE|RESOLVED STATE|THEN SUSTAIN)\]/i).slice(onset ? 2 : 1).join(" ");
        if (/\b(?:do\s+not|don't|never|without\s+repeating|no\s+more|avoid)\b/i.test(carriedParts) || /^\s*after\s+.+?\s+(?:has|have)\s+finished/i.test(carriedParts)) {
            throw new Error(`Evolving phase at ${beat.start_seconds}s contains a negative reminder in its carried state. Describe only the positive resulting state.`);
        }
        if (!onset && /\b(?:takes?\s+(?:one|a)\s+(?:deep\s+)?breath\s+and|stops?(?:\s+(?:advancing|walking|moving|marching))?\s+and\s+(?:then\s+)?starts?\s+to)\b/i.test(action)) {
            throw new Error(`Evolving phase at ${beat.start_seconds}s mixes a one-shot onset with an ongoing action. Use ONSET ONCE + THEN SUSTAIN.`);
        }
    }
    return text;
}

function validateEvolvingGlobalPrompt(value) {
    const text = String(value || "");
    if (/(?:^|\n)\s*(?:(?:at|from)\s+)?\d+(?::\d+)?(?:[.,]\d+)?\s*(?:sec(?:ond(?:s|i)?)?|s)?\s*(?:-|–|—|to\b|a\b|:)|\b(?:at|from|after|before|until|during)\s+\d+(?:[.,]\d+)?\s*(?:seconds?|secs?)\b|\[(?:ONSET|RESOLVED|THEN|SUSTAIN)/i.test(text)) {
        throw new Error("FINAL GLOBAL contains timed/action syntax. Move actions and events to FINAL LOCAL / TIMELINE.");
    }
    const withoutMusic = text.replace(/non_diegetic_music:\s*[\s\S]*$/i, "");
    if (/(?:^|[.!?]\s+|\n)\s*(?:No\b|Do\s+not\b|Don't\b|Never\b|Without\b|Avoid\b)/i.test(withoutMusic)) {
        throw new Error("FINAL GLOBAL contains negative H3 instructions. Rewrite them as positive stable visual/camera state; music may still use 'No score'.");
    }
}

function parseEvolvingTimeline(text, durationSeconds = null) {
    const duration = Number(durationSeconds) > 0 ? Number(durationSeconds) : null;
    const number = "(?:\\d+(?::\\d+)?(?:[.,]\\d+)?)";
    const range = new RegExp(`^\\s*(?:(?:from|da)\\s+)?(${number})\\s*(?:sec(?:ond(?:s|i)?)?|s)?\\s*(?:-|–|—|to|a|fino\\s+a)\\s*(${number})\\s*(?:sec(?:ond(?:s|i)?)?|s)?\\s*[:;,\\-]?\\s*(.+)$`, "i");
    const point = new RegExp(`^\\s*(?:(?:at|a|from|da|dal\\s+secondo)\\s+)?(${number})\\s*(?:sec(?:ond(?:s|i)?)?|s)\\s*[:;,\\-]?\\s*(.+)$`, "i");
    const seconds = (value) => {
        const token = String(value).replace(",", ".");
        if (!token.includes(":")) return Number(token);
        const parts = token.split(":"); return Number(parts[0]) * 60 + Number(parts[1]);
    };
    const events = String(text || "").split(/\r?\n/).map((raw, index) => ({line:raw.replace(/^\s*(?:[-*•]\s*|\d+[.)]\s+)/, "").trim(),source_line:index+1})).filter(item => item.line).map(item => {
        const match = item.line.match(range) || item.line.match(point);
        if (!match) throw new Error(`Evolving line ${item.source_line} needs seconds: use “0-5 seconds: action” or “At 5 seconds action”.`);
        const ranged = match.length === 4;
        const action = String(match[ranged?3:2] || "").replace(/^[ :\-]+|[ :\-]+$/g, "");
        return {start_seconds:seconds(match[1]),end_seconds:ranged?seconds(match[2]):null,
            action:/<Subject\s+[1-9][0-9]*>\s*:/i.test(action) ? action : action.replace(/^\.+|\.+$/g, ""),
            source_line:item.source_line};
    }).sort((a,b) => a.start_seconds-b.start_seconds || a.source_line-b.source_line);
    return events.map((event,index) => {
        const nextStart = events[index+1]?.start_seconds ?? duration;
        const label = `Evolving line ${event.source_line}`;
        if (!event.action) throw new Error(`${label} has no action.`);
        if (duration !== null && event.start_seconds >= duration)
            throw new Error(`${label} starts at ${event.start_seconds}s. The Shotboard ends at ${duration}s. Set a take duration after ${event.start_seconds}s in H3 Settings PRO or Shotboard before injecting.`);
        const end = event.end_seconds ?? nextStart;
        if (duration !== null && end !== null && end > duration)
            throw new Error(`${label} ends at ${end}s. The Shotboard ends at ${duration}s. Set the take duration to at least ${end}s in H3 Settings PRO or Shotboard before injecting.`);
        if (end !== null && end <= event.start_seconds) throw new Error(`${label} has no positive duration (${event.start_seconds}–${end}s).`);
        if (end !== null && nextStart !== null && end > nextStart)
            throw new Error(`${label} ends at ${end}s and overlaps the next Local at ${nextStart}s.`);
        return {...event,end_seconds:end};
    });
}

function evolvingInjectionDuration(beats, boardDuration, fps = 24) {
    const last = beats.at(-1);
    if (!last) return boardDuration;
    if (last.end_seconds !== null) return Math.max(boardDuration, last.end_seconds);
    if (Math.round(boardDuration * fps) > Math.round(last.start_seconds * fps)) return boardDuration;
    const previous = beats.at(-2);
    const tail = previous ? previous.end_seconds - previous.start_seconds : boardDuration;
    return Math.max(boardDuration, last.start_seconds + Math.max(1 / fps, tail));
}

function extractExplicitEvolvingSeconds(value) {
    const number = "(?:\\d+(?::\\d+)?(?:[.,]\\d+)?)";
    const token = new RegExp(`(?:from\\s+)?(${number})(?:\\s*(?:-|–|—|to|a|fino\\s+a)\\s*(${number}))?\\s*(?:sec(?:ond(?:s|i)?)?|s)\\b`, "gi");
    const seconds = (raw) => {
        const text = String(raw || "").replace(",", ".");
        if (!text.includes(":")) return Number(text);
        const parts = text.split(":");
        return Number(parts[0]) * 60 + Number(parts[1]);
    };
    const out = [];
    let match;
    while ((match = token.exec(String(value || "")))) {
        out.push({ value: seconds(match[1]), index: match.index });
        if (match[2] != null) out.push({ value: seconds(match[2]), index: match.index });
    }
    return out.filter((item) => Number.isFinite(item.value));
}

function validateEvolvingTimelineAgainstRequest(request, timed) {
    const supplied = extractExplicitEvolvingSeconds(request);
    if (!supplied.length) return;
    const generated = extractExplicitEvolvingSeconds(timed);
    const has = (items, value) => items.some((item) => Math.abs(item.value - value) < 0.01);
    const uniqueSupplied = [...new Set(supplied.map((item) => Number(item.value.toFixed(4))))];
    const uniqueGenerated = [...new Set(generated.map((item) => Number(item.value.toFixed(4))))];
    const missing = uniqueSupplied.filter((value) => !has(generated, value));
    if (missing.length) throw new Error(`AI changed or omitted immutable Evolving timestamp(s): ${missing.join(", ")}s. Nothing was injected.`);
    const maxSupplied = Math.max(...uniqueSupplied);
    const inventedInterior = uniqueGenerated.filter((value) => value > 0.001 && value < maxSupplied - 0.001 && !has(supplied, value));
    if (inventedInterior.length) throw new Error(`AI invented Evolving timestamp(s) not present in REQUEST: ${inventedInterior.join(", ")}s. Nothing was injected.`);
}

const actingBlockPattern = /(?:<Subject\s+([1-9][0-9]*)>\s+got the following emotion:\s*)?<emo\b([^>]*)>([\s\S]*?)<\/emo\s*>/gi;

function renderActing(value) {
    return String(value || "").replace(actingBlockPattern, (_block, subject, options, body) => {
        const id = subject || options.match(/\bsubject="([1-9][0-9]*)"/i)?.[1];
        return id ? `<Subject ${id}>: ${body.trim()}` : body.trim();
    });
}

function normalizeActingTags(value) {
    return String(value || "").replace(actingBlockPattern, (block, subject) => {
        if (subject) return block;
        const old = renderActing(block).match(/^<Subject\s+([1-9][0-9]*)>\s*:\s*([\s\S]+)$/i);
        return old ? `<Subject ${old[1]}> got the following emotion: <emo>${old[2]}</emo>` : block;
    });
}

function positiveH3Text(value) {
    const acting = [];
    return String(value || "").replace(actingBlockPattern, (block) => `__IAMCCS_HELD_ACTING_${acting.push(block) - 1}__`)
        .split(/\r?\n/)
        .map((line) => line.split(/;\s*/).filter((part) => !/^\s*(?:no\b|do\s+not\b|don't\b|never\b|without\b|avoid\b)/i.test(part)).join("; ").trim())
        .filter(Boolean)
        .join("\n")
        .replace(/(?:^|[.!?]\s+)(?:No\b|Do\s+not\b|Never\b|Without\b|Avoid\b)[^.!?]*(?=[.!?]|$)/gi, " ")
        .replace(/\s{2,}/g, " ")
        .trim()
        .replace(/__IAMCCS_HELD_ACTING_(\d+)__/g, (token, index) => acting[index] ?? token);
}

function uniquePromptParts(values) {
    const seen = new Set();
    const out = [];
    for (const value of values) {
        const text = String(value || "").trim();
        if (!text) continue;
        const key = text.replace(/\s+/g, " ").trim().toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        out.push(text);
    }
    return out;
}

function sanitizeEvolvingGlobalSections(sections) {
    const out = { ...(sections || {}) };
    const timed = /(?:^|\n)\s*(?:(?:from|at)\s+)?\d+(?::\d+)?(?:[.,]\d+)?\s*(?:sec(?:ond(?:s|i)?)?|s)?\s*(?:-|–|—|to\b|a\b|:)|\b(?:at|from|after|before|until|during)\s+\d+(?:[.,]\d+)?\s*(?:seconds?|secs?)\b|\[(?:ONSET|RESOLVED|THEN|SUSTAIN)/i;
    for (const key of ["scene", "boundary_frames", "reference_use", "identity_continuity_locks", "light_and_image", "camera"]) {
        out[key] = String(out[key] || "").split(/\r?\n/).filter((line) => !timed.test(line)).join("\n").trim();
    }
    return out;
}

function composeFl2vaGlobalPrompt(project) {
    const sections = project?.sections || {};
    const alignment = positiveH3Text(sections.boundary_frames);
    const detail = uniquePromptParts([
        positiveH3Text(sections.reference_use),
        positiveH3Text(sections.identity_continuity_locks),
        positiveH3Text(sections.light_and_image),
        positiveH3Text(sections.camera),
    ]).join("\n");
    return [
        alignment,
        `integrated_multimodal_description:\n${detail ? `[Shot 1] ${detail}` : "N/A"}`,
        "overall_soundscape:\nN/A",
        `non_diegetic_music:\n${String(sections.non_diegetic_music || "").trim() || "N/A"}`,
    ].filter(Boolean).join("\n\n");
}

function composeFl2vaLocalPrompt(project) {
    if (project?.extended_conditioning_policy === "evolving") return String(project.evolving_timeline || project.sections?.action || project.sections?.shot_list || "").trim();
    const sections = project?.sections || {};
    return uniquePromptParts([
        sections.action,
        sections.shot_list,
        sections.acting,
        sections.dialogue,
        sections.production_sound,
    ]).join("\n");
}

function withoutTimeDivisions(value) {
    return String(value || "").split(/\r?\n/).map((line) => line
        .replace(/^\s*(?:[-*•]\s*)?(?:timeline\s+)?(?:from\s+|at\s+)?\d+(?::\d+(?:[.,]\d+)?)?(?:\s*(?:sec(?:ond(?:s|i)?)?|s))?(?:\s*(?:-|–|—|to|a|fino\s+a)\s*\d+(?::\d+(?:[.,]\d+)?)?(?:\s*(?:sec(?:ond(?:s|i)?)?|s))?)?\s*[:;,\-]?\s*/i, "")
        .trim()).filter(Boolean).join("\n");
}

function composeContinuousGlobalPrompt(project) {
    const stable = composeFl2vaGlobalPrompt(project);
    const sections = project?.sections || {};
    const authoredAction = withoutTimeDivisions(uniquePromptParts([
        sections.action, sections.shot_list, sections.acting, sections.dialogue, sections.production_sound,
    ]).join("\n"));
    if (!authoredAction) return stable;
    return uniquePromptParts([
        stable,
        `continuous_action:\nPerform only the following user-authored action as one uninterrupted continuous action throughout the complete take. Preserve the same action, direction, identity, environment and camera continuity across every technical generation boundary. Do not divide it into timed phases or local prompts.\n${authoredAction}`,
    ]).join("\n\n");
}


function isLongTake(project) {
    return ["fl2va", "t2va"].includes(project.task_mode) && ["continuous", "evolving"].includes(project.extended_conditioning_policy);
}

function requestTargetKeys(project) {
    if (isLongTake(project) && project.extended_conditioning_policy === "evolving") {
        return project.task_mode === "t2va" ? ["scene", "light_and_image", "camera", "shot_list", "non_diegetic_music"]
            : ["boundary_frames", "reference_use", "identity_continuity_locks", "light_and_image", "camera", "action", "shot_list", "non_diegetic_music"];
    }
    return (project.task_mode === "3dref2va" ? threeDFields(project) : MODE_META[project.task_mode].sections).map(([key]) => key);
}

function generatedGlobalPrompt(project) {
    if (project.task_mode === "t2va" && isLongTake(project) && project.extended_conditioning_policy === "evolving") {
        const { shot_list, acting, dialogue, production_sound, ...scene } = project.sections || {};
        return composePrompt({ ...project, sections: scene });
    }
    if (canonicalMode(project?.task_mode) !== "fl2va") return composePrompt(project);
    return project?.extended_conditioning_policy === "continuous"
        ? composeContinuousGlobalPrompt(project) : composeFl2vaGlobalPrompt(project);
}

function generatedLocalPrompt(project) {
    if (isLongTake(project) && project.extended_conditioning_policy === "evolving") return composeFl2vaLocalPrompt(project);
    if (canonicalMode(project?.task_mode) !== "fl2va" || project?.extended_conditioning_policy === "continuous") return "";
    return composeFl2vaLocalPrompt(project);
}

function effectiveGlobalPrompt(project) {
    return renderActing(project?.final_prompt_override_enabled ? project.final_prompt_override : generatedGlobalPrompt(project));
}

function effectiveLocalPrompt(project) {
    return renderActing(project?.final_local_prompt_override_enabled ? project.final_local_prompt_override : generatedLocalPrompt(project));
}

function omniVoicePrompt(project) {
    return (project.omni_voice_bindings || []).filter(row => row.enabled !== false).map(row =>
        `\n[Shot ${row.shot}] ${row.character || "The character"} from <Picture ${row.picture}> speaks with the voice identity of <Audio ${row.audio}>. Keep the authored dialogue and timing for this shot.`).join("");
}
function omniRequestDirection(project) {
    return "FASTH3 OMNI REF2VA: Write the six lowercase H3 sections. In detailed_description use chronological [Shot N] intervals with explicit framing, lens feeling, camera movement and performance, driven by the user's request. Preserve authored timings and exact dialogue. Bind real supplied references using <Picture N>, <Video N>, <Audio N> and stable <Subject N> labels. Use affirmative observable descriptions. Assign custom voices only to the enabled shot/character bindings below; a voice reference is timbre conditioning, not an exact soundtrack. For longer continuations keep physical action and ambience coherent at technical window boundaries.\n" + omniVoicePrompt(project);
}
function composePrompt(project) {
    const mode = canonicalMode(project.task_mode);
    if (mode === THREE_D_MODE) return composeThreeD(project);
    const value = (key) => String(project.sections?.[key] || "").trim();
    if (!MODE_META[mode].sections.some(([key]) => value(key))) return "";
    if (mode === "v2va_face_swap_lora") return value("swap_prompt");
    if (mode === "ref2va_vfx_edit") return value("vfx_prompt");
    const join = (keys) => keys.map(value).filter(Boolean).join("\n");
    const joinBasePositive = (keys) => uniquePromptParts(keys.map((key) => key === "dialogue" ? value(key) : positiveH3Text(value(key)))).join("\n");
    if (["ref2va", "reference_image", "graytracking_reference"].includes(mode)) {
        return MODE_META[mode].sections.map(([key, label]) => {
            let body = value(key) || "N/A";
            if (project.omni_preset && key === "detailed_description") body += omniVoicePrompt(project);
            if (key === "summary" && body !== "N/A" && !/^\[[^\]\r\n]+\]/.test(body)) body = `[reference generation] ${body}`;
            return `${label}:\n${body}`;
        }).join("\n\n");
    }
    if (mode === "v2va_object_swap") {
        let summary = value("v2va_source_video_authority") || "N/A";
        if (summary !== "N/A" && !/^\[[^\]\r\n]+\]/.test(summary)) summary = `[video editing] ${summary}`;
        return [
            `subject_definitions:\n${value("v2va_subject_definitions") || "N/A"}`,
            `summary:\n${summary}`,
            `retention_analysis:\n${value("v2va_replacement_retention") || "N/A"}`,
            `detailed_description:\n${join(["v2va_interval_edits", "v2va_exclusions"]) || "N/A"}`,
            `overall_soundscape:\n${value("v2va_sound_policy") || "N/A"}`,
            "non_diegetic_music:\nN/A",
        ].join("\n\n");
    }
    let detailKeys = [];
    let alignment = "";
    let sound = "";
    let music = "";
    if (mode === "t2va") {
        detailKeys = ["scene", "shot_list", "acting", "dialogue", "light_and_image", "camera"];
        sound = positiveH3Text(value("production_sound"));
        music = value("non_diegetic_music");
    } else if (mode === "i2va") {
        detailKeys = ["reference_use", "identity_continuity_locks", "scene", "shot_list", "acting", "dialogue", "light_and_image", "camera"];
        alignment = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.";
        sound = positiveH3Text(value("production_sound"));
        music = value("non_diegetic_music");
    } else if (mode === "fl2va") {
        detailKeys = ["reference_use", "identity_continuity_locks", "action", "shot_list", "acting", "dialogue", "light_and_image", "camera"];
        alignment = value("boundary_frames");
        sound = value("production_sound");
        music = value("non_diegetic_music");
    } else if (mode === "audio_driven") {
        detailKeys = ["audio_drive_contract", "audio_subject_map", "audio_scene_intent", "audio_timed_performance", "audio_dialogue_map", "audio_visual_sync", "audio_camera_sync", "audio_continuity_locks"];
        sound = value("audio_environment");
        music = "N/A";
    } else {
        detailKeys = ["multishot_audio_contract", "multishot_subject_map", "multishot_global_direction", "multishot_shot_plan", "multishot_dialogue_map", "multishot_lip_sync", "multishot_cut_policy", "multishot_chunk_handoff", "multishot_continuity_locks"];
        sound = value("multishot_environment");
        music = "N/A";
    }
    let detail = ["t2va", "i2va", "fl2va"].includes(mode) ? joinBasePositive(detailKeys) : join(detailKeys);
    if (detail && !/^\s*\[Shot\s+1\]/i.test(detail)) detail = `[Shot 1] ${detail}`;
    return [
        alignment,
        `integrated_multimodal_description:\n${detail || "N/A"}`,
        `overall_soundscape:\n${sound || "N/A"}`,
        `non_diegetic_music:\n${music || "N/A"}`,
    ].filter(Boolean).join("\n\n");
}

// Evolving actions must never remain in the global prompt.  H3 sees the
// global text in every technical chunk and will otherwise perform later
// actions as soon as the first chunk.  The timed actions are published as
// editable Shotboard blocks by the conditioning bridge below.
function composeEvolvingGlobalPrompt(project) {
    return canonicalMode(project?.task_mode) === "fl2va" ? composeFl2vaGlobalPrompt(project) : composePrompt(project);
}

function el(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

function button(label, className = "") {
    const result = el("button", `iamccs-pr-btn ${className}`, label);
    result.type = "button";
    result.addEventListener("pointerdown", (event) => event.stopPropagation());
    result.addEventListener("click", (event) => event.stopPropagation());
    return result;
}

function fieldLabel(label, control, hint = "") {
    const wrapper = el("label", "iamccs-pr-field-label");
    wrapper.appendChild(el("span", "iamccs-pr-field-caption", label));
    if (control) wrapper.appendChild(control);
    if (hint) wrapper.appendChild(el("small", "iamccs-pr-field-hint", hint));
    return wrapper;
}

function downloadProject(project) {
    const clean = String(project.project_name || "iamccs_h3_prompt").replace(/[^a-z0-9._-]+/gi, "_").replace(/^_+|_+$/g, "") || "iamccs_h3_prompt";
    const blob = new Blob([JSON.stringify(project, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${clean}.iamccs-h3-prompt.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function nodeType(node) {
    return String(node?.comfyClass || node?.type || node?.constructor?.comfyClass || "");
}

function shotboardsForPrompter(node) {
    const graph = node?.graph || app?.graph;
    const connected = [];
    const queue = [node];
    const visited = new Set([String(node?.id ?? "prompter")]);
    // CineLinX is composable: Prompter can feed H3 Settings (or another
    // IAMCCS pass-through stage) before reaching the Shotboard. Walk only
    // CineLinX outputs so unrelated branches can never become inject targets.
    while (queue.length) {
        const source = queue.shift();
        for (const output of source?.outputs || []) {
            const outputName = String(output?.name || "").toLowerCase();
            const outputType = String(output?.type || "").toUpperCase();
            if (outputName !== "cine_linx" && outputType !== "IAMCCS_SUPERNODE_LINX") continue;
            for (const linkId of Array.isArray(output?.links) ? output.links : []) {
                const link = graph?.links?.[linkId];
                const targetId = link?.target_id ?? link?.[3];
                const target = targetId != null ? graph?.getNodeById?.(targetId) : null;
                if (!target) continue;
                if (nodeType(target) === "IAMCCS_MiniMaxH3ShotPlanner") {
                    connected.push(target);
                    continue;
                }
                const visitKey = String(target?.id ?? targetId);
                if (!visited.has(visitKey)) {
                    visited.add(visitKey);
                    queue.push(target);
                }
            }
        }
    }
    if (connected.length) return [...new Set(connected)];
    const all = Array.isArray(graph?._nodes) ? graph._nodes.filter((item) => nodeType(item) === "IAMCCS_MiniMaxH3ShotPlanner") : [];
    // A single board is an unambiguous legacy fallback. With multiple boards,
    // require a real CineLinX path instead of modifying the nearest board.
    return all.length === 1 ? all : [];
}

function partialExecutionId(node) {
    const graph = node?.graph;
    const root = graph?.rootGraph ?? app.graph;
    if (!graph || !root || graph === root || graph.isRootGraph) return String(node.id);
    function pathTo(target, current) {
        for (const candidate of current?.nodes ?? current?._nodes ?? []) {
            const subgraph = candidate?.subgraph;
            if (!subgraph) continue;
            if (subgraph === target) return String(candidate.id);
            const child = pathTo(target, subgraph);
            if (child !== undefined) return `${candidate.id}:${child}`;
        }
        return undefined;
    }
    const parent = pathTo(graph, root);
    if (parent === undefined) throw new Error("Could not resolve IAMCCS Prompter inside its subgraph.");
    return `${parent}:${node.id}`;
}

function mountPrompter(node) {
    if (node._iamccsPrompterMounted) return;
    node._iamccsPrompterMounted = true;

    const rawNames = ["project_data", "task_mode", "injection_target", "writing_mode", "merge_policy", "character_budget", "audio_transcription_model", "audio_transcription_language", "audio_dialogue_language", "audio_dialogue_subject"];
    rawNames.forEach((name) => hideWidget(widget(node, name)));

    let project = safeProject(widget(node, "project_data")?.value);
    node.properties = node.properties || {};
    const snapshotProject = (reason = "manual edit") => {
        node.properties.iamccs_prompter_previous = JSON.stringify({ ...project, _snapshot_reason: reason });
    };
    project.task_mode = project.task_mode === THREE_D_MODE ? THREE_D_MODE : canonicalMode(widget(node, "task_mode")?.value || project.task_mode);
    if (project.task_mode === THREE_D_MODE) normalizeThreeD(project);
    project.injection_target = String(widget(node, "injection_target")?.value || project.injection_target);
    project.writing_mode = String(widget(node, "writing_mode")?.value || project.writing_mode);
    project.merge_policy = String(widget(node, "merge_policy")?.value || project.merge_policy);
    if(project.task_mode===THREE_D_MODE){project.injection_target="global";project.extended_conditioning_policy="default";project.merge_policy="replace";}
    if (project.task_mode === "v2va_face_swap_lora") {
        project.request ||= SWAPCHAR_REQUEST;
        project.sections.swap_prompt ||= SWAPCHAR_PROMPT;
    }

    if (project.task_mode === "ref2va_vfx_edit") project.sections.vfx_prompt ||= VFX_EDIT_PROMPT;
    let workspace = null;
    let quickStartOpen = false;
    const root = el("div", "iamccs-pr-root");
    root.innerHTML = `
        <style>
            .iamccs-pr-root{--ink:#17191d;--paper:#f3efe5;--paper2:#e7e0d0;--gold:#d9ad58;--blue:#79a8d8;--muted:#9aa3ad;width:100%;height:100%;min-width:0;min-height:0;background:linear-gradient(140deg,#151820,#0c0e13 72%);color:#e9edf2;border:1px solid #363c48;border-radius:7px;overflow:hidden;font:12px Inter,Segoe UI,sans-serif;box-shadow:none;display:flex;flex-direction:column}
            .iamccs-pr-root *{box-sizing:border-box}.iamccs-pr-top{height:58px;display:flex;align-items:center;gap:12px;padding:9px 14px;border-bottom:1px solid #303641;background:#10131a}.iamccs-pr-mark{width:34px;height:34px;border-radius:9px;display:grid;place-items:center;background:linear-gradient(135deg,#e0b660,#9b6a25);color:#17130a;font:800 15px Georgia}.iamccs-pr-brand{min-width:180px}.iamccs-pr-title{font:700 15px Georgia,serif;letter-spacing:.4px}.iamccs-pr-sub{font-size:10px;color:#9fa8b5;margin-top:2px}.iamccs-pr-name{height:34px;flex:1;min-width:160px;border:1px solid #38404d!important;border-radius:7px!important;background:#171b23!important;color:#f4f6f8!important;padding:0 10px!important}.iamccs-pr-actions{display:flex;gap:6px}.iamccs-pr-btn{height:30px;border:1px solid #3b4350;border-radius:6px;background:#202630;color:#e6ebf0;padding:0 10px;cursor:pointer;font:600 11px Inter,Segoe UI,sans-serif}.iamccs-pr-btn:hover{border-color:#d9ad58;color:#fff}.iamccs-pr-actions .iamccs-pr-btn.active{border-color:#7fe7ff!important;background:linear-gradient(135deg,#17647a,#153c56)!important;color:#fff!important;box-shadow:0 0 0 1px #7fe7ff55,0 0 15px #21c7ef55!important}.iamccs-pr-btn.primary{background:#b78537;border-color:#e1ba70;color:#15110a}.iamccs-pr-btn.danger{color:#e9a29c}.iamccs-pr-modes{height:46px;min-width:0;padding:7px 10px;display:flex;align-items:center;gap:5px;border-bottom:1px solid #303641;background:#141820;overflow:hidden}.iamccs-pr-mode{height:30px;min-width:0;flex:0 0 auto;padding:0 7px;font-size:9px;white-space:nowrap}.iamccs-pr-mode.active{background:#30455d;border-color:#79a8d8;color:#fff}.iamccs-pr-mode-note{min-width:0;max-width:132px;margin-left:auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#9ea7b2;font-size:9px}.iamccs-pr-layout{display:grid;grid-template-columns:236px minmax(0,1fr) 272px;min-height:0;flex:1}.iamccs-pr-left{min-width:0;border-right:1px solid #303641;padding:11px;background:#11151c;overflow-y:auto;overflow-x:hidden;scrollbar-gutter:stable}.iamccs-pr-kicker{font-size:9px;text-transform:uppercase;letter-spacing:1.4px;color:#d9ad58;margin:2px 0 7px}.iamccs-pr-targets,.iamccs-pr-writing{display:grid;gap:5px;margin-bottom:13px}.iamccs-pr-target,.iamccs-pr-write{height:29px;text-align:left}.iamccs-pr-target.active,.iamccs-pr-write.active{border-color:#d9ad58;background:#382f20;color:#ffe6ad}.iamccs-pr-hint{font-size:10px;line-height:1.45;color:#929ba7;padding:8px;border-radius:7px;background:#181d25;border:1px solid #2c333e;margin-bottom:12px}.iamccs-pr-policy{width:100%;height:30px;background:#1b2029;color:#e9edf2;border:1px solid #343c48;border-radius:6px;padding:0 7px}.iamccs-pr-center{min-width:0;overflow:auto;padding:12px 14px;background:radial-gradient(circle at 50% -10%,#262d3a 0,#181c24 45%,#141820 100%)}.iamccs-pr-section{background:#f4f0e6;color:#17191d;border-radius:6px;margin-bottom:10px;box-shadow:0 4px 12px #0005;overflow:hidden;border:1px solid #cfc5b1}.iamccs-pr-section-head{height:35px;display:flex;align-items:center;gap:8px;padding:0 10px;background:#e7e0d2;border-bottom:1px solid #cdc3b1}.iamccs-pr-num{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;background:#1e2938;color:#f4d596;font:700 10px Georgia}.iamccs-pr-section-title{font:700 12px Georgia,serif;letter-spacing:.3px}.iamccs-pr-state{margin-left:auto;color:#75808c;font-size:9px;text-transform:uppercase}.iamccs-pr-text{display:block;width:100%;min-height:82px;resize:vertical;border:0!important;outline:0!important;background:#f8f5ed!important;color:#181a1d!important;padding:10px 12px!important;font:12px/1.5 'Courier New',monospace!important}.iamccs-pr-tip{padding:7px 11px;background:#eee8dc;color:#66645e;font-size:10px;line-height:1.35;border-top:1px dashed #d3c8b5}.iamccs-pr-right{min-width:0;border-left:1px solid #303641;background:#10141a;padding:11px;display:flex;min-height:0;flex-direction:column}.iamccs-pr-status{display:flex;gap:6px;margin-bottom:8px}.iamccs-pr-pill{border-radius:10px;padding:3px 7px;background:#222a35;color:#aeb7c2;font-size:9px}.iamccs-pr-pill.ok{background:#1d3a2b;color:#99ddb2}.iamccs-pr-pill.warn{background:#493322;color:#f3c184}.iamccs-pr-preview{flex:1;min-height:0;overflow:auto;border:1px solid #3a414c;border-radius:6px;background:#f4f0e7;color:#1b1b1b;padding:12px;white-space:pre-wrap;font:11px/1.5 'Courier New',monospace}.iamccs-pr-preview:empty:before{content:'The composed H3 prompt will appear here.';color:#8c8981}.iamccs-pr-footer{margin-top:8px;display:flex;gap:6px}.iamccs-pr-footer .iamccs-pr-btn{flex:1}.iamccs-pr-assist{display:none;margin-bottom:8px;padding:8px;border:1px solid #44637d;background:#172635;color:#bed8ec;border-radius:6px;font-size:10px;line-height:1.4}.iamccs-pr-assist.show{display:block}.iamccs-pr-load{display:none}.iamccs-pr-empty .iamccs-pr-section-head{background:#f0e0d7}.iamccs-pr-empty .iamccs-pr-state{color:#b26751}.iamccs-pr-root.mode-manual .iamccs-pr-tip{display:none}
        </style>`;
    const aiStyle = document.createElement("style");
    aiStyle.textContent = `
        .iamccs-pr-ai{display:none;min-width:0;margin-top:10px;padding:10px;border:1px solid #425d78;border-radius:9px;background:linear-gradient(145deg,#172330,#101821);gap:8px;box-shadow:inset 0 1px 0 #ffffff0d,0 8px 20px #0005}.iamccs-pr-ai [hidden]{display:none!important}
        .iamccs-pr-ai.show{display:grid;grid-template-columns:minmax(0,1fr)}.iamccs-pr-ai-head{display:flex;align-items:center;gap:7px;min-width:0}.iamccs-pr-ai-title{min-width:0;color:#b6dbfb;font-size:10px;font-weight:900;letter-spacing:.08em;text-transform:uppercase}.iamccs-pr-ai-provider-chip{margin-left:auto;max-width:92px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding:3px 6px;border:1px solid #456784;border-radius:999px;background:#112638;color:#9bcdf2;font-size:8px;font-weight:800;text-transform:uppercase}.iamccs-pr-ai-provider-chip.ok{border-color:#3e7958;background:#153226;color:#9de1b7}.iamccs-pr-ai-help{padding:7px 8px;border-left:2px solid #6b9fc9;border-radius:4px;background:#101d28;color:#9fb0bf;font-size:9px;line-height:1.4}
        .iamccs-pr-ai-row{display:grid;grid-template-columns:minmax(0,1fr);gap:7px;min-width:0}.iamccs-pr-ai label{display:grid;gap:4px;min-width:0;color:#94a6b7;font-size:9px;font-weight:800;letter-spacing:.02em}
        .iamccs-pr-ai input,.iamccs-pr-ai select{display:block;min-width:0;width:100%;height:31px;border:1px solid #3b5065;border-radius:6px;background:#0b141d;color:#edf4fa;padding:0 8px;font-size:10px;outline:none}.iamccs-pr-ai input:focus,.iamccs-pr-ai select:focus,.iamccs-pr-ai textarea:focus{border-color:#77add7;box-shadow:0 0 0 2px #5b9bcc26}
        .iamccs-pr-ai textarea{display:block;min-width:0;width:100%;min-height:72px;resize:vertical;border:1px solid #3b5065;border-radius:6px;background:#0b141d;color:#edf4fa;padding:8px;font:10px/1.45 Inter,Segoe UI,sans-serif;outline:none}
        .iamccs-pr-ai-status{min-width:0;min-height:31px;padding:7px 8px;border:1px solid #2c4052;border-radius:6px;background:#0d1720;color:#91a4b5;font-size:9px;line-height:1.4;overflow-wrap:anywhere}.iamccs-pr-ai-status.ok{border-color:#356c4e;color:#8fd1aa}.iamccs-pr-ai-status.error{border-color:#75443f;color:#ed9c92}
        .iamccs-pr-ai .iamccs-pr-btn{width:100%;height:auto;min-height:31px;border-color:#6094c0;background:#274866;color:#eef7ff;padding:6px 8px;line-height:1.25;white-space:normal}
        .iamccs-pr-transcribe{min-height:44px!important;border:2px solid #f1ca78!important;background:linear-gradient(135deg,#d9a84d,#8f5e20)!important;color:#171109!important;font-size:11px!important;font-weight:950!important;letter-spacing:.045em!important;box-shadow:0 5px 14px #0008,inset 0 1px 0 #fff5!important;transition:transform .08s ease,filter .08s ease,box-shadow .08s ease}.iamccs-pr-transcribe:hover{filter:brightness(1.12)}.iamccs-pr-transcribe:active{transform:translateY(2px) scale(.985);box-shadow:0 1px 5px #0008,inset 0 2px 5px #0005!important}.iamccs-pr-transcribe:disabled{cursor:wait!important;filter:saturate(.65);opacity:.88}
        .iamccs-pr-ai-modelrow{display:grid;grid-template-columns:minmax(0,1fr) 32px;gap:6px;min-width:0}.iamccs-pr-ai-modelrow .iamccs-pr-btn{height:31px;min-height:31px;padding:0!important;font-size:14px}.iamccs-pr-ai-modelrow datalist{display:none}
        .iamccs-pr-ai-images{display:grid;grid-template-columns:minmax(0,1fr);gap:5px;min-width:0}.iamccs-pr-ai-image{display:grid;grid-template-columns:44px minmax(0,1fr) 25px;gap:6px;padding:5px;border:1px solid #304255;border-radius:6px;background:#0c141c;min-width:0}.iamccs-pr-ai-thumb{width:44px;height:44px;object-fit:cover;border-radius:4px;background:#202832}.iamccs-pr-ai-image-meta{display:grid;gap:3px;min-width:0}.iamccs-pr-ai-image-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#aebdca;font-size:8px}.iamccs-pr-ai-image select{height:24px!important;font-size:8px!important}.iamccs-pr-ai-remove{width:25px!important;min-height:25px!important;height:25px!important;padding:0!important;border-color:#75443f!important;background:#301b1b!important;color:#f1aaa2!important}.iamccs-pr-ai-file{display:none}.iamccs-pr-ai-add{height:28px!important;min-height:28px!important;border:1px dashed #6b9fc9!important;background:#152738!important;color:#c7e7ff!important;font-size:16px!important;line-height:1!important}
        .iamccs-pr-example-select{height:30px;max-width:146px;border:1px solid #3b4350;border-radius:6px;background:#171b23;color:#e9edf2;padding:0 6px;font:600 10px Inter,Segoe UI,sans-serif}
        .iamccs-pr-inject{width:100%;height:38px!important;margin:0 0 7px;background:linear-gradient(135deg,#d3a447,#8d5c20)!important;border:1px solid #f0ca7d!important;color:#171109!important;font-size:12px!important;font-weight:900!important;letter-spacing:.06em;box-shadow:0 5px 14px #0007}
        .iamccs-pr-inject-status{min-height:30px;margin-bottom:12px;padding:7px;border:1px solid #303944;border-radius:6px;background:#151b22;color:#91a0ae;font-size:9px;line-height:1.35}.iamccs-pr-inject-status.ok{border-color:#3f7957;color:#9fe0b7}.iamccs-pr-inject-status.error{border-color:#824b45;color:#efaaa1}
        .iamccs-pr-field-ai{margin:0!important;width:auto!important;max-width:180px!important;height:25px!important;min-height:25px!important;max-height:25px!important;min-width:0!important;flex:0 0 auto!important;align-self:center!important;position:static!important;inset:auto!important;transform:none!important;padding:0 8px!important;border:1px solid #9271d8!important;border-radius:4px!important;background:linear-gradient(145deg,#5b3f93,#302452)!important;color:#f4ebff!important;box-shadow:inset 0 1px 0 #ffffff25,0 2px 7px #2b174f55!important;font-size:9px!important;font-weight:900!important;line-height:23px!important;letter-spacing:.045em!important;white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important}.iamccs-pr-field-ai:hover{border-color:#c8a9ff!important;background:linear-gradient(145deg,#7555b5,#3d2d68)!important;box-shadow:0 0 0 1px #b68cff33,0 3px 10px #28134688!important}.iamccs-pr-field-ai:disabled{cursor:wait;opacity:.72}.iamccs-pr-field-tools{margin-left:4px;display:flex;align-items:center;justify-content:flex-end;gap:4px;flex:0 0 auto;min-width:0;max-width:220px;height:25px;overflow:hidden}.iamccs-pr-field-tools .iamccs-pr-field-ai{max-width:96px!important}.iamccs-pr-request-actions{margin-left:auto;display:flex;align-items:center;justify-content:flex-end;gap:5px;flex:0 1 auto;min-width:0;max-width:100%;height:25px}.iamccs-pr-request-actions .iamccs-pr-field-ai{max-width:220px!important}.iamccs-pr-section-head>.iamccs-pr-section-title{min-width:0;flex:1 1 auto}.iamccs-pr-section-head>.iamccs-pr-state{flex:0 0 auto;margin-left:6px}
        .iamccs-pr-tagdeck{position:sticky;top:-12px;z-index:4;margin:-2px 0 12px;padding:9px 10px;border:1px solid #45505f;border-radius:8px;background:linear-gradient(145deg,#111720f5,#1c2430f5);box-shadow:0 5px 16px #0008;backdrop-filter:blur(6px)}
        .iamccs-pr-taghead{display:flex;align-items:center;gap:8px;margin-bottom:7px}.iamccs-pr-tagtitle{color:#f1d492;font:800 10px Georgia,serif;letter-spacing:.09em}.iamccs-pr-taghint{margin-left:auto;color:#93a1b1;font-size:9px}.iamccs-pr-tag-toggle{height:23px!important;padding:0 7px!important;font-size:9px!important}.iamccs-pr-tagdeck.is-collapsed{padding:6px 10px}.iamccs-pr-tagdeck.is-collapsed .iamccs-pr-taghead{margin-bottom:0}.iamccs-pr-tagdeck.is-collapsed .iamccs-pr-tagrows{display:none}.iamccs-pr-tagrows{display:grid;gap:5px}.iamccs-pr-tagrow{display:flex;align-items:center;gap:4px;flex-wrap:wrap}.iamccs-pr-taglabel{width:51px;color:#718297;font-size:8px;font-weight:900;letter-spacing:.08em;text-transform:uppercase}.iamccs-pr-tag{height:24px!important;padding:0 7px!important;border-color:#3d4a5b!important;background:#1c2632!important;color:#dce7f2!important;font:700 9px 'Courier New',monospace!important}.iamccs-pr-tag:hover{border-color:#d9ad58!important;color:#ffe5ab!important}.iamccs-pr-tag.syntax{background:#342a1c!important;border-color:#685536!important;color:#f5d38e!important}
        .iamccs-pr-zoom-wrap{position:relative;min-width:0;width:100%}.iamccs-pr-zoom-wrap textarea{width:100%;padding-right:38px!important}.iamccs-pr-zoom-btn{position:absolute;top:5px;right:5px;z-index:2;width:25px;height:25px;border:1px solid #8b7650;border-radius:5px;background:#262a31;color:#ffe0a0;cursor:pointer;font-size:15px;line-height:1}.iamccs-pr-zoom-overlay{position:fixed;inset:0;z-index:100000;display:grid;place-items:center;background:#05070bdc;padding:24px}.iamccs-pr-zoom-panel{display:flex;flex-direction:column;gap:10px;width:min(1100px,94vw);height:min(820px,90vh);padding:16px;border:1px solid #9c7842;border-radius:12px;background:#171c25;box-shadow:0 20px 80px #000c}.iamccs-pr-zoom-head{display:flex;align-items:center;gap:10px;color:#f3d99f;font-weight:800}.iamccs-pr-zoom-head .iamccs-pr-btn{margin-left:auto}.iamccs-pr-zoom-editor{flex:1;min-height:0;width:100%;resize:none;border:1px solid #71869b;border-radius:8px;background:#f8f5ed;color:#181a1d;padding:18px;font:24px/1.5 'Courier New',monospace;outline:none}
        .iamccs-pr-top{height:auto!important;min-height:58px;gap:10px!important;overflow:hidden}.iamccs-pr-mark{flex:0 0 34px}.iamccs-pr-brand{min-width:165px!important;flex:0 1 205px}.iamccs-pr-name{flex:1 1 210px!important;min-width:145px!important}.iamccs-pr-actions{min-width:0;flex:0 1 auto;justify-content:flex-end}.iamccs-pr-actions .iamccs-pr-btn{min-width:0;flex:0 1 auto;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding-left:9px;padding-right:9px}.iamccs-pr-zoom-wrap textarea{padding-right:54px!important}.iamccs-pr-ai .iamccs-pr-zoom-btn{right:19px!important;width:25px!important;min-width:25px!important;max-width:25px!important;height:25px!important;min-height:25px!important;max-height:25px!important;padding:0!important;font-size:18px!important;font-weight:900!important;line-height:23px!important;white-space:nowrap!important}
        .iamccs-pr-zoom-wrap > .iamccs-pr-zoom-btn{right:26px!important}
    `;
    root.appendChild(aiStyle);

    const top = el("div", "iamccs-pr-top");
    top.innerHTML = `<div class="iamccs-pr-mark">H3</div><div class="iamccs-pr-brand"><div class="iamccs-pr-title">IAMCCS Prompter</div><div class="iamccs-pr-sub">Structured screenplay desk · MiniMax H3</div></div>`;
    const nameInput = el("input", "iamccs-pr-name");
    nameInput.type = "text";
    nameInput.placeholder = "Project title";
    top.appendChild(nameInput);
    const actions = el("div", "iamccs-pr-actions");
    const exampleSelect = el("select", "iamccs-pr-example-select");
    T2V_PROJECTS.forEach((preset) => {
        const option = document.createElement("option");
        option.value = preset.id;
        option.textContent = preset.name;
        exampleSelect.appendChild(option);
    });
    const exampleBtn = button("Load Example");
    const restoreBtn = button("Restore Previous");
    restoreBtn.title = "Restore the project state saved before the last preset, AI rewrite, load, clear or authority apply.";
    const loadBtn = button("Load Project");
    const saveBtn = button("Save Project", "primary");
    const fileInput = el("input", "iamccs-pr-load");
    fileInput.type = "file";
    fileInput.accept = ".json,.iamccs-h3-prompt.json,application/json";
    fileInput.hidden = true;
    fileInput.tabIndex = -1;
    fileInput.setAttribute("aria-hidden", "true");
    actions.append(restoreBtn, loadBtn, saveBtn, fileInput);
    top.appendChild(actions);

    const modeBar = el("div", "iamccs-pr-modes");
    const modeButtons = new Map();
    Object.entries(MODE_META).forEach(([key, meta]) => {
        const item = button(meta.label, "iamccs-pr-mode");
        item.dataset.mode = key;
        modeButtons.set(key, item);
        modeBar.appendChild(item);
    });
    for (const [key, label] of [
        ["fl2va:continuous", "I2V · Continuous"], ["fl2va:evolving", "I2V · Evolving"],
        ["t2va:continuous", "T2V · Continuous"], ["t2va:evolving", "T2V · Evolving"],
    ]) {
        const item = button(label, "iamccs-pr-mode");
        modeButtons.set(key, item);
        modeBar.appendChild(item);
    }
    const omniButton = button("FASTH3 OMNI", "iamccs-pr-mode");
    modeBar.appendChild(omniButton);
    const multitracksButton = button("MULTITRACKS", "iamccs-pr-mode");
    modeBar.appendChild(multitracksButton);
    const modeNote = el("div", "iamccs-pr-mode-note");
    modeBar.appendChild(modeNote);
    const currentModeKey = () => project.omni_preset ? "omni" : project.multitracks_preset ? "multitracks"
        : isLongTake(project) ? project.task_mode + ":" + project.extended_conditioning_policy : project.task_mode;
    const presetButtons = new Map([...modeButtons, ["omni", omniButton], ["multitracks", multitracksButton]]);
    const generationModeName = (key) => ({
        "fl2va:continuous":"Long Take Continuous · Image", "fl2va:evolving":"Long Take Continuous · Image",
        "t2va:continuous":"T2VA Continuous", "t2va:evolving":"T2VA Continuous",
        fl2va_extended_av:"Long Take Continuous · Image", t2va_continuous:"T2VA Continuous",
        fl2va_stable:"FLF · Keyframe-to-Keyframe", fl2va_continuous:"FL2VA · Keyframe Chain + Native AV",
        fl2va:"FLF / FL2VA Keyframe Chain", i2va:"I2VA · Opening Image", t2va:"T2VA · Text",
        "3dref2va":"REF2VA · Video motion_camera + identity/style references", ref2va:"REF2VA · References", omni:"REF2VA · References", reference_image:"Image Generator · References", graytracking_reference:"REF2VA / Subject Swap · SAM motion guide",
        v2va_face_swap_lora:"Subject Swap · LoRA", ref2va_vfx_edit:"REF2VA · VFX Edit",
        multi_shot_lipsync:"Long Multi-Shot · FL2VA",
    })[key];
    const makeModePicker = () => {
        const select = el("select", "iamccs-pr-example-select");
        select.setAttribute("aria-label", "H3 translation mode");
        for (const [key, item] of presetButtons) select.add(new Option(item.textContent, key));
        select.value = currentModeKey();
        select.title = "H3 Settings PRO: " + (generationModeName(select.value) || "Choose the matching generation route");
        select.onchange = () => presetButtons.get(select.value)?.click();
        return select;
    };
    const headerMode = makeModePicker();
    headerMode.style.maxWidth = "none";
    actions.prepend(headerMode);

    const layout = el("div", "iamccs-pr-layout");
    const left = el("aside", "iamccs-pr-left");
    left.appendChild(el("div", "iamccs-pr-kicker", "Inject into Shotboard"));
    const targets = el("div", "iamccs-pr-targets");
    const targetLabels = {
        global: "Global Prompt",
        local_auto: "Local · Auto detect",
        local_1: "Local Prompt 1",
        local_2: "Local Prompt 2",
        local_3: "Local Prompt 3",
    };
    const targetButtons = new Map();
    Object.entries(targetLabels).forEach(([key, label]) => {
        const item = button(label, "iamccs-pr-target");
        item.dataset.target = key;
        targetButtons.set(key, item);
        targets.appendChild(item);
    });
    left.appendChild(targets);
    const targetHint = el("div", "iamccs-pr-hint");
    left.appendChild(targetHint);
    const injectBtn = button("INJECT → SHOTBOARD", "iamccs-pr-inject");
    injectBtn.title = "Transfer the current GLOBAL and requested LOCAL prompts into the connected MiniMax Shotboard. Does not run AI analysis, rewrite prompts or start Queue. The visible Shotboard boxes are final truth.";
    const injectStatus = el("div", "iamccs-pr-inject-status", "Connect CineLinX to a MiniMax Shotboard, choose a target, then inject.");
    left.append(injectBtn, injectStatus);
    const audioPanel = el("section", "iamccs-pr-ai show");
    const audioHead = el("div", "iamccs-pr-ai-title", "AUDIO → H3 DIALOGUE · WHISPER");
    const audioModel = el("select"), audioSourceLanguage = el("select"), audioDialogueLanguage = el("select"), audioSubject = el("select");
    ["tiny", "base", "small", "medium", "medium.en", "large-v2", "large-v3", "large-v3-turbo"].forEach(value => audioModel.add(new Option(value, value)));
    [["auto","Auto detect"],["de","German"],["en","English"],["es","Spanish"],["fr","French"],["it","Italian"],["ja","Japanese"],["ko","Korean"],["nl","Dutch"],["pt","Portuguese"],["ru","Russian"],["zh","Chinese"]].forEach(([value,label]) => audioSourceLanguage.add(new Option(label,value)));
    ["English", "Italian", "French", "German", "Spanish", "Portuguese", "Arabic", "Chinese", "Japanese", "Korean", "Russian"].forEach(value => audioDialogueLanguage.add(new Option(value,value)));
    [1,2,3,4].forEach(value => audioSubject.add(new Option(`<Subject ${value}> · S${value}`,String(value))));
    audioModel.value = String(widget(node,"audio_transcription_model")?.value || "tiny");
    audioSourceLanguage.value = String(widget(node,"audio_transcription_language")?.value || "auto");
    audioDialogueLanguage.value = String(widget(node,"audio_dialogue_language")?.value || "English");
    audioSubject.value = String(widget(node,"audio_dialogue_subject")?.value || "1");
    const audioTranscriptDraft = el("textarea");
    audioTranscriptDraft.placeholder = "Connect AUDIO, click REQUEST, GLOBAL or LOCAL, then press TRANSCRIBE + INSERT AT CURSOR.";
    audioTranscriptDraft.value = project.audio_transcript || "";
    const audioStatus = el("div", "iamccs-pr-ai-status", project.audio_dialogue_tag ? "H3 dialogue tag ready for cursor insertion." : "1 · Connect AUDIO   2 · Click a GLOBAL or LOCAL prompt box   3 · Press the gold button.");
    const audioTranscribe = button("TRANSCRIBE + INSERT AT CURSOR", "primary iamccs-pr-transcribe");
    let pendingAudioInsertion = null;
    let audioTranscriptionWatchdog = null;
    const setAudioTranscriptionBusy = (busy) => {
        audioTranscribe.disabled = Boolean(busy);
        audioTranscribe.textContent = busy ? "● TRANSCRIBING… PLEASE WAIT" : "TRANSCRIBE + INSERT AT CURSOR";
        audioTranscribe.setAttribute("aria-busy", busy ? "true" : "false");
    };
    const refreshAudioDialogueTag = () => {
        const transcript = String(audioTranscriptDraft.value || "").replace(/\s+/g," ").trim();
        project.audio_transcript = transcript;
        project.audio_dialogue_tag = transcript ? `<Subject ${audioSubject.value}> (S${audioSubject.value}): <d>[${audioDialogueLanguage.value}] ${transcript}</d>` : "";
        audioStatus.textContent = transcript ? `Ready: ${project.audio_dialogue_tag}` : "No transcript is available yet.";
    };
    const persistAudioControls = () => {
        setWidget(node,"audio_transcription_model",audioModel.value);
        setWidget(node,"audio_transcription_language",audioSourceLanguage.value);
        setWidget(node,"audio_dialogue_language",audioDialogueLanguage.value);
        setWidget(node,"audio_dialogue_subject",audioSubject.value);
        refreshAudioDialogueTag();
        commit();
    };
    audioModel.onchange = persistAudioControls; audioSourceLanguage.onchange = persistAudioControls;
    audioDialogueLanguage.onchange = persistAudioControls; audioSubject.onchange = persistAudioControls;
    audioTranscriptDraft.oninput = () => { refreshAudioDialogueTag(); commit(); };
    audioTranscribe.addEventListener("pointerdown", (event) => event.preventDefault());
    audioTranscribe.onclick = async () => {
        const audioInput = (node.inputs || []).find((input) => String(input?.name || "").toLowerCase() === "audio");
        if (!audioInput || audioInput.link == null) {
            audioStatus.className = "iamccs-pr-ai-status error";
            audioStatus.textContent = "No AUDIO link detected. Connect Load Audio to the Prompter AUDIO socket first.";
            return;
        }
        const targetArea = activePromptArea;
        if (!targetArea) {
            audioStatus.className = "iamccs-pr-ai-status error";
            audioStatus.textContent = "Click inside REQUEST, GLOBAL or LOCAL where the dialogue must be inserted, then press TRANSCRIBE.";
            return;
        }
        pendingAudioInsertion = {
            area: targetArea,
            key: activePromptKey,
            start: Number.isFinite(targetArea.selectionStart) ? targetArea.selectionStart : targetArea.value.length,
            end: Number.isFinite(targetArea.selectionEnd) ? targetArea.selectionEnd : targetArea.value.length,
        };
        persistAudioControls();
        commit();
        setAudioTranscriptionBusy(true);
        audioStatus.className = "iamccs-pr-ai-status";
        audioStatus.textContent = `Queueing this Prompter only with Whisper ${audioModel.value}…`;
        try {
            project._transcribe_once = true;
            commit();
            const queued = await app.queuePrompt(0, 1, [partialExecutionId(node)]);
            if (queued === false) throw new Error("ComfyUI rejected the partial execution request.");
            audioStatus.textContent = "Whisper is running. The H3 dialogue tag will be inserted automatically at the saved cursor.";
            clearTimeout(audioTranscriptionWatchdog);
            audioTranscriptionWatchdog = setTimeout(() => {
                pendingAudioInsertion = null;
                setAudioTranscriptionBusy(false);
                audioStatus.className = "iamccs-pr-ai-status error";
                audioStatus.textContent = "Transcription timed out. Check the ComfyUI queue/log, then try again.";
            }, 120000);
        } catch (error) {
            pendingAudioInsertion = null;
            clearTimeout(audioTranscriptionWatchdog);
            setAudioTranscriptionBusy(false);
            audioStatus.className = "iamccs-pr-ai-status error";
            audioStatus.textContent = `Could not start transcription: ${error?.message || error}`;
        } finally {
            delete project._transcribe_once;
            commit();
        }
    };
    audioPanel.append(audioHead, fieldLabel("Whisper model",audioModel), fieldLabel("Audio language",audioSourceLanguage), fieldLabel("H3 dialogue language",audioDialogueLanguage), fieldLabel("Speaker / subject",audioSubject), fieldLabel("Transcript",audioTranscriptDraft), audioTranscribe, audioStatus);
    left.append(audioPanel);
    left.appendChild(el("div", "iamccs-pr-kicker", "Writing mode"));
    const writing = el("div", "iamccs-pr-writing");
    const writingLabels = { manual: "Manual", guided: "Guided checklist", assistant_fill: "AI rewrite fields" };
    const writingButtons = new Map();
    Object.entries(writingLabels).forEach(([key, label]) => {
        const item = button(label, "iamccs-pr-write");
        item.dataset.writing = key;
        writingButtons.set(key, item);
        writing.appendChild(item);
    });
    left.appendChild(writing);
    left.appendChild(el("div", "iamccs-pr-kicker", "Existing text"));
    const policy = el("select", "iamccs-pr-policy");
    policy.innerHTML = `<option value="replace">Replace target</option><option value="append">Append to target</option>`;
    left.appendChild(policy);
    left.appendChild(el("div", "iamccs-pr-kicker", "Reference demos & prompt baselines"));
    const referencePresetSelect = el("select", "iamccs-pr-policy");
    referencePresetSelect.setAttribute("aria-label", "MiniMax reference demo preset");
    referencePresetSelect.innerHTML = [
        `<option value="ref2va_motion">REF2VA · Video 1 motion/camera authority</option>`,
        `<option value="ref2va_paired_av">REF2VA · Video 1 + Audio 1 paired authority</option>`,
        `<option value="v2va_replace">V2VA · Picture replacement in Video 1</option>`,
    ].join("");
    H3_REFERENCE_DEMOS.forEach(demo => referencePresetSelect.append(new Option(demo.label, demo.id)));
    const applyReferencePresetBtn = button("APPLY REFERENCE BASELINE", "iamccs-pr-write");
    applyReferencePresetBtn.title = "Populate editable reference fields. DEMO entries replace the global fields and clear local demo prompts; reference files and generation settings are not changed. Nothing is queued.";
    const referencePresetStatus = el("div", "iamccs-pr-hint");
    referencePresetStatus.setAttribute("role", "status");
    referencePresetStatus.style.cssText = "white-space:normal;overflow-wrap:anywhere;line-height:1.45";
    left.append(referencePresetSelect, applyReferencePresetBtn, referencePresetStatus);
    const assistantHint = el("div", "iamccs-pr-hint", "AI Rewrite treats every filled box as your rough idea, then rewrites those same boxes into MiniMax H3-ready English in one request. Blank boxes stay blank and your project remains editable before queueing.");
    left.appendChild(assistantHint);
    const aiPanel = el("div", "iamccs-pr-ai");
    const aiHead = el("div", "iamccs-pr-ai-head");
    aiHead.appendChild(el("div", "iamccs-pr-ai-title", "✦ MiniMax AI rewrite"));
    const aiProviderChip = el("div", "iamccs-pr-ai-provider-chip", "LOCAL");
    aiHead.appendChild(aiProviderChip);
    aiPanel.append(aiHead, el("div", "iamccs-pr-ai-help", "1 · Connect the provider  2 · Choose a model  3 · Write a rough idea in a prompt box  4 · Press that box's ✦ AI button. ComfyUI will not queue."));
    const aiScope = el("select");
    const aiDirection = el("textarea");
    aiDirection.placeholder = "Your direction for the AI: what to preserve, emphasize, simplify or change. The rough idea remains in the selected prompt field.";
    const aiScopeLabel = el("label", "", "Improve target"); aiScopeLabel.appendChild(aiScope);
    const aiDirectionLabel = el("label", "", "User direction (applies only when AI Rewrite is active)"); aiDirectionLabel.appendChild(aiDirection);
    aiPanel.append(aiScopeLabel, aiDirectionLabel);
    const aiProvider = el("select");
    aiProvider.innerHTML = `<option value="qwen_native">Qwen / native CLIP</option><option value="openai_compatible">OpenAI-compatible</option><option value="gemini">Google Gemini</option><option value="anthropic">Anthropic</option>`;
    aiProvider.add(new Option("LM Studio / local", "lm_studio"), 1);
    const aiBaseUrl = el("input");
    aiBaseUrl.placeholder = "Provider base URL";
    const aiModel = el("input");
    aiModel.placeholder = "Model name";
    const aiModelPicker = el("select");
    aiModelPicker.setAttribute("aria-label", "Installed local AI model");
    aiModelPicker.title = "All models reported by the selected local provider";
    const refreshModelsBtn = button("↻");
    refreshModelsBtn.title = "Read installed Qwen text encoders";
    const connectLocalBtn = button("READ QWEN MODELS", "iamccs-pr-write");
    connectLocalBtn.title = "List installed native Qwen encoders without loading the model.";
    const aiApiKey = el("input");
    aiApiKey.type = "password";
    aiApiKey.autocomplete = "off";
    aiApiKey.placeholder = "API key or environment variable";
    const aiTemperature = el("input");
    aiTemperature.type = "number";
    aiTemperature.min = "0";
    aiTemperature.max = "1.5";
    aiTemperature.step = "0.05";
    aiTemperature.value = "0.35";
    const aiRow1 = el("div", "iamccs-pr-ai-row");
    const providerLabel = el("label", "", "Provider"); providerLabel.appendChild(aiProvider);
    const modelLabel = el("label", "", "Prompt writer model");
    const aiVisionModel = el("select");
    const aiVisionList = aiVisionModel;
    aiVisionList.setAttribute("aria-label", "Installed vision model (choose an image-capable model)");
    const visionLabel = fieldLabel("Vision model · image reader", aiVisionModel,
        "Choose an image-capable model. Blank uses the writer for image reading too. SwapChar always reads Picture 1 before composing the swap prompt.");
    const modelRow = el("div", "iamccs-pr-ai-modelrow"); modelRow.append(aiModel, aiModelPicker, refreshModelsBtn); modelLabel.appendChild(modelRow);
    aiRow1.append(providerLabel, modelLabel, visionLabel);
    const aiRow2 = el("div", "iamccs-pr-ai-row");
    const urlLabel = el("label", "", "Base URL"); urlLabel.appendChild(aiBaseUrl);
    const tempLabel = el("label", "", "Creativity"); tempLabel.appendChild(aiTemperature);
    aiRow2.append(urlLabel, tempLabel);
    const keyLabel = el("label", "", "API key (never saved)"); keyLabel.appendChild(aiApiKey);
    const aiImageInput = el("input", "iamccs-pr-ai-file");
    aiImageInput.type = "file";
    aiImageInput.accept = "image/png,image/jpeg,image/webp";
    aiImageInput.multiple = true;
    aiImageInput.hidden = true;
    aiImageInput.tabIndex = -1;
    aiImageInput.setAttribute("aria-hidden", "true");
    const addAIImagesBtn = button("ADD AI REFERENCE IMAGES · MAX 4");
    addAIImagesBtn.title = "Add images incrementally. Each file is uploaded to ComfyUI input and can be removed with × before Shotboard injection.";
    const aiImages = el("div", "iamccs-pr-ai-images");
    const visualRelationship = el("textarea");
    visualRelationship.placeholder = "Describe exactly how the action unfolds from Picture 1 through Picture 2, Picture 3… Say whether transitions are continuous movement or explicit editorial cuts, and what must remain unchanged.";
    visualRelationship.value = project.visual_story_relationship || "";
    const relationshipLabel = el("label", "", "ORDERED IMAGE ACTION / STORY IDEA");
    relationshipLabel.appendChild(visualRelationship);
    const buildVisualStoryBtn = button("✦ BUILD H3 GLOBAL + LOCAL PROMPTS");
    const rewriteBtn = button("✦ Improve selected section with AI");
    const aiStatus = el("div", "iamccs-pr-ai-status", "Qwen uses the installed ComfyUI encoder. REQUEST prepares a draft; INJECT transfers it to Shotboard.");
    aiPanel.append(aiRow1, aiRow2, keyLabel, connectLocalBtn, addAIImagesBtn, aiImageInput, aiImages, relationshipLabel, buildVisualStoryBtn, rewriteBtn, aiStatus);
    left.appendChild(aiPanel);

    const center = el("main", "iamccs-pr-center");
    let activePromptArea = null;
    let activePromptKey = null;
    const actingSelection = {subject: "1", emotion: "Fear", strength: "1"};
    const tagDeck = el("section", "iamccs-pr-tagdeck");
    tagDeck.dataset.workspace = "tags";
    const tagHead = el("div", "iamccs-pr-taghead");
    tagHead.append(el("div", "iamccs-pr-tagtitle", "MINIMAX H3 PROMPT TAGS"));
    const tagHint = el("div", "iamccs-pr-taghint", "Click a field, then insert a tag");
    tagHead.appendChild(tagHint);
    const tagToggle = button("COLLAPSE ▲", "iamccs-pr-tag-toggle");
    tagToggle.type = "button";
    const setTagCollapsed = (collapsed) => {
        tagDeck.classList.toggle("is-collapsed", collapsed);
        tagToggle.textContent = collapsed ? "EXPAND ▼" : "COLLAPSE ▲";
        tagToggle.setAttribute("aria-expanded", String(!collapsed));
        node.properties.iamccs_prompter_tags_collapsed = collapsed;
        node.setDirtyCanvas?.(true, true);
    };
    tagToggle.onclick = () => setTagCollapsed(!tagDeck.classList.contains("is-collapsed"));
    tagHead.appendChild(tagToggle);
    const tagRows = el("div", "iamccs-pr-tagrows");
    tagDeck.append(tagHead, tagRows);
    setTagCollapsed(node.properties.iamccs_prompter_tags_collapsed !== false);

    const openZoomEditor = (area) => {
        const overlay = el("div", "iamccs-pr-zoom-overlay");
        overlay.setAttribute("role", "dialog");
        overlay.setAttribute("aria-modal", "true");
        overlay.setAttribute("aria-label", "Expanded prompt editor");
        const panel = el("div", "iamccs-pr-zoom-panel");
        const head = el("div", "iamccs-pr-zoom-head", "EXPANDED TEXT EDITOR · 2× TYPE");
        const done = button("DONE", "iamccs-pr-btn primary");
        const editor = el("textarea", "iamccs-pr-zoom-editor");
        editor.value = area.value;
        editor.placeholder = area.placeholder;
        editor.style.fontSize = `${Math.max(18, 2 * parseFloat(getComputedStyle(area).fontSize || "12"))}px`;
        head.appendChild(done);
        panel.append(head, editor);
        overlay.appendChild(panel);
        const close = () => {
            area.value = editor.value;
            area.dispatchEvent(new Event("input", { bubbles: true }));
            overlay.remove();
            area.focus();
            const cursor = Math.min(editor.selectionStart, area.value.length);
            area.setSelectionRange(cursor, cursor);
        };
        done.onclick = close;
        overlay.onclick = (event) => { if (event.target === overlay) close(); };
        overlay.onkeydown = (event) => { if (event.key === "Escape") { event.preventDefault(); close(); } };
        editor.oninput = () => { area.value = editor.value; area.dispatchEvent(new Event("input", { bubbles: true })); };
        document.body.appendChild(overlay);
        editor.focus();
        editor.setSelectionRange(area.selectionStart, area.selectionEnd);
    };
    const decorateTextEditors = () => {
        root.querySelectorAll("textarea:not(.iamccs-pr-zoom-editor):not(.iamccs-pr-preview)").forEach((area) => {
            if (area.dataset.iamccsZoomReady) return;
            area.dataset.iamccsZoomReady = "1";
            const wrap = el("div", "iamccs-pr-zoom-wrap");
            area.parentNode.insertBefore(wrap, area);
            wrap.appendChild(area);
            const zoom = button("+", "iamccs-pr-zoom-btn");
            zoom.type = "button";
            zoom.title = "Open this text box in the 2× expanded editor";
            zoom.setAttribute("aria-label", "Expand text editor");
            zoom.onclick = () => openZoomEditor(area);
            wrap.appendChild(zoom);
        });
    };

    const insertIntoActiveField = (text, selectionText = "", placement = null) => {
        const area = placement?.area
            ? (placement.area.isConnected ? placement.area : null)
            : (activePromptArea || center.querySelector("textarea.iamccs-pr-text"));
        if (!area) {
            tagHint.textContent = "No prompt field is available in this mode";
            return false;
        }
        const requestedStart = Number.isFinite(placement?.start) ? placement.start : area.selectionStart;
        const requestedEnd = Number.isFinite(placement?.end) ? placement.end : area.selectionEnd;
        const start = Math.max(0, Math.min(area.value.length, Number.isFinite(requestedStart) ? requestedStart : area.value.length));
        const end = Math.max(start, Math.min(area.value.length, Number.isFinite(requestedEnd) ? requestedEnd : start));
        const before = area.value.slice(0, start);
        const after = area.value.slice(end);
        const prefix = before && !/[\s\n]$/.test(before) ? " " : "";
        const suffix = after && !/^[\s\n.,;:!?]/.test(after) ? " " : "";
        const insertion = `${prefix}${text}${suffix}`;
        area.setRangeText(insertion, start, end, "end");
        if (selectionText) {
            const selectionOffset = insertion.indexOf(selectionText);
            if (selectionOffset >= 0) {
                area.setSelectionRange(start + selectionOffset, start + selectionOffset + selectionText.length);
            }
        }
        area.focus();
        area.dispatchEvent(new Event("input", { bubbles: true }));
        tagHint.textContent = `${text} inserted in the active field`;
        return true;
    };
    const addTagRow = (label, definitions) => {
        const row = el("div", "iamccs-pr-tagrow");
        row.appendChild(el("div", "iamccs-pr-taglabel", label));
        definitions.forEach(({ caption, value, select = "", syntax = false, title = "" }) => {
            const item = button(caption, `iamccs-pr-tag${syntax ? " syntax" : ""}`);
            item.type = "button";
            item.title = title || `Insert ${value}`;
            item.addEventListener("pointerdown", (event) => event.preventDefault());
            item.onclick = () => insertIntoActiveField(value, select);
            row.appendChild(item);
        });
        tagRows.appendChild(row);
    };
    addTagRow("Subject", [1, 2, 3, 4].map((index) => ({ caption: `<Subject ${index}>`, value: `<Subject ${index}>` })));
    addTagRow("Picture", [1, 2, 3, 4].map((index) => ({ caption: `<Picture ${index}>`, value: `<Picture ${index}>` })));
    addTagRow("Media", [
        { caption: "<Video 1>", value: "<Video 1>" },
        { caption: "<Video 2>", value: "<Video 2>" },
        { caption: "<Audio 1>", value: "<Audio 1>" },
        { caption: "<Audio 2>", value: "<Audio 2>" },
    ]);
    addTagRow("Speech", [
        { caption: "(S1)", value: "(S1)", syntax: true, title: "Stable speaker identity 1" },
        { caption: "(S2)", value: "(S2)", syntax: true, title: "Stable speaker identity 2" },
        { caption: "<d> dialogue", value: "<d>[Language] ...</d>", select: "...", syntax: true, title: "MiniMax dialogue or lyrics block; replace Language and the ellipsis" },
        { caption: "<scenetrans>", value: "<scenetrans>", syntax: true, title: "Dialogue continues across a scene transition" },
        { caption: "<cutoff>", value: "<cutoff>", syntax: true, title: "Speech is intentionally cut off by the video ending" },
    ]);
    addTagRow("Voice beta", [
        { caption: "<laughs>", value: "<laughs>", syntax: true, title: "Community-tested non-verbal cue inside <d>; experimental and seed-dependent." },
        { caption: "<sighs>", value: "<sighs>", syntax: true, title: "Community-tested breath/emotion cue inside <d>; experimental and seed-dependent." },
        { caption: "<cough>", value: "<cough>", syntax: true, title: "Community-reported non-verbal cue inside <d>; experimental and seed-dependent." },
        { caption: "<shuddering breath>", value: "<shuddering breath>", syntax: true, title: "Community-tested micro-performance cue inside <d>; experimental and seed-dependent." },
        { caption: "<i>stress</i>", value: "<i>...</i>", select: "...", syntax: true, title: "Community-tested word emphasis; it can produce gibberish on some seeds." },
        { caption: "whispered tone", value: "<d>[English, whispered in a pleading tone] ...</d>", select: "...", syntax: true, title: "Community-tested delivery instruction in the language tag; replace language, tone and text." },
    ]);
    addTagRow("Audio drive", [
        {
            caption: "S1 driven line",
            value: "<Subject 1> (S1): <d>[Language] ...</d>",
            select: "...",
            syntax: true,
            title: "Content-free R21 audio-drive template. Replace Language and transcript; the connected audio remains timing authority.",
        },
    ]);
    addTagRow("Boundaries", [
        { caption: "Lyrics", value: "<lyrics_start>...<lyrics_end>", select: "...", syntax: true, title: "Tokenizer-supported lyrics boundary. Use only when lyrics are explicitly authored; connected audio remains timing authority." },
        { caption: "Caption", value: "<caption_start>...<caption_end>", select: "...", syntax: true, title: "Tokenizer-supported caption boundary for an explicitly authored caption segment." },
    ]);
    const right = el("aside", "iamccs-pr-right");
    const promptPanel = el("div");
    promptPanel.style.cssText = "height:100%;min-width:0;min-height:0;display:grid;grid-template-rows:minmax(0,1fr) auto";
    const promptScroll = el("div", "iamccs-pr-review-scroll");
    promptScroll.style.cssText = "min-width:0;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:8px;scrollbar-gutter:stable";
    promptPanel.append(promptScroll);
    const finalKicker = el("div", "iamccs-pr-kicker", "Final prompt · editable queue truth");
    promptScroll.appendChild(finalKicker);
    const assistantBanner = el("div", "iamccs-pr-assist", "AI Rewrite is active. Write a rough idea in any field, choose an engine, then rewrite. Review and edit the final prompt before injection. The editable final text is authoritative.");
    promptScroll.appendChild(assistantBanner);
    const status = el("div", "iamccs-pr-status");
    const charPill = el("div", "iamccs-pr-pill");
    const completePill = el("div", "iamccs-pr-pill");
    const manualPill = el("div", "iamccs-pr-pill");
    status.append(charPill, completePill, manualPill);
    promptScroll.appendChild(status);
    const reviewActions = el("div", "iamccs-pr-footer");
    const acceptBtn = button("Accept");
    const discardBtn = button("Discard", "danger");
    reviewActions.append(acceptBtn, discardBtn);
    const promptActions = el("div", "iamccs-pr-review-actions");
    promptActions.style.cssText = "padding-top:6px;border-top:1px solid #526469;background:#172124";
    promptActions.appendChild(reviewActions);
    const review = () => node.properties.iamccs_prompter_pending_review;
    const beginReview = () => { if (!review()) node.properties.iamccs_prompter_pending_review = JSON.stringify(project); };
    const showReviewState = () => {
        reviewActions.hidden = !review();
        reviewActions.style.display = review() ? "flex" : "none";
        injectBtn.disabled = Boolean(review());
        if (review()) {
            injectStatus.className = "iamccs-pr-inject-status";
            injectStatus.textContent = "Accept or discard the translation before injecting.";
        }
    };
    const finishReview = (accepted) => {
        const previous = review();
        if (!previous) return;
        delete node.properties.iamccs_prompter_pending_review;
        if (!accepted) {
            project = safeProject(previous);
            restoreAIVisualFiles();
            renderControls();
            renderSections();
        }
        renderPreview();
        commit();
        injectStatus.className = "iamccs-pr-inject-status ok";
        injectStatus.textContent = accepted ? "Translation accepted. Ready to inject." : "Translation discarded. Original prompts restored.";
    };
    acceptBtn.onclick = () => finishReview(true);
    discardBtn.onclick = () => finishReview(false);
    const preview = el("textarea", "iamccs-pr-preview");
    preview.spellcheck = false;
    preview.style.cssText = "flex:none;height:210px;min-height:150px";
    preview.title = "Editable final GLOBAL prompt. Any manual edit becomes the exact global text injected into Shotboard.";
    promptScroll.appendChild(preview);
    const localFinalWrap = el("div");
    localFinalWrap.style.cssText = "display:none;flex:none;flex-direction:column;gap:8px";
    const localFinalKicker = el("div", "iamccs-pr-kicker", "Final local / timeline · editable");
    localFinalKicker.style.marginTop = "0";
    const localPreview = el("textarea", "iamccs-pr-preview");
    localPreview.spellcheck = false;
    localPreview.style.cssText = "display:block;width:100%;height:240px;min-height:180px;margin-top:8px;resize:vertical";
    localPreview.setAttribute("aria-label", "Timeline source");
    localPreview.title = "Editable FL2VA LOCAL prompt. For Extended Evolving this is the exact timed schedule parsed into Shotboard blocks.";
    const finalLocalCards = el("div");
    finalLocalCards.style.cssText = "display:grid;gap:10px";
    const timelineEditor = el("details", "iamccs-pr-timeline-editor");
    timelineEditor.style.cssText = "flex:none;width:100%;padding:10px;border:1px solid #526469;border-radius:4px";
    const timelineSummary = el("summary", "", "Edit timeline source");
    timelineSummary.style.cssText = "color:#efd18e;cursor:pointer";
    timelineEditor.append(timelineSummary, localPreview);
    localFinalWrap.append(localFinalKicker, finalLocalCards, timelineEditor);
    promptScroll.appendChild(localFinalWrap);
    const footer = el("div", "iamccs-pr-footer");
    const copyBtn = button("Copy Final");
    const resetFinalBtn = button("Use Generated");
    const clearBtn = button("Clear Mode", "danger");
    footer.append(copyBtn, resetFinalBtn, clearBtn);
    promptActions.appendChild(footer);
    promptPanel.appendChild(promptActions);
    const inspectorHost = el("div");
    inspectorHost.style.cssText = "height:100%;min-height:0";
    inspectorHost.appendChild(promptPanel);
    right.appendChild(inspectorHost);

    layout.append(left, center, right);
    root.append(top, modeBar, layout);

    const commit = () => {
        project.project_name = nameInput.value.trim() || "Untitled H3 Prompt";
        project.merge_policy = project.task_mode === THREE_D_MODE ? "replace" : policy.value;
        if(project.task_mode===THREE_D_MODE)project.injection_target="global";
        project.ai_direction = aiDirection.value;
        project.ai_scope = aiScope.value || "active_field";
        project.visual_story_relationship = visualRelationship.value;
        project.ai_visual_files = aiVisualFiles.map((item) => ({
            name: item.file.name, path: item.path, mime_type: item.file.type || "image/png",
            size: item.file.size || 0, last_modified: item.file.lastModified || 0,
        })).filter((item) => item.path).slice(0, 9);
        setWidget(node, "project_data", JSON.stringify(project));
        setWidget(node, "task_mode", project.task_mode);
        setWidget(node, "injection_target", project.injection_target);
        setWidget(node, "writing_mode", project.writing_mode);
        setWidget(node, "merge_policy", project.merge_policy);
        node.setDirtyCanvas?.(true, true);
    };

    const inspector = createPrompterInspector({
        getProject: () => project,
        composePrompt,
        getShotboard: () => shotboardsForPrompter(node)[0] || null,
        getWidget: widget,
        snapshotProject,
        onProjectChanged: ({ rerender = false } = {}) => {
            commit();
            if (rerender) renderSections();
            renderPreview();
            inspector?.refresh?.();
        },
    });
    inspector.promptMount.appendChild(promptPanel);
    inspectorHost.replaceWith(inspector.root);

    const aiDefaults = {
        qwen_native: { baseUrl: "", model: "__workflow__" },
        lm_studio: { baseUrl: "http://localhost:1234/v1", model: "" },
        openai_compatible: { baseUrl: "https://api.openai.com/v1", model: "gpt-4.1-mini" },
        gemini: { baseUrl: "https://generativelanguage.googleapis.com/v1beta", model: "gemini-2.5-flash" },
        anthropic: { baseUrl: "https://api.anthropic.com/v1", model: "claude-sonnet-4-5" },
    };
    const AI_PREFS_KEY = "iamccs.h3_prompter.ai_models.v1";
    const sessionAISettings = () => {
        try {
            const parsed = JSON.parse(globalThis.localStorage?.getItem(AI_PREFS_KEY) || "{}");
            return parsed && typeof parsed === "object" ? parsed : {};
        } catch { return {}; }
    };
    const restoreAISettings = () => {
        const savedAI = {...sessionAISettings(), ...(node.properties.iamccs_prompter_ai || {})};
        const migrateOllama = !savedAI.provider || savedAI.provider === "ollama";
        aiProvider.value = migrateOllama ? "qwen_native" : String(savedAI.provider);
        aiBaseUrl.value = migrateOllama ? "" : String(savedAI.base_url || aiDefaults[aiProvider.value]?.baseUrl || "");
        aiModel.value = migrateOllama ? "__workflow__" : String(savedAI.model || aiDefaults[aiProvider.value]?.model || "");
        aiModelPicker.replaceChildren(new Option(aiModel.value || "Choose prompt writer model", aiModel.value));
        const vision = aiProvider.value === "qwen_native" ? "" : String(savedAI.vision_model || "");
        aiVisionList.replaceChildren(new Option("Use prompt writer for images", ""));
        if (vision) aiVisionList.appendChild(new Option(vision, vision));
        aiVisionModel.value = vision;
        aiTemperature.value = String(savedAI.temperature ?? 0.35);
    };
    restoreAISettings();
    const persistAI = () => {
        node.properties.iamccs_prompter_ai = {
            provider: aiProvider.value,
            base_url: aiBaseUrl.value.trim(),
            model: aiModel.value.trim(),
            vision_model: aiVisionModel.value.trim(),
            temperature: Number(aiTemperature.value || 0.35),
        };
        try { globalThis.localStorage?.setItem(AI_PREFS_KEY, JSON.stringify(node.properties.iamccs_prompter_ai)); } catch {}
    };
    const renderAIProviderChrome = () => {
        const isNative = aiProvider.value === "qwen_native";
        const isLocal = isNative || aiProvider.value === "lm_studio";
        keyLabel.hidden = isLocal;
        urlLabel.hidden = isNative;
        visionLabel.hidden = isNative;
        connectLocalBtn.hidden = !isLocal;
        refreshModelsBtn.hidden = !isLocal;
        connectLocalBtn.textContent = isNative ? "READ QWEN MODELS" : "CONNECT LM STUDIO";
        refreshModelsBtn.title = isNative ? "List installed Qwen encoders" : "Read LM Studio models";
        aiProviderChip.textContent = isLocal ? `${isNative ? "QWEN CLIP" : "LM STUDIO"} · LOCAL` : "CLOUD / API";
        aiProviderChip.classList.toggle("ok", isLocal);
        aiModel.hidden = isLocal;
        aiModelPicker.hidden = !isLocal;
    };
    const fetchAI = (path, options) => api.fetchApi(path, {...options, timeoutMs: aiProvider.value === "qwen_native" ? 900000 : 300000});
    let aiVisualFiles = [];
    const restoreAIVisualFiles = () => {
        aiVisualFiles = (project.ai_visual_files || []).map((item) => ({
            file: { name: item.name, type: item.mime_type, size: item.size, lastModified: item.last_modified },
            path: item.path, dataUrl: "",
        }));
    };
    restoreAIVisualFiles();
    const generatedImages = el("select");
    generatedImages.appendChild(new Option("Queue Reference Image Save to list generated PNGs", ""));
    const reuseImageBtn = button("ADD GENERATED PNG AS REFERENCE");
    reuseImageBtn.disabled = true;
    aiPanel.insertBefore(generatedImages, relationshipLabel);
    aiPanel.insertBefore(reuseImageBtn, relationshipLabel);
    const onReferenceExecuted = (event) => {
        const detail = event.detail || {};
        const source = app.graph?.getNodeById(detail.display_node ?? detail.node);
        if (source?.comfyClass !== "IAMCCS_H3ReferenceImageSaveR42" && source?.type !== "IAMCCS_H3ReferenceImageSaveR42") return;
        for (const output of detail.output?.images || []) {
            const value = JSON.stringify(output);
            if (![...generatedImages.options].some(option => option.value === value))
                generatedImages.appendChild(new Option(output.filename, value));
            generatedImages.value = value;
            reuseImageBtn.disabled = false;
        }
    };
    api.addEventListener("executed", onReferenceExecuted);
    const previousRemoved = node.onRemoved;
    node.onRemoved = function() {
        api.removeEventListener("executed", onReferenceExecuted);
        return previousRemoved?.apply(this, arguments);
    };
    reuseImageBtn.onclick = async () => {
        if (!generatedImages.value || aiVisualFiles.length >= (project.omni_preset ? 9 : 4)) {
            aiStatus.textContent = "Select a generated PNG and leave one free reference slot (Omni: 9; other presets: 4)."; return;
        }
        reuseImageBtn.disabled = true;
        try {
            const saved = JSON.parse(generatedImages.value);
            const response = await api.fetchApi(`/view?${new URLSearchParams(saved)}`);
            if (!response.ok) throw Error(`Generated PNG unavailable: HTTP ${response.status}`);
            const file = new File([await response.blob()], saved.filename, {type:"image/png"});
            const path = await uploadVisualFile(file);
            aiVisualFiles.push({file, path, dataUrl:await readFileDataUrl(file)});
            visualRolesForTarget()[String(aiVisualFiles.length)] = "reference";
            project.visual_story_plan = {};
            renderAIImages(); commit();
            aiStatus.textContent = "Generated PNG copied to input and added as a reference. Review before injecting.";
        } catch (error) { aiStatus.textContent = error.message; }
        finally { reuseImageBtn.disabled = false; }
    };
    const visualRolesForTarget = () => {
        project.ai_visual_roles = project.ai_visual_roles && typeof project.ai_visual_roles === "object" ? project.ai_visual_roles : {};
        const key = project.injection_target || "global";
        project.ai_visual_roles[key] = project.ai_visual_roles[key] && typeof project.ai_visual_roles[key] === "object" ? project.ai_visual_roles[key] : {};
        return project.ai_visual_roles[key];
    };
    const readFileDataUrl = (file) => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(reader.error || new Error("Unable to read image"));
        reader.readAsDataURL(file);
    });
    const imageViewURL = (path) => {
        const parts = String(path || "").replaceAll("\\", "/").split("/");
        const name = parts.pop() || "";
        return `/view?filename=${encodeURIComponent(name)}&subfolder=${encodeURIComponent(parts.join("/"))}&type=input`;
    };
    const ensureImageData = async (item) => {
        if (item.dataUrl) return item.dataUrl;
        const response = await api.fetchApi(imageViewURL(item.path));
        if (!response.ok) throw new Error(`Saved reference image unavailable: ${item.file.name} (${response.status})`);
        item.dataUrl = await readFileDataUrl(await response.blob());
        return item.dataUrl;
    };
    const uploadVisualFile = async (file) => {
        const form = new FormData();
        const safeName = `${Date.now()}_${String(file.name || "visual.png").replace(/[^a-z0-9._-]+/gi, "_")}`;
        form.append("image", file, safeName);
        form.append("subfolder", "IAMCCS/Prompter");
        form.append("overwrite", "false");
        const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
        if (!response.ok) throw new Error(`Image upload failed (${response.status})`);
        const data = await response.json();
        return [data.subfolder, data.name].filter(Boolean).join("/");
    };
    const renderAIImages = () => {
        aiImages.replaceChildren();
        const roles = visualRolesForTarget();
        aiVisualFiles.forEach((item, index) => {
            const slot = String(index + 1);
            const card = el("div", "iamccs-pr-ai-image");
            const thumb = el("img", "iamccs-pr-ai-thumb");
            thumb.src = item.dataUrl || imageViewURL(item.path);
            const meta = el("div", "iamccs-pr-ai-image-meta");
            meta.appendChild(el("div", "iamccs-pr-ai-image-name", `Picture ${slot} · ${item.file.name}`));
            const role = el("select");
            ["ignore", "opening", "closing", "identity", "composition", "style", "reference"].forEach((value) => {
                const option = document.createElement("option"); option.value = value; option.textContent = ({
                    ignore:"IGNORE", opening:"OPENING FRAME", closing:"CLOSING FRAME", identity:"IDENTITY",
                    composition:"COMPOSITION", style:"STYLE", reference:"GENERAL REFERENCE",
                })[value]; role.appendChild(option);
            });
            role.value = project.task_mode === "v2va_face_swap_lora" ? (index === 0 ? "identity" : "composition")
                : project.task_mode === THREE_D_MODE ? (isFaceMotion(project.three_d_method) ? "identity" : String(roles[slot] || (index === 0 ? "identity" : "composition")))
                : project.task_mode === "graytracking_reference" ? String(roles[slot] || (index === 0 ? "identity" : index === 1 ? "composition" : "reference"))
                : String(roles[slot] || ((project.omni_preset || project.task_mode === "reference_image") ? "reference" : index === 0 ? "opening" : index === 1 ? "closing" : "reference"));
            role.disabled = project.task_mode === "v2va_face_swap_lora" || (project.task_mode===THREE_D_MODE&&isFaceMotion(project.three_d_method));
            role.onchange = () => { visualRolesForTarget()[slot] = role.value; commit(); };
            meta.appendChild(role);
            const remove = button("×", "iamccs-pr-ai-remove");
            remove.title = `Remove Picture ${slot}`;
            remove.onclick = () => {
                const previousRoles = aiVisualFiles.map((_entry, oldIndex) => String(roles[String(oldIndex + 1)] || (oldIndex === 0 ? "opening" : oldIndex === 1 ? "closing" : "reference")));
                aiVisualFiles.splice(index, 1);
                project.visual_story_plan = {};
                const nextRoles = {};
                previousRoles.filter((_value, oldIndex) => oldIndex !== index).forEach((value, nextIndex) => { nextRoles[String(nextIndex + 1)] = value; });
                project.ai_visual_roles[project.injection_target || "global"] = nextRoles;
                renderAIImages(); commit();
                aiStatus.textContent = `${aiVisualFiles.length} persistent workflow image reference(s) ready.`;
            };
            card.append(thumb, meta, remove);
            aiImages.appendChild(card);
        });
        if (aiVisualFiles.length < (project.omni_preset ? 9 : 4)) {
            const add = button("+", "iamccs-pr-ai-add");
            add.type = "button";
            add.title = "Add another reference image; existing images stay in their slots";
            add.setAttribute("aria-label", "Add another reference image");
            add.onclick = () => aiImageInput.click();
            aiImages.appendChild(add);
        }
        addAIImagesBtn.textContent = `ADD AI REFERENCE IMAGES · ${aiVisualFiles.length}/${project.omni_preset ? 9 : 4}`;
        addAIImagesBtn.disabled = aiVisualFiles.length >= (project.omni_preset ? 9 : 4);
    };
    const buildAIImagePayload = async () => {
        const roles = visualRolesForTarget();
        const files = project.task_mode === "ref2va_vfx_edit" ? [] : project.task_mode === "v2va_face_swap_lora" ? aiVisualFiles.slice(0, project.swapchar_variant === "environment" ? 2 : 1) : aiVisualFiles;
        return Promise.all(files.map(async (item, index) => ({
            slot: index + 1,
            name: item.file.name,
            role: project.task_mode === "v2va_face_swap_lora" ? (index === 0 ? "identity" : "composition") : project.task_mode === "3dref2va" ? (isFaceMotion(project.three_d_method) ? "identity" : String(roles[String(index + 1)] || (index === 0 ? "identity" : "composition"))) : project.task_mode === "graytracking_reference" ? String(roles[String(index + 1)] || (index === 0 ? "identity" : index === 1 ? "composition" : "reference")) : project.task_mode === "reference_image" ? "reference" : String(roles[String(index + 1)] || (project.omni_preset ? "reference" : index === 0 ? "opening" : index === 1 ? "closing" : "reference")),
            mime_type: item.file.type || "image/png",
            data: await ensureImageData(item),
            path: item.path || "",
        }))).then((items) => items.filter((item) => item.role !== "ignore"));
    };
    let aiModelsRevision = 0;
    const loadAIModels = async ({ quiet = false } = {}) => {
        if (!["qwen_native", "lm_studio"].includes(aiProvider.value)) return [];
        const revision = ++aiModelsRevision;
        const providerName = aiProvider.value === "lm_studio" ? "LM Studio" : "Qwen CLIP";
        refreshModelsBtn.disabled = true;
        connectLocalBtn.disabled = true;
        connectLocalBtn.textContent = "CONNECTING…";
        if (!quiet) aiStatus.textContent = `Reading ${providerName} models…`;
        try {
            const endpoint = aiProvider.value === "lm_studio" ? "lmstudio" : "qwen";
            const response = await api.fetchApi(`/iamccs/prompter/${endpoint}/models?base_url=${encodeURIComponent(aiBaseUrl.value.trim() || aiDefaults[aiProvider.value].baseUrl)}`);
            const data = await response.json();
            if (revision !== aiModelsRevision) return [];
            if (!response.ok || !data?.ok) throw new Error(data?.error || `HTTP ${response.status}`);
            const names = [...new Set((data.models || []).map((item) => String(item.name || "").trim()).filter(Boolean))];
            const previousModel = aiModel.value.trim();
            const previousVision = aiVisionModel.value;
            aiModelPicker.replaceChildren(...names.map((name) => new Option(name === "__workflow__" ? "Follow H3 Settings PRO (Qwen)" : name, name)));
            aiVisionList.replaceChildren(new Option("Choose vision model · blank uses writer", ""), ...names.map((name) => new Option(name === "__workflow__" ? "Follow H3 Settings PRO (Qwen)" : name, name)));
            if (previousVision && !names.includes(previousVision))
                aiVisionList.appendChild(new Option(`${previousVision} (saved; unavailable)`, previousVision));
            aiVisionList.value = previousVision;
            if (previousModel && !names.includes(previousModel))
                aiModelPicker.appendChild(new Option(`${previousModel} (saved; unavailable)`, previousModel));
            const selectedModel = previousModel || (names[0] || "");
            aiModelPicker.value = selectedModel;
            aiModel.value = selectedModel;
            persistAI();
            aiStatus.className = "iamccs-pr-ai-status ok";
            aiStatus.textContent = names.length ? `${names.length} ${providerName} model(s) available. Selected: ${aiModel.value}.` : `${providerName} is reachable but exposes no models.`;
            connectLocalBtn.textContent = `${providerName.toUpperCase()} CONNECTED`;
            connectLocalBtn.style.borderColor = "#5F9C79";
            connectLocalBtn.style.background = "#17352D";
            aiProviderChip.textContent = `${providerName.toUpperCase()} · READY`;
            return names;
        } catch (error) {
            if (revision !== aiModelsRevision) return [];
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = `${providerName} unavailable: ${error?.message || error}`;
            connectLocalBtn.textContent = `${providerName.toUpperCase()} ERROR · RETRY`;
            connectLocalBtn.style.borderColor = "#B76464";
            connectLocalBtn.style.background = "#3B2020";
            aiProviderChip.textContent = `${providerName.toUpperCase()} · ERROR`;
            return [];
        } finally {
            if (revision === aiModelsRevision) {
                refreshModelsBtn.disabled = false;
                connectLocalBtn.disabled = false;
            }
        }
    };
    aiModelPicker.onchange = () => {
        aiModel.value = aiModelPicker.value;
        persistAI();
        aiStatus.className = "iamccs-pr-ai-status ok";
        aiStatus.textContent = `${aiProvider.value === "lm_studio" ? "LM Studio" : "Qwen CLIP"} model selected: ${aiModel.value}.`;
    };
    aiVisionList.onchange = () => {
        aiVisionModel.value = aiVisionList.value;
        persistAI();
        aiStatus.textContent = aiVisionModel.value ? `Vision: ${aiVisionModel.value} → prompt writer: ${aiModel.value}.` : "The prompt writer will also read images.";
    };
    aiProvider.onchange = async () => {
        ++aiModelsRevision;
        const selected = aiDefaults[aiProvider.value] || {};
        aiBaseUrl.value = selected.baseUrl || "";
        aiModel.value = selected.model || "";
        aiVisionModel.value = "";
        aiApiKey.value = "";
        persistAI();
        renderAIProviderChrome();
        if (["qwen_native", "lm_studio"].includes(aiProvider.value)) await loadAIModels();
    };
    [aiBaseUrl, aiModel, aiVisionModel, aiTemperature].forEach((control) => control.addEventListener("change", persistAI));
    refreshModelsBtn.onclick = () => loadAIModels();
    connectLocalBtn.onclick = () => loadAIModels();
    addAIImagesBtn.onclick = () => aiImageInput.click();
    aiImageInput.onchange = async () => {
        const selected = Array.from(aiImageInput.files || []).filter((file) => /^image\//.test(file.type));
        const existing = new Set(aiVisualFiles.map((item) => `${item.file.name}:${item.file.size}:${item.file.lastModified}`));
        const files = selected.filter((file) => !existing.has(`${file.name}:${file.size}:${file.lastModified}`)).slice(0, Math.max(0, (project.omni_preset ? 9 : 4) - aiVisualFiles.length));
        aiStatus.className = "iamccs-pr-ai-status";
        aiStatus.textContent = files.length ? "Uploading visual references to ComfyUI input…" : "No new image added (reference capacity reached or duplicate selection).";
        try {
            for (const file of files) aiVisualFiles.push({ file, dataUrl: await readFileDataUrl(file), path: await uploadVisualFile(file) });
            if (files.length) project.visual_story_plan = {};
            renderAIImages();
            commit();
            aiStatus.className = "iamccs-pr-ai-status ok";
            aiStatus.textContent = `${aiVisualFiles.length} image reference(s) saved in ComfyUI input, readable by AI and ready for Shotboard injection.`;
        } catch (error) {
            renderAIImages(); commit();
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = error?.message || "Image upload failed";
        } finally {
            aiImageInput.value = "";
        }
    };

    visualRelationship.addEventListener("input", () => { project.visual_story_relationship = visualRelationship.value; commit(); });
    buildVisualStoryBtn.onclick = async () => {
        if (!aiVisualFiles.length) { aiStatus.className = "iamccs-pr-ai-status error"; aiStatus.textContent = "Add at least one image first."; return; }
        if (!visualRelationship.value.trim()) { visualRelationship.focus(); aiStatus.className = "iamccs-pr-ai-status error"; aiStatus.textContent = "Describe how the action must unfold across the ordered pictures."; return; }
        if (!aiModel.value.trim()) { aiModel.focus(); aiStatus.className = "iamccs-pr-ai-status error"; aiStatus.textContent = "Select an AI vision model first."; return; }
        if (node._iamccsPromptAiBusy) return;
        if (isLongTake(project)) {
            aiStatus.textContent = "Use REQUEST for a long take. Describe the opening scene and, for Evolving, give each change a time.";
            return;
        }
        const originalProject = project;
        const originalMode = currentModeKey();
        const originalRelationship = visualRelationship.value;
        node._iamccsPromptAiBusy = true;
        try {
            buildVisualStoryBtn.disabled = true; persistAI();
            aiStatus.className = "iamccs-pr-ai-status"; aiStatus.textContent = "Reading images and building H3 global/local motion prompts…";
            const response = await fetchAI("/iamccs/prompter/visual-story", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ provider: aiProvider.value, base_url: aiBaseUrl.value.trim(), model: aiModel.value.trim(),
                    api_key: aiApiKey.value, native_clip: nativeClipConfig(), relationship: visualRelationship.value.trim(), task_mode: project.task_mode,
                    images: await buildAIImagePayload(), temperature: Number(aiTemperature.value || 0.3), timeout: 150 }),
            });
            const payload = await response.json();
            if (!response.ok || !payload?.ok) throw new Error(payload?.error || `HTTP ${response.status}`);
            const plan = payload.plan || {};
            if (project !== originalProject || currentModeKey() !== originalMode || visualRelationship.value !== originalRelationship)
                throw Error("Story direction or mode changed while the writer was working. Run the request again.");
            beginReview();
            snapshotProject("visual story rewrite");
            project.visual_story_plan = { ...plan, image_paths: aiVisualFiles.map((item) => item.path).filter(Boolean) };
            const globalKey = ({
                ref2va: "detailed_description",
                v2va_object_swap: "v2va_interval_edits",
                audio_driven: "audio_timed_performance",
                multi_shot_lipsync: "multishot_shot_plan",
            })[project.task_mode] || "scene";
            const globalText = String(plan.global_prompt || [plan.global_direction,
                plan.continuity_locks ? `Continuity locks: ${plan.continuity_locks}` : ""].filter(Boolean).join("\n")).trim();
            if (project.task_mode === "fl2va") {
                project.final_prompt_override_enabled = Boolean(globalText);
                project.final_prompt_override = globalText;
            } else if (globalText) project.sections[globalKey] = globalText;
            if (project.task_mode === "multi_shot_lipsync") {
                project.sections.multishot_global_direction = String(plan.global_direction || project.sections.multishot_global_direction || "");
                project.sections.multishot_continuity_locks = String(plan.continuity_locks || project.sections.multishot_continuity_locks || "");
            }
            project.local_prompts = (plan.shots || []).map((shot, index) => ({
                slot: Number(shot.slot || index + 1), enabled: true,
                prompt: [shot.local_prompt, shot.h3_transition_prompt ? `H3 transition: ${shot.h3_transition_prompt}` : ""].filter(Boolean).join("\n"),
                h3_transition_prompt: String(shot.h3_transition_prompt || ""), image_path: aiVisualFiles[index]?.path || "",
            }));
            aiApiKey.value = ""; commit(); renderSections(); renderPreview();
            aiStatus.className = "iamccs-pr-ai-status ok";
            inspector.select("prompt");
            workspace?.showReview();
            aiStatus.textContent = `H3 global prompt + ${project.local_prompts.length} ordered local shot(s) · recommended mode ${String(plan.recommended_mode || "auto").toUpperCase()}.`;
        } catch (error) {
            aiStatus.className = "iamccs-pr-ai-status error"; aiStatus.textContent = error?.message || "Visual story planning failed";
        } finally { buildVisualStoryBtn.disabled = false; node._iamccsPromptAiBusy = false; aiApiKey.value = ""; }
    };

    const shotboardDuration = () => {
        const board = shotboardsForPrompter(node)[0];
        try {
            const timeline = JSON.parse(String(widget(board, "timeline_data")?.value || "{}"));
            return Number(timeline.duration_seconds || widget(board, "duration_seconds")?.value || 0);
        } catch { return 0; }
    };
    const renderFinalLocals = () => {
        finalLocalCards.replaceChildren();
        const evolving = isLongTake(project) && project.extended_conditioning_policy === "evolving";
        if (project.task_mode===THREE_D_MODE || (isLongTake(project) && !evolving)) return;
        const rows = [];
        if (evolving && localPreview.value.trim()) {
            const duration = shotboardDuration();
            try {
                const beats = parseEvolvingTimeline(localPreview.value);
                const target = duration > 0 ? evolvingInjectionDuration(beats, duration) : null;
                if (target > duration) {
                    finalLocalCards.append(el("div", "iamccs-pr-inject-status",
                        `INJECT extends Shotboard and H3 Settings PRO from ${duration}s to ${target}s.`));
                }
                beats.forEach((beat, index) => {
                    const end = beat.end_seconds ?? target;
                    rows.push([`Local ${index + 1} · ${beat.start_seconds}s–${end === null ? "end" : end + "s"}`, beat.action, null]);
                });
            } catch (error) {
                finalLocalCards.append(el("div", "iamccs-pr-inject-status error", error.message));
            }
        } else if (!evolving) {
            [...(project.local_prompts || [])].sort((a,b) => Number(a.slot)-Number(b.slot))
                .filter(row => row.enabled !== false && row.prompt?.trim())
                .forEach(row => rows.push([`Local ${row.slot}`, row.prompt, row]));
        }
        timelineEditor.hidden = !evolving && (project.task_mode !== "fl2va" || rows.length > 0);
        if (!evolving || !rows.length) timelineEditor.open = true;
        else if (!timelineEditor.dataset.hasTimedRows) timelineEditor.open = false;
        timelineEditor.dataset.hasTimedRows = evolving && rows.length ? "yes" : "";
        localFinalKicker.textContent = evolving ? "Timed local prompts" : "Local prompts";
        for (const [label, prompt, row] of rows) {
            const card = el("label", "iamccs-pr-section");
            card.style.cssText = "display:grid;gap:6px;padding:10px;margin:0";
            card.append(el("strong", "", label));
            const field = el("textarea", "iamccs-pr-preview");
            field.value = prompt;
            field.style.cssText = "height:125px;min-height:85px;width:100%;resize:vertical";
            field.readOnly = !row;
            if (row) field.oninput = () => { row.prompt = field.value; refreshFinalStatus(); commit(); };
            card.append(field);
            finalLocalCards.append(card);
        }
    };
    const refreshFinalStatus = () => {
        const globalPrompt = String(preview.value || "");
        const localPrompt = String(localPreview.value || "");
        const total = globalPrompt.length + (localPrompt || (isLongTake(project) ? ""
            : (project.local_prompts || []).filter(row => row.enabled !== false).map(row => row.prompt).join("\n"))).length;
        const budget = Number(widget(node, "character_budget")?.value || 6800);
        charPill.textContent = `${total} / ${budget} chars`;
        charPill.className = `iamccs-pr-pill ${total > 7000 ? "warn" : "ok"}`;
        const manual = project.final_prompt_override_enabled || project.final_local_prompt_override_enabled;
        manualPill.textContent = manual ? "MANUAL FINAL" : "GENERATED";
        manualPill.className = `iamccs-pr-pill ${manual ? "warn" : "ok"}`;
    };

    preview.oninput = () => {
        project.final_prompt_override_enabled = true;
        project.final_prompt_override = preview.value;
        refreshFinalStatus();
        commit();
    };
    localPreview.oninput = () => {
        project.final_local_prompt_override_enabled = true;
        project.final_local_prompt_override = localPreview.value;
        if (project.extended_conditioning_policy === "evolving" && isLongTake(project)) {
            project.evolving_timeline = localPreview.value;
            if (project.task_mode === "fl2va") project.sections.action = localPreview.value;
            project.sections.shot_list = localPreview.value;
        }
        renderFinalLocals();
        refreshFinalStatus();
        commit();
    };

    const renderPreview = () => {
        const isFl2va = canonicalMode(project.task_mode) === "fl2va";
        finalKicker.textContent = isFl2va ? "Final GLOBAL prompt · editable queue truth" : "Final prompt · editable queue truth";
        const showLocals = project.task_mode !== THREE_D_MODE && project.extended_conditioning_policy !== "continuous"
            && (isFl2va || isLongTake(project) || project.local_prompts?.some(row => row.enabled !== false && row.prompt?.trim()));
        localFinalWrap.style.display = showLocals ? "flex" : "none";
        preview.value = effectiveGlobalPrompt(project);
        localPreview.value = effectiveLocalPrompt(project);
        renderFinalLocals();
        showReviewState();
        refreshFinalStatus();
        const fields = (project.task_mode === "3dref2va" ? threeDFields(project) : MODE_META[project.task_mode].sections);
        const filled = fields.filter(([key]) => String(project.sections?.[key] || "").trim()).length;
        completePill.textContent = `${filled}/${fields.length} sections`;
        completePill.className = `iamccs-pr-pill ${filled === fields.length ? "ok" : "warn"}`;
        assistantBanner.classList.toggle("show", project.writing_mode === "assistant_fill");
        inspector?.refresh?.();
    };

    const renderCameraBuilder = () => {
        const card = el("section", "iamccs-pr-section");
        const head = el("div", "iamccs-pr-section-head");
        head.append(el("div", "iamccs-pr-section-title", "CAMERA BUILDER · one physical camera authority"));
        const body = el("div"); body.style.cssText = "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;padding:9px;background:#eef0ed";
        const fields = [
            ["Framing", ["medium shot", "close-up", "wide shot", "medium-wide", "extreme close-up"]],
            ["Angle", ["eye level", "low angle", "high angle", "shoulder height", "waist height"]],
            ["Movement", ["locked-off", "slow dolly-in", "slow dolly-out", "lateral track", "gentle arc", "handheld follow"]],
            ["Speed", ["restrained", "very slow", "steady", "deliberate", "urgent"]],
            ["Target", ["active speaker", "Subject 1", "Subject 2", "hands / prop", "environment reveal"]],
            ["End framing", ["hold composition", "settle in close-up", "settle in medium shot", "reveal the environment", "finish on reaction"]],
        ];
        const controls = fields.map(([label, values]) => {
            const wrap = el("label"); wrap.style.cssText = "display:grid;gap:3px;color:#59616a;font-size:8px;font-weight:800"; wrap.append(document.createTextNode(label));
            const select = el("select"); select.style.cssText = "min-width:0;height:28px;border:1px solid #b9b8b1;border-radius:4px;background:#fff;color:#20242a;font-size:9px";
            values.forEach((value) => select.appendChild(new Option(value, value))); wrap.appendChild(select); body.appendChild(wrap); return select;
        });
        const apply = button("APPLY TO CAMERA BOX"); apply.style.cssText = "grid-column:1/-1";
        apply.onclick = () => {
            snapshotProject("camera builder apply");
            const [framing, angle, movement, speed, target, ending] = controls.map((control) => control.value);
            const sentence = `Begin in a ${framing} at ${angle}, then use one ${speed} ${movement} keeping ${target} readable; ${ending}. Maintain this single motivated camera path and continuous spatial logic.`;
            const key = ({ ref2va:"detailed_description", v2va_object_swap:"v2va_source_video_authority", audio_driven:"audio_camera_sync", multi_shot_lipsync:"multishot_shot_plan" })[project.task_mode] || "camera";
            project.sections[key] = sentence;
            renderSections(); commit();
        };
        body.appendChild(apply); card.append(head, body, el("div", "iamccs-pr-tip", "This tool writes one editable sentence into the visible camera-related box. APPLY replaces only that box; Shotboard and Queue are untouched.")); return card;
    };

    const editGraphNodes = () => {
        const found=[]; const seen=new Set();
        const walk=graph=>{if(!graph||seen.has(graph))return;seen.add(graph);for(const candidate of graph.nodes||graph._nodes||[]){found.push(candidate);walk(candidate.subgraph);}};
        walk(app.graph);return found;
    };
    const nativeClipConfig = () => {
        const settings = editGraphNodes().find(n => nodeType(n) === "IAMCCS_ShotboardH3SettingsPro");
        return {profile: String(widget(settings, "h3_clipproj_profile")?.value || "4b_v3.1")};
    };
    const editMediaConfig = () => {
        const graphNodes=editGraphNodes();
        const settings=graphNodes.find(n=>nodeType(n)==="IAMCCS_ShotboardH3SettingsPro");
        const vfx=graphNodes.find(n=>nodeType(n)==="IAMCCS_H3VFXInput");
        const loader=graphNodes.find(n=>["VHS_LoadVideoPath","VHS_LoadVideo"].includes(nodeType(n)));
        const backend=project.task_mode==="ref2va_vfx_edit"
            ? {path:String(widget(vfx,"video_path")?.value||""),start_seconds:Number(widget(vfx,"start_seconds")?.value||0),duration_seconds:Number(widget(vfx,"duration_seconds")?.value||widget(settings,"duration_seconds")?.value||0)}
            : {path:String(widget(loader,"video")?.value||""),start_seconds:Number(widget(settings,"v2v_source_offset_seconds")?.value||0),duration_seconds:Number(widget(settings,"duration_seconds")?.value||0),skip_first_frames:Number(widget(loader,"skip_first_frames")?.value||0),force_rate:Number(widget(loader,"force_rate")?.value||0)};
        const policy=String(widget(settings,"h3_edit_video_source")?.value||project.edit_video_source||"auto");
        project.edit_video_source=policy;project.edit_backend_video=backend;
        const imageNodes=graphNodes.filter(n=>nodeType(n)==="VHS_LoadImagePath");
        const backendImages=[imageNodes.find(n=>/PICTURE 1|Knight reference/i.test(n.title||"")),imageNodes.find(n=>/PICTURE 2|Environment/i.test(n.title||""))].map(n=>String(widget(n,"image")?.value||""));
        project.edit_backend_images=backendImages;
        const renderDuration=Number(widget(settings,"duration_seconds")?.value||0);
        const analyzedVideo=project.edit_video?{...project.edit_video,duration_seconds:Math.min(Number(project.edit_video.duration_seconds)||renderDuration||Infinity,renderDuration||Infinity)}:null;
        return {variant:project.swapchar_variant||"identity",video:analyzedVideo,backend_video:backend,video_source:policy,backend_images:backendImages};
    };
    const renderEditMedia = () => {
        const card=el("section","iamccs-pr-section");card.style.cssText="padding:12px;border:1px solid #8e6ab1";
        card.appendChild(el("strong","","SWAPCHAR / ENVIRONMENT / VIDEO VFX"));
        const variant=el("select");
        for(const [value,label] of [["identity","Swap · Picture 1 identity"],["environment","Swap · Picture 1 identity + Picture 2 environment"],["vfx","VFX Edit · source video + user direction"]]) variant.appendChild(new Option(label,value));
        variant.value=project.task_mode==="ref2va_vfx_edit"?"vfx":project.swapchar_variant||"identity";
        variant.onchange=()=>{project.swapchar_variant=variant.value;project.task_mode=variant.value==="vfx"?"ref2va_vfx_edit":"v2va_face_swap_lora";
            project.sections[variant.value==="vfx"?"vfx_prompt":"swap_prompt"] ||= variant.value==="vfx"?VFX_EDIT_PROMPT:SWAPCHAR_PROMPT;
            project.final_prompt_override_enabled=false;commit();renderControls();renderSections();renderPreview();};
        card.appendChild(variant);
        const policy=el("select");for(const [value,label] of [["auto","AUTO · Prompter first, backend fallback"],["prompter","PROMPTER · selected clip only"],["backend","BACKEND · backend clip only"]])policy.appendChild(new Option(label,value));
        policy.value=editMediaConfig().video_source;
        policy.onchange=()=>{project.edit_video_source=policy.value;const settings=editGraphNodes().find(n=>nodeType(n)==="IAMCCS_ShotboardH3SettingsPro");const field=widget(settings,"h3_edit_video_source");if(field){field.value=policy.value;field.callback?.(field.value);}commit();renderSections();};card.appendChild(policy);
        const input=el("input");input.type="file";input.accept="video/mp4,video/webm,video/quicktime,.mkv,.avi";input.hidden=true;
        const add=button("ADD VIDEO REFERENCE");add.onclick=()=>input.click();
        input.onchange=async()=>{try{const file=input.files?.[0];if(!file)return;const path=await uploadVisualFile(file);project.edit_video={path,name:file.name,start_seconds:0,duration_seconds:0};project.swapchar_ai_signature="";commit();renderSections();}catch(error){aiStatus.textContent=error.message;}};
        const remove=button("REMOVE PROMPTER VIDEO");remove.onclick=()=>{project.edit_video=null;project.swapchar_ai_signature="";commit();renderSections();};
        card.append(add,remove,input);
        const config=editMediaConfig();const active=config.video_source==="backend"?config.backend_video:config.video_source==="prompter"?config.video:(config.video||config.backend_video);
        card.appendChild(el("div","iamccs-pr-tip",`Active ${config.video_source.toUpperCase()} source: ${active?.path||"add a video in Prompter or backend"}. ${project.task_mode === "ref2va_vfx_edit" ? "The source clip supplies the aligned guide; image references are unused in this standard VFX mode." : "Picture 1 = identity; Picture 2 = environment."} Video frames are analysis evidence, not extra Picture references.`));
        if(project.edit_video){
            const trim=el("div");for(const [key,label] of [["start_seconds","Trim start (seconds)"],["duration_seconds","Trim duration (0 = remaining clip)"]]){const field=el("input");field.type="number";field.min="0";field.step="0.01";field.value=project.edit_video[key]||0;field.setAttribute("aria-label",label);field.onchange=()=>{project.edit_video[key]=Math.max(0,Number(field.value)||0);project.swapchar_ai_signature="";commit();};trim.appendChild(fieldLabel(label,field));}card.appendChild(trim);
        }
        if(active?.path){const video=el("video");video.controls=true;video.preload="metadata";video.src=`/iamccs/prompter/edit-video/view?path=${encodeURIComponent(active.path)}`;video.style.cssText="width:100%;max-height:210px;background:#05080d";card.appendChild(video);}
        const filmstrip=el("div");filmstrip.style.cssText="display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:3px";
        const inspect=button("READ 6 VIDEO FRAMES / FILMSTRIP");inspect.onclick=async()=>{inspect.disabled=true;try{const response=await api.fetchApi("/iamccs/prompter/edit-video/inspect",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(editMediaConfig())});const data=await response.json();if(!response.ok||!data.ok)throw Error(data.error||"Video read failed");filmstrip.replaceChildren();for(const item of data.images){const image=el("img");image.src=`data:${item.mime_type};base64,${item.data}`;image.title=item.name;image.style.width="100%";filmstrip.appendChild(image);}project.edit_video_info=data.video;commit();}catch(error){aiStatus.textContent=error.message;}finally{inspect.disabled=false;}};
        card.append(inspect,filmstrip,el("div","iamccs-pr-tip","REQUEST describes the desired edit. Vision reads sampled frames; the render receives the complete selected video. Choose the matching mode in Settings PRO before INJECT. VFX means visual effects; audio follows its separate output policy."));
        return card;
    };
    const renderOmniBindings = () => {
        const card = el("section", "iamccs-pr-section");
        card.dataset.workspace = "voices";
        card.appendChild(el("strong", "", "FASTH3 OMNI · SHOTS & VOICE REFERENCES"));
        card.appendChild(el("div", "iamccs-pr-tip", "Write your scene and shot timings in REQUEST. Add up to 9 images here. Upload voice clips below, or connect CineInfoH3 Audio inputs as fallback; Audio numbering includes video soundtracks first. Select FASTH3 OMNI in Settings PRO. Voice references guide timbre; locked dialogue waveforms use Custom Audio instead."));
        for (let i=0;i<3;i++) {
            const line=el("div");line.style.cssText="display:flex;gap:6px;align-items:center;padding:4px";
            const input=el("input");input.type="file";input.accept="audio/*,.wav,.flac,.mp3,.ogg";input.hidden=true;
            const addVoice=button(`VOICE ${i+1} · ADD AUDIO`);addVoice.onclick=()=>input.click();
            input.onchange=async()=>{try{const file=input.files?.[0];if(!file)return;const path=await uploadVisualFile(file);project.omni_audio_files ||= [];project.omni_audio_files[i]={path,name:file.name};commit();renderSections();}catch(error){aiStatus.textContent=error.message;}};
            const stored=project.omni_audio_files?.[i];
            const name=el("span","",stored?.name||"Backend reference fallback");
            const clear=button("CLEAR");clear.onclick=()=>{project.omni_audio_files[i]=null;commit();renderSections();};
            line.append(addVoice,input,name,clear);card.appendChild(line);
        }
        for (const row of project.omni_voice_bindings || []) {
            const line = el("div"); line.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;padding:6px";
            const enabled = el("input"); enabled.type = "checkbox"; enabled.checked = row.enabled !== false;
            enabled.onchange = () => {row.enabled=enabled.checked;commit();renderPreview();}; line.appendChild(fieldLabel("Use voice", enabled));
            for (const [key, label, max] of [["shot","Shot",999],["picture","Picture",9],["audio","Audio",6]]) {
                const input=el("input");input.type="number";input.min="1";input.max=String(max);input.value=row[key]||1;input.style.width="65px";
                input.onchange=()=>{row[key]=Math.max(1,Math.min(max,Number(input.value)||1));commit();renderPreview();};line.appendChild(fieldLabel(label,input));
            }
            const subject=el("input");subject.value=row.character||"";subject.placeholder="Character name / label";
            subject.onchange=()=>{row.character=subject.value.trim();commit();renderPreview();};line.appendChild(subject);
            const remove=button("REMOVE");remove.onclick=()=>{project.omni_voice_bindings=project.omni_voice_bindings.filter(x=>x!==row);commit();renderSections();renderPreview();};line.appendChild(remove);card.appendChild(line);
        }
        const add=button("ADD SHOT / CHARACTER / VOICE BINDING");add.onclick=()=>{project.omni_voice_bindings ||= [];project.omni_voice_bindings.push({enabled:true,shot:1,picture:1,audio:1,character:""});commit();renderSections();};card.appendChild(add);
        return card;
    };
    const graytrackingSettings = () => editGraphNodes().find(n => nodeType(n) === "IAMCCS_ShotboardH3SettingsPro");
    const standaloneGraytracker = () => editGraphNodes().find(n => nodeType(n) === "IAMCCS_GrayTracker");
    const graytrackingMarkers = () => {
        const current = widget(graytrackingSettings(), "h3_graytracking_markers");
        if (current) return Boolean(current.value);
        const nativeMode = widget(standaloneGraytracker(), "mode");
        return nativeMode ? nativeMode.value === "tracked_markers" : project.graytracking_markers !== false;
    };
    const setGraytrackingMarkers = enabled => {
        const settings = graytrackingSettings();
        project.graytracking_markers = Boolean(enabled);
        if (widget(settings, "h3_graytracking_markers")) {
            setWidget(settings, "h3_graytracking_markers", Boolean(enabled));
            settings?._iamccsSettingsProRefresh?.();
        } else {
            setWidget(standaloneGraytracker(), "mode", enabled ? "tracked_markers" : "gray_only");
        }
    };
    const graytrackingDirection = () => graytrackingMarkers()
        ? "GUIDE STATE: SAM foreground on neutral gray WITH moving tracking markers. Use marker displacement only as camera-motion evidence, and replace every marker and all gray with the requested environment."
        : "GUIDE STATE: SAM foreground on neutral gray WITHOUT markers. Use source actor motion and framing as temporal authority. Replace the gray with the requested environment. Do not claim that crosses, points or other tracking marks exist.";
    const renderGraytracking = () => {
        const panel = el("section", "iamccs-pr-section");
        panel.append(el("div", "iamccs-pr-section-title", "GRAYTRACKING REFERENCE · guide and generation route"));
        const engine = el("select"); engine.setAttribute("aria-label", "GrayTracking generation engine");
        engine.add(new Option("REF2VA · reference generation", "ref2va")); engine.add(new Option("CharSwap · LoRA", "charswap"));
        engine.value = project.graytracking_engine;
        engine.onchange = () => { project.graytracking_engine = engine.value; commit(); };
        panel.append(engine);
        const settings = graytrackingSettings();
        for (const [field, label, fallback] of [["enabled", "Prepare source with SAM (OFF for an already prepared guide)", false], ["markers", "GrayTracker markers (OFF = SAM + gray only)", true]]) {
            const input = el("input"); input.type = "checkbox"; input.setAttribute("aria-label", label);
            const current = widget(settings, "h3_graytracking_" + field);
            input.checked = field === "markers" ? graytrackingMarkers() : current ? Boolean(current.value) : fallback;
            input.disabled = field === "enabled" && !current;
            const wrap = el("label", "", label); wrap.prepend(input); panel.append(wrap);
            input.onchange = () => {
                if (field === "markers") setGraytrackingMarkers(input.checked);
                else { setWidget(settings, "h3_graytracking_" + field, input.checked); settings?._iamccsSettingsProRefresh?.(); }
                commit(); aiStatus.textContent = "Guide state updated. Rewrite REQUEST to update the prompt for this marker state; existing authored text is preserved.";
            };
        }
        panel.append(el("p", "", "Picture roles and REQUEST define the actual appearance and environment. Video 1 owns performance, timing, framing and camera. " +
            (settings ? "Marker style/depth and export controls are in Settings PRO → SAM / GRAYTRACKER; inspect the prepared guide before H3." :
                "Marker style/depth controls are on IAMCCS_GrayTracker. The marker switch updates that node directly. Queue its connected video-preview output and inspect the guide before H3.")));
        return panel;
    };
    const renderThreeD = () => {
        normalizeThreeD(project);
        const card=el("section","iamccs-pr-section");card.dataset.workspace="direction";card.style.cssText="padding:12px;border:1px solid #D7A74F";
        card.append(el("strong","","3DREF2VA · PLASMA / SPATIAL & PERFORMANCE"));
        const picker=el("select");picker.setAttribute("aria-label","3D guide method");picker.style.cssText="width:100%;margin:8px 0";
        for(const [label,keys] of [["Spatial 3D",["spatial_3d","blocks_primitives","clay","textured"]],["Facial 3D · GNM",["facial_3d_gnm","multi_face_gnm"]],["Hybrid · Experimental",["hybrid_3d_gnm"]]]){
            const group=el("optgroup");group.label=label;for(const m of keys)group.append(new Option(THREE_D_METHODS[m][0],m));picker.append(group);
        }
        picker.value=threeDMethod(project.three_d_method);
        picker.onchange=()=>{snapshotProject("3D method switch");switchThreeD(project,picker.value);project.injection_target="global";project.merge_policy="replace";commit();renderControls();renderSections();renderPreview();};
        card.append(picker,el("p","iamccs-pr-tip",THREE_D_METHODS[picker.value][1]));
        const count=FACE_COUNTS[picker.value];
        if(count){
            card.append(el("p","iamccs-pr-tip",count===1?"GNM studio / one face / Face Motion adapter 512p. Picture 1 is identity.":"GNM per_person / two independent identities / Face Motion adapter 384p. Blue track → Picture 1; red track → Picture 2. Verify ordering in the actual guide."));
            card.append(el("p","iamccs-pr-tip","Load the corresponding Face Motion LoRA in the existing R49 model route. The editor does not enable adapters automatically. Lip/complex expression transfer is approximate."));
            const dialogue=el("textarea","iamccs-pr-text");dialogue.value=project.three_d_dialogue||"";dialogue.placeholder="Verified exact dialogue, one utterance per line (leave empty if unknown)";dialogue.style.minHeight="56px";dialogue.oninput=()=>{project.three_d_dialogue=dialogue.value;commit()};card.append(fieldLabel("Verified dialogue",dialogue));
        }
        const source=el("select");source.setAttribute("aria-label","3D video guide source");
        for(const [v,l] of [["auto","AUTO · uploaded guide or connected backend"],["prompter","PROMPTER · uploaded guide"],["backend","BACKEND · connected Video 1"]])source.append(new Option(l,v));
        source.value=project.edit_video_source||"auto";
        source.onchange=()=>{project.edit_video_source=source.value;commit();renderSections();};
        card.append(source);
        const input=el("input");input.type="file";input.accept="video/mp4,video/webm,video/quicktime,.mkv,.avi";input.hidden=true;
        const add=button("ADD 3D / GNM GUIDE"), remove=button("REMOVE UPLOADED GUIDE");add.onclick=()=>input.click();
        input.onchange=async()=>{const file=input.files?.[0];if(!file)return;try{const path=await uploadVisualFile(file);project.edit_video={path,name:file.name,start_seconds:0,duration_seconds:0};project.edit_video_source="prompter";commit();renderSections()}catch(error){aiStatus.textContent=error.message;}};
        remove.onclick=()=>{project.edit_video=null;project.edit_video_source="backend";commit();renderSections();};card.append(add,remove,input);
        card.append(el("p","iamccs-pr-tip",project.edit_video?.path ? "Uploaded Video 1: "+project.edit_video.path : "Use the connected CineInfo Video 1 input when no guide is uploaded."));
        if(project.edit_video?.path){
            for(const [key,label] of [["start_seconds","Trim start (seconds)"],["duration_seconds","Trim duration (0 = remaining / take duration)"]]){const field=el("input");field.type="number";field.min="0";field.step="0.01";field.value=project.edit_video[key]||0;field.onchange=()=>{project.edit_video[key]=Math.max(0,Number(field.value)||0);commit()};card.append(fieldLabel(label,field));}
            const video=el("video");video.controls=true;video.preload="metadata";video.src="/iamccs/prompter/edit-video/view?path="+encodeURIComponent(project.edit_video.path);video.style.cssText="width:100%;max-height:210px";card.append(video);
        }
        const audio=el("input");audio.type="checkbox";audio.checked=!!project.three_d_use_guide_audio;audio.onchange=()=>{project.three_d_use_guide_audio=audio.checked;commit()};const al=el("label",""," Use audio from uploaded guide (otherwise guide video is visual only)");al.prepend(audio);card.append(al);
        card.append(el("p","iamccs-pr-tip","Settings PRO: choose native REF2VA. The guide owns motion/camera; Pictures own declared appearance. Inject writes GLOBAL only. No sampler, resolution, checkpoint or LoRA changes. For separate body/face video streams, use staged passes; Hybrid is experimental."));
        return card;
    };
    const renderSections = () => {
        center.replaceChildren();
        activePromptArea = null;
        activePromptKey = null;
        center.appendChild(tagDeck);
        if (project.task_mode === THREE_D_MODE) center.appendChild(renderThreeD());
        if (project.task_mode === "graytracking_reference") center.appendChild(renderGraytracking());
        if (isEditMode(project.task_mode)) center.appendChild(renderEditMedia());
        if (project.omni_preset && project.task_mode === "ref2va") center.appendChild(renderOmniBindings());
        if (project.multitracks_preset) {
            const panel = el("section", "iamccs-pr-section"); panel.dataset.workspace = "direction";
            panel.appendChild(el("strong", "", "MULTITRACKS · AUDIOBOARD TRACK 1 / 2 / 3"));
            const quick = el("div", "iamccs-pr-row");
            for (const [mode,label] of [["t2va","FL2VA · TEXT ONLY"],["fl2va","FL2VA · FIRST / LAST"],["ref2va","REF2VA · PICTURES + 3 AUDIO REFS"]]) {
                const b = button(label,"iamccs-pr-small"); b.classList.toggle("active",project.task_mode === mode);
                b.onclick = () => { project.task_mode = mode; project.omni_preset = false; project.final_prompt_override_enabled = false; commit(); renderControls(); renderSections(); renderPreview(); };
                quick.appendChild(b);
            }
            panel.appendChild(quick);
            panel.appendChild(el("p","", "Describe each track in REQUEST: who follows Track 1 footsteps, who follows Track 2 rhythm, and which track supplies the score. Picture numbers refer only to attached images. FL2VA uses one locked master; Ref2VA maps Tracks 1/2/3 to Audio 1/2/3. Match the generation mode in Settings PRO; these quick choices select prompting grammar."));
            const lip = el("input"); lip.type="checkbox"; lip.checked=Boolean(project.multitracks_lipsync);
            const label = el("label",""," Voice track needs lip sync "); label.prepend(lip); panel.appendChild(label);
            const transcript=el("textarea"); transcript.value=project.multitracks_transcript || ""; transcript.placeholder="Exact spoken words and language. Identify the speaking character and voice track in REQUEST."; transcript.style.minHeight="70px";
            lip.onchange=()=>{project.multitracks_lipsync=lip.checked;commit();};
            transcript.oninput=()=>{project.multitracks_transcript=transcript.value;commit();};
            panel.appendChild(transcript); center.appendChild(panel);
        }
        const imageMode = project.task_mode === "reference_image";
        const swapChar = isEditMode(project.task_mode);
        {
            const key = currentModeKey();
            const helper = createModeHelper(key === "omni" || key === "multitracks" ? project.task_mode : key,
                { select:makeModePicker(), settings:generationModeName(key) });
            const linkedMode = el("div", "iamccs-pr-mode-note");
            const refreshLinkedMode = () => {
                const active = String(widget(shotboardsForPrompter(node)[0], "task_mode")?.value || "");
                linkedMode.textContent = active ? "Connected Shotboard: " + (generationModeName(active) || active)
                    : "Connect a Shotboard through CineLinX to check the active generation mode.";
            };
            helper.append(linkedMode);
            refreshLinkedMode();
            helper.open = quickStartOpen;
            helper.ontoggle = () => { quickStartOpen = helper.open; if (helper.open) refreshLinkedMode(); };
            center.appendChild(helper);
        }
        const requestCard = el("section", "iamccs-pr-section");
        requestCard.dataset.workspace = "direction";
        requestCard.style.cssText = "border:2px solid #a077cf;background:#271c3c;padding:12px";
        const requestHead = el("div", "iamccs-pr-section-head");
        requestHead.style.cssText="height:auto;min-height:38px;flex-wrap:wrap;padding:6px 10px";
        const extendedEvolving = isLongTake(project) && project.extended_conditioning_policy === "evolving";
        const extendedContinuous = isLongTake(project) && project.extended_conditioning_policy === "continuous";
        const requestAI = button(extendedEvolving ? "✦ REQUEST → GLOBAL + TIMED LOCALS" : extendedContinuous ? "✦ REQUEST → CONTINUOUS GLOBAL" : "✦ REQUEST → GLOBAL", "iamccs-pr-field-ai");
        const requestStory = button("✦ REQUEST → GLOBAL + LOCALS", "iamccs-pr-field-ai");
        requestStory.style.display = project.task_mode===THREE_D_MODE || imageMode || swapChar || extendedEvolving || extendedContinuous ? "none" : "";
        if (swapChar) requestAI.textContent = project.task_mode === "ref2va_vfx_edit" ? "✦ REQUEST → VFX EDIT PROMPT" : "✦ REQUEST → SWAPCHAR PROMPT";
        requestStory.onclick = async () => {
            if (!project.request.trim()) { aiStatus.textContent = "Write the global idea and numbered local prompt directions first."; return; }
            if (node._iamccsPromptAiBusy) return;
            const originalProject = project, originalRequest = project.request, originalMode = currentModeKey();
            node._iamccsPromptAiBusy = true;
            const finish = beginAiBusy(requestStory);
            try {
                persistAI();
                aiStatus.textContent = "Developing global direction and numbered local prompts…";
                const response = await fetchAI("/iamccs/prompter/visual-story", {
                    method: "POST", headers: {"Content-Type":"application/json"},
                    body: JSON.stringify({provider:aiProvider.value,base_url:aiBaseUrl.value.trim(),model:aiModel.value.trim(),
                        api_key:aiApiKey.value,native_clip:nativeClipConfig(),relationship:project.request,task_mode:project.task_mode,images:[],
                        temperature:Number(aiTemperature.value || 0.3),timeout:150}),
                });
                const data = await response.json();
                if (!response.ok || !data.ok) throw Error(data.error || `HTTP ${response.status}`);
                if (project !== originalProject || project.request !== originalRequest || currentModeKey() !== originalMode)
                    throw Error("REQUEST or mode changed while the writer was working. Run the request again.");
                beginReview();
                snapshotProject("request global and locals");
                project.sections = {};
                project.final_prompt_override_enabled = false;
                project.final_prompt_override = "";
                project.final_local_prompt_override_enabled = false;
                project.final_local_prompt_override = "";
                const globalKey = ({ref2va:"detailed_description",v2va_object_swap:"v2va_interval_edits",audio_driven:"audio_timed_performance",multi_shot_lipsync:"multishot_shot_plan"})[project.task_mode] || "scene";
                if (project.task_mode === "fl2va") {
                    project.final_prompt_override_enabled = true;
                    project.final_prompt_override = String(data.plan.global_prompt || "");
                } else {
                    project.sections[globalKey] = data.plan.global_prompt;
                }
                project.local_prompts = data.plan.shots.map(shot => ({slot:shot.slot, enabled:true,
                    prompt:[shot.local_prompt,shot.h3_transition_prompt].filter(Boolean).join("\n")}));
                project.injection_target = "global";
                aiApiKey.value = ""; commit(); renderSections(); renderPreview();
                inspector.select("prompt");
                workspace?.showReview();
                aiStatus.className = "iamccs-pr-ai-status ok";
                aiStatus.textContent = `Global + ${project.local_prompts.length} local prompts ready. Review, then INJECT → SHOTBOARD.`;
            } catch (error) { aiStatus.className = "iamccs-pr-ai-status error"; aiStatus.textContent = error.message; }
            finally { node._iamccsPromptAiBusy = false; aiApiKey.value = ""; finish(); }
        };
        const requestActions = el("div", "iamccs-pr-request-actions");
        requestActions.style.cssText = "display:flex;flex-wrap:wrap;justify-content:flex-start;align-items:stretch;gap:6px;width:100%;min-width:0;max-width:100%;height:auto;margin-left:0;flex:1 1 100%";
        requestActions.append(requestAI, requestStory);
        for (const action of [requestAI, requestStory]) {
            action.style.setProperty("max-width", "100%", "important");
            action.style.setProperty("white-space", "normal", "important");
            action.style.setProperty("height", "auto", "important");
            action.style.setProperty("max-height", "none", "important");
            action.style.setProperty("line-height", "1.4", "important");
            action.style.setProperty("padding", "6px 8px", "important");
            action.style.setProperty("flex", "0 1 auto", "important");
        }
        if (imageMode) {
            const preset = el("select");
            preset.style.cssText = "flex:1 1 200px;min-width:0;max-width:100%;width:100%;height:auto;min-height:30px;font-size:11px";
            preset.append(new Option("Single image", "single_image"), new Option("Reference sheet · all subjects + props", "reference_sheet"));
            preset.value = project.image_preset || "single_image";
            preset.onchange = () => { project.image_preset = preset.value; commit(); };
            requestActions.appendChild(preset);
            requestAI.textContent = "✦ REQUEST → H3 IMAGE PROMPT";
        }
        requestHead.append(el("div","iamccs-pr-section-title","REQUEST · describe what you want"), requestActions);
        const requestBox = el("textarea", "iamccs-pr-text"); requestBox.value = normalizeActingTags(project.request);
        if (swapChar) requestBox.title = project.task_mode === "ref2va_vfx_edit" ? "Describe the visual effect, its location and motion. Vision reads the selected source video." : "Optional edits to the swap contract. Blank REQUEST uses this same structure and the actual identity in Picture 1.";
        requestBox.placeholder = project.task_mode === "ref2va_vfx_edit" ? "Example: animate drifting fog between the trees behind the character while retaining the performance and camera." : extendedEvolving
            ? "Describe the opening image or scene, then the first action and each timed change. Example: close-up of a woman by a window. From 0 to 3 seconds she looks past the lens. At 3 seconds she stiffens. At 7 seconds she pulls back."
            : extendedContinuous
                ? "Describe the single action that must continue uninterrupted for the complete take. Do not divide it into times or phases."
                : "Describe the global scene, then: Prompt 1: I want… Prompt 2: then… Prompt 3: finally… Choose GLOBAL + LOCALS to develop all numbered prompts and inject them together.";
        requestBox.oninput = () => { project.request = requestBox.value; commit(); };
        if (imageMode) requestBox.placeholder = "Optional: describe one image or a reference sheet. Leave this empty to let the Vision model build the selected preset from the uploaded references while preserving their visual style.";
        requestBox.onfocus = () => { activePromptArea = requestBox; activePromptKey = "request"; };
        requestAI.onclick = () => {
            project.request = requestBox.value;
            return runAIRewrite({
            directTargetKeys: requestTargetKeys(project),
            triggerButton:requestAI,
            narrativeRequest:requestBox.value,
            });
        };
        const supportsActing = ["t2va", "i2va", "fl2va", "ref2va", "audio_driven", "multi_shot_lipsync"].includes(project.task_mode);
        if (supportsActing) {
            requestHead.style.setProperty("padding-bottom", "16px", "important");
            requestHead.style.setProperty("flex-shrink", "0", "important");
            const actingHeader = el("div", "iamccs-pr-request-actions");
            actingHeader.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;flex:1 0 100%;padding:7px 0 6px;border-top:1px solid #66538c";
            const subject = el("select"), emotion = el("select"), strength = el("select");
            const subjects = new Set([1, 2, 3, 4]);
            const definitions = String(project.sections?.subject_definitions || project.sections?.audio_subject_map || "");
            for (const match of `${requestBox.value}\n${definitions}`.matchAll(/<Subject\s+([1-9][0-9]*)>/gi)) subjects.add(Number(match[1]));
            for (const n of [...subjects].sort((a, b) => a - b)) subject.add(new Option(`Subject ${n}`, String(n)));
            for (const name of Object.keys(H3_EMOTION_PRESETS)) emotion.add(new Option(name, name));
            for (let n = 1; n <= 5; n++) strength.add(new Option(String(n), String(n)));
            for (const [key, control] of Object.entries({subject, emotion, strength})) {
                control.value = actingSelection[key];
                control.onchange = () => { actingSelection[key] = control.value; };
                control.style.setProperty("color-scheme", "light", "important");
                control.style.setProperty("color", "#241a36", "important");
                control.style.setProperty("background-color", "#fffdf8", "important");
                control.style.setProperty("border", "1px solid #78678f", "important");
                control.style.setProperty("padding", "3px 6px", "important");
                control.style.setProperty("min-height", "25px", "important");
            }
            const insertActing = button("INJECT ACTING", "iamccs-pr-field-ai");
            const feedback = el("div", "iamccs-pr-ai-status");
            feedback.setAttribute("role", "status");
            feedback.style.flex = "1 0 100%";
            let resetActingButton;
            insertActing.onclick = () => {
                const name = emotion.value;
                const level = strength.value;
                const prose = H3_EMOTION_PRESETS[name][Number(level) - 1];
                const block = `<Subject ${subject.value}> got the following emotion: <emo>${prose}</emo>`;
                const position = requestBox.selectionEnd;
                if (!insertIntoActiveField(block, "", {area:requestBox, start:position, end:position})) return;
                tagHint.textContent = "Acting preset inserted in REQUEST.";
                feedback.textContent = `Subject ${subject.value} · ${name} ${level} inserted in REQUEST.`;
                feedback.className = "iamccs-pr-ai-status ok";
                insertActing.textContent = "✓ ACTING INSERTED";
                insertActing.style.background = "#246a55";
                clearTimeout(resetActingButton);
                resetActingButton = setTimeout(() => {
                    insertActing.textContent = "INJECT ACTING";
                    insertActing.style.background = "";
                }, 1250);
            };
            for (const [label, control] of [["Subject", subject], ["Emotion", emotion], ["Strength", strength]]) {
                const field = fieldLabel(label, control);
                field.style.cssText = "display:inline-flex;align-items:center;gap:6px";
                actingHeader.appendChild(field);
            }
            actingHeader.append(insertActing, feedback);
            requestHead.appendChild(actingHeader);
            requestActions.remove();
        }
        requestCard.append(requestHead, requestBox);
        if (supportsActing) requestCard.appendChild(requestActions);
        requestCard.append(el("div","iamccs-pr-tip", swapChar
            ? project.task_mode === "ref2va_vfx_edit" ? "Add a source video in Prompter or the dedicated VFX backend branch. Describe the visual change in REQUEST, review the sampled frames, then INJECT the vfx_edit prompt. Select REF2VA VFX EDIT in Settings PRO." : "Add Picture 1 with ADD AI REFERENCE IMAGES. Use the explicit AI controls to analyze or rewrite, then review the result. INJECT transfers the current prompt to Shotboard without starting AI or Queue. The first image supplies identity, never a keyframe. Without a Prompter image, the backend reference is used. Select SUBJECT SWAP -LorA in Settings PRO."
            : imageMode
            ? "1. Add references. REQUEST is optional: when blank, Vision identifies the actual subjects and builds the selected preset while preserving the reference style. 2. Press REQUEST → H3 IMAGE PROMPT. 3. Review FINAL PROMPT, then INJECT → SHOTBOARD."
            : extendedEvolving
            ? "Review the opening Global and each timed Local. After Accept, INJECT → SHOTBOARD creates the editable Extended Prompt blocks."
            : extendedContinuous
                ? "REQUEST → CONTINUOUS GLOBAL writes one scene and one sustained action for the whole take."
                : "GLOBAL fills the structured global boxes. GLOBAL + LOCALS replaces the global and local draft with an ordered development of your numbered directions. Review the local slot numbers before INJECT; no generation is queued."));
        const requestStatus = el("div", "iamccs-pr-ai-status");
        requestStatus.setAttribute("role", "status");
        requestStatus.style.cssText = "padding:8px;white-space:pre-wrap;overflow-wrap:anywhere";
        const syncRequestStatus = () => {
            requestStatus.textContent = aiStatus.textContent;
            requestStatus.className = aiStatus.className;
        };
        syncRequestStatus();
        node._iamccsRequestStatusObserver?.disconnect();
        node._iamccsRequestStatusObserver = new MutationObserver(syncRequestStatus);
        node._iamccsRequestStatusObserver.observe(aiStatus, {childList:true,characterData:true,subtree:true,attributes:true,attributeFilter:["class"]});
        requestCard.append(requestStatus);
        center.append(requestCard);
        if (project.task_mode!==THREE_D_MODE && !imageMode && !swapChar) center.appendChild(renderCameraBuilder());
        const meta = project.task_mode===THREE_D_MODE ? {...MODE_META[project.task_mode],sections:threeDFields(project)} : MODE_META[project.task_mode];
        meta.sections.forEach(([key, label, tip], index) => {
            const card = el("section", "iamccs-pr-section");
            card.dataset.workspace = "structure";
            const head = el("div", "iamccs-pr-section-head");
            head.append(el("div", "iamccs-pr-num", String(index + 1)), el("div", "iamccs-pr-section-title", label));
            const state = el("div", "iamccs-pr-state");
            head.appendChild(state);
            const area = el("textarea", "iamccs-pr-text");
            area.dataset.sectionKey = key;
            area.addEventListener("focus", () => {
                activePromptArea = area;
                activePromptKey = key;
                tagHint.textContent = `Active field: ${label}`;
            });
            area.value = String(project.sections?.[key] || "");
            area.placeholder = `Write ${label}…`;
            const refreshState = () => {
                const empty = !area.value.trim();
                card.classList.toggle("iamccs-pr-empty", empty);
                state.textContent = empty ? "empty" : `${area.value.trim().length} chars`;
            };
            area.addEventListener("input", () => {
                project.sections[key] = area.value;
                if (project.task_mode === "fl2va"
                    && project.extended_conditioning_policy === "evolving"
                    && (key === "action" || key === "shot_list")) {
                    const timed = extractTimedEvolvingLines(area.value);
                    if (timed) {
                        project.evolving_timeline = timed;
                        project.sections.action = timed;
                        project.sections.shot_list = timed;
                    }
                }
                refreshState();
                renderPreview();
                commit();
            });
            const fieldAIButton = button("✦ AI", "iamccs-pr-field-ai");
            fieldAIButton.title = `Rewrite only ${label} as a MiniMax H3-ready section. This calls the selected AI service without queueing ComfyUI.`;
            fieldAIButton.addEventListener("pointerdown", (event) => event.preventDefault());
            fieldAIButton.onclick = (event) => {
                event.preventDefault();
                event.stopPropagation();
                activePromptArea = area;
                activePromptKey = key;
                aiScope.value = key;
                project.ai_scope = key;
                runAIRewrite({ directTargetKeys: [key], triggerButton: fieldAIButton });
            };
            const fieldAudioButton = button("AUDIO LINE", "iamccs-pr-field-ai");
            fieldAudioButton.title = "Insert the last Whisper transcript as an official MiniMax H3 <d> dialogue block at this field's cursor.";
            fieldAudioButton.addEventListener("pointerdown", (event) => event.preventDefault());
            fieldAudioButton.onclick = (event) => {
                event.preventDefault(); event.stopPropagation(); refreshAudioDialogueTag();
                if (!project.audio_dialogue_tag) { audioStatus.textContent = "No transcript yet. Use the large gold TRANSCRIBE + INSERT AT CURSOR button first."; return; }
                activePromptArea = area; activePromptKey = key; insertIntoActiveField(project.audio_dialogue_tag);
                audioStatus.textContent = `Inserted into GLOBAL · ${label}.`;
            };
            const fieldTools = el("div", "iamccs-pr-field-tools");
            fieldTools.append(fieldAIButton, fieldAudioButton);
            head.appendChild(fieldTools);
            card.append(head, area, el("div", "iamccs-pr-tip", tip));
            center.appendChild(card);
            refreshState();
        });
        // Keep slot actions in their own production panel after the complete
        // GLOBAL document. This prevents LOCAL cards from splitting/reflowing
        // the global H3 section stack on narrower ComfyUI windows.
        if (project.task_mode!==THREE_D_MODE && !imageMode && !swapChar) center.appendChild(renderLocalPrompts());
        modeButtons.forEach((item, key) => item.classList.toggle("active", key === currentModeKey()));
        omniButton.classList.toggle("active", project.omni_preset && project.task_mode === "ref2va");
        multitracksButton.classList.toggle("active", Boolean(project.multitracks_preset));
        modeNote.textContent = meta.subtitle;
        modeNote.title = meta.subtitle;
        decorateTextEditors();
        renderPreview();
        workspace?.refresh();
    };

    const populateAIScope = () => {
        const previous = String(project.ai_scope || aiScope.value || "active_field");
        aiScope.replaceChildren();
        const choices = [
            ["active_field", "Active prompt field"],
            ["all_filled", "All filled fields"],
            ...(project.task_mode === "3dref2va" ? threeDFields(project) : MODE_META[project.task_mode].sections).map(([key, label]) => [key, `Section · ${label}`]),
        ];
        choices.forEach(([value, label]) => {
            const option = document.createElement("option"); option.value = value; option.textContent = label; aiScope.appendChild(option);
        });
        aiScope.value = choices.some(([value]) => value === previous) ? previous : "active_field";
        project.ai_scope = aiScope.value;
    };

    const renderControls = () => {
        nameInput.value = project.project_name;
        policy.value = project.task_mode===THREE_D_MODE?"replace":project.merge_policy;
        policy.disabled = project.task_mode===THREE_D_MODE;
        headerMode.value = currentModeKey();
        headerMode.title = "H3 Settings PRO: " + (generationModeName(headerMode.value) || "Choose the matching generation route");
        const desiredExamples = project.task_mode === "fl2va"
            ? [[project.extended_conditioning_policy === "evolving" ? "army_extended" : "army_continuous",
                project.extended_conditioning_policy === "evolving" ? "Army Extended" : "Army Continuous"]]
            : project.task_mode === "t2va"
                ? T2V_PROJECTS.map((preset) => [preset.id, preset.name])
                : [];
        const exampleSignature = JSON.stringify(desiredExamples);
        if (exampleSelect.dataset.signature !== exampleSignature) {
            exampleSelect.replaceChildren(...desiredExamples.map(([value, label]) => new Option(label, value)));
            exampleSelect.dataset.signature = exampleSignature;
        }
        exampleSelect.disabled = !desiredExamples.length;
        exampleSelect.title = project.task_mode === "t2va"
            ? "Choose a cinematic T2V prompt project"
            : project.task_mode === "fl2va"
                ? `Load the ${project.extended_conditioning_policy === "evolving" ? "Army Extended" : "Army Continuous"} example for the active conditioning policy.`
            : project.task_mode === "audio_driven"
                ? "Audio Drive loads a content-free structural template; write the user's own scene and transcript."
                : "T2V cinematic projects are available in T2VA mode";
        exampleBtn.textContent = project.task_mode === "fl2va" && project.extended_conditioning_policy === "evolving"
            ? "Load Army Extended"
            : project.task_mode === "fl2va"
                ? "Load Army Continuous"
            : project.task_mode === "audio_driven"
            ? "Load Audio Drive Template"
            : project.task_mode === "multi_shot_lipsync"
                ? "Load Long Multi-Shot Demo"
                : "Load Example";
        targetButtons.forEach((item, key) => { item.classList.toggle("active", key === project.injection_target); item.disabled=project.task_mode===THREE_D_MODE&&key!=="global"; });
        writingButtons.forEach((item, key) => item.classList.toggle("active", key === project.writing_mode));
        populateAIScope();
        aiDirection.value = String(project.ai_direction || "");
        visualRelationship.value = String(project.visual_story_relationship || "");
        root.classList.toggle("mode-manual", project.writing_mode === "manual");
        // Provider/model selection and per-field AI buttons are editing tools,
        // not generation modes. Keep them available in Manual and Guided too.
        aiPanel.classList.add("show");
        renderAIImages();
        targetHint.textContent = project.injection_target === "local_auto"
            ? "The MiniMax Shotboard reads its timeline, selects the first empty local slot among 1–3, and appends to Local 3 only when all three already contain text."
            : project.injection_target === "global"
                ? "The composed prompt becomes the Shotboard global context. Local prompts can still add per-chunk action."
                : `Targets ${targetLabels[project.injection_target]}. If that slot does not exist, the Shotboard detects the available slots and uses a safe fallback.`;
    };

    const loadExample = (mode) => {
        snapshotProject("load example");
        project.task_mode = mode;
        if(mode===THREE_D_MODE){
            normalizeThreeD(project);
            for(const [key,value] of Object.entries(threeDExample(project.three_d_method)))project.sections["three_d_"+key]=value;
            project.three_d_dialogue="";project.final_prompt_override_enabled=false;project.final_prompt_override="";
            project.injection_target="global";project.merge_policy="replace";
            project.project_name="3DREF2VA · "+THREE_D_METHODS[project.three_d_method][0]+" example";
            renderControls();renderSections();commit();return;
        }
        if (mode === "fl2va" && project.extended_conditioning_policy === "evolving") {
            project.project_name = "Army Extended";
            project.request = EXTENDED_ARMY_REQUEST;
            project.evolving_timeline = EXTENDED_ARMY_DEMO;
            project.sections = armyExampleSections(EXTENDED_ARMY_DEMO, { evolving:true });
            project.local_prompts = [];
            renderControls(); renderSections(); commit();
            return;
        }
        if (mode === "fl2va") {
            project.project_name = "Army Continuous";
            project.request = CONTINUOUS_ARMY_REQUEST;
            project.evolving_timeline = "";
            project.sections = armyExampleSections(CONTINUOUS_ARMY_ACTION);
            project.local_prompts = [];
            renderControls(); renderSections(); commit();
            return;
        }
        const selectedT2V = mode === "t2va" ? T2V_PROJECTS.find((item) => item.id === exampleSelect.value) : null;
        const exampleSections = selectedT2V?.sections || EXAMPLES[mode] || {};
        project.sections = { ...project.sections, ...exampleSections };
        project.project_name = selectedT2V?.name || (mode === "audio_driven"
            ? "Audio Drive Prompt Template"
            : mode === "multi_shot_lipsync"
                ? "Long Multi-Shot Guided Cuts Demo"
                : `${MODE_META[mode].label} Example Project`);
        renderControls();
        renderSections();
        commit();
    };

    applyReferencePresetBtn.onclick = () => {
        snapshotProject("reference baseline");
        const preset = referencePresetSelect.value;
        const demo = H3_REFERENCE_DEMOS.find(item => item.id === preset);
        if (demo) {
            project.task_mode = demo.mode;
            project.sections = { ...project.sections, ...demo.sections };
            project.local_prompts = [];
            project.request = demo.request;
            project.project_name = demo.name;
            project.injection_target = "global";
            referencePresetStatus.textContent = `✓ DEMO APPLIED · ${demo.hint} All prompt boxes remain editable. Press INJECT SHOTBOARD after editing.`;
            applyReferencePresetBtn.classList.add("active");
        } else if (preset === "v2va_replace") {
            project.task_mode = "v2va_object_swap";
            project.sections = { ...project.sections, ...EXAMPLES.v2va_object_swap };
            project.project_name = "V2VA Picture Replacement · Video 1 Authority";
        } else {
            project.task_mode = "ref2va";
            const pairedAudio = preset === "ref2va_paired_av";
            project.sections = {
                ...project.sections,
                subject_definitions: "<Picture 1> defines <Subject 1> identity, anatomy, wardrobe and visible materials. Name additional <Picture N> references only for their explicit subjects or continuity roles.",
                summary: pairedAudio
                    ? "Recreate the source performance with <Picture 1> identity while preserving <Video 1> timing/camera and <Audio 1> dialogue or musical timing."
                    : "Recreate the source motion and camera design from <Video 1> with the identity and appearance established by <Picture 1>.",
                retention_analysis: pairedAudio
                    ? "<Video 1> is authoritative for duration, action timing, camera path, framing, occlusion order and edit rhythm. <Audio 1> is authoritative for dialogue/music order, pauses, breaths and audible timing. <Picture 1> is authoritative only for <Subject 1> identity and appearance. Do not inherit an unwanted source performer identity or source background unless explicitly requested."
                    : "<Video 1> is authoritative for duration, action timing, camera path, framing, occlusion order and edit rhythm. <Picture 1> is authoritative for <Subject 1> identity and appearance. Retain only the named source environment/style facts; do not blend source and reference identities.",
                detailed_description: pairedAudio
                    ? "Follow <Video 1> chronologically and keep every visible action aligned to <Audio 1>. Preserve readable mouth visibility, phoneme timing, pauses, breaths, contacts and camera continuity; change only the appearance facts assigned to <Picture 1>."
                    : "Follow <Video 1> chronologically. Preserve its physical action, contacts, camera movement, composition changes and occlusion order; replace only the identity/appearance facts assigned to <Picture 1>.",
                overall_soundscape: pairedAudio
                    ? "Keep <Audio 1> intact as the timing/performance reference. Add only production sounds that are visibly motivated and do not mask dialogue or musical transients."
                    : "Retain source-video sound only when it is connected and explicitly requested; otherwise generate production sound synchronized to the retained visible contacts and space.",
                non_diegetic_music: "None unless an audience-only score is explicitly requested.",
            };
            project.project_name = pairedAudio ? "REF2VA Paired Video + Audio Authority" : "REF2VA Video Motion Authority";
        }
        if (!demo) referencePresetStatus.textContent = "✓ BASELINE APPLIED · Edit the fields, then inject. References and generation settings are unchanged.";
        renderControls();
        renderSections();
        commit();
    };

    const runAIRewrite = async (options) => {
        try { return await performAIRewrite(options); }
        catch (error) {
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = `Rewrite failed: ${error?.message || error}`;
        }
    };
    const performAIRewrite = async ({ directTargetKeys = null, triggerButton = rewriteBtn, narrativeRequest = null } = {}) => {
        if (narrativeRequest === null && activePromptKey === "request") {
            narrativeRequest = activePromptArea?.value ?? project.request;
            project.request = narrativeRequest;
            directTargetKeys = requestTargetKeys(project);
        }
        if (node._iamccsPromptAiBusy) { aiStatus.textContent = "An AI rewrite is already running; wait for the spinner to finish."; return; }
        const requestMode = project.task_mode;
        const requestPolicy = project.extended_conditioning_policy;
        const requestThreeDMethod = project.three_d_method;
        const requestThreeDDialogue = project.three_d_dialogue;
        if (isEditMode(project.task_mode)) editMediaConfig();
        const swapSignature = swapcharSignature(project, aiVisualFiles);
        const allSections = Object.fromEntries(
            (project.task_mode === "3dref2va" ? threeDFields(project) : MODE_META[project.task_mode].sections).map(([key]) => [key, String(project.sections?.[key] || "").trim()])
        );
        let targetKeys = Array.isArray(directTargetKeys)
            ? directTargetKeys.filter((key) => Object.prototype.hasOwnProperty.call(allSections, key))
            : [];
        if (!targetKeys.length && aiScope.value === "all_filled") {
            targetKeys = Object.entries(allSections).filter(([, value]) => value).map(([key]) => key);
        } else if (!targetKeys.length && aiScope.value === "active_field") {
            if (activePromptKey && Object.prototype.hasOwnProperty.call(allSections, activePromptKey)) targetKeys = [activePromptKey];
        } else if (!targetKeys.length && Object.prototype.hasOwnProperty.call(allSections, aiScope.value)) {
            targetKeys = [aiScope.value];
        }
        const isExtendedEvolvingRequest = narrativeRequest !== null
            && isLongTake(project)
            && project.extended_conditioning_policy === "evolving";
        const isExtendedContinuousRequest = narrativeRequest !== null
            && isLongTake(project)
            && project.extended_conditioning_policy === "continuous";
        const isSwapCharRequest = narrativeRequest !== null && isEditMode(requestMode);
        const isImageRequest = narrativeRequest !== null && requestMode === "reference_image";
        const isEmptyImageRequest = isImageRequest && !String(narrativeRequest || "").trim();
        const emptySheetDirection = isEmptyImageRequest && project.image_preset === "reference_sheet"
            ? EMPTY_CHARACTER_SHEET_CONTRACT : "";
        const direction = narrativeRequest !== null
            ? (isSwapCharRequest
                ? String(narrativeRequest || (requestMode === "ref2va_vfx_edit" ? "Animate drifting fog behind the subject, preserving the performance and scene layout." : SWAPCHAR_REQUEST)).trim()
                : isImageRequest
                ? (isEmptyImageRequest
                    ? (emptySheetDirection || "Build one static image autonomously from the supplied reference images and Vision observations. Identify only the actual visible subjects and props; do not assume a person, gender or object.")
                    : `Turn this REQUEST into one static H3 image prompt. Use the supplied references as visual authority. Preserve their medium, photographic or illustrative style, lighting, palette, texture, lens character and finish unless the REQUEST explicitly asks for a different style. REQUEST: ${String(narrativeRequest).trim()}`)
                : isExtendedEvolvingRequest
                ? `Turn this REQUEST into MiniMax H3 ${requestMode.toUpperCase()} Extended Evolving conditioning. Write the initial scene, subjects and stable camera in GLOBAL fields (${requestMode === "t2va" ? "SCENE, LIGHT_AND_IMAGE, CAMERA" : "BOUNDARY_FRAMES, REFERENCE_USE, IDENTITY_CONTINUITY_LOCKS, LIGHT_AND_IMAGE, CAMERA"}). GLOBAL describes the still image or opening composition: identity, pose, eyeline, setting, style, lighting and framing. Keep all timing, actions, reactions, camera moves and timed sound in LOCAL fields. Put every action or change in its own timed LOCAL phase in ${requestMode === "t2va" ? "SHOT_LIST" : "ACTION"}. Preserve the user's timestamps for the whole authored take. If the brief gives only a start time for the last LOCAL, use a start-only line and let the generation timeline supply its end. Start each LOCAL line with its time or range. Use only canonical [ONSET ONCE], [RESOLVED STATE] and [THEN SUSTAIN] tags. Put the first action in a LOCAL starting at 0 seconds, or retain its explicitly authored start time. Use [ONSET ONCE] only when paired with a positive [THEN SUSTAIN] state. Keep timed audio and performance in the corresponding phase, preserving supplied dialogue. REQUEST: ${String(narrativeRequest).trim()}`
                : isExtendedContinuousRequest
                    ? `Turn this REQUEST into one MiniMax H3 ${requestMode.toUpperCase()} Continuous prompt. Preserve one uninterrupted take with the single action supplied by the user. Use stable subject, setting and camera fields and preserve dialogue verbatim. Put the action in ${requestMode === "t2va" ? "SHOT_LIST" : "ACTION"}. Do not create timestamps, local phases or cuts. REQUEST: ${String(narrativeRequest).trim()}`
                    : `Turn this REQUEST into the selected MiniMax global fields. Preserve supplied dialogue verbatim; do not invent a transcript. REQUEST: ${String(narrativeRequest).trim()}`)
            : aiDirection.value.trim();
        if (narrativeRequest !== null && !String(narrativeRequest).trim() && !isImageRequest && !isSwapCharRequest) { aiStatus.textContent = "Write your narrative REQUEST first."; return; }
        if (isEmptyImageRequest && !aiVisualFiles.length) {
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = "Add at least one AI reference image before using an empty image REQUEST.";
            return;
        }
        const hasRoughText = targetKeys.some((key) => String(allSections[key] || "").trim());
        if (!targetKeys.length) {
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = aiScope.value === "active_field" ? "Click the prompt field you want the AI to improve first." : "No filled field is available for this target.";
            return;
        }
        if (!hasRoughText && !direction && !aiVisualFiles.length) {
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = "Write a rough idea in the selected field or in User direction first.";
            return;
        }
        let finishBusy = () => {};
        try {
            project.ai_direction = direction;
            project.ai_scope = aiScope.value;
            persistAI();
            commit();
            node._iamccsPromptAiBusy = true;
            finishBusy = beginAiBusy(triggerButton);
            aiStatus.className = "iamccs-pr-ai-status";
            aiStatus.textContent = aiProvider.value === "qwen_native"
                ? "Qwen CLIP: loading the encoder, reading references and writing the H3 prompt. The first REQUEST includes model loading; keep this window open."
                : `Sending ${targetKeys.join(", ")} to ${aiProvider.options[aiProvider.selectedIndex]?.text || aiProvider.value}.`;
            const imagePayload = await buildAIImagePayload();
            // REQUEST replaces selected drafts; unselected fields remain context.
            const rewriteInputSections = narrativeRequest !== null
                ? Object.fromEntries(Object.entries(allSections).map(([key, value]) => [key, targetKeys.includes(key) ? "" : value]))
                : allSections;
            const response = await fetchAI("/iamccs/prompter/rewrite", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    provider: aiProvider.value,
                    base_url: aiBaseUrl.value.trim(),
                    model: aiModel.value.trim(),
                    api_key: aiApiKey.value, native_clip: nativeClipConfig(),
                    task_mode: project.task_mode,
                    sections: rewriteInputSections,
                    target_keys: targetKeys,
                    request_text: narrativeRequest,
                    graytracking_markers: project.task_mode === "graytracking_reference" ? graytrackingMarkers() : null,
                    ...(requestMode==="3dref2va"?{three_d_method:requestThreeDMethod,three_d_dialogue:requestThreeDDialogue||""}:{}),
                    multitracks: {enabled:Boolean(project.multitracks_preset), lipsync:Boolean(project.multitracks_lipsync), transcript:project.multitracks_transcript || ""},
                    user_direction: project.task_mode === "graytracking_reference" ? `${graytrackingDirection()}\n${direction}` : project.omni_preset && project.task_mode === "ref2va" ? `${omniRequestDirection(project)}\n${direction}` : project.task_mode === "reference_image"
                        ? `${project.image_preset === "reference_sheet" ? "REFERENCE SHEET: one combined canvas containing every requested character and prop." : "SINGLE STATIC IMAGE."}\n${direction}` : direction,
                    vision_model: aiVisionModel.value.trim(),
                    images: imagePayload,
                    ...(isEditMode(requestMode) ? {edit_media:editMediaConfig()} : {}),
                    temperature: Number(aiTemperature.value || 0.35),
                    timeout: 180,
                }),
            });
            const data = await response.json();
            if (!response.ok || !data?.ok) throw new Error(data?.error || `HTTP ${response.status}`);
            if (!targetKeys.some(key => String(data.sections?.[key] || "").trim()))
                throw new Error("The model returned no H3 prompt fields. Choose another model and retry.");
            if (project.task_mode !== requestMode || project.extended_conditioning_policy !== requestPolicy || (requestMode==="3dref2va"&&(project.three_d_method!==requestThreeDMethod||project.three_d_dialogue!==requestThreeDDialogue)) || (narrativeRequest !== null && project.request !== narrativeRequest) || targetKeys.some(key => String(project.sections?.[key] || "").trim() !== allSections[key]))
                throw new Error("The mode or target boxes changed while AI was working. Your edits were kept; request a new rewrite.");
            if (isEditMode(requestMode) && swapcharSignature(project, aiVisualFiles) !== swapSignature)
                throw new Error("The SwapChar reference changed during AI analysis. Request a new rewrite.");
            const rewrittenSections = { ...project.sections };
            if (narrativeRequest !== null) for (const key of targetKeys) rewrittenSections[key] = "";
            Object.entries(data.sections || {}).forEach(([key, value]) => {
                if (targetKeys.includes(key)) rewrittenSections[key] = String(value || "");
            });
            if (isExtendedEvolvingRequest) {
                const cleanedGlobal = sanitizeEvolvingGlobalSections(rewrittenSections);
                Object.assign(rewrittenSections, cleanedGlobal);
            }
            let timed = "";
            if (isExtendedEvolvingRequest) {
                const rawTimed = String((requestMode === "t2va" ? rewrittenSections.shot_list : rewrittenSections.action || rewrittenSections.shot_list) || "").trim();
                if (!rawTimed) throw new Error("The AI response has no readable action timeline. Nothing was injected.");
                timed = validateCanonicalEvolvingTimeline(rawTimed);
                validateEvolvingTimelineAgainstRequest(narrativeRequest, timed);
                if (requestMode === "fl2va") rewrittenSections.action = timed;
                rewrittenSections.shot_list = timed;
            }
            beginReview();
            snapshotProject(narrativeRequest !== null ? "AI request rewrite" : "AI field rewrite");
            project.sections = rewrittenSections;
            if (isEditMode(requestMode)) project.swapchar_ai_signature = swapSignature;
            project.final_prompt_override_enabled = false;
            project.final_prompt_override = "";
            project.final_local_prompt_override_enabled = false;
            project.final_local_prompt_override = "";
            if (isExtendedEvolvingRequest) {
                project.evolving_timeline = timed;
                if (requestMode === "fl2va") project.sections.action = timed;
                project.sections.shot_list = timed;
                project.local_prompts = [];
            } else if (isExtendedContinuousRequest) {
                // Continuous owns one user-authored action in GLOBAL. Remove
                // any stale timeline/local material left by Default/Evolving.
                if (requestMode === "fl2va") project.sections.shot_list = "";
                project.evolving_timeline = "";
                project.local_prompts = [];
            }
            renderControls();
            renderSections();
            renderPreview();
            commit();
            inspector.select("prompt");
            workspace?.showReview();
            aiStatus.className = "iamccs-pr-ai-status ok";
            const visualCount = Number(data.report?.visual_references?.length || 0);
            aiStatus.textContent = isExtendedEvolvingRequest
                ? `Timed prompts ready${visualCount ? ` with ${visualCount} visual reference(s)` : ""}. Review them, then press INJECT → SHOTBOARD to create the Extended Prompt blocks.`
                : isExtendedContinuousRequest
                    ? `Continuous action ready${visualCount ? ` with ${visualCount} visual reference(s)` : ""}. It will be injected in GLOBAL only, without timed or local divisions.`
                : `Improved: ${(data.report?.rewritten_sections || Object.keys(data.sections || {})).join(", ")}${visualCount ? ` with ${visualCount} visual reference(s)` : ""}. Review, then inject.`;
            const actingCount = Number(data.report?.preserved_acting_cues || 0);
            if (actingCount) aiStatus.textContent += ` Preserved acting blocks: ${actingCount}.${data.report?.acting_timing_source === "authored" ? " Used the time ranges from REQUEST." : ""}`;
            return true;
        } catch (error) {
            aiStatus.className = "iamccs-pr-ai-status error";
            aiStatus.textContent = `Rewrite failed: ${error?.message || error}`;
        } finally {
            aiApiKey.value = "";
            node._iamccsPromptAiBusy = false;
            finishBusy();
        }
    };
    const renderLocalPrompts = () => {
        const panel = el("section", "iamccs-pr-section");
        panel.dataset.workspace = "shots";
        panel.style.cssText = "border:2px solid #468eb8;background:#142b3a;color:#e6f4ff;padding:12px";
        panel.append(el("div","iamccs-pr-section-title","LOCAL PROMPTS · one direction per Shotboard slot"));
        panel.append(el("div","iamccs-pr-tip","GLOBAL defines the world. LOCAL defines this shot: active speaker, silent listener, action and camera. These fields are injected together with the selected main target; images/audio stay in Shotboard."));
        const actions = el("div","iamccs-pr-footer"), add = button("+ LOCAL"), read = button("READ SHOTBOARD SLOTS");
        actions.append(add,read); panel.append(actions);
        const locals = project.local_prompts ||= [];
        add.onclick = () => { locals.push({slot:Math.max(0,...locals.map(r => Number(r.slot)||0))+1,prompt:"",enabled:true}); commit(); renderSections(); };
        read.onclick = () => {
            const shotboard = shotboardsForPrompter(node)[0];
            if (!shotboard) { aiStatus.textContent = "Connect the Prompter to a MiniMax Shotboard first."; return; }
            let timeline; try { timeline = JSON.parse(widget(shotboard,"timeline_data")?.value || "{}"); } catch { timeline = {}; }
            const rows = (timeline.segments || timeline.rows || []).filter(r => !r.placeholder && !["audio","motion","video"].includes(r.type || "image")).sort((a,b) => Number(a.start||0)-Number(b.start||0));
            rows.forEach((row,index) => {
                const existing = locals.find(local => (row.id && local.slot_id === String(row.id)) || (!local.slot_id && Number(local.slot) === index+1));
                if (existing) { existing.slot=index+1; existing.slot_id=String(row.id || ""); return; }
                locals.push({slot:index+1,slot_id:String(row.id || ""),prompt:String(row.prompt || row.local_prompt || ""),enabled:true});
            });
            commit(); renderSections();
        };
        locals.forEach((row,index) => {
            const card = el("div","iamccs-pr-section"); card.style.marginTop = "8px";
            const head = el("div","iamccs-pr-section-head"), slot = el("input"), enabled = el("input"), ai = button("✦ AI"), audioLine = button("AUDIO LINE"), inject = button("INJECT"), remove = button("REMOVE");
            head.style.cssText="height:auto;min-height:38px;flex-wrap:wrap;padding:6px 10px";
            slot.type="number"; slot.min="1"; slot.step="1"; slot.value=String(row.slot || index+1); slot.style.cssText="width:64px;min-width:0";
            slot.title="One-based chronological visual slot. Editing this removes the previous stable slot binding.";
            enabled.type="checkbox"; enabled.checked=row.enabled !== false; enabled.title="Inject this local prompt";
            const area = el("textarea","iamccs-pr-text"); area.value=String(row.prompt || "");
            area.placeholder="<Subject 1> (S1) speaks, mouth clearly visible; <Subject 2> listens silently. Describe this slot's performance and framing. Supplied audio owns the timing.";
            slot.onchange=()=>{if(slot.checkValidity()){row.slot=Number(slot.value);row.slot_id="";commit();}};
            enabled.onchange=()=>{row.enabled=enabled.checked;commit();};
            area.oninput=()=>{row.prompt=area.value;commit();};
            area.addEventListener("focus",()=>{
                activePromptArea=area;
                activePromptKey=`local_${row.slot || index+1}`;
                tagHint.textContent=`Active field: LOCAL SLOT ${row.slot || index+1}`;
            });
            remove.onclick=()=>{locals.splice(index,1);commit();renderSections();};
            audioLine.onclick=()=>{
                refreshAudioDialogueTag();
                if(!project.audio_dialogue_tag){audioStatus.textContent="No transcript yet. Use the large gold TRANSCRIBE + INSERT AT CURSOR button first.";return;}
                activePromptArea=area;activePromptKey=`local_${row.slot || index+1}`;insertIntoActiveField(project.audio_dialogue_tag);
                audioStatus.textContent=`Inserted into LOCAL SLOT ${row.slot || index+1}.`;
            };
            inject.onclick=()=>{
                try {
                    if (review()) throw Error("Accept or discard the translation before injecting.");
                    commit();
                    const shotboard = shotboardsForPrompter(node)[0];
                    if (typeof shotboard?._iamccsMiniMaxInjectPrompt !== "function") throw Error("Connect a ready Shotboard first.");
                    const result = shotboard._iamccsMiniMaxInjectPrompt({
                        prompt: area.value, target: `local_${Number(row.slot) || index+1}`,
                        slotId: row.slot_id || "", strictSlot: true, createMissing: true,
                        taskMode: project.task_mode, mergePolicy: project.merge_policy,
                    });
                    injectStatus.className = "iamccs-pr-inject-status ok";
                    injectStatus.textContent = `Injected ${result.actualTarget}.`;
                } catch(error) {
                    injectStatus.className = "iamccs-pr-inject-status error";
                    injectStatus.textContent = `Injection failed: ${error.message}`;
                }
            };
            ai.onclick=async()=>{
                if(node._iamccsPromptAiBusy) {aiStatus.textContent="An AI rewrite is already running.";return;}
                const rough=area.value, requestMode=project.task_mode;
                if(!rough.trim() || !aiModel.value.trim()){aiStatus.textContent="Write in this LOCAL box and select an AI model first.";return;}
                const key=({ref2va:"detailed_description",v2va_object_swap:"v2va_interval_edits",multi_shot_lipsync:"multishot_lip_sync",audio_driven:"audio_timed_performance"})[requestMode] || "acting";
                node._iamccsPromptAiBusy=true; const done=beginAiBusy(ai);
                try {
                    persistAI();
                    const response=await fetchAI("/iamccs/prompter/rewrite",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({provider:aiProvider.value,base_url:aiBaseUrl.value.trim(),model:aiModel.value.trim(),api_key:aiApiKey.value,native_clip:nativeClipConfig(),task_mode:requestMode,sections:{[key]:rough},target_keys:[key],user_direction:`Rewrite only LOCAL slot ${row.slot}. Keep its active speaker and supplied dialogue unchanged; do not write a new global story. Global context: ${generatedGlobalPrompt(project).slice(0,3500)}`,images:await buildAIImagePayload(),temperature:Number(aiTemperature.value||0.35),timeout:180})});
                    const result=await response.json(); if(!response.ok||!result.ok) throw new Error(result.error||`HTTP ${response.status}`);
                    if(project.task_mode!==requestMode || row.prompt!==rough) throw new Error("Your box changed while AI was working; your edit was kept.");
                    if(!result.sections?.[key]) throw new Error("No local prompt returned.");
                    beginReview();
                    snapshotProject(`AI local slot ${row.slot} rewrite`);
                    row.prompt=String(result.sections[key]);area.value=row.prompt;
                    renderPreview();commit();inspector.select("prompt");workspace?.showReview();
                    aiStatus.textContent=`LOCAL ${row.slot} rewritten. Accept or discard in Generation review.`;
                } catch(error){aiStatus.textContent=`Local rewrite failed: ${error.message}`;}
                finally{done();node._iamccsPromptAiBusy=false;aiApiKey.value="";}
            };
            head.append(enabled,el("span","","SLOT"),slot,ai,audioLine,inject,remove);card.append(head,area);panel.append(card);
        });
        return panel;
    };
    rewriteBtn.onclick = () => runAIRewrite({ triggerButton: rewriteBtn });

    multitracksButton.onclick = () => {
        project.multitracks_preset = true; project.omni_preset = false;
        if (!["t2va","fl2va","ref2va"].includes(project.task_mode)) project.task_mode="t2va";
        project.injection_target="global"; project.final_prompt_override_enabled=false;
        commit(); renderControls(); renderSections(); renderPreview();
    };
    omniButton.onclick = () => {
        project.multitracks_preset = false;
        project.task_mode = "ref2va"; project.omni_preset = true;
        project.injection_target = "global"; project.final_prompt_override_enabled = false;
        commit(); renderControls(); renderSections(); renderPreview();
    };

    modeButtons.forEach((item, presetKey) => {
        item.onclick = () => {
            const [key, conditioning = "default"] = presetKey.split(":");
            if (currentModeKey() === presetKey) return;
            snapshotProject("translation mode change");
            project.multitracks_preset = false;
            if (project.extended_conditioning_policy !== conditioning || project.task_mode !== key) {
                project.evolving_timeline = "";
                if (project.extended_conditioning_policy !== "default" || conditioning !== "default") project.local_prompts = [];
            }
            project.extended_conditioning_policy = conditioning;
            project.conditioning_mode_explicit = true;
            project.omni_preset = false;
            project.task_mode = key;
            if (key === THREE_D_MODE) {
                if (!project.three_d_method) for (const [field] of threeDFields({})) project.sections[field] ??= "";
                normalizeThreeD(project);
                project.injection_target="global";project.extended_conditioning_policy="default";project.merge_policy="replace";
                project.omni_preset=false;project.multitracks_preset=false;
            }
            if (key === "graytracking_reference") {
                project.injection_target = "global"; project.local_prompts = [];
                const roles = visualRolesForTarget();
                for (const [slot, role] of [["1", "identity"], ["2", "composition"]])
                    if (!roles[slot] || ["opening", "closing", "reference"].includes(roles[slot])) roles[slot] = role;
            }
            if (key === "v2va_face_swap_lora") {
                project.request ||= SWAPCHAR_REQUEST;
                project.sections.swap_prompt ||= SWAPCHAR_PROMPT;
                project.local_prompts = [];
                project.extended_conditioning_policy = "default";
                project.injection_target = "global";
            }
            if (key === "ref2va_vfx_edit") {project.swapchar_variant="vfx";project.sections.vfx_prompt ||= VFX_EDIT_PROMPT;project.injection_target="global";project.local_prompts=[];}
            if (key === "reference_image") {
                project.extended_conditioning_policy = "default";
                project.injection_target = "global";
            }
            project.final_prompt_override_enabled = false;
            project.final_prompt_override = "";
            project.final_local_prompt_override_enabled = false;
            project.final_local_prompt_override = "";
            renderControls();
            renderSections();
            commit();
        };
    });
    targetButtons.forEach((item, key) => {
        item.onclick = () => {
            project.injection_target = key;
            renderControls();
            commit();
        };
    });
    injectBtn.onclick = () => {
        const isFl2va = canonicalMode(project.task_mode) === "fl2va";
        const isI2va = canonicalMode(project.task_mode) === "i2va";
        const imageOnly = project.task_mode === "reference_image";
        const swapChar = isEditMode(project.task_mode);
        if (review()) return;
        const graytracking = project.task_mode === "graytracking_reference";
        const threeD = project.task_mode===THREE_D_MODE;
        const continuousOnly = imageOnly || swapChar || graytracking || threeD || (isLongTake(project) && project.extended_conditioning_policy === "continuous");
        const evolving = isLongTake(project) && project.extended_conditioning_policy === "evolving";
        const requiredMode = isFl2va ? "fl2va_extended_av" : "t2va_continuous";
        const finalGlobalPrompt = effectiveGlobalPrompt(project).trim();
        let finalLocalPrompt = continuousOnly ? "" : effectiveLocalPrompt(project).trim();
        if (evolving) {
            try {
                validateEvolvingGlobalPrompt(finalGlobalPrompt);
                if (!finalGlobalPrompt || !finalGlobalPrompt.split("\n").some(line => {
                    const text = line.trim();
                    return text && !/^(?:integrated_multimodal_description:|overall_soundscape:|non_diegetic_music:|N\/A)$/i.test(text);
                }))
                    throw Error("Write the opening scene in GLOBAL before injecting timed locals.");
                finalLocalPrompt = validateCanonicalEvolvingTimeline(finalLocalPrompt);
                // The editable FINAL LOCAL/TIMELINE box is the exact schedule authority.
                // Canonicalization is visible immediately so what the filmmaker reads is Queue Truth.
                project.final_local_prompt_override_enabled = true;
                project.final_local_prompt_override = finalLocalPrompt;
                localPreview.value = finalLocalPrompt;
                project.evolving_timeline = finalLocalPrompt;
                if (isFl2va) project.sections.action = finalLocalPrompt;
                project.sections.shot_list = finalLocalPrompt;
            } catch (error) {
                injectStatus.className = "iamccs-pr-inject-status error";
                injectStatus.textContent = `Evolving validation failed: ${error?.message || error}`;
                return;
            }
        }
        commit();
        const activeLocals = (continuousOnly || evolving) ? [] : (project.local_prompts || []).filter(row => row.enabled !== false && String(row.prompt || "").trim());
        if (!finalGlobalPrompt && !finalLocalPrompt && !activeLocals.length) {
            injectStatus.className = "iamccs-pr-inject-status error";
            injectStatus.textContent = "Nothing injected: fill at least one prompt section.";
            return;
        }
        const targets = shotboardsForPrompter(node);
        if (!targets.length) {
            injectStatus.className = "iamccs-pr-inject-status error";
            injectStatus.textContent = "MiniMax Shotboard not found. Add one to this workflow and connect the Prompter CineLinX output.";
            return;
        }
        const shotboard = targets[0];
        try {
            if(threeD){
                validateThreeD(project,finalGlobalPrompt);
                if(String(widget(shotboard,"task_mode")?.value||"")!=="ref2va")throw Error("3DREF2VA requires native REF2VA in H3 Settings PRO (not FL2VA or VFX).");
                const settings=graytrackingSettings();
                if(!settings||String(widget(settings,"task_mode")?.value||"")!=="ref2va")throw Error("Choose REF2VA in H3 Settings PRO.");
                const count=FACE_COUNTS[threeDMethod(project.three_d_method)];
                if(count&&aiVisualFiles.length&&aiVisualFiles.length!==count)throw Error("Face Motion requires exactly "+count+" identity Picture(s), in guide track order.");
                if(aiVisualFiles.length>4)throw Error("Native R49 REF2VA accepts at most four Picture slots.");
                if(project.edit_video_source==="prompter"&&!project.edit_video?.path)throw Error("Add the Prompter guide or select Backend.");
                const roles=visualRolesForTarget();
                if(aiVisualFiles.length)for(let i=0;i<4;i++){const role=count?"identity":String(roles[String(i+1)]||(i===0?"identity":"composition"));setWidget(settings,"reference_role_"+(i+1),i>=aiVisualFiles.length?"disabled":({identity:"subject_identity",composition:"composition",style:"style",reference:"subject_identity",ignore:"disabled"})[role]||"subject_identity");}
                setWidget(settings,"reference_video_role","motion_camera");
                if(widget(settings,"h3_edit_video_source")) setWidget(settings,"h3_edit_video_source",project.edit_video_source||"auto");
                settings._iamccsSettingsProRefresh?.();
            }
            if (graytracking) {
                const expected = project.graytracking_engine === "charswap" ? "v2va_face_swap_lora" : "ref2va";
                if (String(widget(shotboard, "task_mode")?.value || "") !== expected)
                    throw Error("Select the matching " + (expected === "ref2va" ? "REF2VA" : "SUBJECT SWAP · LoRA") + " generation mode in Settings PRO before injecting.");
                project.graytracking_markers = graytrackingMarkers(); commit();
                const settings = graytrackingSettings(), roles = visualRolesForTarget();
                for (let index = 0; aiVisualFiles.length && index < 4; index++) {
                    if (index >= aiVisualFiles.length) { setWidget(settings, "reference_role_" + (index + 1), "disabled"); continue; }
                    const role = roles[String(index + 1)] || (index === 0 ? "identity" : "composition");
                    setWidget(settings, "reference_role_" + (index + 1), ({identity:"subject_identity",composition:"composition",style:"style",ignore:"disabled"})[role] || "subject_identity");
                }
                if (expected === "ref2va") setWidget(settings, "reference_video_role", "motion_camera");
                settings?._iamccsSettingsProRefresh?.();
            }
            if (isLongTake(project) && String(widget(shotboard, "task_mode")?.value || "") !== requiredMode)
                throw Error("Select " + generationModeName(currentModeKey()) + " in H3 Settings PRO before injecting.");
            if (evolving && !isFl2va) {
                const timeline = JSON.parse(String(widget(shotboard, "timeline_data")?.value || "{}"));
                const visualSlots = (timeline.segments || timeline.rows || []).filter(row => !row?.placeholder
                    && !["audio", "motion", "video"].includes(String(row?.type || "image").toLowerCase()));
                if (visualSlots.length > 1) throw Error("T2V Evolving needs one take. Remove extra Shotboard slots.");
            }
            if (swapChar && widget(shotboard, "task_mode")?.value !== project.task_mode)
                throw new Error("Select the matching SUBJECT SWAP -LorA or REF2VA VFX EDIT mode in Settings PRO before INJECT.");
            if (imageOnly && widget(shotboard, "task_mode")?.value !== "reference_image")
                throw new Error("Select IMAGE GENERATOR · REFERENCES in Settings Pro first (use the R42 reference image workflow with Reference Image Save).");
            if (typeof shotboard._iamccsMiniMaxInjectPrompt !== "function") {
                throw new Error("Shotboard UI bridge is not ready; reload ComfyUI once");
            }
            if (activeLocals.length) {
                const timeline = JSON.parse(String(widget(shotboard,"timeline_data")?.value || "{}"));
                const slots = (timeline.segments || []).filter(row => !row?.placeholder && !["audio","motion","video"].includes(String(row?.type || "image").toLowerCase()))
                    .sort((a,b) => Number(a.start || 0)-Number(b.start || 0));
                const used = new Set();
                for (const row of activeLocals) {
                    const bound = row.slot_id ? slots.findIndex(slot => String(slot.id) === String(row.slot_id)) : -1;
                    const index = bound >= 0 ? bound : Number(row.slot)-1;
                    if (!Number.isInteger(index) || index < 0 || used.has(index)) {
                        throw Error(`Local prompt ${row.slot}: invalid or duplicate Shotboard slot; nothing changed.`);
                    }
                    used.add(index);
                }
            }
            const visualPaths = [
                ...(project.visual_story_plan?.image_paths || []),
                ...aiVisualFiles.map((item) => item.path),
            ].map((value) => String(value || "").trim()).filter(Boolean);
            const uniqueVisualPaths = [...new Set(visualPaths)];
            const orderedI2VPaths = [];
            if (isI2va) {
                const planPaths = Array.isArray(project.visual_story_plan?.image_paths)
                    ? project.visual_story_plan.image_paths : [];
                const uploadedPaths = aiVisualFiles.map(item => item.path);
                const fallbackPaths = planPaths.length ? planPaths : uploadedPaths;
                fallbackPaths.forEach((path, index) => {
                    const clean = String(path || "").trim();
                    if (clean) orderedI2VPaths[index] = clean;
                });
                (project.local_prompts || []).forEach(row => {
                    const slotIndex = Math.max(0, Number(row?.slot || 1) - 1);
                    const clean = String(row?.image_path || "").trim();
                    if (clean) orderedI2VPaths[slotIndex] = clean;
                });
            }
            const compactI2VPaths = orderedI2VPaths.map(path => String(path || "").trim()).filter(Boolean).slice(0, 4);
            if (isI2va && compactI2VPaths.length) {
                if (typeof shotboard._iamccsMiniMaxSetI2VHardCutSlots !== "function")
                    throw Error("Reload ComfyUI to enable ordered I2VA image-slot injection.");
                shotboard._iamccsMiniMaxSetI2VHardCutSlots({paths:compactI2VPaths});
            } else if (!threeD && !swapChar && !project.omni_preset && uniqueVisualPaths.length) {
                setWidget(shotboard, "image_paths", JSON.stringify(uniqueVisualPaths));
            }
            if (imageOnly) {
                if (typeof shotboard._iamccsMiniMaxSetImageReferences !== "function")
                    throw Error("Reload ComfyUI to enable the image reference injection bridge.");
                shotboard._iamccsMiniMaxSetImageReferences(aiVisualFiles.map(item => item.path));
            }
            const boardMode = String(widget(shotboard, "task_mode")?.value || "").toLowerCase();
            const evolvingExtended = evolving && boardMode === requiredMode;
            // DEFAULT keeps the normal GLOBAL/LOCAL authoring contract.
            // CONTINUOUS deliberately folds the one authored action into GLOBAL.
            // EVOLVING keeps timed actions in its dedicated schedule.
            const queuePrompt = finalGlobalPrompt;
            const injectedResults = [];
            if (isFl2va || imageOnly || swapChar || graytracking || threeD || isLongTake(project)) {
                if (queuePrompt) injectedResults.push(shotboard._iamccsMiniMaxInjectPrompt({
                    prompt:queuePrompt,target:"global",mergePolicy:project.merge_policy
                }));
            } else {
                const localFallbackKeys = {
                    t2va:["shot_list","acting","dialogue","camera"],
                    i2va:["shot_list","acting","dialogue","camera"],
                    ref2va:["detailed_description"],
                    v2va_object_swap:["v2va_interval_edits"],
                    audio_driven:["audio_timed_performance","audio_dialogue_map","audio_visual_sync"],
                    multi_shot_lipsync:["multishot_shot_plan","multishot_dialogue_map","multishot_lip_sync"],
                };
                const localFallback = (localFallbackKeys[project.task_mode] || ["acting","camera"])
                    .map(key => String(project.sections?.[key] || "").trim()).filter(Boolean).join("\n");
                const targetIsGlobal = project.injection_target === "global";
                // REQUEST → GLOBAL + LOCALS is an atomic I2VA authoring action:
                // every ordered image shot still shares the generated GLOBAL,
                // even if the last manual target selection was a local box.
                if ((targetIsGlobal || (isI2va && activeLocals.length)) && queuePrompt) injectedResults.push(shotboard._iamccsMiniMaxInjectPrompt({prompt:queuePrompt,target:"global",mergePolicy:project.merge_policy}));
                else if (!activeLocals.length && (localFallback || queuePrompt)) injectedResults.push(shotboard._iamccsMiniMaxInjectPrompt({prompt:localFallback || queuePrompt,target:project.injection_target,createMissing:true,taskMode:project.task_mode,mergePolicy:project.merge_policy}));
            }

            // A Shotboard rebuild can legitimately replace segment ids while
            // preserving the visible chronological slots. Treat the stable id
            // as first choice and the visible one-based slot as fallback.
            const localResults = evolvingExtended ? [] : activeLocals.map(row =>
                shotboard._iamccsMiniMaxInjectPrompt({prompt:row.prompt,target:`local_${Math.max(1, Number(row.slot) || 1)}`,slotId:row.slot_id || "",strictSlot:true,createMissing:true,taskMode:project.task_mode,mergePolicy:project.merge_policy}));
            injectedResults.push(...localResults);
            if (isFl2va && !continuousOnly && !evolvingExtended && !activeLocals.length && finalLocalPrompt) {
                const requestedLocal = /^local_[1-9][0-9]*$/i.test(String(project.injection_target || ""))
                    ? String(project.injection_target).toLowerCase()
                    : "local_1";
                injectedResults.push(shotboard._iamccsMiniMaxInjectPrompt({
                    prompt:finalLocalPrompt,target:requestedLocal,createMissing:true,taskMode:"fl2va",mergePolicy:project.merge_policy
                }));
            }
            if (!injectedResults.length && !evolvingExtended) throw new Error("No effective GLOBAL or LOCAL prompt is available for injection.");
            let conditioningResult = null;
            if (!swapChar && project.extended_conditioning_policy === "default") {
                conditioningResult = typeof shotboard._iamccsMiniMaxSetConditioningSchedule === "function"
                    ? shotboard._iamccsMiniMaxSetConditioningSchedule({policy:"default"}) : null;
            } else if (boardMode === requiredMode && isLongTake(project)) {
                if (typeof shotboard._iamccsMiniMaxSetConditioningSchedule !== "function") throw new Error("Reload ComfyUI so the Extended AV conditioning bridge is available.");
                let timeline = {};
                try { timeline = JSON.parse(String(widget(shotboard, "timeline_data")?.value || "{}")); } catch {}
                const duration = Number(timeline.duration_seconds || widget(shotboard, "duration_seconds")?.value || 0);
                const fps = Math.max(1, Number(timeline.frame_rate || timeline.fps || widget(shotboard, "frame_rate")?.value || 24));
                const sourceText = project.extended_conditioning_policy === "evolving" ? finalLocalPrompt : "";
                const beats = evolving ? parseEvolvingTimeline(sourceText) : [];
                const requestedDurationSeconds = evolving ? evolvingInjectionDuration(beats, duration, fps) : duration;
                conditioningResult = shotboard._iamccsMiniMaxSetConditioningSchedule({
                    policy:project.extended_conditioning_policy, beats, globalContext:queuePrompt, sourceText, requestedDurationSeconds
                });
            }
            injectStatus.className = "iamccs-pr-inject-status ok";
            const injectedTargets = injectedResults.filter(Boolean).map(r => r.actualTarget);
            const visualStatus = swapChar
                ? (aiVisualFiles.length ? " Picture 1 uses the Prompter identity reference." : " Picture 1 uses the backend reference.")
                : isI2va && compactI2VPaths.length
                ? ` ${compactI2VPaths.length} ordered I2VA image slot(s) synchronized as independent hard-cut shots.`
                : (uniqueVisualPaths.length ? ` ${uniqueVisualPaths.length} visual path(s) synchronized to Shotboard.` : "");
            const durationStatus = conditioningResult?.durationExtended ? ` Take extended to ${conditioningResult.durationSeconds}s.` : "";
            injectStatus.textContent = `Injected into ${injectedTargets.join(", ") || "Extended timed blocks"}.${conditioningResult ? ` Extended AV ${conditioningResult.policy.toUpperCase()} · ${conditioningResult.eventCount} timed event(s).` : ""}${durationStatus}${visualStatus} The editable FINAL GLOBAL/LOCAL text and visible Shotboard boxes are now Queue truth; Queue was not started.`;
            injectBtn.textContent = "INJECTED ✓";
            setTimeout(() => { injectBtn.textContent = "INJECT → SHOTBOARD"; }, 1200);
        } catch (error) {
            injectStatus.className = "iamccs-pr-inject-status error";
            injectStatus.textContent = `Injection failed: ${error?.message || error}`;
        }
    };
    writingButtons.forEach((item, key) => {
        item.onclick = () => {
            project.writing_mode = key;
            renderControls();
            renderPreview();
            commit();
        };
    });
    aiScope.onchange = () => { project.ai_scope = aiScope.value; commit(); };
    aiDirection.addEventListener("input", () => { project.ai_direction = aiDirection.value; commit(); });
    nameInput.addEventListener("input", commit);
    policy.addEventListener("change", commit);
    exampleBtn.onclick = () => loadExample(project.task_mode);
    restoreBtn.onclick = () => {
        const previous = node.properties?.iamccs_prompter_previous;
        if (!previous) { injectStatus.className = "iamccs-pr-inject-status error"; injectStatus.textContent = "No previous Prompter state is available yet."; return; }
        const current = JSON.stringify(project);
        project = safeProject(previous);
        restoreAIVisualFiles();
        node.properties.iamccs_prompter_previous = current;
        renderControls(); renderSections(); commit();
        injectStatus.className = "iamccs-pr-inject-status ok";
        injectStatus.textContent = "Previous Prompter state restored. Press again to toggle back; Queue was not started.";
    };
    resetFinalBtn.onclick = () => {
        snapshotProject("reset final prompt to generated");
        project.final_prompt_override_enabled = false;
        project.final_prompt_override = "";
        project.final_local_prompt_override_enabled = false;
        project.final_local_prompt_override = "";
        renderPreview();
        commit();
    };
    saveBtn.onclick = () => { commit(); downloadProject(project); };
    loadBtn.onclick = () => fileInput.click();
    fileInput.onchange = async () => {
        const file = fileInput.files?.[0];
        if (!file) return;
        try {
            snapshotProject("load project");
            project = safeProject(await file.text());
            restoreAIVisualFiles();
            renderControls();
            renderSections();
            commit();
        } catch (error) {
            alert(`IAMCCS Prompter: invalid project file\n${error?.message || error}`);
        } finally {
            fileInput.value = "";
        }
    };
    copyBtn.onclick = async () => {
        const globalPrompt = effectiveGlobalPrompt(project);
        const localPrompt = effectiveLocalPrompt(project);
        const prompt = canonicalMode(project.task_mode) === "fl2va" && localPrompt
            ? `GLOBAL PROMPT:\n${globalPrompt}\n\nLOCAL PROMPT / TIMELINE:\n${localPrompt}`
            : globalPrompt;
        try {
            await navigator.clipboard.writeText(prompt);
            copyBtn.textContent = "Copied";
            setTimeout(() => { copyBtn.textContent = "Copy Prompt"; }, 900);
        } catch {
            const area = document.createElement("textarea");
            area.value = prompt;
            document.body.appendChild(area);
            area.select();
            document.execCommand("copy");
            area.remove();
        }
    };
    clearBtn.onclick = () => {
        if (!confirm(`Clear all ${MODE_META[project.task_mode].label} boxes?`)) return;
        snapshotProject("clear mode");
        (project.task_mode === "3dref2va" ? threeDFields(project) : MODE_META[project.task_mode].sections).forEach(([key]) => { project.sections[key] = ""; });
        project.final_prompt_override_enabled = false;
        project.final_prompt_override = "";
        project.final_local_prompt_override_enabled = false;
        project.final_local_prompt_override = "";
        renderSections();
        renderPreview();
        commit();
    };

    workspace = createPrompterWorkspace({ root, layout, left, center, right, modeBar, audioPanel, aiPanel,
        references: [addAIImagesBtn, aiImageInput, aiImages, generatedImages, reuseImageBtn], injectBtn, injectStatus });

    const domWidget = node.addDOMWidget("IAMCCS Prompter", "iamccs_prompter", root, { serialize: false });
    const PROMPTER_NODE_SIZE = [1120, 790];
    domWidget.computeSize = () => [1100, 720];
    node.setSize(PROMPTER_NODE_SIZE.slice());
    node.resizable = false;

    // Edits already commit on input. Do not flush UI state during serialization:
    // LiteGraph may be restoring another project's widget values at that point.
    const originalConfigure = node.onConfigure;
    node.onConfigure = function(info) {
        const result = originalConfigure?.call?.(this, info);
        // Restore synchronously: draft saving may run before the next timer.
        project = safeProject(widget(node, "project_data")?.value);
        ++aiModelsRevision;
        restoreAISettings();
        renderAIProviderChrome();
        if (["qwen_native", "lm_studio"].includes(aiProvider.value)) loadAIModels({quiet:true});
        renderControls();
        renderSections();
        // Saved workflows may retain an old oversized node rectangle. Keep the
        // DOM surface flush with the normal node frame instead of leaving a
        // large empty canvas-colored gutter around it.
        if (review()) workspace?.showReview();
        this.setSize(PROMPTER_NODE_SIZE.slice());
        this.setDirtyCanvas?.(true, true);
        return result;
    };

    const originalExecuted = node.onExecuted;
    node.onExecuted = function(message) {
        try { originalExecuted?.apply(this, arguments); } catch {}
        const transcript = Array.isArray(message?.iamccs_audio_transcript) ? message.iamccs_audio_transcript[0] : message?.iamccs_audio_transcript;
        const dialogueTag = Array.isArray(message?.iamccs_h3_dialogue_tag) ? message.iamccs_h3_dialogue_tag[0] : message?.iamccs_h3_dialogue_tag;
        const transcriptionError = Array.isArray(message?.iamccs_audio_transcription_error) ? message.iamccs_audio_transcription_error[0] : message?.iamccs_audio_transcription_error;
        if (pendingAudioInsertion && transcript != null) {
            clearTimeout(audioTranscriptionWatchdog);
            setAudioTranscriptionBusy(false);
            project.audio_transcript = String(transcript || "");
            project.audio_dialogue_tag = String(dialogueTag || "");
            audioTranscriptDraft.value = project.audio_transcript;
            refreshAudioDialogueTag();
            commit();
            const insertion = pendingAudioInsertion;
            pendingAudioInsertion = null;
            let insertedAtSavedCursor = false;
            if (project.audio_dialogue_tag && insertion) {
                activePromptArea = insertion.area;
                activePromptKey = insertion.key;
                insertedAtSavedCursor = insertIntoActiveField(project.audio_dialogue_tag, "", insertion);
            }
            audioStatus.className = `iamccs-pr-ai-status${project.audio_dialogue_tag ? " ok" : " error"}`;
            audioStatus.textContent = project.audio_dialogue_tag
                ? (insertedAtSavedCursor
                    ? `Whisper transcript inserted automatically at the saved ${String(insertion.key || "prompt").toUpperCase()} cursor. Shotboard is unchanged until INJECT.`
                    : "Whisper transcript ready, but the original text field is no longer open. Click inside REQUEST, GLOBAL or LOCAL and insert the saved AUDIO LINE.")
                : (transcriptionError
                    ? `Whisper failed: ${transcriptionError}`
                    : "No usable transcript returned. Check that the connected audio contains audible speech.");
        }
    };

    renderControls();
    renderSections();
    renderAIProviderChrome();
    commit();
    if (review()) workspace?.showReview();
    if (["qwen_native", "lm_studio"].includes(aiProvider.value)) setTimeout(() => loadAIModels({ quiet: true }), 0);
}

app.registerExtension({
    name: "IAMCCS.Prompter.MiniMaxH3",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;
        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            const result = originalCreated?.apply?.(this, arguments);
            // Imported nodes receive their saved ID during configure. Register
            // the DOM widget after that ID exists, as Settings PRO does.
            window.setTimeout(() => {
                try { mountPrompter(this); } catch (error) { console.error("[IAMCCS Prompter] UI mount failed", error); }
            }, 0);
            return result;
        };
    },
});
