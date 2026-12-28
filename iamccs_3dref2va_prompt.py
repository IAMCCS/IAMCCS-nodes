# SPDX-License-Identifier: GPL-3.0-or-later
"""3DREF2VA authoring contracts. No model or sampling dependencies."""
from __future__ import annotations
import re
from collections.abc import Mapping

MODE = "3dref2va"
PREFIX = "three_d_"
LEGACY = "spatial_3d"
METHODS = {
    LEGACY: ("Spatial / existing guide", "Respect the authored guide as the authority for geometry, placement, timing, camera, scale, parallax and occlusions. Interpret only visible/authored spatial evidence; pictures control declared appearance."),
    "blocks_primitives": ("Spatial / Blocks & Primitives", "Treat the primitive proxy as a layout and choreography map: relative dimensions, screen position, depth ordering, entrances, exits, camera trajectory, contacts and timing are fixed by the guide. Rebuild abstract blocks, cylinders and mannequin forms as the requested live-action subjects, objects and environment. Do not copy proxy materials, block edges or labels. Do not invent detailed poses or fingers not encoded by the proxy."),
    "clay": ("Spatial / Clay & untextured", "Treat the untextured clay render as geometry, silhouettes, pose, anatomy, surface volume, motion, contact, shadow direction and camera evidence. Maintain subject scale and occlusion, but replace clay materials, uniform colors and preview lighting with the requested photographic surfaces, fabrics, skin and environment. Reconstruct the scene rather than photographing a clay sculpture unless explicitly requested."),
    "textured": ("Spatial / Textured 3D", "Use the textured guide for spatial continuity, performance, camera and the explicitly requested retained details. Separate the source textures or lighting that should remain from the attributes supplied by each Picture; do not accidentally preserve CG artifacts when the target is live action. Rebuild physically plausible materials and lighting while preserving tracking, scale, contact and shot timing."),
    "facial_3d_gnm": ("Facial / GNM Single", "One head track and exactly one identity Picture. Map <Subject 1> to <Picture 1>. Describe the final photographic subject, opening composition, head movement, eyeline, expression, visible mouth articulation, breathing and light. The tracking render is conditioning, not final on-screen content. Do not name mesh, guide, renderer or marker colors in the caption. Unknown mouth movements are not evidence of words."),
    "multi_face_gnm": ("Facial / GNM Dual", "Exactly two distinct identity Pictures in track order: <Subject 1> binds to <Picture 1> and <Subject 2> to <Picture 2>. Describe each opening screen position independently; preserve the relative placement and head motion, gaze, reactions, speaker/listener behavior and identities. Never swap subjects or infer a transcript from mouth movement. Describe the final scene, not mesh, marker colors or renderer."),
    "hybrid_3d_gnm": ("Hybrid / Spatial + facial", "Experimental one-guide or staged pipeline. A single time-aligned composite preview controls staging, body motion, perspective, camera and visible facial performance. Separate body/camera authority from head angle, gaze and facial expression, with Pictures providing identities and appearance. Respect the shared timing and stable screen geography. Do not assume two independently conditioned video streams or perfect lip synchronization. If body/facial guides are separate, use a separate Face Motion pass; do not claim independent channels in R49."),
}
FACE = {"facial_3d_gnm": 1, "multi_face_gnm": 2}
SECTIONS = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music")
FACE_SECTIONS = ("subject_definitions", "detailed_description", "overall_soundscape", "non_diegetic_music")

def method_id(value):
    value = str(value or LEGACY).strip().lower()
    return value if value in METHODS else LEGACY

def method_fields(method=None):
    return tuple((PREFIX+k,k) for k in (FACE_SECTIONS if method_id(method) in FACE else SECTIONS))

def migrate(project):
    """Import the six legacy R49 fields once; never modify shared REF2VA fields."""
    if project.get("task_mode") != MODE:
        return project
    project["three_d_method"] = method_id(project.get("three_d_method"))
    project["three_d_dialogue"] = str(project.get("three_d_dialogue") or "")
    project["three_d_use_guide_audio"] = bool(project.get("three_d_use_guide_audio", False))
    sections = project.setdefault("sections", {})
    for k in SECTIONS:
        sections.setdefault(PREFIX+k, str(sections.get(k) or ""))
    return project

def writer_contract(method, selected, verified_dialogue=""):
    method = method_id(method)
    base = (
        "You are the IAMCCS 3DREF2VA screenplay compiler. The filmmaker's REQUEST is the content authority. "
        "Return exactly one JSON object with plain string values for these selected fields only: " + repr(selected) + ". "
        "Write production-ready English while retaining exact authored spoken words in their original language. "
        "Use actual supplied Picture references; do not invent unseen identity facts or unavailable media. "
        "Do not invent camera moves, cuts, characters, dialogue, sound or timestamps. "
        "Respect source timing, framing and relative placement. This is one aligned take, not independent chunk authoring. "
        "Use N/A for unrequested sound or music. Return field contents, without headings or markdown. "
    )
    if method in FACE:
        base += ("FACE MOTION native adapter contract: four editable fields. Define each <Subject N> once and bind once to the corresponding <Picture N>. "
                 "The compiler supplies face_motion: and the exact six-line structure, so do not type the trigger or section headings. "
                 "Start detailed_description with intended style and [Shot 1]. Describe both subjects individually when dual. "
                 "Only one continuous shot. Do not use Video or Audio tags in Face Motion caption. "
                 "Use Subject and speaker numbering consistently; <Subject N> (SN) says: <d>[Language] exact words</d>. "
                 "Use dialogue tags only for exact lines in the verified dialogue text below. If it is empty, do not write dialogue tags. "
                 "Keep small mouth movement and complex expression transfer as target behavior, not an accuracy guarantee. "
                 "VERIFIED DIALOGUE (one utterance per line): " + repr(str(verified_dialogue or "")) + ". ")
    else:
        base += ("Use the native six-field REF2VA grammar: subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music. "
                 "Bind <Video 1> as the guide, explicitly separate what is fully_preserved from attribute_transfer supplied by actual Pictures. "
                 "Use one [Shot 1], bind all and only available reference slots. Guide-specific instructions must never override the intended visual finish. "
                 "If no transcript is supplied, do not invent words. ")
    return base + "METHOD: " + METHODS[method][1]

def _field(sections,k):
    return str(sections.get(PREFIX+k, sections.get(k,"")) or "").strip()

def _one_line(s):
    # Preserve exact text inside dialogue tags.
    pieces=re.split(r"(<d>.*?</d>)",s,flags=re.S)
    return "".join(p if i%2 else re.sub(r"\s+"," ",p) for i,p in enumerate(pieces)).strip()

def compile_prompt(method, sections):
    method=method_id(method); keys=FACE_SECTIONS if method in FACE else SECTIONS
    if not any(_field(sections,k) for k in keys):
        return ""
    if method in FACE:
        vals={k:_one_line(_field(sections,k)) or "N/A" for k in keys}
        return "\n".join(("face_motion:", "subject_definitions:", vals["subject_definitions"],
                          "detailed_description: "+vals["detailed_description"],
                          "overall_soundscape: "+vals["overall_soundscape"],
                          "non_diegetic_music: "+vals["non_diegetic_music"]))
    blocks=[]
    for k in keys:
        v=_field(sections,k) or "N/A"
        if k=="summary" and v!="N/A" and not re.match(r"^\[(?:reference generation|keyframe completion|video editing|video continuation|audio reuse|audio reference)(?:\s*\+[^\]]*)?\]",v,re.I):
            v="[reference generation] "+v
        blocks.append(k+":\n"+v)
    return "\n\n".join(blocks)

def validate_caption(method, caption, verified_dialogue=""):
    """Fail closed for malformed Face Motion; keep legacy spatial authored text."""
    method=method_id(method); caption=str(caption or "").strip()
    if not caption:
        raise ValueError("3DREF2VA: write a prompt before injection")
    if method not in FACE:
        headers=re.findall(r"(?m)^(subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)\s*:",caption)
        if headers!=list(SECTIONS):
            raise ValueError("3DREF2VA uses the six ordered native REF2VA fields")
        return caption
    count=FACE[method]; lines=caption.splitlines()
    if (len(lines)!=6 or lines[:2]!=["face_motion:","subject_definitions:"] or
        any(not lines[i].startswith(k+": ") for i,k in [(3,"detailed_description"),(4,"overall_soundscape"),(5,"non_diegetic_music")])):
        raise ValueError("Face Motion requires exactly six logical lines and the face_motion: trigger")
    defs=lines[2]; detail=lines[3].partition(": ")[2]
    targets=list(re.finditer(r"<Subject\s+(\d+)>",defs,re.I))
    if [int(m.group(1)) for m in targets]!=list(range(1,count+1)):
        raise ValueError("Define each subject once, in Picture order")
    for idx,m in enumerate(targets,1):
        segment=defs[m.end():targets[idx].start() if idx<len(targets) else len(defs)]
        if re.findall(r"<Picture\s+(\d+)>",segment,re.I)!=[str(idx)]:
            raise ValueError(f"Subject {idx} must bind once to Picture {idx}")
        if count==2 and not re.search(r"\b(?:initially|at the start|starts?|opening)\b",segment,re.I):
            raise ValueError(f"Describe opening screen position of Subject {idx}")
        if not re.search(rf"<Subject\s+{idx}>",detail,re.I):
            raise ValueError(f"Describe the performance of Subject {idx}")
    if re.findall(r"\[Shot\s+(\d+)\]",detail,re.I)!=["1"]:
        raise ValueError("Face Motion in 3DREF2VA is one [Shot 1] take")
    tags=re.findall(r"<(Picture|Subject|Video|Audio)\s+(\d+)>",caption,re.I)
    if any(k.lower() not in ("picture","subject") or not 1<=int(n)<=count for k,n in tags):
        raise ValueError("Face Motion has an unavailable reference label")
    no_dialogue=re.sub(r"<d>.*?</d>","",caption,flags=re.S)
    if re.search(r"\b(?:facemesh|face\s+mesh|wireframe|tracking\s+markers|gnm|per_person|gnm_studio)\b",no_dialogue,re.I):
        raise ValueError("Describe the photographic result, not the mesh or renderer")
    words=re.findall(r"<d>\[[^\[\]<>\n]+\]\s+(.+?)</d>",detail)
    verified=[x.strip() for x in str(verified_dialogue or "").splitlines() if x.strip()]
    if words!=verified or caption.count("<d>")!=len(words) or caption.count("</d>")!=len(words):
        raise ValueError("Face Motion dialogue must match the verified dialogue lines exactly")
    speakers=re.findall(r"<Subject\s+(\d+)>\s*\(S(\d+)\)\s*(?:says|sings)\s*:\s*<d>",detail,re.I)
    if len(speakers)!=len(words) or any(a!=b for a,b in speakers):
        raise ValueError("Use the matching Subject N (SN) says: dialogue syntax")
    return caption

def resource_contract(project, prompt):
    method=method_id(project.get("three_d_method"))
    files=[dict(x) for x in (project.get("ai_visual_files") or []) if isinstance(x,dict) and x.get("path")]
    if len(files)>4:
        raise ValueError("Native REF2VA accepts at most four Picture slots")
    if method in FACE and files and len(files)!=FACE[method]:
        raise ValueError(f"Face Motion requires exactly {FACE[method]} identity Picture(s)")
    roles=(project.get("ai_visual_roles") or {}).get("global",{})
    return {"method":method, "picture_count":FACE.get(method), "files":files,
            "roles":roles if isinstance(roles,dict) else {},
            "video":project.get("edit_video") if isinstance(project.get("edit_video"),dict) else None,
            "video_source":project.get("edit_video_source","auto"),
            "guide_audio":bool(project.get("three_d_use_guide_audio",False)),
            "prompt":prompt,"verified_dialogue":str(project.get("three_d_dialogue") or "")}

def uploaded_guide(contract):
    source = contract.get("video_source", "auto")
    if source not in ("auto", "prompter", "backend"):
        raise ValueError("3DREF2VA: invalid video source")
    video = contract.get("video")
    has_upload = isinstance(video, dict) and bool(video.get("path"))
    if source == "prompter" and not has_upload:
        raise ValueError("3DREF2VA: add the Prompter guide or select Backend")
    return video if has_upload and source != "backend" else None


def prepare_media(contract, plan, task_override, images, roles, video, audio,
                  is_tensor, load_picture, load_video):
    """Use one native REF2VA video reference and ordered active pictures."""
    if plan.get("task_mode") != "ref2va" or task_override not in ("from_shotboard", "ref2va"):
        raise ValueError("3DREF2VA requires native REF2VA in H3 Settings PRO and CineInfo")
    if plan.get("fasth3_omni", {}).get("enabled"):
        raise ValueError("3DREF2VA uses native REF2VA, not Omni")
    if plan.get("reference_video_role") != "motion_camera":
        raise ValueError("3DREF2VA requires the Motion / Camera video reference role")
    method = method_id(contract.get("method"))
    prompt = validate_caption(method, plan.get("global_prompt") or contract.get("prompt"), contract.get("verified_dialogue"))
    roles = list(roles)
    configured = plan.get("reference_roles") or []
    roles = [configured[i] if i < len(configured) else role for i, role in enumerate(roles)]
    images = list(images)
    files = contract.get("files") or []
    if len(files) > 4:
        raise ValueError("3DREF2VA accepts at most four Pictures")
    for i, item in enumerate(files):
        if roles[i] == "disabled":
            continue
        images[i] = load_picture(item)
        if not is_tensor(images[i]):
            raise ValueError(f"3DREF2VA: Picture {i+1} is unavailable; replace the file")
    active = [i+1 for i,(image,role) in enumerate(zip(images,roles)) if role != "disabled" and is_tensor(image)]
    if method in FACE:
        expected = list(range(1, FACE[method]+1))
        if active != expected or any(roles[i-1] != "subject_identity" for i in expected):
            raise ValueError(f"Face Motion requires exactly {len(expected)} active identity Picture(s), in track order starting at slot 1")
    elif method != LEGACY:
        for i in re.findall(r"<Picture\s+(\d+)>", prompt, re.I):
            if int(i) not in active:
                raise ValueError(f"3DREF2VA: prompt refers to unavailable Picture {i}")
    guide = uploaded_guide(contract)
    if guide:
        if int(plan.get("fps",24) or 24) != 24:
            raise ValueError("Prompter guide loading uses the native H3 24 fps path")
        duration = float(plan.get("effective_duration_seconds") or plan.get("requested_duration_seconds") or 0)
        loaded = load_video(guide, duration=duration)
        video, audio = loaded.get("video"), loaded.get("audio")
    if not is_tensor(video):
        raise ValueError("3DREF2VA: connect a video guide or upload one in the Prompter")
    if not contract.get("guide_audio"):
        audio = None
    return images, roles, video, audio
