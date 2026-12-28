// SPDX-License-Identifier: GPL-3.0-or-later
export const THREE_D_MODE = "3dref2va";
export const THREE_D_LEGACY = "spatial_3d";
export const THREE_D_KEYS = ["subject_definitions","summary","retention_analysis","detailed_description","overall_soundscape","non_diegetic_music"];
export const FACE_KEYS = ["subject_definitions","detailed_description","overall_soundscape","non_diegetic_music"];
export const FACE_COUNTS = {facial_3d_gnm:1,multi_face_gnm:2};
export const THREE_D_METHODS = {
  "spatial_3d": [
    "Spatial / existing guide",
    "Respect the authored guide as the authority for geometry, placement, timing, camera, scale, parallax and occlusions. Interpret only visible/authored spatial evidence; pictures control declared appearance."
  ],
  "blocks_primitives": [
    "Spatial / Blocks & Primitives",
    "Treat the primitive proxy as a layout and choreography map: relative dimensions, screen position, depth ordering, entrances, exits, camera trajectory, contacts and timing are fixed by the guide. Rebuild abstract blocks, cylinders and mannequin forms as the requested live-action subjects, objects and environment. Do not copy proxy materials, block edges or labels. Do not invent detailed poses or fingers not encoded by the proxy."
  ],
  "clay": [
    "Spatial / Clay & untextured",
    "Treat the untextured clay render as geometry, silhouettes, pose, anatomy, surface volume, motion, contact, shadow direction and camera evidence. Maintain subject scale and occlusion, but replace clay materials, uniform colors and preview lighting with the requested photographic surfaces, fabrics, skin and environment. Reconstruct the scene rather than photographing a clay sculpture unless explicitly requested."
  ],
  "textured": [
    "Spatial / Textured 3D",
    "Use the textured guide for spatial continuity, performance, camera and the explicitly requested retained details. Separate the source textures or lighting that should remain from the attributes supplied by each Picture; do not accidentally preserve CG artifacts when the target is live action. Rebuild physically plausible materials and lighting while preserving tracking, scale, contact and shot timing."
  ],
  "facial_3d_gnm": [
    "Facial / GNM Single",
    "One head track and exactly one identity Picture. Map <Subject 1> to <Picture 1>. Describe the final photographic subject, opening composition, head movement, eyeline, expression, visible mouth articulation, breathing and light. The tracking render is conditioning, not final on-screen content. Do not name mesh, guide, renderer or marker colors in the caption. Unknown mouth movements are not evidence of words."
  ],
  "multi_face_gnm": [
    "Facial / GNM Dual",
    "Exactly two distinct identity Pictures in track order: <Subject 1> binds to <Picture 1> and <Subject 2> to <Picture 2>. Describe each opening screen position independently; preserve the relative placement and head motion, gaze, reactions, speaker/listener behavior and identities. Never swap subjects or infer a transcript from mouth movement. Describe the final scene, not mesh, marker colors or renderer."
  ],
  "hybrid_3d_gnm": [
    "Hybrid / Spatial + facial",
    "Experimental one-guide or staged pipeline. A single time-aligned composite preview controls staging, body motion, perspective, camera and visible facial performance. Separate body/camera authority from head angle, gaze and facial expression, with Pictures providing identities and appearance. Respect the shared timing and stable screen geography. Do not assume two independently conditioned video streams or perfect lip synchronization. If body/facial guides are separate, use a separate Face Motion pass; do not claim independent channels in R49."
  ]
};
export const threeDMethod = v => Object.hasOwn(THREE_D_METHODS,String(v||"").toLowerCase()) ? String(v).toLowerCase() : THREE_D_LEGACY;
export const isFaceMotion = m => Object.hasOwn(FACE_COUNTS,threeDMethod(m));
const hints = {
 subject_definitions:"Map only actual pictures, subjects and their roles.",
 summary:"A concise continuous reference-generated shot.",
 retention_analysis:"Separate geometry, camera and performance authority from appearance transfer.",
 detailed_description:"One chronological [Shot 1]; stage the desired photographic result.",
 overall_soundscape:"Only authored sound and verified dialogue policy.",
 non_diegetic_music:"Only the requested score, or N/A."
};
export function threeDFields(p) {
 const m=threeDMethod(p?.three_d_method);
 return (isFaceMotion(m)?FACE_KEYS:THREE_D_KEYS).map(k=>["three_d_"+k,k,
  isFaceMotion(m)&&k==="subject_definitions" ? "One definition per identity, in Picture order; dual: each opening screen position." :
  isFaceMotion(m)&&k==="detailed_description" ? "Intended photographic style + [Shot 1], subject performance, gaze and expression; exact verified dialogue only." : hints[k]]);
}
export function normalizeThreeD(p,parsed=p){
 if (p.task_mode!==THREE_D_MODE && !parsed.three_d_method) return p;
 p.three_d_method=threeDMethod(parsed.three_d_method);
 p.three_d_dialogue=String(parsed.three_d_dialogue||"");
 p.three_d_use_guide_audio=parsed.three_d_use_guide_audio===true;
 p.three_d_drafts=parsed.three_d_drafts&&typeof parsed.three_d_drafts==="object"?{...parsed.three_d_drafts}:{};
 if(p.task_mode===THREE_D_MODE) for(const k of THREE_D_KEYS) if(!Object.hasOwn(p.sections,"three_d_"+k))p.sections["three_d_"+k]=String(p.sections[k]||"");
 return p;
}
export function switchThreeD(p,next){
 normalizeThreeD(p);
 const before=threeDMethod(p.three_d_method),after=threeDMethod(next);
 if(before===after)return;
 p.three_d_drafts[before]={sections:Object.fromEntries(THREE_D_KEYS.map(k=>[k,String(p.sections["three_d_"+k]||"")])),dialogue:p.three_d_dialogue||"",overrideEnabled:!!p.final_prompt_override_enabled,override:String(p.final_prompt_override||"")};
 const draft=p.three_d_drafts[after]||{};
 p.three_d_method=after;
 for(const k of THREE_D_KEYS)p.sections["three_d_"+k]=String(draft.sections?.[k]||"");
 p.three_d_dialogue=String(draft.dialogue||"");p.final_prompt_override_enabled=!!draft.overrideEnabled;p.final_prompt_override=String(draft.override||"");
}
export function composeThreeD(p) {
 const v=k=>String(p.sections?.["three_d_"+k]??p.sections?.[k]??"").trim(), m=threeDMethod(p.three_d_method),face=isFaceMotion(m);
 const keys=face?FACE_KEYS:THREE_D_KEYS;
 if(!keys.some(k=>v(k)))return "";
 if(face){const one=s=>s.split(/(<d>.*?<\/d>)/gs).map((part,i)=>i%2?part:part.replace(/\s+/g," ")).join("").trim()||"N/A";return ["face_motion:","subject_definitions:",one(v("subject_definitions")),"detailed_description: "+one(v("detailed_description")),"overall_soundscape: "+one(v("overall_soundscape")),"non_diegetic_music: "+one(v("non_diegetic_music"))].join("\n")}
 return keys.map(k=>{let b=v(k)||"N/A";if(k==="summary"&&b!=="N/A"&&!/^\[(?:reference generation|keyframe completion|video editing|video continuation|audio reuse|audio reference)(?:\s*\+[^\]]*)?\]/i.test(b))b="[reference generation] "+b;return k+":\n"+b}).join("\n\n");
}
export function validateThreeD(p,prompt){
 const m=threeDMethod(p.three_d_method),count=FACE_COUNTS[m],s=String(prompt||"").trim();
 if(!s)throw Error("3DREF2VA: write a prompt before injection");
 if(!count){const headers=[...s.matchAll(/^(subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)\s*:/gm)].map(x=>x[1]);if(headers.join()!==THREE_D_KEYS.join())throw Error("3DREF2VA uses six ordered native REF2VA fields");return s}
 const lines=s.split(/\r?\n/);if(lines.length!==6||lines[0]!=="face_motion:"||lines[1]!=="subject_definitions:"||!lines[3].startsWith("detailed_description: ")||!lines[4].startsWith("overall_soundscape: ")||!lines[5].startsWith("non_diegetic_music: "))throw Error("Face Motion requires exactly six logical lines and the face_motion: trigger");
 const defs=lines[2],detail=lines[3].slice("detailed_description: ".length),subs=[...defs.matchAll(/<Subject\s+(\d+)>/gi)];
 if(subs.map(a=>+a[1]).join()!==Array.from({length:count},(_,i)=>i+1).join())throw Error("Define each subject once, in Picture order");
 subs.forEach((match,i)=>{const segment=defs.slice(match.index+match[0].length,subs[i+1]?.index??defs.length);if([...segment.matchAll(/<Picture\s+(\d+)>/gi)].map(a=>a[1]).join()!==String(i+1))throw Error("Subject must bind once to the corresponding Picture");if(count===2&&!/\b(?:initially|at the start|starts?|opening)\b/i.test(segment))throw Error("Describe each opening screen position");if(!new RegExp("<Subject\\s+"+(i+1)+">","i").test(detail))throw Error("Describe each subject performance")});
 if([...detail.matchAll(/\[Shot\s+(\d+)\]/gi)].map(a=>a[1]).join()!=="1")throw Error("Face Motion is one [Shot 1] take");
 for(const a of s.matchAll(/<(Picture|Subject|Video|Audio)\s+(\d+)>/gi))if(!["picture","subject"].includes(a[1].toLowerCase())||+a[2]<1||+a[2]>count)throw Error("Face Motion has an unavailable reference label");
 if(/\b(?:facemesh|face\s+mesh|wireframe|tracking\s+markers|gnm|per_person|gnm_studio)\b/i.test(s.replace(/<d>.*?<\/d>/gs,"")))throw Error("Describe the photograph, not the mesh or renderer");
 const words=[...detail.matchAll(/<d>\[[^\[\]<>\n]+\]\s+(.+?)<\/d>/g)].map(a=>a[1]),verified=String(p.three_d_dialogue||"").split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
 if(JSON.stringify(words)!==JSON.stringify(verified)||[...s.matchAll(/<d>/g)].length!==words.length||[...s.matchAll(/<\/d>/g)].length!==words.length)throw Error("Face Motion dialogue must match verified dialogue lines exactly");
 const speakers=[...detail.matchAll(/<Subject\s+(\d+)>\s*\(S(\d+)\)\s*(?:says|sings)\s*:\s*<d>/gi)];if(speakers.length!==words.length||speakers.some(a=>a[1]!==a[2]))throw Error("Use matching Subject N (SN) says: dialogue syntax");
 return s;
}

export function threeDExample(method) {
 const m=threeDMethod(method);
 if(isFaceMotion(m)){
  return m==="facial_3d_gnm" ? {
   subject_definitions:"<Subject 1> is the woman from <Picture 1>, seated near a window.",
   detailed_description:"Naturalistic close-up, soft daylight. [Shot 1] <Subject 1> looks down, breathes, lifts her eyes toward the window, and lets a hesitant smile fade.",
   overall_soundscape:"Quiet room tone and breathing.",non_diegetic_music:"N/A"
  } : {
   subject_definitions:"<Subject 1> is the woman from <Picture 1>, initially screen left. <Subject 2> is the man from <Picture 2>, initially screen right.",
   detailed_description:"Restrained live-action two-shot inside an empty railway café. [Shot 1] <Subject 1> glances at <Subject 2> and then lowers her gaze. <Subject 2> turns toward her, holds the look and slowly relaxes his jaw.",
   overall_soundscape:"Distant railway ambience and room tone.",non_diegetic_music:"N/A"
  };
 }
 const examples={
  spatial_3d:["A quiet continuous walk through a station.","The guide owns staging, motion, perspective and camera; the picture owns appearance.","[Shot 1] The traveller from <Picture 1> crosses the station, keeping the authored pace and camera relationship."],
  blocks_primitives:["A traveller crosses a courtyard as the camera moves past a column.","Fully preserve the layout, screen paths, depth and camera from <Video 1>. Transfer photographic identity and clothing from <Picture 1>; reconstruct the primitive architecture as stone.","[Shot 1] The traveller crosses the limestone courtyard. The foreground column occludes her at the guide's authored moment; she reappears in the same trajectory."],
  clay:["A dancer passes through a shaft of daylight.","Fully preserve body proportions, pose, silhouettes, foot contact and camera from <Video 1>. Transfer real skin and garment appearance from <Picture 1>; replace clay surface and preview lighting.","[Shot 1] The dancer turns slowly, her wool coat following the visible body movement, and plants her foot at the same moment as the guide."],
  textured:["An old fisherman stands beside a moored boat.","Keep the boat geometry, waterline, staging and camera from <Video 1>. Retain the requested timber pattern, transfer the fisherman's identity from <Picture 1>, and replace CG lighting with photographic overcast light.","[Shot 1] The camera tracks past the boat as the fisherman looks toward the quay; preserve the boat's position and parallax."],
  hybrid_3d_gnm:["A traveller pauses at a doorway and reacts to a sound.","Keep body position, camera, contact and visible head angle and expression from the single aligned <Video 1>. Transfer identity and costume from <Picture 1>.","[Shot 1] The traveller reaches the doorway and stops, looks toward the far room, then lowers her eyes as her shoulders settle. Preserve the shared timing."],
 };
 const a=examples[m];
 return {subject_definitions:"<Subject 1> is the performer from <Picture 1>. <Video 1> defines the authored motion and camera.",summary:a[0],retention_analysis:a[1],detailed_description:a[2],overall_soundscape:"Natural location ambience.",non_diegetic_music:"N/A"};
}
