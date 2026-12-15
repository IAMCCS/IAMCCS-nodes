import {app} from "../../scripts/app.js";
import {api} from "../../scripts/api.js";

const type = "IAMCCS_FrameDesignerEasyV3";
const sizes = [[1536,1024],[1024,1536],[1536,1536],[1920,1088],[1088,1920],[2304,960],[2048,2048]];

function install(node) {
 if (node.easyView || !node.graph || !node.addDOMWidget) return;
 const field = name => node.widgets?.find(w => w.name === name);
 if (!field("mode") || !field("image")) return;
 const read = name => field(name).value;
 const set = (name,value) => {
  const w = field(name);
  if(w.value === value) return;
  w.value = value;
  w.callback?.(value);
  node.graph?.change();
 };
 for (const w of node.widgets) {
  w.hidden = true;
  w.type = "hidden";
  w.computeSize = () => [0,-4];
  w.draw = () => {};
  w.options = {...w.options,hidden:true};
 }
 const host = document.createElement('div');
 host.style.cssText = "width:100%;height:100%;overflow:auto";
 const root = host.attachShadow({mode:'open'});
 const el = key => root.getElementById(key);
 root.innerHTML = `<style>
 :host{display:block;color-scheme:dark;font:16px/1.35 "Bahnschrift","Segoe UI",sans-serif;color:#eef6f7}
 *{box-sizing:border-box;border-radius:0;min-width:0}
 [hidden]{display:none!important}
 main{background:#0d1418;height:100%;min-height:470px;display:flex;flex-direction:column;border:1px solid #46565e}
 header,footer,section{display:flex;align-items:stretch;gap:1px;flex-wrap:wrap;background:#38484f}
 b,button,label,select{background:#19262c;border:0;color:inherit;padding:12px 16px;font:600 15px/1.35 "Bahnschrift","Segoe UI",sans-serif;text-transform:uppercase;letter-spacing:.065em}
 b{background:#11191d;font-size:19px;letter-spacing:-.02em}span{color:#80dfda}small{color:#b4c5cb;font:14px Consolas,monospace}
 button,select{cursor:pointer;flex:1}
 button:hover{background:#2b4047}
 button[aria-pressed=true],#run:enabled{color:#101518;background:#ffbc64}
 button:active,#run:active{box-shadow:inset 0 0 0 3px #ffffff90}
 button:disabled{color:#92a3ab;cursor:default}
 textarea{border:1px solid #40545f;background:#10181d;color:inherit;margin:12px;padding:13px;font:18px/1.45 "Segoe UI",sans-serif;resize:vertical;min-height:92px}
 textarea:focus,button:focus-visible,select:focus-visible{outline:2px solid #7fd8d4}
 figure{margin:12px;flex:1;min-height:154px;position:relative;background:#090e10;border:1px solid #27363d;display:grid;place-items:center}
 img{position:absolute;width:100%;height:100%;object-fit:contain}
 output{padding:12px;flex:2;min-width:220px;background:#142025;overflow-wrap:anywhere;color:#b5c7ce}
 </style>
 <main><header><b>FRAME<span>DESIGNER</span> &nbsp; <small>EASY V3</small></b><button id="Create">Create</button><button id="Edit">Edit</button></header>
 <textarea id="prompt" aria-label="Prompt" rows="3"></textarea>
 <section><button id="magic"></button><select id="size" aria-label="Resolution"></select>
 <button id="upload">Load image</button><input id="file" type="file" accept="image/png,image/jpeg,image/webp" hidden></section>
 <figure><small id="hint"></small><img id="image" hidden alt="Frame preview"></figure>
 <footer><output id="message"></output><button id="run">Generate</button></footer></main>`;
 for(const name of ["pointerdown","mousedown","keydown","keyup","wheel","dblclick"])host.addEventListener(name,e=>e.stopPropagation());
 const widget = node.addDOMWidget("FrameDesigner Easy","iamccs_easy_v3",host,{serialize:false});
 widget.computeSize = () => [860,620];
 node.setSize([Math.max(920,node.size[0]),Math.max(800,node.size[1])]);
 const role = name => node.graph?._nodes?.find(n=>n.properties?.easyRole===name);
 const edit = () => read('mode')==='Edit';
 const status = text => el("message").textContent=text;
 const show = file => {
  el("image").hidden=!file;
  el("hint").hidden=!!file;
  if(file) el("image").src=api.apiURL('/view?'+new URLSearchParams(file));
  else el("image").removeAttribute("src");
 };
 const valid = () => read("prompt").trim() && (!edit()||read("image"));
 let loading=false,queued=false;
 function update(){
  el("run").disabled=loading||queued||!valid();
  status(loading?'Uploading image…':queued?'Queued in ComfyUI':edit()&&!read("image")?'Load a source image.':
   !read("prompt").trim()?'Write a prompt to begin.':edit()?'Source size / Random seed':'Ready / Random seed');
 }
 function refresh(){
  for(const key of ["Create","Edit"])el(key).setAttribute("aria-pressed",String(read("mode")===key));
  el("magic").setAttribute("aria-pressed",String(!!read("magic")));
  el("magic").textContent="Magic Prompt / "+(read("magic")?"On":"Off");
  el("prompt").value=read("prompt");
  el("prompt").placeholder=edit()?"Describe the change to image 1 and what should stay the same.":"Describe a subject, action, setting and light in one natural sentence.";
  el("size").hidden=edit();el("upload").hidden=!edit();
  el("size").replaceChildren();
  for(const [w,h] of sizes)el("size").add(new Option(w+' × '+h,w+'x'+h));
  const size=read('width')+'x'+read('height');
  el("size").value=size;
  if(!el("size").value){el("size").add(new Option(size,size));el("size").value=size}
  el("hint").textContent=edit()?'SOURCE IMAGE':'FRAME PREVIEW';
  show(edit()&&read("image")?{filename:read("image"),type:"input"}:null);
  update();
 }
 for(const key of ["Create","Edit"])el(key).onclick=()=>{
  if(read("mode")===key||loading||queued)return;
  const drafts=node.properties.easyDrafts??={};
  drafts[read("mode")]=read("prompt");
  set("mode",key);set("prompt",drafts[key]||'');refresh();
 };
 el("magic").onclick=()=>{set("magic",!read("magic"));refresh()};
 el("prompt").oninput=e=>{set("prompt",e.target.value);update()};
 el("size").onchange=e=>{
  const [w,h]=e.target.value.split('x').map(Number);
  set("width",w);set("height",h);refresh();
 };
 el("upload").onclick=()=>el("file").click();
 el("file").onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  e.target.value='';loading=true;update();
  try{
   const body=new FormData();body.append("image",f);body.append("type","input");
   const response=await api.fetchApi("/upload/image",{method:"POST",body});
   if(!response.ok)throw Error("Upload failed. Check the image file.");
   const data=await response.json();
   if(!data.name)throw Error("Missing file name.");
   set("image",[data.subfolder,data.name].filter(Boolean).join("/"));
   loading=false;refresh();
  }catch(error){loading=false;update();status(error.message)}
 };
 el("run").onclick=async()=>{
  const save=role('save'),noise=role('noise');
  if(!save||!noise){status("Open the supplied Easy V3 workflow.");return}
  queued=true;show(null);update();
  const seed=noise.widgets.find(w=>w.name==='noise_seed');
  if(seed)seed.value=crypto.getRandomValues(new Uint32Array(2)).reduce((a,b)=>a*2097152+(b>>>11));
  try{
   if(await app.queuePrompt(0,1,[String(save.id)])===false)throw Error("Queue rejected. Check model loaders.");
  }catch(error){queued=false;update();status(error.message)}
 };
 const output=({detail})=>{
  if(node.graph!==app.graph||String(detail.node)!==String(role('save')?.id))return;
  const frame=detail.output?.images?.[0];
  if(frame){queued=false;update();show({filename:frame.filename,subfolder:frame.subfolder||'',type:frame.type||'output'});status('Saved / '+frame.filename)}
 };
 const failed=()=>{if(queued){queued=false;update();status('Run stopped. Check ComfyUI for details.')}};
 const events={executed:output,execution_error:failed,execution_interrupted:failed};
 for(const [key,fn] of Object.entries(events))api.addEventListener(key,fn);
 const old=node.onRemoved;
 node.onRemoved=function(...args){
  for(const [key,fn] of Object.entries(events))api.removeEventListener(key,fn);
  return old?.apply(this,args);
 };
 node.easyView=refresh;
 refresh();
}

app.registerExtension({
 name:"IAMCCS.Nodes.FrameDesignerEasyV3",
 nodeCreated(node){if(node.comfyClass===type)setTimeout(()=>install(node),0)},
 loadedGraphNode(node){if(node.comfyClass===type)setTimeout(()=>node.easyView?node.easyView():install(node),0)}
});


// Only the supplied FrameDesigner graphs opt in. Never change ComfyUI's locale,
// widget names, prompt keys or values.
const fields = {
  unet_name: "Model", weight_dtype: "Weight type", clip_name: "Text encoder",
  type: "Type", device: "Device", vae_name: "VAE", lora_name: "LoRA",
  strength_model: "Model strength", strength_clip: "CLIP strength",
  sampler_name: "Sampler", noise_seed: "Noise seed", control_after_generate: "After generation",
  steps: "Steps", width: "Width", height: "Height", mu: "Mu", std: "Std", alpha: "Alpha",
  filename_prefix: "Filename prefix", change_threshold: "Change threshold",
  blur: "Blur", feather: "Feather", shade_match: "Match shades", image: "Image",
  upload: "Choose image", mode: "Mode", prompt: "Prompt", magic_seed: "Magic seed",
  canvas_first: "Canvas first", max_length: "Max length", temperature: "Temperature",
  top_k: "Top K", top_p: "Top P"
};
app.registerExtension({
  name: "IAMCCS.Nodes.FrameDesigner.Easy.EnglishLabels",
  loadedGraphNode(node) {
    if (node.properties?.iamccsEnglish !== "Easy") return;
    for (const widget of node.widgets ?? []) {
      if (Object.hasOwn(fields, widget.name) && widget.type !== "hidden") {
        widget.label = fields[widget.name];
      }
    }
  }
});
