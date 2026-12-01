// SPDX-License-Identifier: GPL-3.0-or-later
import { app } from '/scripts/app.js';
import { api } from '/scripts/api.js';
import { openSubjectPicker } from './iamccs_graytracker_picker.js';

const kind=node=>String(node?.comfyClass||node?.type||'');
const widget=(node,name)=>node?.widgets?.find(item=>item.name===name);
function linkSource(node,name) {
  const input=node?.inputs?.find(port=>port.name===name), graph=node?.graph;
  const link=graph?.links?.[input?.link];
  return link?graph.getNodeById(link.origin_id??link[1]):null;
}
function upstream(node) {
  const result=[],seen=new Set(),pending=[node];
  while(pending.length){const item=pending.pop();if(!item||seen.has(item.id))continue;seen.add(item.id);result.push(item);for(const input of item.inputs||[])pending.push(linkSource(item,input.name));}
  return result;
}
function setting(node,name,value) {
  const item=widget(node,name);if(!item)throw new Error(`Missing editable field ${name}.`);
  item.value=value;item.callback?.(value);
  node.setDirtyCanvas?.(true,true);node.graph?.change?.();
}
export function pointsFromJSON(text,normalized,width,height) {
  const list=JSON.parse(String(text||'[]'));
  if(!Array.isArray(list))throw new Error('SAM points must be a JSON list.');
  return list.map(p=>{const x=Number(normalized?p[0]:p.x/Math.max(1,width-1)),y=Number(normalized?p[1]:p.y/Math.max(1,height-1));if(!Number.isFinite(x)||!Number.isFinite(y)||x<0||x>1||y<0||y>1)throw new Error('Existing SAM points are outside the selected processed frame.');return [x,y];});
}
export function pixelPoints(points,width,height) {return points.map(([x,y])=>({x:Math.round(x*(width-1)),y:Math.round(y*(height-1))}));}
function videoSources(nodes) {
  return nodes.filter(n=>['VHS_LoadVideo','VHS_LoadVideoPath'].includes(kind(n))).map(node=>{
    const value=name=>widget(node,name)?.value;
    const name=String(value('video')||'');if(!name)return null;
    if(kind(node)==='VHS_LoadVideoPath')throw new Error('Select the source with VHS Load Video from the input folder for visual SAM picking. Absolute video paths are not exposed to the browser.');
    let width=Number(value('custom_width')||0),height=Number(value('custom_height')||0);
    const legacy=/^(\d+)x(\d+)$/.exec(String(value('force_size')||''));if(legacy){width=Number(legacy[1]);height=Number(legacy[2]);}
    if(!width||!height)throw new Error('Set both source Custom width and Custom height before placing SAM points, so the processed canvas is unambiguous.');
    const fps=Number(value('force_rate')||0),skip=Number(value('skip_first_frames')||0);
    if(skip&&!fps)throw new Error('Set Force rate before placing points on a trimmed clip.');
    const parts=name.replaceAll('\\','/').split('/'),filename=parts.pop();
    return {node,label:`${node.title||kind(node)} · ${name}`,width,height,start:skip/(fps||1),url:api.apiURL('/view?'+new URLSearchParams({filename,subfolder:parts.join('/'),type:'input'}))};
  }).filter(Boolean);
}
function readLinkedPoints(sam,name,source) {
  const primitive=linkSource(sam,name);
  if(!primitive)return [];
  const text=widget(primitive,'value');
  if(!text)throw new Error('The connected SAM coordinate node is not an editable String node. Keep its own point editor.');
  return pointsFromJSON(text.value,false,source.width,source.height);
}
function writeLinkedPoints(sam,name,points,source) {
  let primitive=linkSource(sam,name);
  if(!primitive&&points.length){
    primitive=LiteGraph.createNode('PrimitiveStringMultiline');
    if(!primitive)throw new Error('PrimitiveStringMultiline is required to store SAM coordinates.');
    primitive.title=name==='coordinates_positive'?'SAM KEEP POINTS / visual selection':'SAM EXCLUDE POINTS / visual selection';
    primitive.pos=[sam.pos[0]-380,sam.pos[1]+(name==='coordinates_positive'?0:260)];sam.graph.add(primitive);
    primitive.connect(0,sam,sam.inputs.findIndex(p=>p.name===name));
  }
  if(primitive)setting(primitive,'value',JSON.stringify(pixelPoints(points,source.width,source.height)));
}

export function openGrayTrackerSubjectPicker(node,options={}) {
  const pro=kind(node)==='IAMCCS_ShotboardH3SettingsPro';
  const nodes=options.nodes||upstream(node);
  const sam=pro?null:linkSource(node,'foreground_masks');
  if(!pro&&kind(sam)!=='Sam2Segmentation')throw new Error('Connect Sam2Segmentation masks to GrayTracker to edit its initial subject points.');
  const sources=videoSources(nodes);
  return openSubjectPicker({sources,
    parent:document.fullscreenElement||document.body,
    readPoints:source=>pro?{
      positive:pointsFromJSON(widget(node,'h3_graytracking_positive_points')?.value,true,source.width,source.height),
      negative:pointsFromJSON(widget(node,'h3_graytracking_negative_points')?.value,true,source.width,source.height)
    }:{positive:readLinkedPoints(sam,'coordinates_positive',source),negative:readLinkedPoints(sam,'coordinates_negative',source)},
    applyPoints:(points,source)=>{
      if(pro){for(const [key,suffix] of [['positive','positive_points'],['negative','negative_points']]){
        const name='h3_graytracking_'+suffix;
        if(options.setValue)options.setValue(name,JSON.stringify(points[key]));else setting(node,name,JSON.stringify(points[key]));
      }} else {for(const [key,name] of [['positive','coordinates_positive'],['negative','coordinates_negative']])writeLinkedPoints(sam,name,points[key],source);}
    },
    previewGuide:options.previewGuide||(!pro?async()=>{
      const target=node.graph?._nodes?.find(n=>kind(n)==='VHS_VideoCombine'&&linkSource(n,'images')===node);
      if(!target)throw new Error('Connect GrayTracker images to a VHS Video Combine guide preview first.');
      const result=await app.queuePrompt(0,1,[String(target.id)]);if(result===false)throw new Error('Guide preparation was rejected. Inspect the ComfyUI error.');
    }:null)
  });
}

app.registerExtension({
  name:'IAMCCS.GrayTracker.SubjectPicker',
  async beforeRegisterNodeDef(nodeType,nodeData){
    if(nodeData.name!=='IAMCCS_GrayTracker')return;
    const previous=nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated=function(){
      const result=previous?.apply(this,arguments);
      const button=this.addWidget('button','SELECT SAM SUBJECT / visual points',null,()=>{
        try{openGrayTrackerSubjectPicker(this);}catch(error){
          const toast=app.extensionManager?.toast;
          if(toast?.add)toast.add({severity:'error',summary:'GrayTracker subject picker',detail:error.message,life:7000});
          else window.alert('GrayTracker subject picker: '+error.message);
        }
      },{serialize:false});
      button.serialize=false;
      return result;
    };
  }
});
