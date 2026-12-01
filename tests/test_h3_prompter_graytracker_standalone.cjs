const fs=require('node:fs');const vm=require('node:vm');const assert=require('node:assert/strict');const path=require('node:path');
const text=fs.readFileSync(path.join(__dirname,'../web/iamccs_prompter_ui.js'),'utf8');
const start=text.indexOf('    const graytrackingSettings =');const end=text.indexOf('    const graytrackingDirection =',start);
const fragment=text.slice(start,end)+'\nthis.read=graytrackingMarkers;this.write=setGraytrackingMarkers;';
const native={type:'IAMCCS_GrayTracker',widgets:[{name:'mode',value:'gray_only'}]};
let nodes=[native];const state={project:{graytracking_markers:true},editGraphNodes:()=>nodes,nodeType:n=>n.type,
widget:(n,k)=>n?.widgets.find(w=>w.name===k),setWidget:(n,k,v)=>{const w=n?.widgets.find(w=>w.name===k);if(w)w.value=v;}};
vm.runInNewContext(fragment,state);
assert.equal(state.read(),false,'Writer must read the actual gray-only node, not a stale project flag');
state.write(true);assert.equal(native.widgets[0].value,'tracked_markers');assert.equal(state.read(),true);
state.write(false);assert.equal(native.widgets[0].value,'gray_only');
const pro={type:'IAMCCS_ShotboardH3SettingsPro',widgets:[{name:'h3_graytracking_markers',value:true}]};nodes=[native,pro];
assert.equal(state.read(),true,'R49 Settings PRO remains authority when present');state.write(false);assert.equal(pro.widgets[0].value,false);
nodes=[];assert.equal(state.read(),false,'An unconnected authoring project retains its stored guide-state fallback');
console.log('PASS: native GrayTracker and R49 marker state stay authoritative for the Qwen writer.');
