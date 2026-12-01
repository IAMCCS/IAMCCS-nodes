const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync(path.join(__dirname,'../web/iamccs_h3_settings_pro_ui.js'),'utf8');
const start = source.indexOf('    if (active === "graytracking") {');
const end = source.indexOf('    if (active === "scout")',start);
assert(start > source.indexOf('  function renderMain(mode) {'), 'Preview action must render in the active panel, not inside Scout');
const block = source.slice(start,end);
async function exercise(enabled) {
  const elements=[], calls=[];
  const scope={active:'graytracking',node:{},recipes:{append(){}},
    document:{createElement:tag=>{const e={tag};elements.push(e);return e;}},
    connectedNodes:()=>[{id:40,comfyClass:'IAMCCS_H3GrayTrackingReference'}],nodeClass:n=>n.comfyClass,
    widget:()=>({value:enabled}),app:{queuePrompt:async(...args)=>{calls.push(args);return true;}},openGrayTrackerSubjectPicker(){}};
  vm.runInNewContext(block,scope);
  const button=elements.find(e=>e.tag==='button'&&e.textContent==='PREPARE GUIDE / PREVIEW ONLY');
  assert.equal(button.textContent,'PREPARE GUIDE / PREVIEW ONLY');
  await button.onclick();
  if(enabled) {
    assert.equal(calls.length,1);assert.equal(JSON.stringify(calls[0]),JSON.stringify([0,1,['40']]));assert.equal(button.disabled,false);
  } else assert.equal(calls.length,0);
}
(async()=>{await exercise(true);await exercise(false);console.log('PASS: SAM preview queues only its guide node; disabled preparation queues nothing.');})().catch(e=>{console.error(e);process.exitCode=1;});
