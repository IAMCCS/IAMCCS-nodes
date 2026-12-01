const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const path=require('node:path');
const core=fs.readFileSync(path.join(__dirname,'../web/iamccs_graytracker_picker.js'),'utf8').replaceAll('export function ','function ');
const adapter=fs.readFileSync(path.join(__dirname,'../web/iamccs_graytracker_subject_ui.js'),'utf8').replace(/^import .*;\r?\n/gm,'').replaceAll('export function ','function ');
const scope={app:{registerExtension(){}},api:{},document:{},console,URLSearchParams};
vm.createContext(scope);vm.runInContext(core,scope);vm.runInContext(adapter,scope);
const plain=value=>JSON.parse(JSON.stringify(value));
assert.deepEqual(plain(scope.cropFrame(1280,720,960,544)),[4.705882352941217,0,1270.5882352941176,720]);
assert.deepEqual(plain(scope.pointerPoint({clientX:360,clientY:220},{left:120,top:100,width:480,height:240})),[.5,.5]);
assert.deepEqual(plain(scope.pixelPoints([[0,0],[1,1],[.5,.5]],960,544)),[{x:0,y:0},{x:959,y:543},{x:480,y:272}]);
assert.deepEqual(plain(scope.pointsFromJSON('[{"x":959,"y":543}]',false,960,544)),[[1,1]]);
assert.throws(()=>scope.pointsFromJSON('[[1.2,.5]]',true,960,544));
assert.throws(()=>scope.pointsFromJSON('{"x":2}',true,960,544));
// A real video trim must use its forced FPS, never its native source FPS.
const video={id:1,type:'VHS_LoadVideo',title:'Video',widgets:Object.entries({video:'shots/actor.mp4',force_rate:24,skip_first_frames:48,custom_width:960,custom_height:544}).map(([name,value])=>({name,value}))};
scope.api.apiURL=value=>value;
const sources=scope.videoSources([video]);
assert.equal(sources[0].start,2);assert.equal(sources[0].width,960);assert.match(sources[0].url,/filename=actor.mp4/);assert.match(sources[0].url,/subfolder=shots/);
// Standalone coordinates must update the connected primitive, keeping its link.
let changed=0;
const primitive={id:3,widgets:[{name:'value',value:'[]'}],setDirtyCanvas(){}};
const graph={links:{7:{origin_id:3}},getNodeById:id=>id===3?primitive:null,change(){changed++;}};
primitive.graph=graph;
const sam={graph,inputs:[{name:'coordinates_positive',link:7}]};
scope.writeLinkedPoints(sam,'coordinates_positive',[[.5,.5]],sources[0]);
assert.equal(primitive.widgets[0].value,'[{"x":480,"y":272}]');assert.equal(sam.inputs[0].link,7);assert.equal(changed,1);
console.log('PASS: center crop, canvas click mapping, normalized/pixel conversion, trimmed frame offset and connected SAM point persistence.');
