const assert=require("node:assert/strict"),fs=require("fs"),path=require("path");
(async()=>{
 const source=fs.readFileSync(path.join(__dirname,"../web/iamccs_3dref2va_prompt.js"),"utf8");
 const d=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
 const p={task_mode:"3dref2va",sections:{summary:"Old",subject_definitions:"<Video 1> guide."}};
 d.normalizeThreeD(p);assert.equal(p.three_d_method,"spatial_3d");assert.equal(p.sections.three_d_summary,"Old");
 d.switchThreeD(p,"facial_3d_gnm");assert.equal(p.sections.three_d_summary,"");
 p.sections.three_d_subject_definitions="<Subject 1> is <Picture 1>.";
 p.sections.three_d_detailed_description="Portrait. [Shot 1] <Subject 1> looks down.";
 const caption=d.composeThreeD(p);assert.equal(caption.split("\n").length,6);assert.equal(d.validateThreeD(p,caption),caption);
 assert.throws(()=>d.validateThreeD(p,caption.replace("Picture 1","Picture 2")));
 d.switchThreeD(p,"clay");d.switchThreeD(p,"facial_3d_gnm");assert.equal(d.composeThreeD(p),caption);
 d.switchThreeD(p,"spatial_3d");assert.equal(p.sections.three_d_summary,"Old");assert.equal(p.sections.summary,"Old");
 console.log("PASS: method drafts, migration, canonical caption and reference validation");
})().catch(err=>{console.error(err);process.exit(1)});
