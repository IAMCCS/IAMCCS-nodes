// SPDX-License-Identifier: GPL-3.0-or-later
// Shared visual point editor. Coordinates are normalized to the processed frame.
export function cropFrame(sourceWidth, sourceHeight, width, height) {
  const scale = Math.max(width / sourceWidth, height / sourceHeight);
  return [(sourceWidth - width / scale) / 2, (sourceHeight - height / scale) / 2, width / scale, height / scale];
}

export function pointerPoint(event, rect) {
  return [Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
    Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))];
}

export function openSubjectPicker({ sources, readPoints, applyPoints, previewGuide, parent = document.body }) {
  if (!sources.length) throw new Error('No connected VHS video source was found. Connect the original source video first.');
  const dialog = document.createElement('dialog');
  dialog.className = 'iamccs-subject-picker';
  dialog.setAttribute('aria-label', 'GrayTracker · select SAM subject');
  dialog.innerHTML = `<style>
    .iamccs-subject-picker{width:min(1050px,94vw);max-height:94vh;padding:20px;border:1px solid #617a73;border-radius:10px;background:#151d21;color:#e7eeee;font:14px/1.45 system-ui;overflow:auto}
    .iamccs-subject-picker::backdrop{background:#000b}.iamccs-subject-picker h2{font:600 19px 'Courier New',monospace;margin:0}.iamccs-subject-picker p{margin:7px 0 12px;color:#b6c7c4}
    .iamccs-subject-picker header,.iamccs-subject-picker .tools,.iamccs-subject-picker footer{display:flex;align-items:center;gap:9px;flex-wrap:wrap}.iamccs-subject-picker header{justify-content:space-between}
    .iamccs-subject-picker button,.iamccs-subject-picker select{font:inherit;padding:8px 12px;border:1px solid #61766e;border-radius:5px;background:#283832;color:#fff;cursor:pointer}
    .iamccs-subject-picker button[aria-pressed=true]{outline:2px solid #c3e5d6}.iamccs-subject-picker [data-action=apply]{background:#abd9be;color:#10251c;font-weight:650}
    .iamccs-subject-picker [data-action=keep]{color:#83efab}.iamccs-subject-picker [data-action=exclude]{color:#ff9999}.iamccs-subject-picker button:disabled{opacity:.45;cursor:default}
    .iamccs-subject-picker .frame{position:relative;max-width:900px;margin:12px auto;background:#070a0c;line-height:0}.iamccs-subject-picker canvas{display:block;width:100%;height:auto;cursor:crosshair;touch-action:none}
    .iamccs-subject-picker .counts{font:13px monospace;color:#bdd2c9}.iamccs-subject-picker footer{justify-content:space-between;margin-top:14px}.iamccs-subject-picker .notice{color:#eed8a1;min-height:20px}
    .iamccs-subject-picker .source-row{display:flex;align-items:center;gap:12px;margin-top:12px}.iamccs-subject-picker select{max-width:90%}
  </style>
  <header><h2>GRAYTRACKER · SELECT SAM SUBJECT</h2><button data-action="close" aria-label="Close subject picker">Close</button></header>
  <p>1 · Review the first loaded frame. 2 · Click inside the subject to keep it; mark unwanted areas to exclude. 3 · Apply the points, then prepare the guide.</p>
  <label class="source-row">Source video <select aria-label="SAM source video"></select></label>
  <p data-time></p><div class="tools"><button data-action="keep" aria-pressed="true">Keep subject · green</button><button data-action="exclude" aria-pressed="false">Exclude background · red</button><button data-action="remove" aria-pressed="false">Remove point</button><button data-action="undo">Undo</button><button data-action="clear">Clear points</button></div>
  <div class="frame"><canvas aria-label="First loaded video frame · click to place SAM points"></canvas></div>
  <p class="counts" aria-live="polite"></p><p class="notice" aria-live="polite">Loading the first source frame…</p>
  <footer><span>Only the initial selection points are edited. SAM tracks the silhouette afterward.</span><div><button data-action="apply">Apply points to workflow</button><button data-action="preview">Prepare guide / preview only</button></div></footer>`;
  parent.append(dialog);
  const q = selector => dialog.querySelector(selector);
  const canvas = q('canvas'), context = canvas.getContext('2d');
  const video = document.createElement('video'); video.muted = true; video.preload = 'auto'; video.playsInline = true;
  let current = sources[0], points = readPoints(current), mode = 'keep', ready = false, frameReady = false, generation = 0;
  const history = [];
  const clone = value => JSON.parse(JSON.stringify(value));
  const notify = message => { q('.notice').textContent = message; };
  function draw() {
    if (!frameReady) return;
    context.drawImage(video, ...cropFrame(video.videoWidth, video.videoHeight, canvas.width, canvas.height), 0, 0, canvas.width, canvas.height);
    for (const [kind, color] of [['positive','#67ff9a'],['negative','#ff7777']]) {
      points[kind].forEach(([x,y],index) => {
        const px=x*canvas.width, py=y*canvas.height, radius=Math.max(7,canvas.width/110);
        context.beginPath();context.arc(px,py,radius,0,Math.PI*2);context.fillStyle='#07130ccc';context.fill();context.strokeStyle=color;context.lineWidth=2;context.stroke();
        context.fillStyle=color;context.font=`bold ${Math.max(11,radius*1.3)}px sans-serif`;context.textAlign='center';context.textBaseline='middle';context.fillText(String(index+1),px,py);
      });
    }
    q('.counts').textContent = `${points.positive.length} keep point(s) · ${points.negative.length} exclude point(s) · ${canvas.width} × ${canvas.height} processed canvas`;
  }
  function finishFrame() {
    if (!video.videoWidth || video.readyState < 2) return;
    frameReady=true;ready=true;draw();
    notify('Click on the person, not the scenery. The points are not applied until you press Apply.');
    q('[data-action=apply]').disabled=false;q('[data-action=preview]').disabled=!previewGuide;
  }
  video.addEventListener('seeked',finishFrame);
  video.addEventListener('error',()=>notify('The source video could not be decoded. Select a local video in VHS Load Video, then reopen this picker.'));
  video.addEventListener('loadeddata',()=>{if(current.start===0)finishFrame();});
  function loadSource() {
    generation++;ready=false;frameReady=false;history.length=0;points=readPoints(current);
    canvas.width=current.width;canvas.height=current.height;
    context.fillStyle='#070a0c';context.fillRect(0,0,canvas.width,canvas.height);
    q('[data-action=apply]').disabled=true;q('[data-action=preview]').disabled=true;
    q('[data-time]').textContent=`First loaded frame · source offset ${current.start.toFixed(3)} s · ${current.label}`;
    notify('Loading the first source frame…');
    const token=generation;
    video.onloadedmetadata=()=>{
      if(token!==generation)return;
      if(current.start>=video.duration){notify('The selected skip exceeds the video duration. Adjust Skip first frames.');return;}
      if(current.start>0)video.currentTime=current.start;else if(video.readyState>=2)finishFrame();
    };
    video.src=current.url;video.load();
  }
  for(const [index,source] of sources.entries()) {
    const option=document.createElement('option');option.value=String(index);option.textContent=source.label;q('select').append(option);
  }
  q('select').onchange=()=>{current=sources[Number(q('select').value)];loadSource();};
  canvas.addEventListener('pointerdown',event=>{
    event.preventDefault();event.stopPropagation();if(!ready)return;
    const point=pointerPoint(event,canvas.getBoundingClientRect());history.push(clone(points));
    if(mode==='remove') {
      let closest=null;
      for(const key of ['positive','negative'])points[key].forEach((p,index)=>{const distance=Math.hypot((p[0]-point[0])*canvas.width,(p[1]-point[1])*canvas.height);if(!closest||distance<closest.distance)closest={key,index,distance};});
      if(closest&&closest.distance<canvas.width*.04)points[closest.key].splice(closest.index,1);else history.pop();
    } else points[mode==='keep'?'positive':'negative'].push(point.map(v=>Math.round(v*100000)/100000));
    draw();
  });
  for(const tool of ['keep','exclude','remove'])q(`[data-action=${tool}]`).onclick=()=>{mode=tool;for(const key of ['keep','exclude','remove'])q(`[data-action=${key}]`).setAttribute('aria-pressed',String(key===mode));};
  q('[data-action=undo]').onclick=()=>{if(history.length){points=history.pop();draw();}};
  q('[data-action=clear]').onclick=()=>{history.push(clone(points));points={positive:[],negative:[]};draw();};
  function apply() {
    if(!ready||!points.positive.length)throw new Error('Place at least one green point inside the subject first.');
    applyPoints(clone(points),current);
    notify('Points applied to the actual workflow. Save the workflow to retain your selection.');
  }
  q('[data-action=apply]').onclick=()=>{try{apply();}catch(error){notify(error.message);}};
  q('[data-action=preview]').onclick=async()=>{const button=q('[data-action=preview]');button.disabled=true;try{apply();await previewGuide();notify('Guide queued. Inspect the entire guide preview before H3 generation.');}catch(error){notify(error.message);}finally{button.disabled=!ready||!previewGuide;}};
  function close() {video.pause();video.removeAttribute('src');video.load();dialog.close();dialog.remove();}
  q('[data-action=close]').onclick=close;
  dialog.addEventListener('cancel',event=>{event.preventDefault();close();});
  dialog.addEventListener('wheel',event=>event.stopPropagation(),{passive:true});
  dialog.showModal();loadSource();
  return dialog;
}
