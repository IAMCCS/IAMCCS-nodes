// Display-referred RGB waveform parade from sampled decoded pixels.
export function paradeData(rgba,width,height,bins=128){
    const density=new Uint32Array(3*bins*bins),means=[0,0,0];
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const pixel=4*(y*width+x),column=Math.min(bins-1,Math.floor(x*bins/width));
        for(let channel=0;channel<3;channel++){
            const value=rgba[pixel+channel],row=Math.round((255-value)*(bins-1)/255);
            density[(channel*bins+column)+row*3*bins]++;means[channel]+=value;
        }
    }
    return {density,means:means.map(sum=>sum/(width*height)),bins};
}
export class RGBParade {
    constructor(root){
        this.root=root;this.reference=null;this.last=null;this.lastDraw=-Infinity;
        this.sample=document.createElement('canvas');this.context=this.sample.getContext('2d',{willReadFrequently:true});
        root.innerHTML='<div class="bar"><h3>RGB Parade · compare with opening frame</h3><span class="scope-time">Load a video</span></div><div class="scope-grid">'+['FRAME 0 · ORIGINAL REFERENCE','CURRENT · ORIGINAL','CURRENT · LIVE CORRECTION'].map((label,i)=>`<figure><figcaption>${label}</figcaption><canvas width="408" height="156" aria-label="${label} RGB Parade"></canvas><div class="scope-values">—</div></figure>`).join('')+'</div><p class="note">8-bit RGB code values · 0–255 · x = image position within each R / G / B panel. Sampled at 384 pixels wide; playback updates up to 4 times/s; paused corrections refresh on input. Color differences include lighting, framing and acting. Scopes follow the live timeline preview.</p>';
        this.canvases=[...root.querySelectorAll('canvas')];this.plots=new Map();this.waveform=document.createElement('canvas');this.waveformContext=this.waveform.getContext('2d');
        this.resizeObserver=new ResizeObserver(()=>{for(const canvas of this.canvases)this.draw(canvas,this.plots.get(canvas)||null);});for(const canvas of this.canvases)this.resizeObserver.observe(canvas);
        this.observer=new IntersectionObserver(entries=>{if(entries.some(entry=>entry.isIntersecting)&&this.last)this.update(...this.last,true);});this.observer.observe(root);
        for(const canvas of this.canvases)this.draw(canvas,null);
    }
    capture(source){
        const width=384,sourceWidth=source.videoWidth||source.naturalWidth||source.width,sourceHeight=source.videoHeight||source.naturalHeight||source.height;
        if(!sourceWidth||!sourceHeight)return null;
        const height=Math.max(1,Math.round(width*sourceHeight/sourceWidth));
        if(this.sample.width!==width||this.sample.height!==height){this.sample.width=width;this.sample.height=height;}
        this.context.drawImage(source,0,0,width,height);
        return paradeData(this.context.getImageData(0,0,width,height).data,width,height);
    }
    setReference(source){this.reference=this.capture(source);this.draw(this.canvases[0],this.reference);this.showValues(0,this.reference);if(this.last)this.update(...this.last,true);}
    clear(){this.reference=null;this.last=null;for(const canvas of this.canvases)this.draw(canvas,null);for(const label of this.root.querySelectorAll('.scope-values'))label.textContent='—';}
    draw(canvas,data){
        this.plots.set(canvas,data);
        const ctx=canvas.getContext('2d'),bins=data?.bins||128,dpr=window.devicePixelRatio||1;
        const logicalWidth=Math.max(80,canvas.clientWidth||408),logicalHeight=Math.max(30,canvas.clientHeight||156);
        const pixelWidth=Math.round(logicalWidth*dpr),pixelHeight=Math.round(logicalHeight*dpr);
        if(canvas.width!==pixelWidth||canvas.height!==pixelHeight){canvas.width=pixelWidth;canvas.height=pixelHeight;}
        ctx.setTransform(dpr,0,0,dpr,0,0);
        const left=24,top=13,width=logicalWidth-left-3,height=Math.max(8,logicalHeight-top-5);
        ctx.fillStyle='#09110d';ctx.fillRect(0,0,logicalWidth,logicalHeight);
        if(data){const columns=3*bins,pixels=ctx.createImageData(columns,bins),colors=[[235,99,99],[113,215,140],[114,164,242]];
            for(let y=0;y<bins;y++)for(let x=0;x<columns;x++){
                const index=y*columns+x,n=data.density[index],gain=1-Math.exp(-n/2.5),color=colors[Math.floor(x/bins)];
                pixels.data[index*4]=9+Math.round(color[0]*gain);pixels.data[index*4+1]=17+Math.round(color[1]*gain);pixels.data[index*4+2]=13+Math.round(color[2]*gain);pixels.data[index*4+3]=255;
            }
            if(this.waveform.width!==columns||this.waveform.height!==bins){this.waveform.width=columns;this.waveform.height=bins;}
            this.waveformContext.putImageData(pixels,0,0);ctx.drawImage(this.waveform,0,0,columns,bins,left,top,width,height);
        }
        ctx.font='9px Consolas,monospace';ctx.lineWidth=1;
        for(const v of (height<58?[0,128,255]:[0,64,128,192,255])){const y=top+(255-v)*(height-1)/255;ctx.strokeStyle='#84987e44';ctx.beginPath();ctx.moveTo(left,y+.5);ctx.lineTo(left+width,y+.5);ctx.stroke();ctx.fillStyle='#a1b29b';ctx.fillText(String(v),1,y+3);}
        ['R','G','B'].forEach((name,i)=>{ctx.fillStyle=['#eb7777','#8cdaa0','#8ab4f2'][i];ctx.fillText(name,left+width*(i+.5)/3-3,10);ctx.strokeStyle='#788b6d55';ctx.beginPath();ctx.moveTo(left+width*i/3,top);ctx.lineTo(left+width*i/3,top+height);ctx.stroke();});
    }
    showValues(index,data){if(!data)return;const mean=data.means.map((value,i)=>`${['R','G','B'][i]} ${value.toFixed(1)}`).join(' · '),delta=index&&this.reference?' | Δ vs F0: '+data.means.map((v,i)=>{const d=v-this.reference.means[i];return ['R','G','B'][i]+' '+(d>=0?'+':'')+d.toFixed(1);}).join(' · '):' | mean code values';this.root.querySelectorAll('.scope-values')[index].textContent=mean+delta;}
    update(original,corrected,time,force=false){
        this.last=[original,corrected,time];const now=performance.now(),rect=this.root.getBoundingClientRect();
        if(rect.bottom<0||rect.top>innerHeight||(!force&&now-this.lastDraw<250))return;
        this.lastDraw=now;
        for(const [index,source] of [[1,original],[2,corrected]]){const data=this.capture(source);this.draw(this.canvases[index],data);this.showValues(index,data);}
        this.root.querySelector('.scope-time').textContent=`Timeline ${time.toFixed(3)} s · reference F0`;
    }
    dispose(){this.observer.disconnect();this.resizeObserver.disconnect();this.plots.clear();this.last=null;this.reference=null;}
}
