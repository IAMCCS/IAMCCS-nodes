import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';
import { mountPostCorrect } from './iamccs_postcorrect_editor.js?v=grading4';

export function deliveryPath(output){
    for(const item of [...(output?.images||[]),...(output?.gifs||[]),...(output?.iamccs_exporter_preview||[])]){
        if(/\.(mp4|mov|mkv|webm)$/i.test(item.filename||''))return [item.subfolder,item.filename].filter(Boolean).join('/')+' ['+(item.type||'output')+']';
    }
    for(const line of [...(output?.text||[])].reverse()){
        const parts=String(line).split(' | ').reverse();
        for(const part of parts){const path=part.replace(/^(film|final finish|path)=/,'');if(/^(?:[A-Za-z]:[\\/]|\/).*\.(mp4|mov|mkv|webm)$/i.test(path))return path;}
    }
    return null;
}

app.registerExtension({
    name: 'IAMCCS.PostCorrect.Timeline',
    setup(){
        api.addEventListener('executed',async event=>{
            const id=String(event.detail.display_node??event.detail.node);
            const path=deliveryPath(event.detail.output);if(!path)return;
            for(const node of app.graph.findNodesByType('IAMCCS_PostCorrect')){
                const slot=node.inputs?.find(i=>i.name==='video_path'),links=app.graph.links;
                const link=slot?.link!=null?(links.get?.(slot.link)||links[slot.link]):null;
                const source=link?.origin_id??node.properties?.postcorrect_source_node;
                if(String(source)!==id)continue;
                const response=await fetch('/iamccs/postcorrect/delivery',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({video_path:path})});
                if(!response.ok)continue;const resolved=await response.json();
                if(resolved.ready)node._iamccsPostCorrect?.setSource(resolved.video_path);
            }
        });
    },
    async beforeRegisterNodeDef(type, data) {
        if(data.name!=='IAMCCS_PostCorrect')return;
        const created=type.prototype.onNodeCreated, configured=type.prototype.onConfigure;
        const executed=type.prototype.onExecuted, removed=type.prototype.onRemoved;
        type.prototype.onNodeCreated=function(...args){
            const value=created?.apply(this,args);
            const root=document.createElement('div');
            const read=()=>Object.fromEntries(this.widgets.filter(w=>['video_path','enabled','keyframes','interpolation','filename_prefix','crf'].includes(w.name)).map(w=>[w.name,w.value]));
            const write=state=>{for(const [name,value] of Object.entries(state)){const w=this.widgets.find(w=>w.name===name);if(w){w.value=value;w.callback?.(value);}}this.setDirtyCanvas(true,true);};
            this._iamccsPostCorrect=mountPostCorrect(root,read,write);
            const widget=this.addDOMWidget('postcorrect_editor','iamccs_postcorrect',root,{serialize:false});
            widget.computeSize=()=>[860,780];
            for(const name of ['video_path','enabled','keyframes','interpolation','filename_prefix','crf']){
                const w=this.widgets.find(w=>w.name===name);w.hidden=true;w.type='hidden';w.computeSize=()=>[0,0];if(w.inputEl)w.inputEl.style.display='none';
            }
            this.setSize([900,850]);return value;
        };
        type.prototype.onConfigure=function(...args){const value=configured?.apply(this,args);this._iamccsPostCorrect?.restore();return value;};
        type.prototype.onExecuted=function(message){executed?.call(this,message);this._iamccsPostCorrect?.showOutput(message?.postcorrect?.[0]);};
        type.prototype.onRemoved=function(...args){this._iamccsPostCorrect?.dispose();return removed?.apply(this,args);};
    }
});
