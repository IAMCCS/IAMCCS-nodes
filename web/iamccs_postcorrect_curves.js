export const neutral = {exposure:0,contrast:1,microcontrast:0,tint:0,temperature:0,saturation:1};
export const softCurve = [1/3,0,2/3,1];
export function bezierEase(position,curve=softCurve){
    const c=(t,a,b)=>3*(1-t)**2*t*a+3*(1-t)*t*t*b+t**3;
    let low=0,high=1;
    for(let i=0;i<28;i++){const t=(low+high)/2;if(c(t,curve[0],curve[2])<position)low=t;else high=t;}
    return c((low+high)/2,curve[1],curve[3]);
}
export const channelKeys=(rows,name)=>rows.filter(row=>Object.hasOwn(row,name));
export function channelAt(rows,name,time,mode='bezier'){
    const keys=channelKeys(rows,name);
    if(!keys.length)return neutral[name];
    if(time<=keys[0].time)return keys[0][name];
    for(let i=1;i<keys.length;i++)if(time<=keys[i].time){
        const a=keys[i-1],b=keys[i];let t=(time-a.time)/(b.time-a.time);
        if(mode==='smooth')t=t*t*(3-2*t);else if(mode==='bezier')t=bezierEase(t,a.curves?.[name]||a.curve||softCurve);
        return a[name]+(b[name]-a[name])*t;
    }
    return keys.at(-1)[name];
}
export function valueAt(rows,time,mode='bezier'){
    return Object.fromEntries(Object.keys(neutral).map(name=>[name,channelAt(rows,name,time,mode)]));
}
export function setChannelKey(rows,name,time,value,curve){
    let row=rows.find(key=>Math.abs(key.time-time)<1e-6);
    if(!row){row={time};rows.push(row);rows.sort((a,b)=>a.time-b.time);}
    row[name]=value;
    if(curve)row.curves={...row.curves,[name]:[...curve]};
    return row;
}
export function removeChannelKey(rows,name,row){
    delete row[name];
    if(row.curves){delete row.curves[name];if(!Object.keys(row.curves).length)delete row.curves;}
    if(!Object.keys(neutral).some(key=>Object.hasOwn(row,key)))rows.splice(rows.indexOf(row),1);
}
export function editChannel(rows,name,time,value,autoKey,selectedTime){
    const keys=channelKeys(rows,name);
    const target=autoKey?time:(keys.find(key=>key.time===selectedTime)||keys.filter(key=>key.time<=time).at(-1)||keys[0])?.time??0;
    return setChannelKey(rows,name,target,value);
}
