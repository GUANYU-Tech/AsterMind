import {Euler,Quaternion,MathUtils} from '/assets/three.module.js';

// New runs include the sampled physical pose. Older fixed-photo archives contain
// the same body-to-orbit quaternions at the command knots.
export function attitudeAngles(data,t){
    const frames=data.frames, measured=Boolean(frames[0].body_to_orbit_xyzw);
    const samples=measured?frames:data.platform.attitude.samples;
    if(!samples.length)return [0,0,0];
    const i=Math.max(0,samples.findLastIndex(s=>s.time_s<=t)),a=samples[i],b=samples[i+1]||a;
    const field=measured?'body_to_orbit_xyzw':'quaternion_xyzw';
    const q=new Quaternion().fromArray(a[field]);
    if(b!==a)q.slerp(new Quaternion().fromArray(b[field]),(t-a.time_s)/(b.time_s-a.time_s));
    const e=new Euler().setFromQuaternion(q,'ZYX');
    return [e.z,e.y,e.x].map(MathUtils.radToDeg);
}
const phases={slewing:'开始转向',settling:'到达指定姿态',captured:'拍摄',returning:'开始回正',nadir:'恢复对地'};
export function pointingHistory(data){
    if(data.task.mode!=='fixed_photo')return [];
    const missions=data.missions||[data];
    return missions.flatMap((m,i)=>m.observation.events.filter(e=>e.stage in phases).map(e=>({
        id:m.task.id,event:e,time_s:e.time_s,
        label:(missions.length>1?'任务 '+(i+1)+' · ':'')+phases[e.stage]
    }))).sort((a,b)=>a.time_s-b.time_s);
}
export function phaseAt(points,t){
    const p=points.findLast(p=>p.time_s<=t);
    return p?p.label:'空闲对地';
}
