// All times are scenario seconds. Network service and arrival are separate events.
export const phases = {
    pending:['未提交','#546270'], waiting:['等待','#718599'], uplink:['上注','#fc72ba'],
    attitude:['姿态准备','#9c9bff'], captured:['拍摄','#ffe578'], offload:['跨星传输','#ff9c59'],
    processing:['处理','#66b7ff'], downlink:['下传','#35dfdc'], received:['地面收齐','#78d89e'],
    rejected:['排期拒绝','#edb264'], failed:['执行失败','#ff7376']
};
const channels = ['uplink','offload','downlink'];
export function makeTrack(mission) {
    const {request, observation} = mission, events = observation.events;
    const when = stage => events.find(e=>e.stage===stage)?.time_s;
    const intervals=[], service=[];
    for(const kind of channels){
        const attempts=new Map(events.filter(e=>Array.isArray(e.path) &&
            (e.stage===kind || e.stage===kind+'_retry')).map(e=>[e.attempt,e.path]));
        for(const seg of observation[kind+'_segments']||[]){
            if(seg.end_s<=seg.start_s || !(seg.bytes>0))continue;
            const piece={kind,start:seg.start_s,end:seg.end_s,path:attempts.get(seg.attempt)||[]};
            service.push(piece);intervals.push(piece);
        }
    }
    const terminal=events.find(e=>['rejected','received','failed'].includes(e.stage));
    function span(kind, from, to){
        const start=when(from), end=when(to)??terminal?.time_s;
        if(start!=null && end!=null && start<end)intervals.push({kind,start,end});
    }
    span('attitude','slewing','captured');span('processing','processing','processed');
    return {id:request.id,mission,submitted:when('submitted')??request.submitted_s,
        captured:when('captured'),terminal,service,intervals:intervals.sort((a,b)=>a.start-b.start)};
}
export function phaseAt(track,t) {
    if(t<track.submitted)return 'pending';
    if(track.terminal && t>=track.terminal.time_s)return track.terminal.stage;
    if(t===track.captured)return 'captured';
    return track.intervals.find(i=>i.start<=t && t<i.end)?.kind||'waiting';
}
export function activeRoutes(tracks,t){
    const groups=new Map();
    for(const track of tracks){
        for(const s of track.service){
            if(t<s.start || t>=s.end || s.path.length<2)continue;
            const nodes=s.path.map(p=>p.replace(/\/terminal(?:\/.*)?$/,'')).filter((n,i,all)=>!i || n!==all[i-1]);
            const key=JSON.stringify([s.kind,nodes]);
            if(!groups.has(key))groups.set(key,{kind:s.kind,nodes,ids:[]});
            const ids=groups.get(key).ids;
            if(ids.at(-1)!==track.id)ids.push(track.id);
        }
    }
    return [...groups.values()];
}
export function firstAction(tracks,kind){
    let chosen;
    for(const track of tracks){
        if(kind==='captured'){
            if(track.captured!=null && (!chosen || track.captured<chosen.t))chosen={id:track.id,t:track.captured};
            continue;
        }
        const first=track.intervals.find(i=>i.kind===kind);
        if(first && (!chosen || first.start<chosen.start))
            chosen={id:track.id,t:(first.start+first.end)/2,start:first.start};
    }
    return chosen;
}
