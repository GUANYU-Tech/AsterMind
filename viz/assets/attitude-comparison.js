export const stateNames = {UP:'已建链', SETTING_UP:'捕获中', DOWN:'不可用'};
const reasons = {body_occluded:'星体遮挡',pointing_limit:'超出指向限位',tracking_rate:'超过跟踪角速度',
    slewing:'光头转向对端',
    azimuth_limit:'方位超限',elevation_limit:'俯仰超限',azimuth_rate:'方位转速超限',elevation_rate:'俯仰转速超限',fine_pointing_error:'精跟踪误差超限',
    outside_capture_cone:'超出捕获范围',geometry_blocked:'地球遮挡或位于窗口外',
    terminal_unavailable:'终端占用或容量不足',missing_laser:'缺少激光终端',horizon_end:'预演结束'};
const seconds = n => Number(n.toFixed(3))+' s';

export function linkIntervals(events,end) {
    const spans=[];
    let start=0,state='DOWN';
    for(const event of events){
        if(event.reason==='horizon_end'||event.time_s>=end||event.state===state)continue;
        if(event.time_s>start)spans.push({start,end:event.time_s,state});
        state=event.state;start=event.time_s;
    }
    if(start<end)spans.push({start,end,state});
    // Multiple updates stamped at the same instant describe one physical transition.
    const merged=[];
    for(const span of spans){
        if(merged.at(-1)?.state===span.state)merged.at(-1).end=span.end;
        else merged.push(span);
    }
    return merged;
}

export function linkStats(spans) {
    let up=0,losses=0;
    spans.forEach((span,i)=>{
        if(span.state==='UP')up+=span.end-span.start;
        else if(spans[i-1]?.state==='UP')losses++;
    });
    return {up,losses};
}

function describe(event,endpoints){
    if(!event)return '';
    const [reason,...where]=(event.reason??'').split(':');
    if(reason)return [reasons[reason]??reason,...where].join(' · ');
    return event.terminal_pair?.every(Boolean)
        ? event.terminal_pair.map((device,i)=>endpoints[i]+'/'+device).join(' ↔ ') : '';
}

// Measure the displayed ITRS frame at the two mounted apertures, including the offset in metres.
export function terminalAngles(frame,ends) {
    function intoITRS(matrix,v){
        return matrix.map(row=>row.reduce((sum,x,j)=>sum+x*v[j],0));
    }
    const beams=ends.map(({id,device})=>{
        const {position_itrs_km:position,body_to_itrs:basis}=frame[id];
        const offset=intoITRS(basis,device.mount.position_m);
        return {point:position.map((x,i)=>x+offset[i]/1000),axis:intoITRS(basis,device.mount.axis)};
    });
    const delta=beams[1].point.map((x,i)=>x-beams[0].point[i]);
    const range=Math.hypot(...delta);
    if(!range)return [];
    return beams.map(({axis},i)=>{
        const dot=delta.reduce((sum,x,j)=>sum+x*axis[j],0)*(i===0?1:-1);
        return Math.acos(Math.max(-1,Math.min(1,dot/(range*Math.hypot(...axis)))))*180/Math.PI;
    });
}

export function renderComparison(result) {
    const $=id=>document.getElementById(id);
    const paired=result?.endpoints.length===2;
    $('linkResult').hidden=!paired;
    $('linkEmpty').hidden=paired;
    if(!paired){
        $('linkEmpty').textContent=result?'单星预演。选择对端并重新运行以比较链路。':'运行双星预演后可比较链路。';
        return ()=>{};
    }
    const end=(result.frames.length-1)*result.step_s;
    const base=linkIntervals(result.orbit_events,end),actual=linkIntervals(result.mounted_events,end);
    const baseStats=linkStats(base),actualStats=linkStats(actual);
    $('pairName').textContent=result.endpoints.join(' ↔ ');
    $('runSpan').textContent='0–'+seconds(end);
    const same=base.length===actual.length&&base.every((s,i)=>s.state===actual[i].state&&s.start===actual[i].start);
    if(same){
        $('verdict').textContent=actualStats.up?'两种模型在整个预演中的链路状态一致。':'两种模型在整个预演中均未接通。';
    }else if(!actualStats.up&&baseStats.up){
        $('verdict').textContent='仅考虑轨道几何时可接通，加入姿态与终端约束后全程未接通。';
    }else if(baseStats.up>actualStats.up){
        $('verdict').textContent='加入姿态与终端约束后，累计连通缩短 '+seconds(baseStats.up-actualStats.up);
    }else{
        $('verdict').textContent='两种模型的链路状态变化时刻不同。';
    }
    for(const [prefix,spans,stats] of [['base',base,baseStats],['actual',actual,actualStats]]){
        $(prefix+'Up').textContent=seconds(stats.up);
        $(prefix+'Loss').textContent=String(stats.losses);
        $(prefix+'Track').replaceChildren(...spans.map(span=>{
            const mark=document.createElement('span');mark.className=span.state.toLowerCase();
            mark.style.width=(span.end-span.start)/end*100+'%';
            mark.title=stateNames[span.state]+' · '+seconds(span.start)+' – '+seconds(span.end);
            return mark;
        }));
    }
    $('trackEnd').textContent=seconds(end);
    const history=$('history');history.replaceChildren();
    for(const event of result.mounted_events){
        const row=history.insertRow();
        const closing=event.reason==='horizon_end';
        const cells=[seconds(event.time_s),closing?'预演结束':stateNames[event.state],closing?'—':describe(event,result.endpoints)||'—'];
        for(const value of cells)row.insertCell().textContent=value;
    }
    const lasers=result.endpoints.map(id=>result.platforms.find(p=>p.id===id).devices.filter(d=>d.kind==='laser'));
    const angleRows=result.endpoints.map(()=>Array.from({length:4},()=>document.createElement('td')));
    $('angles').replaceChildren(...angleRows.map(cells=>{
        const row=document.createElement('tr');row.append(...cells);return row;
    }));
    return function update(t){
        const mounted=result.mounted_events.findLast(e=>e.time_s<=t);
        for(const [id,events] of [['baseline',result.orbit_events],['actual',result.mounted_events]]){
            const event=id==='actual'?mounted:events.findLast(e=>e.time_s<=t);
            $(id).textContent=t>=end?'预演结束':stateNames[event?.state]??'不可用';
            $(id).className=t>=end?'':'status-'+(event?.state??'DOWN').toLowerCase();
            if(id==='actual')$('detail').textContent=t>=end?'':describe(event,result.endpoints);
        }
        // Without an allocation, show a candidate only if each end has exactly one laser.
        const pair=mounted?.terminal_pair;
        const ends=lasers.map((devices,i)=>({id:result.endpoints[i],device:pair?
            devices.find(d=>d.id===pair[i]):devices.length===1?devices[0]:null}));
        const frame=result.frames[Math.floor(t/result.step_s)];
        const angles=t<end&&ends.every(e=>e.device)?terminalAngles(frame,ends):[];
        $('alignment').hidden=!angles.length;
        if(angles.length){
            $('alignmentTitle').textContent=pair?'已分配终端的对准情况':'候选终端的对准情况';
            ends.forEach(({id,device},i)=>{
                const cells=angleRows[i];
                const g=device.gimbal, head=frame[id].laser_head;
                const range=(r,extent)=>r?(r[0]??-extent)+'° … '+(r[1]??extent)+'°':'不限';
                const values=g?[id+'/'+device.id,head?.device_id===device.id?head.az_el_deg.map(x=>x.toFixed(2)+'°').join(' / '):'—',
                    range(g.azimuth_deg,180)+' / '+range(g.elevation_deg,90),
                    '']:
                    [id+'/'+device.id,angles[i].toFixed(2)+'°',device.capture_deg+'°',device.track_deg+'°'];
                values.forEach((value,j)=>{cells[j].textContent=value;});
                if(g){
                    const limits=[[g.azimuth_rate_deg_s,'方位转速','°/s'],[g.elevation_rate_deg_s,'俯仰转速','°/s'],
                        [device.fine_pointing?.allowed_error_urad,'容许残差','µrad']].filter(([value])=>value!=null);
                    if(!limits.length)cells[3].textContent='不限';
                    for(const [value,name,unit] of limits){
                        const line=document.createElement('div'),label=document.createElement('span');
                        label.textContent=name;line.append(label,' '+value+' '+unit);cells[3].append(line);
                    }
                }
                cells[1].className=!g&&angles[i]>device.track_deg+1e-9?'status-down':'';
            });
        }
        $('linkResult').style.setProperty('--cursor',100*t/end+'%');
    };
}
