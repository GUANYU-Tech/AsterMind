import {batchVisual} from './batch-visual.js';
const $ = id => document.getElementById(id);
const operations = {raw:'原图直传',crop:'本星裁剪',compress:'本星压缩',remote:'跨星处理'};
const names = {submitted:'已提交',awaiting_uplink:'等待上注',uplink:'上注中',uplink_received:'指令已到星',
    uplink_failed:'上注失败',uplink_retry:'重试上注',slewing:'转向拍摄姿态',settling:'姿态稳定中',captured:'原图就绪',
    returning:'开始回正',nadir:'恢复对地',awaiting_offload:'等待跨星传输',offload:'原图跨星传输',offload_retry:'重试跨星传输',
    input_received:'算力星收齐原图',processor_wait:'等待处理设备',processing:'处理中',processed:'处理结果就绪',
    awaiting_downlink:'等待下传',downlink:'下传中',received:'地面收齐',received_late:'地面逾期收齐',failed:'执行失败',rejected:'排期拒绝'};
const reasons = {attitude_conflict:'拍摄时刻或姿态机动冲突',uplink_late:'指令赶不上机动开始',no_uplink_window:'上注窗口不足',
    target_below_horizon:'目标不在候选星的可见范围',target_outside_camera:'曝光时相机未覆盖目标',
    no_offload_window:'跨星传输窗口不足',no_downlink_window:'回传窗口不足',no_compute_satellite:'没有可选算力星',
    outside_horizon:'拍摄时间超出场景',unknown_station:'目标站未配置',no_camera:'缺少可选相机',no_image_processor:'缺少图像处理设备',
    no_image_storage:'拍摄卫星未配置星上存储',storage_full:'星上存储空间不足',delivery_deadline_missed:'无法在交付截止前收齐',
    processing_exceeds_horizon:'处理无法在场景结束前完成',horizon_end:'场景结束时仍未完成',attitude_unsettled:'拍摄时姿态未稳定'};
const label = (map,k) => map[k] || k;
const fmt = t => t == null ? '—' : Number(t).toFixed(3);
const interval = (a,b) => a == null && b == null ? '—' : a === b ? fmt(a) : fmt(a)+' → '+fmt(b);
const el = (tag,txt) => {const n=document.createElement(tag); if(txt != null)n.textContent=txt;return n;};
const tone = stage => ({received:'ok',failed:'bad',rejected:'warn',pending:'dim'}[stage] || 'work');
let batch, selected, frame, last, serial=0, visible=[],visual,time=0;

function addRow(r={}) {
    const tr=el('tr');tr._base=r;
    function field(key,title,value,type='text',optional=false) {
        const td=tr.insertCell(),input=el('input');
        input.type=type;input.name=key;input.value=value??'';input.required=!optional;input.setAttribute('aria-label',title);
        if(type==='number'){input.min=0;input.step='any';}
        if(key.endsWith('_station'))input.setAttribute('list','stationChoices');
        if(key==='lat'||key==='lon'){input.min=key==='lat'?-90:-180;input.max=key==='lat'?90:180;}
        td.append(input);
    }
    field('id','请求编号',r.id||'OBS-'+String(++serial).padStart(3,'0'));
    field('submitted_s','提交时刻',r.submitted_s??0,'number');field('capture_s','拍摄时刻',r.capture_s??95,'number');
    field('latest_capture_s','最晚拍摄时刻',r.latest_capture_s,'number',true);
    const select=el('select');select.name='processing';select.setAttribute('aria-label','处理方式');
    Object.entries(operations).forEach(([k,v])=>select.add(new Option(v,k)));select.value=r.processing||'raw';tr.insertCell().append(select);
    field('angles','偏航、俯仰、滚转',(r.yaw_pitch_roll_deg||[0,0,5]).join(', '));
    const station=r.ground_station||batch?.stations?.[0]?.ingress_id||'Shanghai-RX';
    field('uplink_station','上注站',r.uplink_station||station);field('ground_station','回传站',station);
    field('lat','目标纬度',r.target?.lat_deg,'number',true);field('lon','目标经度',r.target?.lon_deg,'number',true);
    const remove=el('button','删除');remove.type='button';remove.onclick=()=>tr.remove();tr.insertCell().append(remove);
    $('inputs').append(tr);
}
function readRequests(){
    const requests=Array.from($('inputs').rows,tr=>{
        const get=k=>tr.querySelector('[name="'+k+'"]').value.trim(),angles=get('angles').split(/[,，\s]+/).map(Number);
        if(angles.length!==3 || !angles.every(Number.isFinite))throw Error('请填写三个姿态角');
        const r={...tr._base,id:get('id'),submitted_s:Number(get('submitted_s')),capture_s:Number(get('capture_s')),
            processing:get('processing'),ground_station:get('ground_station'),uplink_station:get('uplink_station'),yaw_pitch_roll_deg:angles,
            latest_capture_s:get('latest_capture_s')===''?null:Number(get('latest_capture_s'))};
        delete r.image_bytes; // Archived requests are resubmitted using the installed camera.
        if(r.processing!=='remote')delete r.compute_candidates;
        const lat=get('lat'),lon=get('lon');
        if(Boolean(lat)!==Boolean(lon))throw Error('请同时填写目标纬度和经度');
        r.target=lat?{name:tr._base.target?.name||r.id+'-AOI',lat_deg:Number(lat),lon_deg:Number(lon)}:null;
        return r;
    });
    if(!requests.length)throw Error('请至少添加一条请求');return requests;
}
function select(id){
    if(uploadClip)stop();
    selected=batch.missions.find(m=>m.request.id===id);
    const query=new URLSearchParams({batch:batch.id,task:id});
    if(selected.observation.events.some(e=>e.stage==='captured'&&e.time_s===time))query.set('stage','capture');
    history.replaceState(null,'','?'+query);
    const m=selected,row=m.observation,plan=m.plan;
    const req=m.request,target=req.target;
    $('geography').textContent=[ '发起及上注站 '+(req.uplink_station||req.ground_station),'接收站 '+req.ground_station,
        target&&('拍摄目标 '+target.name+' · '+target.lat_deg.toFixed(4)+'°, '+target.lon_deg.toFixed(4)+'°')].filter(Boolean).join(' ｜ ');
    const parts=row.uplink_segments||[],arrival=row.events.find(e=>e.stage==='uplink_received');
    upload=parts.length?{parts,start:parts[0].start_s,end:parts.at(-1).end_s,arrival:arrival?.time_s}:null;
    const path=row.events.find(e=>e.stage==='uplink' && e.path)?.path;
    $('uploadPath').textContent=id+' · '+(path?path.map(p=>p.replace(/\/terminal$/,'')).join(' → '):
        (req.uplink_station||req.ground_station)+' → '+(plan.command?.satellite||'未分配'));
    $('uploadTimes').textContent=upload?'发送 '+upload.start.toFixed(6)+'–'+upload.end.toFixed(6)+' s ｜ 星上收齐 '+
        (arrival?arrival.time_s.toFixed(6)+' s':'—'):'无发送记录';
    $('slowUpload').disabled=!upload;
    $('selected').textContent=id;
    const why=plan.reason||row.events.find(e=>e.stage==='failed')?.reason;
    $('decision').textContent=why ? label(reasons,why)+(plan.blocking_tasks?.length?' · 冲突请求 '+plan.blocking_tasks.join('、'):'') :
        operations[m.request.processing]+' · '+((row.original?.bytes??m.plan.command?.image_bytes??m.request.image_bytes)?.toLocaleString()??'—')+' Byte → '+(row.product?.bytes??0).toLocaleString()+' Byte';
    $('selectedChip').textContent=id+' · '+(why?$('decision').textContent:[m.plan.command?.satellite,operations[m.request.processing],m.plan.command?.compute_satellite].filter(Boolean).join(' · '));
    $('globe').hidden=!plan.command;
    $('globe').href='/observation?'+new URLSearchParams({mode:'fixed',batch:batch.id,task:id});
    const entries=[['uplink','指令上注','uplink','uplink_received'],['motion','姿态准备','slewing','settling'],
        ['capture','拍照','captured','captured'],['offload','跨星传原图','offload','input_received'],
        ['processing','图像处理','processing','processed'],['downlink','回传地面','downlink','received']];
    const steps=$('steps');steps.replaceChildren();
    for(const [key,title,first,end] of entries){
        const p=key==='motion' && plan.attitude ? {start_s:plan.attitude.slew_start_s,end_s:plan.attitude.settle_start_s} : plan.stages?.[key];
        if(!p)continue;
        const tr=steps.insertRow();
        const when=k=>row.events.find(e=>e.stage===k)?.time_s;
        [title,interval(p.start_s,p.end_s),interval(when(first),when(end))].forEach(v=>tr.insertCell().textContent=v);
    }
    $('events').replaceChildren(...row.events.map(e=>{
        const li=el('li');li.dataset.at=e.time_s;const text=el('span',[label(names,e.stage),e.device, e.reason&&label(reasons,e.reason),
            e.path?.join(' → ')].filter(Boolean).join(' · '));text.className=tone(e.stage);li.append(el('time',fmt(e.time_s)+' s'),text);return li;
    }));
    queue();paint();
}
function queue(){
    const filter=$('search').value.trim().toLowerCase();visible=[];
    $('queue').replaceChildren();
    for(const m of batch.missions){
        if(!m.request.id.toLowerCase().includes(filter))continue;
        const tr=$('queue').insertRow(),btn=el('button',m.request.id),cmd=m.plan.command;
        btn.className='select-task';btn.onclick=()=>select(m.request.id);tr.insertCell().append(btn);
        tr.setAttribute('aria-selected',String(m===selected));
        tr.insertCell().textContent=cmd?.satellite||'—';tr.insertCell().textContent=cmd?.compute_satellite||(cmd&&cmd.processing!=='raw'?cmd.satellite:'—');
        visible.push([tr.insertCell(),m.observation.events]);
    }
}
function paint(){
    const t=time;$('time').textContent=fmt(t)+' s';visual?.paint(t,selected.request.id);
    const total=selected.request.command_bytes||256;
    const sent=upload?upload.parts.reduce((n,s)=>n+s.bytes*Math.max(0,Math.min(1,(t-s.start_s)/(s.end_s-s.start_s))),0):0;
    $('uploadBytes').value=Math.min(1,sent/total);
    const state=upload?(t<upload.start?'待上注':t>=upload.arrival?'星上已收齐':t>=upload.end?'已发送':'正在上注'):
        selected.plan.status==='rejected'?'排期拒绝':'未发送';
    $('uploadState').textContent=state+' · '+Math.round(sent)+' / '+total+' Byte';
    for(const [cell,events] of visible){
        let stage='pending';
        for(const e of events){
            if(e.time_s>t)break;
            if(!['returning','nadir'].includes(e.stage))stage=e.stage;
            if(['received','failed','rejected'].includes(stage))break;
        }
        if(cell.dataset.stage!==stage){
            cell.dataset.stage=stage;cell.textContent=stage==='pending'?'尚未提交':label(names,stage);cell.className=tone(stage);
        }
    }
    for(const li of $('events').children)li.classList.toggle('future',Number(li.dataset.at)>t);
}
let upload=null,uploadClip=null;
function stop(){cancelAnimationFrame(frame);frame=0;uploadClip=null;$('play').textContent=time>=batch?.duration_s?'从头回放':'播放';}
function seek(at){time=at;$('clock').value=time;stop();paint();}
function tick(now){const limit=uploadClip?.end??batch.duration_s;
    time=Math.min(limit,time+(now-last)*(uploadClip?.speed??Number($('rate').value))/1000);
    $('clock').value=time;last=now;paint();if(time>=limit)stop();else frame=requestAnimationFrame(tick);}
$('slowUpload').onclick=()=>{if(!upload)return;seek(upload.start);
    const end=upload.arrival??upload.end;uploadClip={end,speed:(end-upload.start)/5};
    last=performance.now();$('play').textContent='暂停';frame=requestAnimationFrame(tick);};
function show(result,id,stage){
    batch=result;stop();$('editor').open=false;$('results').hidden=false;
    document.querySelector('.photo-batch').classList.toggle('global-replay',batch.scenario==='global-photo-v1');
    $('stationChoices').replaceChildren(...(batch.stations||[{ingress_id:'Shanghai-RX'}]).map(s=>new Option(s.ingress_id)));
    $('batchTitle').textContent=batch.missions.length+' 条请求 · 全局回放';
    $('notice').textContent=(batch.audit.length?'事件校验发现 '+batch.audit.length+' 项异常':'事件校验通过')+
        ' · 排期 '+batch.planning_wall_s.toFixed(3)+' s · 执行仿真 '+batch.simulation_wall_s.toFixed(3)+' s';
    const stats=[['批次请求',batch.missions.length,''],['最终收齐',batch.counts.received||0,'ok'],['排期拒绝',batch.counts.rejected||0,'warn'],['执行失败',batch.counts.failed||0,'bad']];
    $('totals').replaceChildren(...stats.map(([name,value,cls])=>{const s=el('span'),n=el('strong',value+' ');n.className=cls;s.append(n,el('small',name));return s;}));
    visual?.dispose();visual=batchVisual(batch,select,seek);
    const requested=batch.missions.find(m=>m.request.id===id);
    const moment=requested?.observation.events.find(e=>['captured','rejected','failed'].includes(e.stage));
    const segment=requested?.observation.uplink_segments?.[0];
    const capture=stage==='capture'&&requested?.observation.events.find(e=>e.stage==='captured');
    time=capture?capture.time_s:segment?(segment.start_s+segment.end_s)/2:(moment?.time_s??visual.initial?.t??0);
    $('clock').max=batch.duration_s;$('clock').value=time;stop();
    select(requested?.request.id??visual.initial?.id??batch.missions[0].request.id);
    if(!location.hash)requestAnimationFrame(()=>$('totals').scrollIntoView({block:'start'}));
}
async function fetchResult(url,opts){const r=await fetch(url,opts),d=await r.json();if(!r.ok)throw Error(d.error||r.statusText);return d;}
$('requests').onsubmit=async e=>{
    e.preventDefault();stop();
    try{const requests=readRequests();$('run').disabled=true;$('notice').textContent='正在计算选星、排期和实际收发事件…';
        show(await fetchResult('/photo-batch/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({requests,scenario:batch?.scenario||'local'})}));}
    catch(error){$('notice').textContent=error.message;}finally{$('run').disabled=false;}
};
$('search').oninput=()=>{queue();paint();};$('clock').oninput=()=>seek(Number($('clock').value));
$('play').onclick=()=>{if(frame){stop();return;}if(time>=batch.duration_s)seek(0);
    last=performance.now();$('play').textContent='暂停';frame=requestAnimationFrame(tick);};
$('add').onclick=()=>addRow();
const query=new URLSearchParams(location.search);
if(query.has('batch')||!query.has('view')||query.get('view')==='100'){
    $('editor').open=false;$('notice').textContent='正在载入批次回放…';
    try{let result;
        if(query.has('batch'))result=await fetchResult('/photo-batch/result?'+new URLSearchParams({batch:query.get('batch')}));
        else {
            const response=await fetch('/photo-batch/hundred?scenario=global');
            if(response.status===404){
                $('notice').textContent='首次运行百请求场景，正在生成真实事件和卫星轨迹…';
                result=await fetchResult('/photo-batch/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({demo:'global-photo-v1'})});
            }else{if(!response.ok)throw Error(response.statusText);result=await response.json();}
        }
        serial=result.missions.length;result.missions.forEach(m=>addRow(m.request));show(result,query.get('task'),query.get('stage'));}
    catch(e){$('notice').textContent=e.message;}
}else{
    for(const r of [{processing:'remote'},{processing:'remote'},{},{processing:'compress',latest_capture_s:108},
        {processing:'crop',capture_s:115},{capture_s:135}])addRow(r);
}
