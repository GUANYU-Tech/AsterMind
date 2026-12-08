import {missionGlobe} from './observation-globe.js';
import {renderInventory} from './device-inventory.js';
import {attitudeAngles,pointingHistory,phaseAt} from './observation-attitude.js';

const $=id=>document.getElementById(id);
const stages={approach:'飞向目标',slewing:'姿态机动',searching:'搜索目标',settling:'稳定指向',exposing:'正在曝光',
    submitted:'地面提交请求',awaiting_uplink:'等待上注',uplink:'指令上注',uplink_retry:'等待重新上注',uplink_failed:'上注未完成',
    uplink_received:'星上收齐指令',returning:'开始回正',nadir:'恢复对地',
    captured:'已生成影像',processing:'正在处理影像',processed:'处理结果就绪',processor_wait:'等待处理设备',
    awaiting_offload:'原图等待跨星传输',offload:'原图星间传输',offload_retry:'等待重传原图',input_received:'算力星收齐原图',
    awaiting_downlink:'等待下传',downlink:'影像下传',received:'地面已收齐',failed:'任务失败'};
const operations={crop:'裁剪',compress:'压缩',remote:'跨星处理'};
const category=s=>s.includes('uplink')?'uplink':s.includes('offload')||s==='input_received'?'offload':
    ['received','downlink','awaiting_downlink'].includes(s)?'downlink':['processing','processed','processor_wait'].includes(s)?'compute':'';
const reasons={below_horizon:'目标在地平线以下',outside_camera_fov:'目标在相机视场外',body_occluded:'星体遮挡',
    uplink_late:'机动开始前未收齐指令',no_uplink_terminal:'缺少上注终端',insufficient_lead_time:'提交时已来不及机动和稳定',
    attitude_conflict:'星体姿态占用冲突',attitude_unsettled:'指定时刻姿态未稳定',
    maneuvering:'姿态尚未稳定',insufficient_stable_dwell:'稳定曝光时长不足',camera_busy:'相机占用',
    processing_exceeds_horizon:'处理超出仿真时长',horizon_end:'仿真结束前未交付',
    no_compute_satellite:'未配置目标算力星',no_image_processor:'未安装图像处理设备',no_compute_terminal:'算力星缺少通信终端',
    no_downlink_terminal:'缺少下传终端','communication deadline exceeded':'仿真结束前未交付'};
const fmt=s=>Number(s.toFixed(6))+' s';
const mb=b=>(b/1048576).toFixed(2)+' MiB';
let library=[],samples=null,view=null,data=null,t=0,animation=0,last=null,version=0;
let events=[],buttons=[],selectedEvent=null,historyPoints=[];
for(const option of $('photoProcessing').options)$('nextProcessing').add(option.cloneNode(true));
$('nextProcessing').value='remote';
try{library=JSON.parse(localStorage.getItem('astermind.attitude.v2')||'[]')
    .map(s=>s.platform).filter(s=>s?.devices.some(d=>d.kind==='camera'));}catch{}
for(const [i,p] of library.entries())$('craft').add(new Option(p.id,String(i)));
function showAssembly(platform=data?.platform){
    if(!data)return;
    stop();
    $('assemblyTitle').textContent=platform.id;
    renderInventory($('installed'),platform.id,platform.devices);
    $('assembly').showModal();
}
$('satPin').onclick=()=>showAssembly();
$('computePin').onclick=()=>showAssembly(data.compute_platform);
try{view=missionGlobe($('earthView'),{sat:$('satPin'),target:$('targetPin'),station:$('stationPin'),compute:$('computePin')},()=>showAssembly());}
catch(error){$('message').textContent='三维视图不可用';console.error(error);}
function stop(){
    cancelAnimationFrame(animation);animation=0;last=null;$('playPass').textContent='播放';
}
function play(){
    if(!data)return;
    selectedEvent=null;
    if(t>=data.duration_s)t=0;
    $('playPass').textContent='暂停';last=null;
    function tick(ms){
        if(last!==null)t=Math.min(data.duration_s,t+(ms-last)/1000*parseInt($('speed').value,10));
        last=ms;paint();if(t<data.duration_s)animation=requestAnimationFrame(tick);else stop();
    }
    animation=requestAnimationFrame(tick);
}
function attitudeEvents(d){
    const keys=d.platform.attitude.samples;
    const start=keys.findIndex((s,i)=>i+1<keys.length&&
        Math.abs(s.quaternion_xyzw.reduce((dot,v,j)=>dot+v*keys[i+1].quaternion_xyzw[j],0))<1-1e-10);
    return start<0?[]:[{stage:'slewing',time_s:keys[start].time_s}];
}
function seekEvent(i){
    stop();selectedEvent=i;t=events[i].time_s;paint();
}
function renderUplink(){
    const panel=$('uplink'),list=$('uplinkSteps');
    list.replaceChildren();
    panel.hidden=data.task.mode!=='fixed_photo';
    if(panel.hidden)return;
    const details={
        submitted:['用户提交拍摄需求',data.task.uplink_station||'地面用户 → 地面任务系统'],
        awaiting_uplink:['交给测控站，等待上注',data.task.uplink_station||data.task.ground_station],
        uplink_retry:['等待重新上注'],uplink_failed:['上注未完成'],
        uplink_received:['星上收齐指令',data.task.satellite]
    };
    for(const [i,e] of events.entries()){
        const parts=e.stage==='uplink'?['发送拍摄指令',e.path?.join(' → ')] : details[e.stage];
        if(!parts)continue;
        const item=document.createElement('li'),b=document.createElement('button'),time=document.createElement('time');
        time.textContent=fmt(e.time_s);b.type='button';b.append(time);
        for(const text of [...parts,e.bytes&&e.bytes+' Byte',e.reason&&(reasons[e.reason]||e.reason)].filter(Boolean)){
            const span=document.createElement('span');span.textContent=text;b.append(span);
        }
        b.onclick=()=>seekEvent(i);item.append(b);list.append(item);
    }
    if(!events.some(e=>e.stage==='uplink')){
        const item=document.createElement('li'),failure=events.find(e=>e.stage==='failed');
        item.textContent='本次没有开始上注';
        if(failure){const why=document.createElement('span');why.textContent=reasons[failure.reason]||failure.reason;item.append(' · ',why);}
        list.append(item);
    }
}
function renderLog(){
    events=data.task.mode==='fixed_photo'?data.observation.events:
        [{stage:'approach',time_s:0},...attitudeEvents(data),...data.observation.events].sort((a,b)=>a.time_s-b.time_s);
    buttons=events.map((e,i)=>{
        const b=document.createElement('button'),time=document.createElement('time'),label=document.createElement('span');
        b.className='obs-event';b.dataset.leg=category(e.stage);b.type='button';time.textContent=fmt(e.time_s);
        label.textContent=[stages[e.stage]||e.stage,e.reason&&(reasons[e.reason]||e.reason),e.bytes&&e.bytes+' Byte',
            operations[e.operation],e.satellite,e.device,e.path?.join(' → ')].filter(Boolean).join(' · ');
        b.append(time,label);b.onclick=()=>seekEvent(i);return b;
    });
    $('milestones').replaceChildren(...buttons);
    renderUplink();
}
function renderPointing(){
    historyPoints=pointingHistory(data);
    $('attitudeReadout').hidden=data.task.mode!=='fixed_photo';
    $('pointingEvents').replaceChildren(...historyPoints.map(p=>{
        const b=document.createElement('button');b.type='button';
        b.textContent=fmt(p.time_s)+' · '+p.label;
        b.onclick=()=>{
            if(p.id!==data.task.id)selectMission(p.id);
            seekEvent(events.findIndex(e=>e.time_s===p.time_s&&e.stage===p.event.stage));
        };
        return b;
    }));
}
function selectMission(id){
    const m=data.missions.find(m=>m.task.id===id);
    data={...data,...m};selectedEvent=null;$('missionView').value=id;
    renderLog();updateIdentity();
}
$('missionView').onchange=()=>{stop();selectMission($('missionView').value);paint();};
function paint(){
    const row=data.observation,p=row.product;
    const active=selectedEvent??events.findLastIndex(e=>e.time_s<=t), event=events[active]||{stage:'approach'};
    const tx=row.downlink_segments.find(s=>s.start_s<=t&&t<s.end_s);
    const onGround=events.some(e=>e.stage==='received'&&e.time_s<=t);
    $('stage').textContent=stages[event.stage];$('simClock').textContent='T + '+fmt(t);
    $('passClock').value=t;
    buttons.forEach((b,i)=>b.setAttribute('aria-current',String(i===active)));
    const up=row.uplink_segments?.find(s=>s.start_s<=t&&t<s.end_s);
    const offload=row.offload_segments?.find(s=>s.start_s<=t&&t<s.end_s);
    const leg=up?'uplink':offload?'offload':'downlink',segment=up||offload||tx;
    const route=segment&&events.findLast(e=>e.stage===leg&&e.attempt===segment.attempt)?.path;
    view?.paint(t,event.stage,segment,leg,route,$('passCoverage').checked);
    $('flowReadout').hidden=!segment;
    if(segment)$('flowReadout').textContent=stages[leg]+' · '+(route||[]).join(' → ');
    if(data.task.mode==='fixed_photo'){
        const a=attitudeAngles(data,t).map(v=>Math.abs(v)<.05?0:v);
        $('rollIndicator').hidden=false;$('rollIndicator').style.setProperty('--roll',a[2]+'deg');
        $('mapRoll').textContent=a[2].toFixed(1)+'°';
        $('bodyAngles').textContent=['偏航','俯仰','侧摆'].map((k,i)=>k+' '+a[i].toFixed(1)+'°').join(' · ');
        $('bodyPhase').textContent=phaseAt(historyPoints,t);
    }
    const captured=p&&row.events.some(e=>e.stage==='captured'&&e.time_s<=t);
    const attempt=events.slice(0,active+1).findLast(e=>e.stage==='downlink'||e.stage==='awaiting_downlink')?.attempt;
    const bytes=row.downlink_segments.filter(s=>s.attempt===attempt).reduce((sum,s)=>
        sum+s.bytes*Math.max(0,Math.min(1,(t-s.start_s)/(s.end_s-s.start_s))),0);
    const delivered=onGround?p.bytes:Math.min(p?.bytes??0,Math.round(bytes));
    $('progress').value=p?delivered/p.bytes:0;
    const ready=captured&&row.events.some(e=>e.stage==='awaiting_downlink'&&e.time_s<=t);
    $('downBytes').textContent=ready?mb(delivered)+' / '+mb(p.bytes):'—';
    const fixed=data.task.mode==='fixed_photo';
    $('imageState').hidden=onGround&&!fixed;
    $('imageState').textContent=event.stage==='failed'?(reasons[event.reason]||event.reason):
        onGround?'地面已收齐':captured?(tx?'正在接收影像':stages[event.stage]):'等待拍摄';
    $('productImage').hidden=$('downloadImage').hidden=!onGround||!p?.image_url;
    $('productMeta').textContent=onGround?(fixed?p.id+' · '+p.bytes+' Byte':p.id+' · '+p.pixels+' × '+p.pixels+' RGB · '+mb(p.bytes)):'';
}
$('playPass').onclick=()=>animation?stop():play();
$('passClock').oninput=()=>{stop();selectedEvent=null;t=Number($('passClock').value);paint();};
$('passCoverage').onchange=()=>{if(data)paint();};
$('resetView').onclick=()=>view?.reset();
function invalidate(){
    version++;stop();data=null;events=[];buttons=[];selectedEvent=null;
    $('playPass').disabled=$('passClock').disabled=$('exportSequence').disabled=true;
    $('runPass').disabled=false;$('milestones').replaceChildren();$('stage').textContent='待预演';
    $('simClock').textContent='—';$('passClock').value=0;$('progress').value=0;$('downBytes').textContent='—';
    $('productImage').hidden=$('downloadImage').hidden=true;$('productMeta').textContent='';
    $('imageState').hidden=false;$('imageState').textContent='等待拍摄';
    $('message').textContent='配置已修改，请重新预演。';$('lookupStatus').textContent='';
    $('earthView').style.visibility='hidden';$('uplink').hidden=$('attitudeReadout').hidden=$('viewLabel').hidden=$('offloadKey').hidden=$('flowReadout').hidden=$('rollIndicator').hidden=true;
    for(const id of ['satPin','targetPin','stationPin','computePin'])$(id).hidden=true;
}
function mode(){
    const fixed=$('missionMode').value==='fixed';
    $('fixedFields').disabled=$('fixedFields').hidden=!fixed;
    $('passFields').disabled=$('passFields').hidden=fixed;
    $('rasterHint').hidden=fixed;
    $('uplinkKey').hidden=!fixed;
    $('nextFields').disabled=$('nextFields').hidden=!$('withNext').checked;
    $('runPass').textContent=fixed?'提交拍摄任务':'重新预演';
}
$('missionMode').onchange=()=>{invalidate();mode();};
for(const key of ['craft','targetLat','targetLon','processing','captureTime','imageBytes','yaw','pitch','roll','photoProcessing',
    'nextTime','nextBytes','nextYaw','nextPitch','nextRoll','nextProcessing'])$(key).addEventListener('input',invalidate);
$('withNext').onchange=()=>{invalidate();mode();};
$('sequenceFile').onchange=async()=>{
    const file=$('sequenceFile').files[0];if(!file)return;
    invalidate();
    try{
        if(file.size>512000)throw Error('姿态文件过大');
        const raw=JSON.parse(await file.text());
        const keys=Array.isArray(raw)?raw:raw.samples;
        if(!Array.isArray(keys)||keys.length<2)throw Error('需要至少两个带时标的四元数');
        samples=keys;$('clearSequence').hidden=false;
    }catch(e){samples=null;$('sequenceFile').value='';$('clearSequence').hidden=true;$('message').textContent=e.message;}
};
$('clearSequence').onclick=()=>{samples=null;$('sequenceFile').value='';$('clearSequence').hidden=true;invalidate();};
$('exportSequence').onclick=()=>{
    if(!data)return;
    const file=new Blob([JSON.stringify(data.platform.attitude,null,2)],{type:'application/json'});
    const url=URL.createObjectURL(file),a=document.createElement('a');
    a.href=url;a.download='body-to-orbit-attitude.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),500);
};
async function run(){
    invalidate();const ticket=version;
    $('runPass').disabled=true;$('message').textContent='正在传播轨道并计算任务窗口…';$('stage').textContent='正在计算轨道';
    try{
        const fixed=$('missionMode').value==='fixed';
        const config=fixed?{}:{lat_deg:$('targetLat').valueAsNumber,lon_deg:$('targetLon').valueAsNumber,use_gpu:$('processing').value==='local'};
        if($('craft').value!=='')config.platform=library[Number($('craft').value)];
        if(fixed)config.fixed_photo={satellite:config.platform?.id||'SW-EO-01',
            camera:config.platform?.devices.find(d=>d.kind==='camera').id||'PAN-1',ground_station:'Shanghai-RX',
            capture_s:$('captureTime').valueAsNumber,image_bytes:$('imageBytes').valueAsNumber,
            yaw_pitch_roll_deg:['yaw','pitch','roll'].map(id=>$(id).valueAsNumber),processing:$('photoProcessing').value};
        else if(samples)config.samples=samples;
        if(fixed&&$('withNext').checked)config.next_photo={...config.fixed_photo,capture_s:$('nextTime').valueAsNumber,
            image_bytes:$('nextBytes').valueAsNumber,yaw_pitch_roll_deg:['nextYaw','nextPitch','nextRoll'].map(id=>$(id).valueAsNumber),
            processing:$('nextProcessing').value};
        for(const task of [config.fixed_photo,config.next_photo])if(task?.processing==='remote')task.compute_satellite='SW-CPU-01';
        const response=await fetch('/observation/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(config)});
        const d=await response.json();if(ticket!==version)return;
        if(!response.ok)throw Error(d.error||d.detail||'预演失败');
        display(d);
    }catch(e){if(ticket===version){$('message').textContent=e.message;$('stage').textContent='预演失败';}}
    finally{if(ticket===version)$('runPass').disabled=false;}
}
function updateIdentity(){
    $('lookupId').value=data.task.id;
    const received=data.observation.events.find(e=>e.stage==='received');
    $('lookupStatus').textContent=[data.task.satellite,data.task.camera,'原图 '+data.task.image_bytes+' Byte',
        operations[data.task.processing]||'原图直传',received?'地面收齐 '+data.observation.product.bytes+' Byte':stages[data.observation.status]].join(' · ');
    const query=new URLSearchParams({mode:'fixed',task:data.task.id});
    if(data.batch_id)query.set('batch',data.batch_id);
    $('batchLink').href=data.batch_id?'/photo-batch?'+new URLSearchParams({batch:data.batch_id,task:data.task.id}):'/photo-batch';
    history.replaceState(null,'','?'+query+location.hash);
}
function display(d){
        data=d;t=0;renderLog();renderPointing();$('earthView').style.visibility='visible';view?.load(d);
        $('offloadKey').hidden=!d.compute_platform;
        $('viewLabel').hidden=!d.missions;
        $('missionView').replaceChildren(...(d.missions||[]).map((m,i)=>new Option((i+1)+' · '+fmt(m.task.capture_s)+' · '+(operations[m.task.processing]||'原图直传'),m.task.id)));
        $('missionView').value=d.task.id;
        $('playPass').disabled=$('passClock').disabled=$('exportSequence').disabled=false;
        $('passClock').max=d.duration_s;
        const p=d.observation.product;
        if(p?.image_url){$('productImage').src=p.image_url;$('downloadImage').href=p.image_url;$('downloadImage').download='EO-001.png';}
        else{$('productImage').removeAttribute('src');$('downloadImage').removeAttribute('href');}
        $('message').textContent=view?'SGP4 2.27 · '+d.duration_s+' s':'三维视图不可用';
        if(d.task.mode==='fixed_photo'){
            updateIdentity();
            const focus=location.hash.slice(1);
            if(['uplink','offload','processed'].includes(focus)){
                const first=events.findIndex(e=>e.stage===focus);
                seekEvent(first>=0?first:0);return;
            }
            if(focus==='slew'&&events.some(e=>e.stage==='slewing')){
                stop();t=(d.observation.plan.slew_start_s+d.observation.plan.settle_start_s)/2;paint();return;
            }
        }else{$('lookupStatus').textContent='';history.replaceState(null,'',location.pathname);}
        paint();if(!matchMedia('(prefers-reduced-motion: reduce)').matches)play();
}
async function lookup(){
    invalidate();const ticket=version;
    try{
        const id=$('lookupId').value.trim(),batch=new URLSearchParams(location.search).get('batch');
        const response=await fetch(batch?'/photo-batch/result?'+new URLSearchParams({batch,task:id}):
            '/observation/task?id='+encodeURIComponent(id));
        const d=await response.json();if(ticket!==version)return;
        if(!response.ok)throw Error(d.error||'未找到该任务 ID');
        const first=d.missions?.[0].task||d.task,second=d.missions?.[1]?.task;
        $('missionMode').value='fixed';$('withNext').checked=Boolean(second);mode();
        $('captureTime').value=first.capture_s;$('imageBytes').value=first.image_bytes;$('photoProcessing').value=first.processing||'raw';
        ['yaw','pitch','roll'].forEach((id,i)=>$(id).value=first.yaw_pitch_roll_deg[i]);
        if(second){
            $('nextTime').value=second.capture_s;$('nextBytes').value=second.image_bytes;$('nextProcessing').value=second.processing||'raw';
            ['nextYaw','nextPitch','nextRoll'].forEach((id,i)=>$(id).value=second.yaw_pitch_roll_deg[i]);
        }
        if(d.task.satellite==='SW-EO-01')$('craft').value='';
        else{
            let i=library.findIndex(p=>p.id===d.platform.id);
            if(i<0){i=library.push(d.platform)-1;$('craft').add(new Option(d.platform.id,String(i)));}
            $('craft').value=String(i);
        }
        display(d);
    }catch(error){if(ticket===version)$('lookupStatus').textContent=error.message;}
}
$('lookupForm').onsubmit=e=>{e.preventDefault();lookup();};
$('missionForm').onsubmit=e=>{e.preventDefault();run();};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
const params=new URLSearchParams(location.search);
if(params.get('mode')==='fixed'||params.has('task')){
    $('missionMode').value='fixed';invalidate();mode();$('message').textContent='';
    if(params.has('task')){$('lookupId').value=params.get('task');lookup();}
}else{mode();run();}
