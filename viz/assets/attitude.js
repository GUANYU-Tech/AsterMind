import {renderComparison} from './attitude-comparison.js';
import {createOrbitView} from './attitude-view.js';
import {deviceNames,renderInventory} from './device-inventory.js';
import {renderLaserSettings,renderCameraSettings,laserInputError} from './laser-settings.js';

const $ = id => document.getElementById(id);
const types = {custom:'自定义卫星',compute:'计算卫星',communication:'通信卫星',remote_sensing:'遥感卫星'};
const presets = {custom:[],compute:['gpu'],communication:['laser','rf'],remote_sensing:['camera','storage']};
const storageKey = 'astermind.attitude.v2';
const option = (value,text) => new Option(text,value);
const options = (el,rows) => el.replaceChildren(...rows.map(([v,t])=>option(v,t)));
function unitDevice(kind,id,sign=1){
    const d={kind,id};
    if(['laser','rf','camera','sar'].includes(kind)){
        const axis=['camera','sar'].includes(kind)?[0,0,1]:[sign,0,0];
        d.mount={axis,position_m:[...axis]};
    }
    if(kind==='rf')Object.assign(d,{capture_deg:12,track_deg:15,max_track_deg_s:30});
    return d;
}
function createSat(id,kind,phase,sign=1){
    return {phase_deg:phase,platform:{id,kind,body_radius_m:0.5,
        devices:presets[kind].map(k=>unitDevice(k,k+'-1',sign))}};
}
const first=createSat('SW-A','remote_sensing',0);
first.platform.devices.push(unitDevice('laser','laser-1'));
let library=[first,createSat('SW-B','communication',14,-1)];
try{
    const saved=JSON.parse(localStorage.getItem(storageKey)??localStorage.getItem('astermind.attitude.v1'));
    if(saved?.length){
        library=saved;
        for(const sat of library)for(const d of sat.platform.devices){
            for(const key of ['electrical_power_w','heat_w']){
                const values=d.modes?.map(m=>m[key]);
                if(d[key]==null&&values?.length&&values.every(v=>v===values[0]))d[key]=values[0];
            }
            delete d.modes;delete d.peak_fp32_tflops;delete d.capacity_gb;
        }
    }
}catch{}
let index=0, equipment=0, result=null, revision=0, timer=0;
let gpuCatalog=null;
async function showGpuModel(d){
    $('gpuModelField').hidden=d?.kind!=='gpu';
    if(d?.kind!=='gpu')return;
    const select=$('gpuModel');
    const populate=models=>{
        const rows=[['','未指定型号'],...models.map(h=>[h.id,h.name])];
        if(d.hardware_id&&!rows.some(([id])=>id===d.hardware_id))rows.push([d.hardware_id,d.hardware_id]);
        options(select,rows);select.value=d.hardware_id??'';
    };
    populate([]);
    try{
        gpuCatalog??=fetch('/native-scene-catalog').then(async r=>{
            if(!r.ok)throw Error(r.statusText);
            return (await r.json()).hardware;
        });
        const models=await gpuCatalog;
        if(platform().devices[equipment]===d){populate(models);select.title='';}
    }catch{gpuCatalog=null;select.title='GPU 型号目录加载失败';}
}
const current=()=>library[index], platform=()=>current().platform;
function pause(){clearInterval(timer);timer=0;$('play').textContent='播放';}
function invalidate(){
    revision++; pause(); clearPreview(); $('run').disabled=false;
    try{localStorage.setItem(storageKey,JSON.stringify(library));}catch{}
    $('message').textContent='配置已修改，请运行预演。'; show(0);
}
function vectorEditor(parent,title,names,values){
    const caption=document.createElement('p');caption.className='caption';caption.textContent=title;
    const row=document.createElement('div');row.className='triple';
    names.forEach((name,i)=>{
        const label=document.createElement('label');label.textContent=name;
        const input=document.createElement('input');input.type='number';input.step='any';input.value=values[i];
        input.onchange=()=>{if(input.value!=='' && Number.isFinite(input.valueAsNumber)){values[i]=input.valueAsNumber;invalidate();}};
        label.append(input);row.append(label);
    });parent.append(caption,row);
}
for(const [id,key] of [['power','electrical_power_w'],['heat','heat_w']]){
    const input=$(id);
    input.onchange=()=>{
        const d=platform().devices[equipment];
        if(!input.validity.valid){input.reportValidity();input.value=d[key]??'';return;}
        d[key]=input.value===''?null:input.valueAsNumber;
        invalidate();
    };
}
function sync(){
    const p=platform();
    options($('sat'),library.map((x,i)=>[i,x.platform.id]));$('sat').value=index;
    const peer=$('peer').options.length ? $('peer').value : null;
    options($('peer'),[['','单星观察'],...library.flatMap((x,i)=>i===index?[]:[[x.platform.id,x.platform.id]])]);
    $('peer').value=peer===''||library.some((x,i)=>i!==index&&x.platform.id===peer)?peer:(library.find((_,i)=>i!==index)?.platform.id??'');
    $('name').value=p.id;$('kind').value=p.kind;$('phase').value=current().phase_deg;$('radius').value=p.body_radius_m;
    options($('device'),p.devices.map((d,i)=>[i,deviceNames[d.kind]+' · '+d.id]));
    equipment=Math.max(0,Math.min(equipment,p.devices.length-1));$('device').value=equipment;
    $('unmount').disabled=!p.devices.length;$('remove').disabled=library.length<2;
    const d=p.devices[equipment], fields=$('mountFields');fields.replaceChildren();
    $('deviceRatings').hidden=!d;
    $('power').value=d?.electrical_power_w??'';$('heat').value=d?.heat_w??'';
    showGpuModel(d);
    $('laserSettings').hidden=d?.kind!=='laser';
    renderLaserSettings($('laserFields'),d,invalidate);
    $('cameraSettings').hidden=d?.kind!=='camera';
    renderCameraSettings($('cameraFields'),d,invalidate);
    if(d?.mount){
        vectorEditor(fields,'孔径位置 · 本体系 m',['X','Y','Z'],d.mount.position_m);
        vectorEditor(fields,'视轴 · 本体系单位向量',['X','Y','Z'],d.mount.axis);

    }
}
function unique(prefix,used){let n=1;while(used.includes(prefix+n))n++;return prefix+n;}
$('sat').onchange=()=>{index=Number($('sat').value);equipment=0;sync();invalidate();};
$('create').onclick=()=>{library.push(createSat(unique('SW-',library.map(x=>x.platform.id)),'custom', Math.min(180,library.length*8)));index=library.length-1;equipment=0;sync();invalidate();};
$('remove').onclick=()=>{library.splice(index,1);index=0;equipment=0;sync();invalidate();};
$('name').onchange=()=>{const id=$('name').value.trim();if(!/^[A-Za-z0-9_.-]{1,40}$/.test(id)||library.some((x,i)=>i!==index&&x.platform.id===id)){sync();$('message').textContent='ID 需唯一，可使用字母、数字、点、下划线和连字符。';return;}platform().id=id;sync();invalidate();};
$('kind').onchange=()=>{const p=platform();p.kind=$('kind').value;
    for(const k of presets[p.kind])if(!p.devices.some(d=>d.kind===k))p.devices.push(unitDevice(k,k+'-1')); sync();invalidate();};
for(const [key,target,prop] of [['phase',current,'phase_deg'],['radius',platform,'body_radius_m']]){
    $(key).onchange=()=>{target()[prop]=$(key).valueAsNumber;invalidate();};
}
$('device').onchange=()=>{equipment=Number($('device').value);sync();show(Number($('time').value));};
$('gpuModel').onchange=()=>{platform().devices[equipment].hardware_id=$('gpuModel').value||null;invalidate();};
$('unmount').onclick=()=>{platform().devices.splice(equipment,1);sync();invalidate();};
$('install').onclick=()=>{const kind=$('equipment').value, ds=platform().devices;ds.push(unitDevice(kind,unique(kind+'-',ds.map(d=>d.id))));equipment=ds.length-1;sync();invalidate();};
for(const id of ['alt','inc','duration','peer'])$(id).onchange=invalidate;
let inspected=null,view=null,runInputs=null,updateComparison=renderComparison(null);
try{view=createOrbitView($('globe'),openConfig);}catch(err){
    console.error(err);$('pickHint').textContent='三维视图不可用，可通过按钮查看卫星配置。';
}
function clearPreview(){
    result=null;runInputs=null;inspected=null;
    $('play').disabled=$('time').disabled=$('openConfig').disabled=true;
    if($('satConfig').open)$('satConfig').close();
    updateComparison=renderComparison(null);
}
function openConfig(id){
    const sat=result?.platforms.find(p=>p.id===id);
    if(!sat)return;
    inspected=id;
    $('inspectSat').value=id;
    const values=$('configValues');values.replaceChildren();
    const orbit=runInputs.satellites.find(s=>s.platform.id===id);
    for(const [key,value] of [['平台类型',types[sat.kind]],['星体指向','对地心'],
        ['轨道高度',runInputs.altitude_km+' km'],['轨道倾角',runInputs.inclination_deg+'°'],
        ['初始轨道相位',orbit.phase_deg+'°'],['星体半径',sat.body_radius_m+' m']]){
        const term=document.createElement('dt'),def=document.createElement('dd');
        term.textContent=key;def.textContent=value;values.append(term,def);
    }
    renderInventory($('inventory'),id,sat.devices);
    const mounted=sat.devices.filter(d=>d.mount);
    $('mountDetails').hidden=!mounted.length;
    const host=$('mountReadout');host.replaceChildren();
    if(mounted.length){
        const table=document.createElement('table'),head=table.createTHead().insertRow();
        for(const label of ['设备 ID','本体系位置（m）','本体系视轴']){
            const th=document.createElement('th');th.textContent=label;th.scope='col';head.append(th);
        }
        const body=table.createTBody();
        for(const d of mounted){
            const row=body.insertRow();
            for(const value of [d.id,d.mount.position_m.join(', '),d.mount.axis.join(', ')])row.insertCell().textContent=value;
        }
        host.append(table);
    }
    if(!$('satConfig').open)$('satConfig').showModal();
    show(Number($('time').value));
}
$('inspectSat').onchange=()=>openConfig($('inspectSat').value);
$('openConfig').onclick=()=>openConfig(inspected??result?.platforms[0].id);
function show(t){
    $('clock').value=t+' s';$('time').value=t;
    updateComparison(t);
    const link=result?.mounted_events.findLast(e=>e.time_s<=t);
    view?.(result,t,inspected,platform().devices[equipment]?.id,link);
}
async function simulate(){
    const invalid=document.querySelector('#laserFields input:invalid, #cameraFields input:invalid');
    if(invalid){invalid.reportValidity();return;}
    const ticket=++revision;pause();clearPreview();show(0);
    const peer=library.find(x=>x.platform.id===$('peer').value);
    // Apply this preview's pointing rule to both nodes, including older saved assemblies.
    const selectedPair=(peer?[current(),peer]:[current()]).map(sat=>({
        ...sat, platform:{...sat.platform,attitude:{mode:'nadir'}}
    }));
    for(const {platform:p} of selectedPair)for(const device of p.devices){
        const error=['laser','camera'].includes(device.kind)&&laserInputError(device);
        if(error){$('message').textContent=p.id+' / '+device.id+' · '+error;return;}
    }
    const payload={satellites:selectedPair,altitude_km:$('alt').valueAsNumber,inclination_deg:$('inc').valueAsNumber,duration_s:$('duration').valueAsNumber};
    $('message').textContent='正在传播轨道、计算姿态并分配终端…';$('run').disabled=true;
    try{
        const response=await fetch('/attitude/simulate',{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify(payload)});
        const data=await response.json();if(ticket!==revision)return;
        if(!response.ok)throw Error(data.error||data.detail||'预演失败');
        result=data;runInputs=payload;updateComparison=renderComparison(data);
        options($('inspectSat'),data.platforms.map(s=>[s.id,s.id]));
        $('time').max=data.frames.length-1;
        $('play').disabled=$('time').disabled=$('openConfig').disabled=false;
        $('message').textContent='Basilisk '+data.versions.bsk+'  ·  SGP4 '+data.versions.sgp4+'  ·  '+data.epoch;
        show(Math.min(2,data.frames.length-1));
    }catch(e){if(ticket===revision)$('message').textContent=e.message;}finally{if(ticket===revision)$('run').disabled=false;}
}
$('run').onclick=simulate;$('time').oninput=()=>{pause();show(Number($('time').value));};
$('play').onclick=()=>{if(timer)return pause();if(!result)return;
    if(Number($('time').value)>=result.frames.length-1)show(0);$('play').textContent='暂停';
    timer=setInterval(()=>{const t=Number($('time').value)+1;if(t>=result.frames.length-1)pause();show(t);},120);};
options($('kind'),Object.entries(types));options($('equipment'),Object.entries(deviceNames).filter(([kind])=>kind!=='terminal'));sync();simulate();
