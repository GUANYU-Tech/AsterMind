<script setup lang="ts">
import {computed,nextTick,onMounted,ref,shallowRef,watch} from 'vue'
import {asset,type Batch,type TracksModule,type Mission,type EventRow,type Scene} from './archive'
import {useClock} from './clock'
import {tr,label,reasonText,stamp,nodeName} from './locale'
import {computePresets,formatThroughput} from './computeThroughput'
import {activityForNode,pathNodes} from './nodeActivity'
import NodeInspector from './NodeInspector.vue'
import OrbitView from './OrbitView.vue'
import FleetOverview from './FleetOverview.vue'
import FaultEvents from './FaultEvents.vue'
import RunTiming from './RunTiming.vue'
import EnergyReport from './EnergyReport.vue'
const p=defineProps<{batch:Batch}>()
function vlmHardwareName(id:string){
  return computePresets.gpu.find(preset=>preset.vlmHardwareId===id)?.name ?? id
}
const query=new URLSearchParams(location.search)
const {time,speed,playing,slow,seek,run,pause,inspect}=useClock(p.batch.duration_s)
const playbackSpeeds=p.batch.duration_s>=3600?[0.25,1,4,16,60,240,1440]:[0.25,1,4,16]
const api=shallowRef<TracksModule>(),error=ref(''),filter=ref('all'),search=ref('')
const selected=ref(p.batch.missions.find(m=>m.request.id===query.get('task'))?.request.id??p.batch.missions.find(m=>m.plan.command)?.request.id??p.batch.missions[0]?.request.id)
const mission=computed(()=>p.batch.missions.find(m=>m.request.id===selected.value))
const tracks=computed(()=>api.value?p.batch.missions.map(api.value.makeTrack):[])
const byId=computed(()=>new Map(tracks.value.map(t=>[t.id,t])))
const scene=shallowRef<Scene>(),node=ref(''),nodePanel=ref(false)
const activity=computed(()=>activityForNode(tracks.value,node.value))
const nodeCue=computed(()=>{
  const a=activity.value,t=time.value
  const live=a.spans.find(s=>s.start<=t&&t<s.end)
  if(live)return live.id+' · '+label(live.kind)
  let last
  for(const item of a.events){if(item.event.time_s>t)break;last=item}
  if(!last)return tr('暂无执行记录','No execution yet')
  const when=last.event.time_s===t?'':tr('最近','Last')+' · '
  return when+last.mission.request.id+' · '+label(last.event.stage)+' · '+stamp(last.event.time_s)+' s'
})
const scope=computed(()=>node.value?activity.value.missions:p.batch.missions)
const visible=computed(()=>scope.value.filter(m=>(filter.value==='all'||m.observation.status===filter.value)&&m.request.id.toLowerCase().includes(search.value.trim().toLowerCase())))
const name=(id:string)=>nodeName(id,scene.value)
const uplink=computed(()=>mission.value?.observation.uplink_segments?.filter(s=>s.end_s>s.start_s&&s.bytes>0)??[])
const firstAttempt=computed(()=>uplink.value.filter(s=>s.attempt===uplink.value[0]?.attempt))
const slowSegment=computed(()=>{
  const segs=firstAttempt.value
  if(!segs.length)return
  return {start:segs[0].start_s,end:segs[segs.length-1].end_s}
})
const uploadBytes=computed(()=>firstAttempt.value.reduce((sum,s)=>sum+s.bytes*Math.min(1,Math.max(0,(time.value-s.start_s)/(s.end_s-s.start_s))),0))
const log=computed(()=>mission.value?.observation.events??[])
const processingDevice=computed(()=>log.value.find(event=>event.stage==='processing')?.device)
const original=computed(()=>mission.value?.observation.original)
const imageSpec=computed(()=>original.value?.metadata??original.value)
const imageBytes=computed(()=>original.value?.bytes??mission.value?.plan.command?.image_bytes??mission.value?.request.image_bytes)
const tab=ref('events')
watch(playing,value=>{if(!value)persist()})
function persist(){
  const q=new URLSearchParams({batch:p.batch.id,t:String(time.value)})
  if(selected.value)q.set('task',selected.value)
  if(node.value){q.set('node',node.value);if(!nodePanel.value)q.set('view','request')}
  history.replaceState(null,'',location.pathname+'?'+q)
}
function jump(t:number){seek(t);persist()}
function select(m:Mission){selected.value=m.request.id;nodePanel.value=false;tab.value='events';persist()}
function follow(id:string){
  node.value=id;nodePanel.value=Boolean(id);filter.value='all';search.value=''
  if(id&&!scope.value.some(m=>m.request.id===selected.value)){
    const live=activity.value.spans.find(s=>s.start<=time.value&&time.value<s.end)
    selected.value=live?.id??scope.value[0]?.request.id??''
  }else if(!id&&!selected.value){selected.value=p.batch.missions[0]?.request.id??''}
  persist()
}
function sceneLoaded(data:Scene){
  scene.value=data
  const id=query.get('node')
  if(id&&(data.actors[id]||data.stations.some(s=>s.ingress_id===id))){
    follow(id)
    if(query.get('view')==='request'&&mission.value)select(mission.value)
  }
}
async function pickOnMap(id:string){
  follow(id)
  if(id&&matchMedia('(max-width: 540px)').matches){
    await nextTick()
    document.querySelector('.node-detail')?.scrollIntoView({block:'nearest'})
  }
}
function jumpOnNode(m:Mission,t:number){selected.value=m.request.id;jump(t)}
function selectFromFleet(m:Mission){
  if(!scope.value.includes(m))follow('')
  filter.value='all';search.value='';select(m);document.querySelector('.inspector')?.scrollIntoView({block:'nearest'})
}
function at(e:EventRow){jump(e.time_s)}
const stage=query.get('stage'),atStage=log.value.find(e=>e.stage===(stage==='capture'?'captured':stage))
if(atStage)seek(atStage.time_s)
else if(query.has('t'))seek(Number(query.get('t')))
function changeFilter(next:string){
  filter.value=next
  if(visible.value.length&&!visible.value.some(m=>m.request.id===selected.value))select(visible.value[0])
}
function phase(m:Mission){
  const t=byId.value.get(m.request.id)
  return t&&api.value?api.value.phaseAt(t,time.value):'pending'
}
onMounted(async()=>{try{api.value=await asset('batch-tracks.js') as TracksModule}catch(e){error.value=String(e)}})
</script>
<template><div class="wrap replay"><div class="run-title"><div><a class="crumb" href="/v1.1/history">← {{tr('遥感运行记录','Observation runs')}}</a><h1>{{tr('遥感任务回放','Observation replay')}}</h1></div>
<div class="run-stats"><span><b>{{batch.missions.length}}</b>{{tr('请求','requests')}}</span><span class="mint"><b>{{batch.counts.received??0}}</b>{{tr('地面收齐','delivered')}}</span><span class="amber"><b>{{batch.counts.rejected??0}}</b>{{tr('排期拒绝','rejected')}}</span><span v-if="batch.counts.failed" class="fault-count"><b>{{batch.counts.failed}}</b>{{tr('执行失败','failed during execution')}}</span></div></div>
<section class="transport card"><button class="play" :aria-label="playing?tr('暂停','Pause'):tr('播放','Play')" @click="playing?pause():run()">{{playing?'Ⅱ':'▶'}}</button><label class="clock">T + {{stamp(time)}} s</label>
<input type="range" min="0" :max="batch.duration_s" step="any" :value="time" @input="jump(Number(($event.target as HTMLInputElement).value))" :aria-label="tr('仿真时刻','Simulation time')">
<span class="duration">{{batch.duration_s}} s</span><select v-model.number="speed" :aria-label="tr('播放速度','Playback speed')"><option v-for="n in playbackSpeeds" :key="n" :value="n">{{n}}×</option></select></section>
<FaultEvents :batch="batch" :scene="scene" :task="selected" :time="time" @seek="jump"/>
<RunTiming v-if="batch.phase_wall_s" :phases="batch.phase_wall_s" :total="batch.total_wall_s!" :rebuilds="batch.pointing_rebuilds??0"/>
<EnergyReport v-if="batch.energy" :report="batch.energy" :node="node" :time="time" @seek="jump"/>
<p v-if="error" role="alert">{{error}}</p><div class="replay-grid" :class="{tracking:node}">
<aside class="card queue"><div class="section-title"><h2>{{node?tr('关联请求','Related requests'):tr('请求','Requests')}}</h2><code>{{visible.length}}</code></div>
<input type="search" v-model="search" :placeholder="tr('搜索请求 ID','Search request ID')" :aria-label="tr('搜索请求','Search requests')">
<select :value="filter" @change="changeFilter(($event.target as HTMLSelectElement).value)" :aria-label="tr('最终结果筛选','Final outcome filter')"><option value="all">{{tr('全部结果','All outcomes')}}</option><option v-for="(_,status) in batch.counts" :value="status">{{label(String(status))}}</option></select>
<div class="request-list"><button v-for="m in visible" :class="{selected:selected===m.request.id}" :aria-pressed="selected===m.request.id" @click="select(m)"><code>{{m.request.id}}</code><small :data-phase="phase(m)">{{label(phase(m))}}</small></button><p v-if="!visible.length">{{tr('没有匹配的请求','No matching requests')}}</p></div></aside>
<OrbitView v-if="api" :batch="batch.id" :missions="batch.missions" :mission="mission" :api="api" :tracks="tracks" :time="time" :node="node" :cue="nodeCue" @loaded="sceneLoaded" @pick="pickOnMap"/><div v-else class="card">{{tr('载入回放…','Loading replay…')}}</div>
<NodeInspector v-if="nodePanel&&scene" :key="node" :node="node" :scene="scene" :activity="activity" :time="time" @release="follow('')" @open="select" @seek="jumpOnNode"/>
<section v-else-if="mission" class="card inspector"><button v-if="node" class="back-node" @click="nodePanel=true;persist()">← {{name(node)}}</button><div class="section-title"><h2>{{mission.request.id}}</h2><span class="status" :data-phase="phase(mission)">{{label(phase(mission))}}</span></div>
<div class="tabs"><button :aria-pressed="tab==='events'" @click="tab='events'">{{tr('执行时间线','Event log')}}</button><button :aria-pressed="tab==='info'" @click="tab='info'">{{tr('任务信息','Request details')}}</button></div>
<div v-if="tab==='events'"><p class="reject" v-if="mission.plan.reason">{{reasonText(mission)}}</p>
<button v-if="slowSegment" class="slow" @click="inspect(slowSegment.start,slowSegment.end)">{{slow?tr('上注慢放中','Slowing uplink'):tr('慢放指令上注','Slow uplink playback')}} ▷</button>
<p v-if="slowSegment&&time>=slowSegment.start&&time<=slowSegment.end" class="uplink-progress">{{tr('本次上注已发送','Uplink sent')}} {{Math.floor(uploadBytes)}} / {{Math.round(firstAttempt.reduce((sum,s)=>sum+s.bytes,0))}} Byte</p>
<ol class="events"><li v-for="(ev,i) in log" :key="i" :class="{future:ev.time_s>time,now:ev.time_s===time}"><button @click="at(ev)"><strong>{{label(ev.stage)}}</strong><time>{{stamp(ev.time_s)}} s</time><small v-if="ev.path||ev.bytes!==undefined||ev.device||ev.station||ev.duration_s!==undefined">{{[pathNodes(ev.path).map(name).join(' → '),ev.device,ev.station&&name(ev.station),ev.bytes!==undefined?ev.bytes.toLocaleString()+' Byte':'',ev.duration_s!==undefined?stamp(ev.duration_s*1000)+' ms':''].filter(Boolean).join(' · ')}}</small><small v-if="ev.storage">{{ev.storage.device_id}} · {{ev.storage.used_blocks}} / {{ev.storage.total_blocks}} {{tr('块已用','blocks used')}}</small><small v-if="ev.reason">{{reasonText(mission,ev)}}</small></button></li></ol></div>
<dl v-else class="details">
<template v-if="mission.capture_series"><dt>{{tr('连续拍摄','Image series')}}</dt><dd>{{mission.capture_series.id}} · {{mission.capture_series.index}} / {{mission.capture_series.count}}</dd></template>
<dt>{{tr('拍摄时间要求','Requested exposure')}}</dt><dd>{{mission.request.capture_s}}<template v-if="mission.request.latest_capture_s!=null"> – {{mission.request.latest_capture_s}}</template> s</dd>
<template v-if="mission.request.delivery_deadline_s!=null"><dt>{{tr('地面收齐截止','Ground receipt deadline')}}</dt><dd>{{mission.request.delivery_deadline_s}} s</dd></template>
<template v-if="mission.plan.command?.capture_s!=null"><dt>{{tr('排定拍摄时刻','Scheduled exposure')}}</dt><dd>{{mission.plan.command.capture_s}} s</dd></template>
<dt>{{tr('地面目标','Ground target')}}</dt><dd v-if="mission.request.target">{{mission.request.target.lat_deg}}°, {{mission.request.target.lon_deg}}°</dd><dd v-else>{{tr('归档请求指定了姿态角','Archived attitude command')}}</dd>
<dt>{{tr('上注站 → 接收站','Uplink → delivery station')}}</dt><dd>{{name(mission.request.uplink_station??mission.request.ground_station)}} → {{name(mission.request.ground_station)}}</dd>
<dt>{{tr('成像星 / 相机','Satellite / camera')}}</dt><dd>{{mission.plan.command?name(mission.plan.command.satellite):'—'}} / {{mission.plan.command?.camera??'—'}}</dd>
<template v-if="mission.plan.command?.yaw_pitch_roll_deg"><dt>{{tr('拍摄姿态（偏航 / 俯仰 / 滚转）','Exposure attitude (yaw / pitch / roll)')}}</dt><dd>{{mission.plan.command.yaw_pitch_roll_deg.map(a=>a.toFixed(2)+'°').join(' / ')}}</dd></template>
<dt>{{tr('任务需求','Task requirement')}}</dt><dd>{{label(mission.request.processing_demo?'demo_'+mission.request.processing_demo.method:mission.request.processing)}}</dd>
<template v-if="mission.request.processing!=='raw'"><dt>{{tr('处理卫星','Processing satellite')}}</dt><dd>{{mission.plan.command?name(mission.plan.command.compute_satellite||mission.plan.command.satellite):'—'}}</dd></template>
<template v-if="processingDevice"><dt>{{tr('处理设备','Processing device')}}</dt><dd>{{processingDevice}}</dd></template>
<dt>{{tr('原图大小','Original image size')}}</dt><dd>{{imageBytes==null?'—':imageBytes.toLocaleString()+' Byte'}}</dd>
<template v-if="original?.metadata"><dt>{{tr('图像格式','Image format')}}</dt><dd>{{original.metadata.format}}</dd><dt>{{tr('像元数据 / 图像头','Pixel data / header')}}</dt><dd>{{original.metadata.data_bytes.toLocaleString()}} / {{original.metadata_bytes}} Byte</dd></template>
<template v-if="imageSpec?.width_pixels"><dt>{{tr('影像规格','Image specification')}}</dt><dd>{{imageSpec.width_pixels}} × {{imageSpec.height_pixels}} · {{imageSpec.bands}} {{tr('波段','bands')}} · {{imageSpec.bits_per_sample}} bit</dd></template>
<template v-if="mission.observation.product?.processing_method">
<dt>{{mission.request.processing_demo?.duration_s?tr('每幅图处理时间','Processing time per image'):tr('计算耗时（估算）','Estimated compute time')}}</dt><dd>{{stamp(mission.observation.product.estimated_duration_s??0)}} s<template v-if="mission.observation.product.effective_gops !== undefined"> · {{formatThroughput(mission.observation.product.effective_gops)}}</template></dd>
<dt>{{tr('回传结果','Delivered result')}}</dt><dd>{{label('demo_result_'+mission.observation.product.result_type)}} · {{mission.observation.product.bytes.toLocaleString()}} Byte</dd>
</template>
<template v-if="mission.observation.product?.model_id"><dt>{{tr('模型','Model')}}</dt><dd>{{mission.observation.product.model_id}}</dd></template>
<template v-if="mission.observation.product?.model_input">
<dt>{{tr('模型图像输入','Model image input')}}</dt>
<dd>{{mission.observation.product.model_input.model_image_px}} × {{mission.observation.product.model_input.model_image_px}}<template v-if="mission.observation.product.model_input.image_tiles>1"> × {{mission.observation.product.model_input.image_tiles}} {{tr('块','tiles')}}</template> · {{mission.observation.product.model_input.vision_tokens}} {{tr('视觉 token','vision tokens')}}</dd>
<dt>{{tr('RGB 波段编号','RGB band indices')}}</dt><dd>{{mission.observation.product.model_input.rgb_bands.join(', ')}}</dd>
</template>
<template v-if="mission.observation.product?.hardware_id">
<dt>{{tr('GPU 型号','GPU model')}}</dt><dd>{{vlmHardwareName(mission.observation.product.hardware_id)}}</dd>
</template>
<template v-if="mission.observation.product?.fast_roofline">
<dt>{{tr('算力／显存带宽利用率','Tensor / HBM utilization')}}</dt><dd>{{stamp(mission.observation.product.fast_roofline.tensor_percent)}}% / {{stamp(mission.observation.product.fast_roofline.hbm_percent)}}%</dd>
</template>
<template v-if="mission.observation.product?.gpu_batch_id"><dt>{{tr('GPU 批次','GPU batch')}}</dt><dd>{{mission.observation.product.gpu_batch_id}} · {{mission.observation.product.gpu_batch_size}} {{tr('条请求','requests')}}</dd></template>
<template v-for="(seconds,phase) in mission.observation.product?.phase_durations_s" :key="phase">
<dt>{{label(phase)}}</dt><dd>{{stamp(seconds*1000)}} ms</dd>
</template>
<template v-if="mission.observation.product?.model_id && !mission.observation.product.processing_method"><dt>{{tr('回传结果','Delivered result')}}</dt><dd>{{mission.observation.product.result_type}} · {{mission.observation.product.bytes.toLocaleString()}} Byte</dd></template>
<dt>{{tr('最终结果','Final outcome')}}</dt><dd>{{label(mission.observation.status)}}</dd></dl></section></div>
<FleetOverview v-if="api" :tracks="tracks" :api="api" :time="time" :selected="selected" @select="selectFromFleet($event.mission)"/>
</div></template>

<style>.fault-count{color:#ff888b}</style>
