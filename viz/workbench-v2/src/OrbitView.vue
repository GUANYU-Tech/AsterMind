<script setup lang="ts">
import {onMounted,onUnmounted,reactive,ref,shallowRef,watch,computed,nextTick} from 'vue'
import {archive,asset,type Mission,type Scene,type Painter,type Track,type TracksModule} from './archive'
import {en,nodeName,tr} from './locale'
const p=defineProps<{batch:string;missions:Mission[];mission?:Mission;tracks:Track[];api:TracksModule;time:number;node:string;cue:string}>()
const emit=defineEmits<{pick:[id:string];loaded:[data:Scene]}>()
const shell=ref<HTMLElement>(),labels=ref<HTMLElement>(),view=ref<'3D'|'2D'>('3D')
const scene=shallowRef<Scene>(),close=ref(false),error=ref(''),fallback=ref(false)
const focused=ref(true)
const inspected=computed(()=>p.node||p.mission?.plan.command?.satellite||'')
const hiddenFootprints=reactive(new Set<string>())
const footprint=computed({
  get:()=>!hiddenFootprints.has(inspected.value),
  set:(visible:boolean)=>{if(visible)hiddenFootprints.delete(inspected.value);else hiddenFootprints.add(inspected.value)}
})
const angles=ref(''),ready=ref(false)
const actor=computed(()=>scene.value?.actors[inspected.value])
const hasCamera=computed(()=>actor.value?.platform.devices.some(d=>d.kind==='camera'))
const anchor=ref<HTMLElement>(),groundHit=ref(false),inView=ref(false)
function onFootprint(hit:boolean,x?:number,y?:number){
  groundHit.value=hit
  inView.value=x!==undefined&&y!==undefined
  if(!anchor.value||x===undefined||y===undefined)return
  anchor.value.style.transform='translate('+x+'px,'+y+'px)'
  anchor.value.classList.toggle('leftward',x>(shell.value?.clientWidth??0)/2)
  anchor.value.classList.toggle('upward',y>(shell.value?.clientHeight??0)-35)
}
let painter:Painter|undefined,generation=0,disposed=false
let poseLabel:((rows:unknown[],t:number)=>string)|undefined
function pick(id:string){emit('pick',id)}
function paint(){
  if(!scene.value||!painter)return
  const actions=[]
  const focus=view.value==='2D'&&focused.value
  const tracks=focus?p.tracks.filter(t=>t.id===p.mission?.request.id):p.tracks
  for(const track of tracks){
    const kind=p.api.phaseAt(track,p.time),cmd=track.mission.plan.command
    if(cmd&&(kind==='captured'||kind==='processing'))actions.push({kind,id:track.id,node:kind==='captured'?cmd.satellite:cmd.compute_satellite||cmd.satellite,camera:cmd.camera})
  }
  painter.paint(p.time,p.api.activeRoutes(tracks,p.time),actions,p.mission,{inspected:inspected.value,close:close.value,focused:focus,coverage:new Set(footprint.value&&hasCamera.value?[inspected.value]:[]),pick,pickStation:pick,name:id=>nodeName(id,scene.value),tracking:Boolean(p.node),onFootprint})
  angles.value=actor.value&&poseLabel?poseLabel(actor.value.frames,p.time):''
}
async function mount(){
  const token=++generation
  painter?.dispose();painter=undefined;ready.value=false;error.value='';onFootprint(false)
  if(!scene.value||!shell.value||!labels.value)return
  const mode=view.value
  try{
    const mod=await asset(mode==='3D'?'batch-orbit.js':'global-photo-map.js')
    if(token!==generation||disposed)return
    const canvas=document.createElement('canvas')
    canvas.setAttribute('aria-label',tr('星座轨道视图','Constellation orbit view'));shell.value.replaceChildren(canvas);labels.value.replaceChildren()
    painter=mode==='3D'?mod.batchOrbit(canvas,labels.value,scene.value):mod.globalMap(canvas,labels.value,scene.value,p.missions)
    ready.value=true;paint()
  }catch(e){
    if(token!==generation||disposed)return
    if(mode==='3D'){fallback.value=true;view.value='2D'}
    else error.value=String(e)
  }
}
watch(view,mount)
watch(inspected,()=>{if(!actor.value)close.value=false})
watch([()=>p.time,()=>p.mission,()=>p.node,inspected,close,footprint,focused,en],paint,{flush:'post'})
onMounted(async()=>{
  try{
    const [data,geo]=await Promise.all([archive<Scene>('/photo-batch/scene?'+new URLSearchParams({batch:p.batch})),asset('photo-view-geometry.js')])
    if(disposed)return
    scene.value=data;emit('loaded',data)
    poseLabel=(rows,t)=>geo.rollPitch(geo.replayPose(rows,t))
    await nextTick();await mount()
  }catch(e){if(!disposed)error.value=String(e)}
})
onUnmounted(()=>{disposed=true;generation++;painter?.dispose()})
</script>
<template><section class="orbit card"><div class="section-title"><h2>{{tr('轨道视图','Orbit view')}}</h2><div class="toggle"><button v-for="mode in (['3D','2D'] as const)" :aria-pressed="view===mode" @click="fallback=false;view=mode">{{mode}}</button></div></div>
<div class="space"><div ref="shell" class="canvas-slot"></div><div ref="labels" class="world-labels"></div>
<div ref="anchor" class="footprint-pin" :hidden="!ready||!hasCamera||!footprint||!inView"><span>{{tr('拍摄范围','Camera footprint')}}</span></div>
<span class="hud">T + {{time.toFixed(3)}} s</span><div class="map-cue" v-if="node"><strong>{{nodeName(node,scene)}}</strong><span>{{cue}}</span></div><p v-if="error||!ready" class="map-msg" role="status">{{error||tr('载入轨道与姿态…','Loading orbit and attitude…')}}</p></div>
<div class="map-tools"><select :value="node" @change="pick(($event.target as HTMLSelectElement).value)" :aria-label="tr('跟踪卫星或地面站','Track satellite or station')"><option value="">{{tr('点选卫星或地面站','Select a satellite or station')}}</option>
<optgroup :label="tr('卫星','Satellites')"><option v-for="(_,id) in scene?.actors" :value="id">{{nodeName(String(id),scene)}}</option></optgroup>
<optgroup :label="tr('地面站','Ground stations')"><option v-for="s in scene?.stations" :value="s.ingress_id">{{nodeName(s.ingress_id,scene)}}</option></optgroup></select>
<label v-if="actor"><input type="checkbox" v-model="close">{{tr('近景','Close-up')}}</label><label v-if="hasCamera"><input type="checkbox" v-model="footprint">{{tr('相机覆盖','Footprint')}}</label></div>
<div v-if="view==='2D'" class="map-key">
  <label><input type="checkbox" v-model="focused">{{tr('只看当前请求','Focus on selected request')}}</label>
  <span v-if="Object.values(scene?.actors??{}).some(a=>a.platform.kind==='communication')"><i style="color:#c59aff">◆</i>{{tr('通信星','Relay satellite')}}</span>
  <span><i style="color:#75ecc2">▲</i>{{tr('地面站','Station')}}</span><span><i style="color:#9cdcff">●</i>{{tr('遥感星','Imaging satellite')}}</span><span><i style="color:#ffad66">■</i>{{tr('计算星','Compute satellite')}}</span><span><i style="color:#ffe679">＋</i>{{tr('拍摄目标','Target')}}</span>
  <details><summary>{{tr('线条与光圈','Lines and rings')}}</summary><p>{{tr('细曲线是卫星轨道。箭头表示此刻有数据传输，粉色是上注、橙色是跨星、青色是下传。紫色半透明区域是相机此刻的地面视场。','Thin curves show orbits. Arrows show active transfers: pink for uplink, orange for crosslink and cyan for downlink. The violet area is the instantaneous camera footprint.')}}</p><p>{{tr('黄圈加十字是本请求的目标，粉圈是上注站，白圈是跟踪对象。卫星外的黄圈和蓝圈分别表示正在拍摄和处理。','A circled yellow cross marks this request’s target, a pink ring its uplink station, and a white ring the tracked object. Yellow and blue activity rings indicate exposure and processing.')}}</p></details>
</div>
<p v-if="actor&&!hasCamera" class="coverage-note">{{tr('未安装相机，无拍摄覆盖区。','No camera installed on this satellite.')}}</p>
<p v-else-if="hasCamera&&footprint&&ready&&!inView" class="coverage-note">{{groundHit?tr('拍摄范围在当前视图外。','The footprint is outside the current view.'):tr('相机视场此刻未与地面相交。','The field of view does not intersect the ground at this time.')}}</p>
<p v-if="actor" class="angle">{{nodeName(inspected,scene)}} · {{tr('相对轨道坐标系','Orbit frame')}} · {{angles?(tr(angles,angles.replace('滚转','Roll').replace('俯仰','Pitch'))):'—'}}</p>
<small v-if="actor" class="devices">{{tr('已安装','Installed')}} · {{actor.platform.devices.map(d=>d.id).join(' / ')}}</small>
<small v-if="fallback">{{tr('当前设备使用二维地图显示。','Showing the 2D map on this device.')}}</small></section></template>

<style scoped>
.map-key{display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 10px;padding:5px 12px;font-size:12px}
.map-key i{font-style:normal;margin-right:3px}.map-key details[open]{width:100%}.map-key summary{cursor:pointer}
.map-key p{margin:4px 0;line-height:1.5}.orbit:has(.map-key){overflow:auto}
</style>
