<script setup lang="ts">
import {computed,nextTick,onMounted,ref,watch} from 'vue'
import {archive,replayUrl,type Outage} from './archive'
import {family,members,post,type Definition,type EditorData,type Role} from './sceneEditor'
import {tr} from './locale'
import ShellEditor from './ShellEditor.vue'
import StationEditor from './StationEditor.vue'
import DraftOutage from './DraftOutage.vue'
import StorageSizeField from './StorageSizeField.vue'
import presentation from './global-presentation.json'

// Same tasks and hardware as the delivery demo. Only the power supply changes.
const energyDemo={...presentation,energy:{by_kind:{compute:{area_m2:1.32,capacity_wh:250}}}}

type Panel='fleet'|'stations'|'faults'|'requests'
const equipment = ref<InstanceType<typeof ShellEditor>>()
type Request={key:number;id:string;capture_s:number;submitted_s:number;lat:number;lon:number;
  capture_count:number;capture_interval_s:number;
  windowed:boolean; deadline:number; latestExposure?:number|'';
  requirement:'raw'|'compress'|'vlm'; execution:'local'|'remote'; uplink_station:string;ground_station:string;
  compressOutput:'fixed'|'ratio'; compressedBytes?:number; compressionRatio:number; compressSeconds:number; textBytes:number;
  vlmModel:'demo'|'qwen_vl'|'earthdial'; promptTokens:number; outputTokens:number; rgbBands:string}
const vlmContext={demo:0,qwen_vl:128000,earthdial:131072}
const minVisionTokens={demo:0,qwen_vl:4,earthdial:256}
const panels:Record<Panel,[string,string]>={fleet:['星座与设备','Constellations and devices'],stations:['地面站','Ground stations'],
  faults:['故障注入','Fault injection'],requests:['拍摄请求','Imaging requests']}
const pane=ref<Panel>('fleet'),data=ref<EditorData>(),requests=ref<Request[]>([]),selected=ref(0)
const enabled=ref<Record<Role,boolean>>({remote_sensing:true,compute:true,communication:true})
const faults=ref<(Outage&{key:number})[]>([]),error=ref(''),busy=ref(false),loading=ref(false),form=ref<HTMLFormElement>()
const active=computed(()=>requests.value[selected.value])
const siteIds=computed(()=>data.value?.stations.map(s=>s.ingress_id)??[])
const definition=computed<Definition>(()=>({
  duration_s:data.value!.duration_s,step_s:data.value!.step_s,stations:data.value!.stations,
  dynamic_islsim_pointing_loss:data.value!.dynamic_islsim_pointing_loss,
  direct_with_backbone:data.value!.direct_with_backbone,
  link_rates:data.value!.link_rates,
  shells:data.value!.shells.filter(s=>enabled.value[s.kind]).map(s=>{
    const ids=new Set(members(s))
    return {...s,overrides:Object.fromEntries(Object.entries(s.overrides).filter(([id])=>ids.has(id)))}
  })
}))
const nodes=computed(()=>[...siteIds.value,...definition.value.shells.flatMap(members)])
let sequence=0
async function load(){
  loading.value=true;error.value=''
  try{data.value=await archive<EditorData>('/photo-batch/editor');addRequest()}catch(e){error.value=String(e)}
  finally{loading.value=false}
}
function addRequest(){
  const key=++sequence,station=siteIds.value[0]
  requests.value.push({key,id:'OBS-'+String(key).padStart(3,'0'),submitted_s:0,capture_s:95,
    capture_count:1,capture_interval_s:5,
    windowed:false, deadline:data.value!.duration_s,
    uplink_station:station,ground_station:station,requirement:'raw',execution:'local',lat:30.274,lon:120.155,
    compressOutput:'fixed',compressedBytes:512_000,compressionRatio:4,compressSeconds:1,textBytes:512,
    vlmModel:'qwen_vl',promptTokens:32,outputTokens:32,rgbBands:''})
  selected.value=requests.value.length-1
}
watch(siteIds,(ids,previous)=>{
  if(!previous.length)return
  // Follow a renamed station; leave a deleted endpoint for an explicit replacement.
  for(const r of requests.value)for(const k of ['uplink_station','ground_station'] as const){
    if(!ids.includes(r[k]))r[k]=ids.length===previous.length?(ids[previous.indexOf(r[k])]??''):''
  }
})
function removeRequest(){requests.value.splice(selected.value,1);selected.value=Math.min(selected.value,requests.value.length-1)}
function requestPayload({key,lat,lon,windowed,deadline,latestExposure,requirement,execution,compressOutput,compressedBytes,compressionRatio,compressSeconds,textBytes,vlmModel,promptTokens,outputTokens,rgbBands,...fields}:Request){
  const target={name:fields.id,lat_deg:lat,lon_deg:lon}
  const timing=windowed?{latest_capture_s:latestExposure||deadline,delivery_deadline_s:deadline}:{}
  if(requirement==='raw')return {...fields,...timing,target,processing:'raw'}
  const processing_demo=requirement==='compress'
    ? {method:requirement,duration_s:compressSeconds,
      ...(compressOutput==='fixed'?{result_bytes:compressedBytes}:{reduction_ratio:compressionRatio})}
    : {method:requirement,result_bytes:textBytes,
      ...(vlmModel!=='demo'?{[vlmModel]:{prompt_tokens:promptTokens,output_tokens:outputTokens,
        rgb_bands:rgbBands?rgbBands.split(',').map(Number):undefined}}:{})}
  return {...fields,...timing,target,processing:execution,processing_demo}
}
function addFault(){faults.value.push({key:++sequence,target_type:'node',target_id:siteIds.value[0],start_s:0,end_s:definition.value.duration_s})}
function fail(at:Panel,reason:string){pane.value=at;throw Error(reason)}
async function run(body?:unknown){
  if(busy.value)return
  error.value=''
  try{
    if(body===undefined){
      const d=definition.value
      if(!enabled.value.remote_sensing)fail('fleet',tr('请启用遥感星座完成拍摄','Enable the imaging constellation to take photos'))
      if(new Set(siteIds.value).size!==siteIds.value.length)fail('stations',tr('站点编号重复','Station IDs must be unique'))
      if(faults.value.some(f=>!f.target_id||f.target_type==='node'&&!nodes.value.includes(f.target_id)||!(0<=f.start_s&&f.start_s<f.end_s&&f.end_s<=d.duration_s)))
        fail('faults',tr('请检查故障对象及中断、恢复时刻','Check the outage target and interval'))
      const invalid=form.value?.querySelector<HTMLInputElement>('input:invalid,select:invalid')
      if(invalid){
        pane.value=invalid.closest<HTMLElement>('[data-pane]')!.dataset.pane as Panel
        await nextTick();invalid.reportValidity();return
      }
      const ids=new Set<string>()
      if(requests.value.reduce((count,r)=>count+r.capture_count,0)>1000)
        fail('requests',tr('每次仿真最多安排 1000 张照片','Each simulation supports at most 1000 images'))
      for(const [i,r] of requests.value.entries()){
        if(!r.id||ids.has(r.id)||!siteIds.value.includes(r.uplink_station)||!siteIds.value.includes(r.ground_station)
          ||r.submitted_s>r.capture_s||r.capture_s>d.duration_s){
          selected.value=i;fail('requests',tr('请检查请求编号、站点和拍摄时刻','Check the request ID, stations and exposure time'))
        }
        ids.add(r.id)
        const lastShot=r.capture_s+(r.capture_count-1)*r.capture_interval_s
        if(!Number.isSafeInteger(r.capture_count)||r.capture_count<1||
          !Number.isFinite(r.capture_interval_s)||r.capture_interval_s<=0||
          lastShot>(r.windowed?r.deadline:d.duration_s)){
          selected.value=i;fail('requests',tr('请检查拍摄张数和间隔，最后一张须在时限内','Check the image count and spacing. The last exposure must fit within the deadline'))
        }
        if(r.windowed&&(!(r.capture_s<=r.deadline&&r.deadline<=d.duration_s)||
          (r.latestExposure!==undefined&&r.latestExposure!==''&&!(r.capture_s<=r.latestExposure&&r.latestExposure<=r.deadline)))){
          selected.value=i;fail('requests',tr('请检查最早拍摄、最晚拍摄和交付截止的先后顺序','Check the exposure window and delivery deadline'))
        }
        if(r.requirement!=='raw'&&r.execution==='remote'&&!enabled.value.compute){
          fail('fleet',tr('请选择遥感星处理或启用计算星座','Choose processing on the imaging satellite or enable the compute constellation'))
        }
        if(r.requirement==='compress'){
          const validOutput=r.compressOutput==='fixed'?!!r.compressedBytes:Number.isFinite(r.compressionRatio)&&r.compressionRatio>=1
          if(!validOutput||!Number.isFinite(r.compressSeconds)||r.compressSeconds<0.000001){
            selected.value=i;fail('requests',tr('请检查压缩后大小或压缩比，以及每幅图的处理时间','Check the compressed size or ratio and the processing time per image'))
          }
        }
        if(r.requirement==='vlm'){
          if(!Number.isSafeInteger(r.textBytes)||r.textBytes<1){
            selected.value=i;fail('requests',tr('请填写文字结果大小','Enter the text result size'))
          }
          if(r.vlmModel!=='demo'&&(!Number.isSafeInteger(r.promptTokens)||!Number.isSafeInteger(r.outputTokens)
            ||r.promptTokens<1||r.outputTokens<1||r.promptTokens+r.outputTokens+minVisionTokens[r.vlmModel]>vlmContext[r.vlmModel])){
            selected.value=i;fail('requests',tr('请检查 VLM 输入和输出 token 数','Check the VLM input and output token counts'))
          }
          if(r.vlmModel!=='demo'&&r.rgbBands){
            const bands=r.rgbBands.split(',').map(Number)
            if(bands.length!==3||bands.some(b=>!Number.isSafeInteger(b)||b<1||b>256)){
              selected.value=i;fail('requests',tr('请按 R、G、B 顺序填写三个波段编号，用英文逗号分隔','Enter three band indices in R, G, B order, separated by commas'))
            }
          }
        }
      }
      let energy
      try{energy=equipment.value?.energyPayload()}
      catch(e){fail('fleet',e instanceof Error?e.message:String(e))}
      body={scenario:'custom',definition:d,energy,faults:faults.value.map(({key,...f})=>f),
        requests:requests.value.map(requestPayload)}
    }
    busy.value=true
    const batch=await post<{id:string}>('/photo-batch/run',body)
    location.assign(replayUrl(batch.id))
  }catch(e){error.value=e instanceof Error?e.message:String(e);busy.value=false}
}
onMounted(load)
</script>
<template><div class="wrap mission-page"><h1>{{tr('遥感场景与任务','Observation scenario and requests')}}</h1>
<p v-if="loading" role="status">{{tr('正在读取卫星模板…','Loading satellite templates…')}}</p>
<form v-if="data&&active" ref="form" novalidate @submit.prevent="run()"><fieldset class="plain" :disabled="busy">
<div class="mission-layout"><aside class="card mission-panel mission-rail"><h2>{{tr('场景配置','Scenario setup')}}</h2>
<div class="draft-list"><button v-for="(names,id) in panels" :key="id" type="button" :aria-pressed="pane===id" @click="pane=id">{{tr(...names)}}
  <span>{{id==='fleet'?definition.shells.length:id==='stations'?data.stations.length:id==='faults'?faults.length:requests.length}}</span></button></div>
<p class="meta">{{definition.shells.map(s=>family(s.kind)+' × '+s.planes*s.satellites_per_plane).join(' · ')}}</p>
<button type="button" @click="run(presentation)">{{tr('运行百请求交付演示','Run 100-request delivery demo')}} →</button>
<button type="button" @click="run(energyDemo)">{{tr('运行百请求充放电演示','Run 100-request battery demo')}} →</button>
<button type="button" @click="run({demo:'global-photo-v1'})">{{tr('打开全球百请求示例','Open 100-request global example')}} ↗</button>
</aside><section class="card mission-panel scenario-panel">
<div v-show="pane==='fleet'" data-pane="fleet" class="editor-stack"><h2>{{tr('星座与设备','Constellations and devices')}}</h2>
<div class="fields"><label>{{tr('仿真时长（秒）','Simulation duration (s)')}}<input type="number" min="1" required v-model.number="data.duration_s"></label>
<label>{{tr('拓扑时间片（秒）','Topology step (s)')}}<input type="number" min="1" required v-model.number="data.step_s"></label></div>
<label class="inline-check"><input type="checkbox" v-model="data.dynamic_islsim_pointing_loss">{{tr('将激光终端指向误差计入链路带宽','Apply laser terminal pointing loss to link bandwidth')}}</label>
<label class="inline-check" v-if="enabled.communication"><input type="checkbox" v-model="data.direct_with_backbone"/> {{tr('优先直连，直连不可用时通过通信骨干中继','Prefer direct links and use the relay backbone when unavailable')}}</label>
<ShellEditor ref="equipment" :energy-defaults="data.energy_defaults" :shells="data.shells" :catalog="data.device_catalog" :enabled="enabled"/>
<div class="fields"><label>{{tr('星地上行（Gbps）','Ground uplink (Gbps)')}}<input type="number" min="0.000001" step="any" required v-model.number="data.link_rates.ground_uplink_gbps"></label>
<label>{{tr('星地下行（Gbps）','Ground downlink (Gbps)')}}<input type="number" min="0.000001" step="any" required v-model.number="data.link_rates.ground_downlink_gbps"></label>
<label>{{tr('星间激光每方向上限（Gbps）','Optical ISL limit per direction (Gbps)')}}<input type="number" min="0.000001" step="any" required v-model.number="data.link_rates.optical_terminal_gbps"></label></div>
<div><button type="button" @click="pane='stations'">{{tr('配置地面站','Configure ground stations')}} →</button></div></div>
<div v-show="pane==='stations'" data-pane="stations" class="editor-stack"><h2>{{tr('地面站','Ground stations')}}</h2>
<StationEditor :stations="data.stations" :catalog="data.station_catalog" :china="data.china_station_catalog"/><div><button type="button" @click="pane='faults'">{{tr('配置故障注入','Configure outages')}} →</button></div></div>
<div v-show="pane==='faults'" data-pane="faults" class="editor-stack"><h2>{{tr('故障注入','Fault injection')}}</h2>
<p class="subtle" v-if="!faults.length">{{tr('当前无故障。可指定某颗卫星、地面站或单条物理链路的通信中断时段。','No outages scheduled. Set a communication outage for a satellite, ground station or physical link.')}}</p>
<DraftOutage v-for="(f,i) in faults" :key="f.key" :fault="f" :definition="definition" :nodes="nodes" @remove="faults.splice(i,1)"/>
<div class="toolbar"><button type="button" @click="addFault">＋ {{tr('添加通信故障','Add outage')}}</button><button type="button" @click="pane='requests'">{{tr('填写拍摄请求','Configure requests')}} →</button></div></div>
<div v-show="pane==='requests'" data-pane="requests" class="editor-stack"><div class="section-title"><h2>{{tr('拍摄请求','Imaging requests')}}</h2>
<button type="button" @click="addRequest" :disabled="requests.length>=1000">＋ {{tr('添加请求','Add request')}}</button></div>
<p class="subtle">{{tr('原图大小按选中的相机规格计算。指令发往目标遥感星；配有射频终端的卫星可向地面站直接回传。','Image size follows the selected camera. Commands go to the selected imaging satellite. RF-equipped satellites can downlink directly.')}}</p>
<div class="toolbar"><select v-model="selected" :aria-label="tr('编辑请求','Request to edit')"><option v-for="(r,i) in requests" :key="r.key" :value="i">{{r.id}}</option></select>
<button v-if="requests.length>1" type="button" @click="removeRequest">{{tr('移除请求','Remove request')}}</button></div>
<div class="fields"><label>{{tr('请求编号','Request ID')}}<input required v-model.trim="active.id"></label>
<label>{{tr('目标纬度（°）','Target latitude (°)')}}<input type="number" v-model.number="active.lat" required step="any" min="-90" max="90"></label>
<label>{{tr('目标经度（°）','Target longitude (°)')}}<input type="number" v-model.number="active.lon" required step="any" min="-180" max="180"></label>
<label>{{tr('提交时刻（秒）','Submission time (s)')}}<input type="number" v-model.number="active.submitted_s" required min="0" :max="active.capture_s" step="any"></label>
<label>{{tr('时间要求','Time requirement')}}<select v-model="active.windowed"><option :value="false">{{tr('定时拍摄','Fixed exposure')}}</option><option :value="true">{{tr('时段内完成并交付','Deliver within a time window')}}</option></select></label>
<label>{{active.windowed?tr('最早拍摄（秒）','Earliest exposure (s)'):tr('拍摄时刻（秒）','Exposure time (s)')}}<input type="number" v-model.number="active.capture_s" required min="0.000001" :max="data.duration_s" step="any"></label>
<label>{{tr('拍摄张数','Image count')}}<input type="number" v-model.number="active.capture_count" required min="1" max="1000" step="1"></label>
<label v-if="active.capture_count>1">{{active.windowed?tr('各张最早拍摄间隔（秒）','Spacing between earliest exposure times (s)'):tr('拍摄间隔（秒）','Exposure spacing (s)')}}<input type="number" v-model.number="active.capture_interval_s" required min="0.000001" step="any"></label>
<template v-if="active.windowed"><label>{{tr('地面收齐截止（秒）','Ground receipt deadline (s)')}}<input type="number" v-model.number="active.deadline" required :min="active.capture_s" :max="data.duration_s" step="any"></label>
<label>{{tr('最晚拍摄（可选，秒）','Latest exposure (optional, s)')}}<input type="number" v-model.number="active.latestExposure" :min="active.capture_s" :max="active.deadline" step="any"></label></template>
<label>{{tr('上注站','Uplink station')}}<select v-model="active.uplink_station" required><option v-for="s in siteIds" :key="s">{{s}}</option></select></label>
<label>{{tr('接收站','Receiving station')}}<select v-model="active.ground_station" required><option v-for="s in siteIds" :key="s">{{s}}</option></select></label>
</div>
<div class="fields" :key="active.key">
<label>{{tr('任务需求','Task requirement')}}<select v-model="active.requirement">
<option value="raw">{{tr('原图回传','Return original image')}}</option>
<option value="compress">{{tr('裁剪／压缩','Crop or compress')}}</option>
<option value="vlm">{{tr('VLM','VLM')}}</option>
</select></label>
<label v-if="active.requirement!=='raw'">{{tr('执行方式','Where to process')}}<select v-model="active.execution">
<option value="local">{{tr('遥感星处理','On the imaging satellite')}}</option>
<option value="remote">{{tr('计算星处理','On a compute satellite')}}</option>
</select></label>
<template v-if="active.requirement==='compress'">
<label>{{tr('压缩后形式','Compressed output mode')}}<select v-model="active.compressOutput">
<option value="fixed">{{tr('固定大小','Fixed size')}}</option>
<option value="ratio">{{tr('固定比例','Fixed ratio')}}</option>
</select></label>
<StorageSizeField v-if="active.compressOutput==='fixed'" v-model="active.compressedBytes" :label="tr('压缩数据大小（另计图像头）','Compressed payload size (header added separately)')" :unit-label="tr('压缩后大小单位','Compressed size unit')"/>
<label v-else>{{tr('压缩比（原图大小 ÷ 结果大小）','Compression ratio (original size ÷ output size)')}}<input v-model.number="active.compressionRatio" type="number" required min="1" step="any"></label>
<label>{{tr('每幅图处理时间（秒）','Processing time per image (s)')}}<input v-model.number="active.compressSeconds" type="number" required min="0.000001" step="any"></label>
</template>
<template v-if="active.requirement==='vlm'">
<label>{{tr('VLM 模型','VLM model')}}<select v-model="active.vlmModel">
<option value="qwen_vl">Qwen2.5-VL-3B-Instruct · H200</option>
<option value="earthdial">EarthDial-4B RGB · H200</option>
<option value="demo">{{tr('简化估算（按原图字节数）','Rough estimate by original image size')}}</option>
</select></label>
<label>{{tr('文字结果大小（Byte）','Text result size (Byte)')}}<input v-model.number="active.textBytes" type="number" required min="1" max="9007199254740991" step="1"></label>
<template v-if="active.vlmModel!=='demo'">
<label>{{tr('文本输入 token 数（含模板）','Input text tokens (including template)')}}<input v-model.number="active.promptTokens" type="number" required min="1" :max="vlmContext[active.vlmModel]-minVisionTokens[active.vlmModel]-1" step="1"></label>
<label>{{tr('输出 token 数','Output tokens')}}<input v-model.number="active.outputTokens" type="number" required min="1" :max="vlmContext[active.vlmModel]-minVisionTokens[active.vlmModel]-1" step="1"></label>
<label>{{tr('RGB 波段编号（可选）','RGB band indices (optional)')}}
  <input v-model.trim="active.rgbBands" type="text" placeholder="1,2,3">
</label>
<p class="vlm-requirements subtle">{{tr('视觉 token 数按相机原图尺寸计算。单波段按灰度图处理，三波段默认按 1、2、3 读取。其他波段数请填写 RGB 编号。执行星请选择 H200 SXM 或沐曦 C500。','Vision token counts follow the original camera image size. Single-band images are grayscale. Three-band images use bands 1, 2, and 3 by default. Other band counts require an RGB mapping. Select H200 SXM or MetaX C500 for the processing satellite.') }}</p>
</template>
<p v-else class="vlm-requirements subtle">{{tr('按原图像元字节数和设备有效算力估算总耗时。','Estimate total processing time from the image pixel bytes and the device effective throughput.')}}</p>
</template>
</div>
<div><button class="cta" type="submit">{{tr('调度并运行','Schedule and run')}} →</button></div></div>
</section></div></fieldset></form>
<p v-if="busy" role="status">{{tr('正在生成物理拓扑、计算姿态并调度任务…','Generating topology, solving attitude and scheduling requests…')}}</p>
<p v-if="error" role="alert">{{error}} <button v-if="!data" @click="load">{{tr('重试','Retry')}}</button></p></div></template>

<style scoped>
.vlm-requirements{grid-column:1/-1;margin:0}
</style>
