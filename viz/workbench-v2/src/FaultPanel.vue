<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {archive,replayUrl,type Batch,type Mission,type Scene,type Outage} from './archive'
import {nodeName,stamp,tr} from './locale'

const p=defineProps<{batch:Batch;scene?:Scene;mission?:Mission;node:string;time:number}>()
const emit=defineEmits<{seek:[at:number]}>()
const open=ref(false),busy=ref(false),error=ref(''),linkError=ref('')
const kind=ref<Outage['target_type']>('node'),endpoint=ref(''),link=ref('')
const start=ref(0),end=ref(p.batch.duration_s)
const links=ref<{id:string;peer:string}[]>([])
const name=(id:string)=>nodeName(id,p.scene)
const target=computed(()=>kind.value==='link'?link.value:endpoint.value)
const events=computed(()=>p.batch.fault_events??[])
const active=computed(()=>p.batch.faults?.filter(f=>f.start_s<=p.time&&p.time<f.end_s).length??0)
function toggle(){
  open.value=!open.value
  if(!open.value)return
  endpoint.value=p.node||p.mission?.request.uplink_station||p.mission?.request.ground_station||p.scene?.stations[0]?.ingress_id||''
  start.value=Math.min(p.time,p.batch.duration_s-1)
}
watch([kind,endpoint],async ([type,node],_,cleanup)=>{
  let current=true
  cleanup(()=>{current=false})
  links.value=[];link.value='';linkError.value=''
  if(type!=='link'||!node)return
  try{
    const data=await archive<{id:string;peer:string}[]>('/photo-batch/fault-links?'+new URLSearchParams({scenario:p.batch.scenario,batch:p.batch.id,node}))
    if(current){links.value=data;link.value=data[0]?.id??''}
  }catch(e){if(current)linkError.value=String(e)}
})
async function run(){
  if(busy.value||!target.value||!(start.value>=0&&end.value>start.value&&end.value<=p.batch.duration_s))return
  busy.value=true;error.value=''
  try{
    const fault:Outage={target_type:kind.value,target_id:target.value,start_s:start.value,end_s:end.value}
    const res=await fetch('/photo-batch/fault-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({batch:p.batch.id,fault})})
    const data=await res.json()
    if(!res.ok||!data.id)throw Error(data.error||String(res.status))
    location.assign(replayUrl(data.id,p.mission?.request.id)+'&t='+start.value)
  }catch(e){error.value=String(e);busy.value=false}
}
</script>
<template><section class="fault-panel card">
  <div class="fault-bar"><button :aria-expanded="open" :disabled="!scene||busy" @click="toggle">{{tr('故障注入','Inject fault')}} {{open?'▴':'▾'}}</button>
    <span v-if="events.length">{{active?tr('通信中断中','Communication outage active')+' · '+active:tr('当前无通信中断','No active communication outage')}}</span>
    <a v-if="batch.source_batch" :href="replayUrl(batch.source_batch,mission?.request.id)">{{tr('对照原运行','Open source run')}} ↗</a>
  </div>
  <div v-if="events.length" class="fault-events"><button v-for="(e,i) in events" :key="i" @click="emit('seek',e.time_s)"><b>{{stamp(e.time_s)}} s</b> · {{e.kind==='fault_injected'?tr('中断','Outage'):tr('恢复','Restored')}} · {{e.target_type==='node'?name(e.target_id):e.target_id}}</button></div>
  <form v-if="open" @submit.prevent="run"><fieldset :disabled="busy"><legend>{{tr('在同一批请求上重跑通信故障','Rerun the same requests with a communication outage')}}</legend>
    <label>{{tr('故障范围','Scope')}}<select v-model="kind"><option value="node">{{tr('节点的全部通信','All communication at a node')}}</option><option value="link">{{tr('单条物理链路','One physical link')}}</option></select></label>
    <label>{{tr('卫星或地面站','Satellite or station')}}<select required v-model="endpoint"><optgroup :label="tr('卫星','Satellites')"><option v-for="(_,id) in scene?.actors" :value="id">{{name(String(id))}}</option></optgroup><optgroup :label="tr('地面站','Ground stations')"><option v-for="s in scene?.stations" :value="s.ingress_id">{{name(s.ingress_id)}}</option></optgroup></select></label>
    <label v-if="kind==='link'">{{tr('链路另一端','Peer endpoint')}}<select required v-model="link"><option v-for="l in links" :value="l.id">{{name(l.peer)}}</option></select></label>
    <label>{{tr('中断时刻（秒）','Outage start (s)')}}<input required type="number" min="0" :max="batch.duration_s" step="any" v-model.number="start"></label>
    <label>{{tr('恢复时刻（秒）','Restore at (s)')}}<input required type="number" :min="start" :max="batch.duration_s" step="any" v-model.number="end"></label>
    <button type="submit" :disabled="!target||!(end>start)">{{busy?tr('仿真运行中…','Simulating…'):tr('运行并生成新回放','Run and open new replay')}}</button>
  </fieldset><p v-if="linkError||error" role="alert">{{linkError||error}}</p></form>
</section></template>

<style scoped>
.fault-panel{padding:8px 12px;margin:9px 0}.fault-bar,.fault-events,fieldset{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.fault-bar span,.fault-bar a,.fault-events button{font-size:12px}.fault-bar a{margin-left:auto}.fault-events{margin-top:8px}
fieldset{margin:9px 0 2px;padding:10px 0 0;border:0;border-top:1px solid var(--line);align-items:end}
legend{font-size:13px}fieldset label{display:grid;gap:4px;font-size:12px}fieldset input{width:9em}fieldset select{max-width:100%}
</style>
