<script setup lang="ts">
import {computed} from 'vue'
import {replayUrl,type Batch,type Scene} from './archive'
import {nodeName,stamp,tr} from './locale'

const p=defineProps<{batch:Batch;scene?:Scene;task?:string;time:number}>()
const emit=defineEmits<{seek:[at:number]}>()
const active=computed(()=>p.batch.faults?.filter(f=>f.start_s<=p.time&&p.time<f.end_s).length??0)
</script>
<template><section v-if="batch.fault_events?.length||batch.source_batch" class="fault-events card">
  <header><strong>{{tr('通信故障记录','Communication outage log')}}</strong>
    <span>{{active?tr('通信中断中','Active outages')+' · '+active:tr('当前无通信中断','No active outage')}}</span>
    <a v-if="batch.source_batch" :href="replayUrl(batch.source_batch,task)">{{tr('对照原运行','Open source run')}} ↗</a>
  </header>
  <div v-if="batch.fault_events?.length" class="events-list">
    <button v-for="(e,i) in batch.fault_events" :key="i" @click="emit('seek',e.time_s)"><b>{{stamp(e.time_s)}} s</b> · {{e.kind==='fault_injected'?tr('中断','Outage'):tr('恢复','Restored')}} · {{e.target_type==='node'?nodeName(e.target_id,scene):e.target_id}}</button>
  </div>
</section></template>
<style scoped>
.fault-events{padding:8px 12px;margin:9px 0}
header,.events-list{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header a{margin-left:auto}.events-list{margin-top:8px}header span,header a,button{font-size:12px}
</style>
