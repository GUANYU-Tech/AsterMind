<script setup lang="ts">
import {computed} from 'vue'
import {replayUrl,type Batch} from './archive'
import {tr} from './locale'
const props=defineProps<{batch?:Batch}>()
const exposure=computed(()=>props.batch?.missions.find(m=>m.request.id==='OBS-072'&&m.observation.status==='received')??props.batch?.missions.find(m=>m.observation.status==='received'))
const rejection=computed(()=>props.batch?.missions.find(m=>m.observation.status==='rejected'))
const ratio=computed(()=>props.batch?100*(props.batch.counts.received??0)/Math.max(1,props.batch.missions.length):0)
</script>
<template><div class="home wrap"><section class="hero"><div class="hero-content"><h1>{{tr('遥感星座仿真','Earth observation constellation simulation')}}</h1>
<p>{{tr('指定拍摄时刻与交付方式，跟踪一份影像从指令上注到地面收齐的全过程。','Set the exposure time and delivery mode, then follow each image from command uplink to ground receipt.')}}</p>
<a class="cta" href="/v1.1/tasks">{{tr('新建遥感任务','Create an observation run')}} →</a></div><div class="atlas" aria-hidden="true"></div></section>
<div class="home-grid"><section class="card archive-card"><div class="section-title"><h2>{{tr('最近一次全球百请求仿真','Latest global 100-request run')}}</h2><a href="/v1.1/history">{{tr('全部记录','All records')}} ↗</a></div>
<template v-if="batch">
<div class="stats"><div><b>{{batch.missions.length}}</b><span>{{tr('并发请求','Requests')}}</span></div><div class="mint"><b>{{batch.counts.received??0}}</b><span>{{tr('地面收齐','Delivered')}}</span></div><div class="amber"><b>{{batch.counts.rejected??0}}</b><span>{{tr('排期拒绝','Rejected')}}</span></div><div v-if="batch.counts.failed" class="fault-count"><b>{{batch.counts.failed}}</b><span>{{tr('执行失败','Execution failed')}}</span></div></div>
<div class="outcomes" :style="{'--received':ratio+'%','--planned-end':(100-100*(batch.counts.failed??0)/batch.missions.length)+'%'}"></div><p class="subtle">{{batch.stations.length}} {{tr('个地面站','ground stations')}} · {{batch.duration_s}} s {{tr('仿真时长','simulation')}} · {{batch.planning_wall_s.toFixed(3)}} s {{tr('规划耗时','planning time')}}</p>
<div class="examples"><a v-if="exposure" :href="replayUrl(batch.id,exposure.request.id,'capture')">{{tr('定位一次拍摄','Inspect an exposure')}} <code>{{exposure.request.id}}</code> ↗</a><a v-if="rejection" :href="replayUrl(batch.id,rejection.request.id,'rejected')">{{tr('查看拒绝原因','Inspect a rejection')}} <code>{{rejection.request.id}}</code> ↗</a><a :href="replayUrl(batch.id)">{{tr('打开整批回放','Open batch replay')}} ↗</a></div></template><p v-else class="subtle">{{tr('尚未载入全球百请求记录。','No global 100-request archive loaded.')}}</p></section>
</div></div></template>

<style scoped>
.outcomes{background:linear-gradient(to right,var(--mint) 0 var(--received),var(--amber) var(--received) var(--planned-end),#ff888b var(--planned-end) 100%)}
.stats:has(.fault-count){gap:clamp(10px,2vw,32px);flex-wrap:wrap}
.home-grid{grid-template-columns:1fr}
</style>
