<script setup lang="ts">
import {computed, onMounted, ref} from 'vue'
import {archive} from './archive'
import {en,tr} from './locale'

type RunKind='global'|'local'|'fault'|'fixed'|'custom'
type Run={id:string; kind:RunKind; counts:Record<string,number>; created_at:string|null; replay_url:string}
const kinds:Record<RunKind,[string,string]>={
  custom:['自定义遥感场景','Custom observation scene'],
  global:['全球遥感星座','Global constellation'],local:['上海过境','Shanghai pass'],
  fault:['故障注入','Fault injection'],fixed:['历史定时拍照','Legacy fixed exposure']
}
const rows=ref<Run[]>([]), kind=ref('all'), query=ref(''), loading=ref(true), error=ref('')
const visible=computed(()=>rows.value.filter(r=>(kind.value==='all'||r.kind===kind.value)&&r.id.toLowerCase().includes(query.value.trim().toLowerCase())))
async function refresh(){
  error.value='';loading.value=true
  try{rows.value=await archive<Run[]>('/photo-batch/history')}catch(e){error.value=String(e)}finally{loading.value=false}
}
function when(value:string){return new Date(value).toLocaleString(en.value?'en':'zh-CN')}
onMounted(refresh)
</script>
<template><div class="wrap mission-page"><div class="section-title"><h1>{{tr('遥感运行记录','Observation run history')}}</h1><a class="cta" href="/v1.1/tasks">{{tr('新建任务','New run')}}</a></div>
<p class="subtle">{{tr('保留最近 5 次运行，较早的记录和回放会自动清除。','The latest 5 runs are kept. Older records and replays are deleted automatically.')}}</p>
<div class="history-filters"><select v-model="kind" :aria-label="tr('场景类型','Scenario type')"><option value="all">{{tr('全部场景','All scenarios')}}</option><option v-for="(text,id) in kinds" :key="id" :value="id">{{tr(...text)}}</option></select>
<input v-model="query" type="search" :placeholder="tr('查找运行编号','Find run ID')" :aria-label="tr('查找运行编号','Find run ID')">
<button :disabled="loading" @click="refresh">{{tr('刷新','Refresh')}}</button></div>
<p v-if="error" role="alert">{{error}}</p><p v-if="loading" role="status">{{tr('正在读取记录…','Loading runs…')}}</p>
<div v-if="visible.length" class="card archive-table"><table><thead><tr><th>{{tr('场景 / 运行编号','Scenario / run ID')}}</th><th>{{tr('归档时间','Archived')}}</th><th>{{tr('请求','Requests')}}</th><th>{{tr('地面收齐','Delivered')}}</th><th>{{tr('排期拒绝','Rejected')}}</th><th>{{tr('执行失败','Failed')}}</th><th>{{tr('回放','Replay')}}</th></tr></thead>
<tbody><tr v-for="r in visible" :key="r.kind+':'+r.id"><td><strong>{{tr(...kinds[r.kind])}}</strong><code>{{r.id}}</code></td>
<td><time v-if="r.created_at" :datetime="r.created_at">{{when(r.created_at)}}</time><span v-else class="subtle">{{tr('未记录','Unrecorded')}}</span></td>
<td>{{Object.values(r.counts).reduce((sum,n)=>sum+n,0)}}</td><td class="mint">{{r.counts.received??0}}</td><td class="amber">{{r.counts.rejected??0}}</td><td>{{r.counts.failed??0}}</td>
<td><a :href="r.replay_url">{{r.kind==='fixed'?tr('原版回放','Legacy replay'):tr('查看回放','Open replay')}} ↗</a></td></tr></tbody></table></div>
<p v-else-if="!loading&&!error">{{rows.length?tr('没有匹配的运行记录','No matching runs'):tr('尚无遥感运行记录','No observation runs yet')}}</p></div></template>
