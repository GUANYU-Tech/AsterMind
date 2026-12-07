<script setup lang="ts">
import {ref,watch} from 'vue'
import {type Outage} from './archive'
import {post,type Definition} from './sceneEditor'
import {tr} from './locale'
const p=defineProps<{fault:Outage;definition:Definition;nodes:string[]}>()
defineEmits<{remove:[]}>()
const endpoint=ref(p.fault.target_id),links=ref<{id:string;peer:string}[]>([]),error=ref(''),loading=ref(false)
watch(()=>[p.fault.target_type,endpoint.value,p.fault.target_type==='link'?JSON.stringify(p.definition):''],async (_,__,cleanup)=>{
  let current=true;cleanup(()=>{current=false})
  const old=p.fault.target_id
  links.value=[];error.value='';loading.value=false
  if(p.fault.target_type==='node'){p.fault.target_id=endpoint.value;return}
  p.fault.target_id='';loading.value=true
  try{
    const result=await post<{id:string;peer:string}[]>('/photo-batch/fault-links',{node:endpoint.value,definition:p.definition})
    if(current){links.value=result;p.fault.target_id=result.find(l=>l.id===old)?.id??result[0]?.id??''}
  }catch(e){if(current)error.value=String(e)}finally{if(current)loading.value=false}
},{immediate:true})
</script>
<template><div class="outage-row"><div class="fields">
<label>{{tr('故障范围','Outage scope')}}<select v-model="fault.target_type"><option value="node">{{tr('节点全部通信中断','All communication at a node')}}</option><option value="link">{{tr('单条链路中断','Single link outage')}}</option></select></label>
<label>{{tr('卫星或地面站','Satellite or station')}}<select v-model="endpoint" required><option v-for="n in nodes" :key="n">{{n}}</option></select></label>
<label v-if="fault.target_type==='link'">{{tr('链路另一端','Peer endpoint')}}<select v-model="fault.target_id" required><option v-for="l in links" :key="l.id" :value="l.id">{{l.peer}}</option></select></label>
<label>{{tr('中断时刻（秒）','Outage start (s)')}}<input required type="number" min="0" :max="definition.duration_s" step="any" v-model.number="fault.start_s"></label>
<label>{{tr('恢复时刻（秒）','Restore at (s)')}}<input required type="number" :min="fault.start_s" :max="definition.duration_s" step="any" v-model.number="fault.end_s"></label>
</div><p v-if="loading||error||fault.target_type==='link'&&!links.length" role="status">{{error||(loading?tr('读取候选链路…','Reading links…'):tr('当前节点没有候选链路','No candidate links for this node'))}}</p>
<button type="button" @click="$emit('remove')">{{tr('移除此故障','Remove outage')}}</button></div></template>
