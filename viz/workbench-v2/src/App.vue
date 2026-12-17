<script setup lang="ts">
import {onMounted,shallowRef,ref,defineAsyncComponent,watchEffect} from 'vue'
import {getBatch,type Batch} from './archive'
import {en,tr} from './locale'
import Home from './Home.vue'
import './mission.css'
const Replay=defineAsyncComponent(()=>import('./Replay.vue'))
const MissionForm=defineAsyncComponent(()=>import('./MissionForm.vue'))
const MissionHistory=defineAsyncComponent(()=>import('./MissionHistory.vue'))
const page=location.pathname.replace(/\/$/,'').split('/').pop()
const inReplay=page==='replay'
const batch=shallowRef<Batch>(),error=ref('')
async function load(){
  error.value=''
  try{batch.value=await getBatch(inReplay?new URLSearchParams(location.search).get('batch'):null)}
  catch(e){if(inReplay||!(e instanceof Error&&e.message==='404'))error.value=String(e)}
}
watchEffect(()=>{document.title=tr('遥感星座仿真','Earth observation constellation simulation')+' · AsterMind'})
onMounted(()=>{if(page==='v1.1'||inReplay)load()})
</script>
<template>
<header class="mast"><div class="mast-inner">
<a class="brand" href="/"><span class="orbit-icon" aria-hidden="true"></span><span class="brand-label">AsterMind<small>{{tr('返回主页面','Back to home')}}</small></span></a>
<nav :aria-label="tr('遥感导航','Observation navigation')"><a href="/v1.1/" :aria-current="page==='v1.1'?'page':undefined">{{tr('遥感星座仿真','Earth observation constellation simulation')}}</a><a href="/v1.1/tasks" :aria-current="page==='tasks'?'page':undefined">{{tr('新建任务','New run')}}</a><a href="/v1.1/history" :aria-current="page==='history'?'page':undefined">{{tr('运行记录','Run history')}}</a></nav>
<div class="util"><button @click="en=!en" :aria-label="tr('切换到英文','Switch to Chinese')">{{en?'中文':'EN'}}</button></div>
</div></header>
<main><MissionForm v-if="page==='tasks'"/><MissionHistory v-else-if="page==='history'"/><Home v-else-if="!inReplay" :batch="batch"/>
<div v-if="error" class="notice" role="alert"><h2>{{tr('无法读取运行记录','Run unavailable')}}</h2><p>{{error}}</p><button @click="load">{{tr('重新读取','Retry')}}</button></div>
<Replay v-else-if="inReplay&&batch" :batch="batch"/>
<p class="notice" v-else-if="inReplay" role="status">{{tr('正在读取运行记录…','Loading archive…')}}</p></main>
</template>
