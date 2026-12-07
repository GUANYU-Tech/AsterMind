<script setup lang="ts">
import {ref} from 'vue'
import type {Station} from './archive'
import {tr} from './locale'
import {copy} from './sceneEditor'
const p=defineProps<{stations:Station[];catalog:Station[]}>()
const index=ref(0)
function add(){
  let n=p.stations.length+1
  while(p.stations.some(s=>s.ingress_id==='GS-'+n))n++
  p.stations.push({ingress_id:'GS-'+n,lat_deg:0,lon_deg:0,min_elevation_deg:10});index.value=p.stations.length-1
}
function importSites(){
  const existing=new Set(p.stations.map(s=>s.ingress_id))
  p.stations.push(...copy(p.catalog.filter(s=>!existing.has(s.ingress_id))))
}
function remove(){p.stations.splice(index.value,1);index.value=Math.min(index.value,p.stations.length-1)}
</script>
<template><div class="toolbar"><label>{{tr('编辑站点','Station to edit')}}<select v-model="index"><option v-for="(s,i) in stations" :value="i" :key="i">{{s.ingress_id}}</option></select></label>
<button type="button" @click="add">＋ {{tr('添加站点','Add station')}}</button><button type="button" @click="importSites">{{tr('导入全球站点','Import worldwide sites')}} ({{catalog.length}})</button></div>
<div v-if="stations[index]" class="fields"><label>{{tr('站点编号','Station ID')}}<input v-model.trim="stations[index].ingress_id" required></label>
<label>{{tr('最低仰角（°）','Minimum elevation (°)')}}<input v-model.number="stations[index].min_elevation_deg" required type="number" min="-90" max="90" step="any"></label>
<label>{{tr('站点纬度（°）','Station latitude (°)')}}<input v-model.number="stations[index].lat_deg" required type="number" min="-90" max="90" step="any"></label>
<label>{{tr('站点经度（°）','Station longitude (°)')}}<input v-model.number="stations[index].lon_deg" required type="number" min="-180" max="180" step="any"></label></div>
<div><button type="button" :disabled="stations.length<=1" @click="remove">{{tr('移除站点','Remove station')}}</button></div></template>
