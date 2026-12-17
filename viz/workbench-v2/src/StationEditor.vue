<script setup lang="ts">
import {ref} from 'vue'
import type {Station} from './archive'
import {tr} from './locale'
import {copy} from './sceneEditor'
const p=defineProps<{stations:Station[];catalog:Station[];china:Station[]}>()
const index=ref(0)
function add(){
  let n=p.stations.length+1
  while(p.stations.some(s=>s.ingress_id==='GS-'+n))n++
  p.stations.push({ingress_id:'GS-'+n,lat_deg:0,lon_deg:0,min_elevation_deg:10,terminal_count:4});index.value=p.stations.length-1
}
function importSites(sites:Station[]){
  const existing=new Set(p.stations.map(s=>s.ingress_id))
  p.stations.push(...copy(sites.filter(s=>!existing.has(s.ingress_id))))
}
function remove(){p.stations.splice(index.value,1);index.value=Math.min(index.value,p.stations.length-1)}
</script>
<template><div class="toolbar"><label>{{tr('编辑站点','Station to edit')}}<select v-model="index"><option v-for="(s,i) in stations" :value="i" :key="i">{{s.ingress_id}}</option></select></label>
<button type="button" @click="add">＋ {{tr('添加站点','Add station')}}</button>
<button type="button" @click="importSites(china)" :title="tr('按城市近似坐标添加示例站点，保留已有站点及配置。','Add simulated city locations and keep existing stations and settings.')">{{tr('导入中国站点示例','Import China example')}} ({{china.length}})</button>
<button type="button" @click="importSites(catalog)">{{tr('导入全球站点','Import worldwide sites')}} ({{catalog.length}})</button></div>
<div v-if="stations[index]" class="fields"><label>{{tr('站点编号','Station ID')}}<input v-model.trim="stations[index].ingress_id" required></label>
<label>{{tr('最低仰角（°）','Minimum elevation (°)')}}<input v-model.number="stations[index].min_elevation_deg" required type="number" min="-90" max="90" step="any"></label>
<label>{{tr('天线数（最大同时连接卫星数）','Antennas (simultaneous satellite links)')}}<input v-model.number="stations[index].terminal_count" type="number" required min="0" step="1"></label>
<label>{{tr('站点纬度（°）','Station latitude (°)')}}<input v-model.number="stations[index].lat_deg" required type="number" min="-90" max="90" step="any"></label>
<label>{{tr('站点经度（°）','Station longitude (°)')}}<input v-model.number="stations[index].lon_deg" required type="number" min="-180" max="180" step="any"></label></div>
<div><button type="button" :disabled="stations.length<=1" @click="remove">{{tr('移除站点','Remove station')}}</button></div></template>
