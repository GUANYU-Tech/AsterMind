<script setup lang="ts">
import {computed} from 'vue'
import {label,nodeName,reasonText,stamp,tr} from './locale'
import {pathNodes,type NodeActivity} from './nodeActivity'
import type {EventRow,Mission,Scene} from './archive'
const p=defineProps<{node:string;scene:Scene;activity:NodeActivity;time:number}>()
defineEmits<{release:[];open:[m:Mission];seek:[m:Mission,t:number]}>()
const station=computed(()=>p.scene.stations.find(s=>s.ingress_id===p.node))
const current=computed(()=>p.activity.spans.filter(s=>s.start<=p.time&&p.time<s.end))
const storage=computed(()=>{
  const disks=(p.scene.actors[p.node]?.platform.devices??[]).filter(d=>d.kind==='storage')
  return disks.flatMap(d=>{
    if(d.capacity_bytes==null||!d.block_size_bytes)return []
    let free=Math.floor(d.capacity_bytes/d.block_size_bytes)*d.block_size_bytes
    for(const {event} of p.activity.events){
      if(event.time_s>p.time)break
      if(event.stage==='image_ready'&&event.storage?.device_id===d.id){
        const state=event.storage
        free=state.free_bytes??(state.total_blocks-state.used_blocks)*d.block_size_bytes
      }
    }
    return [{id:d.id,total:d.capacity_bytes,free}]
  })
})
const isNow=(e:EventRow)=>e.time_s===p.time
function action(e:EventRow){
  if(e.stage==='received'&&!station.value)return tr('结果已送达地面','Result delivered to ground')
  if(e.stage==='offload'||e.stage==='offload_retry'){
    const path=pathNodes(e.path)
    if(path[0]===p.node)return tr('向计算星发送原图','Send image to compute satellite')
    if(path.at(-1)===p.node)return tr('接收跨星原图','Receive image from imaging satellite')
  }
  return label(e.stage)
}
function role(m:Mission){
  if(station.value){
    const roles=[]
    if((m.request.uplink_station||m.request.ground_station)===p.node)roles.push(tr('指定上注站','Uplink station'))
    if(m.request.ground_station===p.node)roles.push(tr('指定接收站','Delivery station'))
    return roles.join(' / ')||tr('中继','Relay')
  }
  if(m.plan.command?.satellite===p.node){
    const role=tr('拍摄','Imaging')
    return ['crop','compress'].includes(m.request.processing)?role+' / '+label(m.request.processing):role
  }
  if(m.plan.command?.compute_satellite===p.node)return tr('跨星处理','Remote processing')
  return tr('转发','Relay')
}
function detail(e:EventRow,m:Mission){
  const path=pathNodes(e.path).map(id=>nodeName(id,p.scene)).join(' → ')
  const peer=e.stage==='received'?nodeName(m.request.ground_station,p.scene):''
  return [path||peer,e.operation&&label(e.operation),e.device,e.bytes!=null?e.bytes.toLocaleString()+' Byte':'',reasonText(m,e)].filter(Boolean).join(' · ')
}
</script>
<template><section class="card inspector node-detail">
<div class="section-title"><h2>{{nodeName(node,scene)}}</h2><button class="release" @click="$emit('release')">{{tr('退出跟踪','Unpin')}}</button></div>
<p class="node-meta"><code>{{node}}</code><template v-if="station"> · {{tr('仿真站点','Simulated site')}} · {{station.lat_deg}}°, {{station.lon_deg}}°<template v-if="station.min_elevation_deg!=null"> · {{tr('最低仰角','Min elevation')}} {{station.min_elevation_deg}}°</template></template></p>
<div class="node-now"><strong>{{tr('此刻','Now')}} · {{stamp(time)}} s</strong>
<p v-for="d in storage" :key="d.id">{{d.id}} · {{tr('剩余 / 总存储','Free / total storage')}} {{d.free.toLocaleString()}} / {{d.total.toLocaleString()}} Byte</p>
<p v-for="s in current" :key="s.id+s.kind+s.start">{{s.id}} · {{label(s.kind)}}</p>
<p v-for="item in activity.events.filter(i=>isNow(i.event))" :key="item.mission.request.id+item.event.stage">{{item.mission.request.id}} · {{action(item.event)}}</p>
<p v-if="!current.length&&!activity.events.some(i=>isNow(i.event))">{{tr('此刻没有记录到任务动作','No recorded task activity at this time')}}</p></div>
<h3>{{tr('本次关联请求','Requests in this run')}} · {{activity.missions.length}}</h3>
<div class="node-requests"><button v-for="m in activity.missions" :key="m.request.id" @click="$emit('open',m)"><code>{{m.request.id}}</code><small>{{role(m)}} · {{label(m.observation.status)}}</small></button></div>
<p v-if="!activity.missions.length" class="node-meta">{{tr('本次仿真没有请求涉及此对象。','No requests involve this object in this run.')}}</p>
<h3 v-if="activity.events.length">{{tr('执行记录','Execution history')}}</h3>
<ol class="events"><li v-for="(item,i) in activity.events" :key="i" :class="{future:item.event.time_s>time,now:isNow(item.event)}"><button @click="$emit('seek',item.mission,item.event.time_s)">
<strong>{{action(item.event)}}</strong><time>{{stamp(item.event.time_s)}} s</time>
<small>{{item.mission.request.id}} · {{detail(item.event,item.mission)||label(item.mission.request.processing)}}</small></button></li></ol>
</section></template>
