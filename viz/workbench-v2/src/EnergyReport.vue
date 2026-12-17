<script setup lang="ts">
import {computed, ref, watch} from 'vue'
import type {EnergyReport} from './archive'
import {tr} from './locale'

const props = defineProps<{report:EnergyReport; node:string; time:number}>()
const emit = defineEmits<{seek:[seconds:number]}>()
const ids = computed(() => Object.keys(props.report.satellites))
const selected = ref('')
watch([() => props.node, ids], ([id, nodes]) => {
  if (props.report.satellites[id]) selected.value = id
  else if (!props.report.satellites[selected.value])
    selected.value = nodes.find(n=>props.report.satellites[n].kind==='compute') ?? nodes[0]
}, {immediate:true})
const sat = computed(() => props.report.satellites[selected.value])
const last = computed(() => sat.value.samples.at(-1)!)
const duration = computed(() => last.value[0])
const shortages = computed(() => ids.value.filter(id => props.report.satellites[id].unmet_wh > 1e-9))
const fmt = (v:number) => v.toLocaleString(undefined, {maximumFractionDigits: v < 1 ? 5 : 3})
const parts:Record<string,[string,string]> = {
  camera:['光学相机','Camera'],sar:['雷达','Radar'],
  camera_active:['拍照增量','Camera activity'],sar_active:['雷达采集增量','Radar activity'],
  cpu_idle:['CPU 基础','CPU baseline'],storage:['星上存储','Storage'],switch:['交换机','Switch'],
  platform:['平台常开','Platform'],host:['主机','Host'],gpu_idle:['GPU 基础','GPU baseline'],
  matrix:['矩阵运算','Matrix'],memory:['显存访问','Memory'],laser:['星间激光','ISL'],rf:['星地射频','GSL'],
  gpu_active:['GPU 活动增量','GPU activity'],cpu_active:['CPU 活动','CPU activity'],auxiliary:['其他设备','Auxiliary']
}
function stepAt(rows:number[][], time:number) {
  let lo = 0, hi = rows.length
  while (lo+1<hi) {
    const mid = (lo+hi)>>1
    if (rows[mid][0] <= time) lo=mid
    else hi=mid
  }
  return lo
}
const interval = computed(() => Math.min(stepAt(sat.value.samples,props.time),sat.value.samples.length-2))
const totals = computed(() => {
  const rows=[]
  for(const [name,summary] of [[selected.value,sat.value],[tr('全星座','Fleet'),props.report.fleet]] as const) {
    if(!summary?.power_samples?.length)continue
    const samples=summary.power_samples
    rows.push({name,watts:samples[stepAt(samples,props.time)][1],avg:summary.average_power_w!,
      peak:summary.peak_power_w!,wh:summary.total_energy_wh!})
  }
  return rows
})
const current = computed(() => {
  const rows=sat.value.samples
  const a=rows[interval.value], b=rows[interval.value+1]
  const part=Math.max(0,Math.min(1,(props.time-a[0])/(b[0]-a[0])))
  return a.map((v,i) => v + (b[i]-v)*part)
})
// Energy is linear between events. Preserve steps at the actual event boundaries.
const power = computed(() => {
  const rows=sat.value.samples
  const steps=rows.slice(1).map((b,i)=>{
    const a=rows[i], factor=3600/(b[0]-a[0])
    return {solar:(b[3]-a[3])*factor, demand:(b[2]-a[2])*factor, battery:(b[1]-a[1])*factor}
  })
  const max=Math.max(1,Math.ceil(steps.reduce((v,s)=>Math.max(v,s.solar,s.demand),0)*1.08))
  const line=(key:'solar'|'demand')=>steps.map((s,i)=>{
    const y=(100*(1-s[key]/max)).toFixed(3)
    const x=(1000*rows[i+1][0]/duration.value).toFixed(4)
    return (i===0?'M0 ':'V')+y+'H'+x
  }).join('')
  return {steps,max,solar:line('solar'),demand:line('demand')}
})
const now = computed(()=>power.value.steps[interval.value])
const charts = computed(() => {
  const rows=sat.value.samples
  const titles=[tr('电池剩余','Battery'),tr('累计耗电','Consumed'),tr('累计太阳能发电','Solar generation')]
  return titles.map((title,index) => {
    const col=[1,4,3][index]
    const low=col===1 ? sat.value.minimum_wh : 0
    const high=rows.reduce((v,r)=>Math.max(v,r[index+1]),0)
    const pad=Math.max(.001,(high-low)*.08)
    const min=Math.max(0,low-pad), max=high+pad
    const line=(key:number)=>rows.map(r => (r[0]/duration.value*360).toFixed(3)+','+
      (100-100*(r[key]-min)/(max-min)).toFixed(3)).join(' ')
    return {title,col,min,max,points:line(col),demand:col===4 && sat.value.unmet_wh>1e-9 ? line(2) : ''}
  })
})
function jump(event:MouseEvent) {
  const rect=(event.currentTarget as SVGElement).getBoundingClientRect()
  emit('seek',duration.value*Math.min(1,Math.max(0,(event.clientX-rect.left)/rect.width)))
}
function download() {
  const steps=sat.value.power_samples
  const csv=['time_s,battery_wh,bus_demand_wh,solar_bus_wh,consumed_wh'+(steps?',load_w':''),
    ...sat.value.samples.map(row=>steps?[...row,steps[stepAt(steps,row[0])][1]].join(','):row.join(','))]
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([csv.join('\n')],{type:'text/csv'}))
  a.download=selected.value+'-energy.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>

<template>
<details v-if="sat" class="card power-report" open>
  <summary>{{tr('星上能源','Onboard energy')}} · {{selected}} · <span v-if="sat.capacity_wh">{{tr('结束电量','Final SOC')}} {{(100*last[1]/sat.capacity_wh).toFixed(2)}}%</span><span v-else>{{tr('未安装电池','No battery')}}</span>
    <strong v-if="shortages.length"> · {{shortages.length}} {{tr('颗卫星有供电缺口','satellites with a shortfall')}}</strong>
  </summary>
  <div class="options">
    <select v-model="selected" :aria-label="tr('能源曲线卫星','Energy report satellite')">
      <option v-for="id in ids" :value="id" :key="id">{{id}}{{report.satellites[id].unmet_wh>1e-9?' ⚠':''}}</option>
    </select>
    <span>{{sat.gpu_count}} GPU · {{fmt(sat.area_m2)}} m² · {{fmt(sat.capacity_wh)}} Wh</span>
    <span v-if="sat.budget_w!=null">{{tr('功率预算','Power budget')}} {{fmt(sat.budget_w)}} W</span>
    <span>T + {{fmt(time)}} s</span>
    <button type="button" @click="download">{{tr('下载曲线','Export')}} CSV ↓</button>
  </div>
  <table v-if="totals.length">
    <thead><tr><th>{{tr('平台与设备需求','Load demand')}}</th><th>{{tr('当前功率','Current')}} (W)</th>
      <th>{{tr('平均功率','Average')}} (W)</th><th>{{tr('峰值功率','Peak')}} (W)</th><th>{{tr('全程电量需求','Energy')}} (Wh)</th></tr></thead>
    <tbody><tr v-for="r in totals" :key="r.name"><th>{{r.name}}</th><td>{{fmt(r.watts)}}</td>
      <td>{{fmt(r.avg)}}</td><td>{{fmt(r.peak)}}</td><td>{{fmt(r.wh)}}</td></tr></tbody>
  </table>
  <div v-if="totals.length" class="foot">{{tr('表中功率与电量按设备端统计，下方母线需求包含配电损耗。','The table shows load demand. Bus demand below includes distribution losses.')}}</div>
  <div class="plots">
    <div v-for="c in charts" :key="c.col" class="plot">
      <label>{{c.title}} <b>{{fmt(current[c.col])}} Wh</b></label>
      <div class="graph">
        <span>{{fmt(c.max)}}</span><span>{{fmt(c.min)}}</span>
        <svg viewBox="0 0 360 100" preserveAspectRatio="none" @click="jump" role="img" :aria-label="c.title+' (Wh)'">
          <path d="M0 50H360" stroke="var(--line)" stroke-dasharray="4 5"/>
          <polyline v-if="c.demand" :points="c.demand" fill="none" stroke="#ff988b" stroke-dasharray="5 4"/>
          <polyline :points="c.points" fill="none" stroke="currentColor" stroke-width="2" vector-effect="non-scaling-stroke"/>
          <line :x1="360*time/duration" :x2="360*time/duration" y1="0" y2="100" stroke="#fff" opacity=".6"/>
        </svg>
      </div>
      <div class="range"><span>0 s</span><span>{{tr('结束','End')}} {{fmt(last[c.col])}} Wh</span><span>{{duration}} s</span></div>
    </div>
  </div>
  <div class="bus">
    <label>
      <span>{{tr('母线功率','Bus power')}}</span>
      <b class="demand">{{tr('负载需求','Demand')}} {{fmt(now.demand)}} W</b>
      <b class="solar">{{tr('太阳翼供电','Solar')}} {{fmt(now.solar)}} W</b>
      <b v-if="sat.capacity_wh" :class="{warn:now.battery < -1e-6}">
        {{now.battery > 1e-6 ? tr('电池充电','Charging') : now.battery < -1e-6 ? tr('电池放电','Discharging') : tr('电池待机','Battery idle')}}
        {{fmt(Math.abs(now.battery))}} W
      </b>
    </label>
    <div class="graph">
      <span>{{fmt(power.max)}}</span><span>0</span>
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" @click="jump" role="img"
        :aria-label="tr('母线负载与太阳翼供电功率（W）','Demand and solar power (W)')">
        <path d="M0 50H1000" stroke="var(--line)" stroke-dasharray="4 5"/>
        <path class="demand" :d="power.demand" stroke="currentColor" vector-effect="non-scaling-stroke" fill="none" stroke-width="2"/>
        <path class="solar" :d="power.solar" stroke="currentColor" vector-effect="non-scaling-stroke" fill="none" stroke-width="2"/>
        <line :x1="1000*time/duration" :x2="1000*time/duration" y1="0" y2="100" stroke="#fff"/>
      </svg>
    </div>
    <div class="range"><span>0 s</span><span>{{tr('蓝线高于黄线时，太阳翼供电不足','Demand exceeds solar when blue is above yellow')}}</span><span>{{duration}} s</span></div>
  </div>
  <div class="foot">
    <span>{{tr('最低电量','Minimum')}} {{fmt(sat.minimum_wh)}} Wh</span>
    <span>{{tr('总需求','Total demand')}} {{fmt(last[2])}} Wh {{sat.unmet_wh>1e-9?tr('（红色虚线）','(dashed red)'):''}}</span>
    <span>{{tr('弃电','Curtailed')}} {{fmt(sat.curtailed_wh)}} Wh</span>
    <span :class="{warn:sat.unmet_wh>1e-9}">{{tr('供电缺口','Shortfall')}} {{fmt(sat.unmet_wh)}} Wh</span>
    <span>{{tr('点击曲线定位。缺电不改变仿真结果。','Click to seek. Shortfalls do not change execution.')}}</span>
  </div>
  <details class="breakdown"><summary>{{tr('组件用电需求（配电损耗前）','Component demand before distribution losses')}}</summary>
    <div class="foot"><span v-for="(value,key) in sat.component_wh" :key="key">{{parts[key]?tr(...parts[key]):key}} · {{fmt(value)}} Wh</span></div>
  </details>
</details>
</template>

<style scoped>
.power-report{padding:14px 17px;margin:12px 0;font-size:14px}
summary{cursor:pointer}strong,.warn{color:var(--amber)}
.options,.foot,.range,label{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.options,.foot,.breakdown{margin-top:12px;color:var(--muted);font-size:13px}
.options button,.options select{padding:6px 10px;font:inherit}
table{width:100%;margin-top:12px;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:7px 4px}
th:first-child{text-align:left}thead{color:var(--muted)}td:first-of-type{color:var(--mint)}
.plots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;margin-top:12px}
.bus{margin-top:16px;color:var(--mint)}
.bus label{justify-content:flex-start;gap:6px 22px}
.plot{color:var(--mint)}.plot:nth-child(2),.demand{color:#83bcff}.plot:nth-child(3),.solar{color:var(--amber)}
label{font-size:13px}.graph{display:grid;grid-template-columns:auto 1fr;gap:0 8px;margin:8px 0}
.graph span,.range{font:11px Consolas,monospace;color:var(--muted)}
.graph span:nth-child(2){align-self:end}
svg{width:100%;height:102px;grid-area:1/2/3/3;border-block:1px solid var(--line);cursor:crosshair;background:#101c25}
b{font-variant-numeric:tabular-nums}
@media(max-width:900px){.plots{grid-template-columns:1fr}}
</style>
