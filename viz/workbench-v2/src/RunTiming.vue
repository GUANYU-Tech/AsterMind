<script setup lang="ts">
import {tr} from './locale'
defineProps<{phases:Record<string,number>;total:number;rebuilds:number}>()
const names:Record<string,[string,string]>={
  energy:['能源核算','Energy accounting'],
  inputs:['输入校验与场景准备','Inputs and manifest'],physical:['物理拓扑预计算','Physical precomputation'],
  scene:['构建仿真场景','Build scene'],initialization:['初始化仿真器','Initialize simulator'],
  planning:['任务排期','Mission planning'],pointing_topology:['姿态变化后的拓扑更新','Topology updates after attitude changes'],
  other_events:['其余离散事件执行','Other event execution'],audit:['逐任务事件审计','Mission audit'],
  run_setup_reporting:['事件注册与运行报告','Event setup and reporting'],replay_frames:['生成轨道回放帧','Generate replay frames'],
  cleanup_summary:['清理与汇总','Cleanup and summary'],archive_encode:['归档序列化','Encode archive'],archive_write:['数据库写入与提交','Write and commit archive']
}
function seconds(s:number){return s<.001?(s*1000).toPrecision(2)+' ms':s.toFixed(3)+' s'}
</script>
<template><details class="card timing"><summary>{{tr('运行耗时分解','Run timing breakdown')}} · {{seconds(total)}}</summary>
<p class="subtle">{{tr('服务器实际耗时','Server wall time')}} · {{tr('姿态触发的拓扑更新次数','Attitude-triggered topology updates')}} {{rebuilds}}</p>
<div v-for="(value,key) in phases" :key="key" class="phase"><span>{{names[key]?tr(...names[key]):key}}</span>
<meter :aria-label="names[key]?tr(...names[key]):key" min="0" :max="total" :value="value"></meter><code>{{seconds(value)}}</code></div>
</details></template>
<style scoped>
.timing{padding:1rem;margin:.75rem 0}.timing summary{cursor:pointer}.phase{display:grid;grid-template-columns:minmax(10em,1.5fr) minmax(3em,2fr) minmax(6em,auto);align-items:center;gap:.6rem;margin:.35rem 0}.phase meter{width:100%;accent-color:var(--mint)}.phase code{text-align:right}
</style>
