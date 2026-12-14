<script setup lang="ts">
import {computed, reactive, ref, watch} from 'vue'
import {members, type Shell} from './sceneEditor'
import {tr} from './locale'

const props = defineProps<{shells:Shell[]}>()
const selected = ref('')
const nodes = computed(() => props.shells.flatMap(shell => members(shell).map(id => ({
  id, cards:(shell.overrides[id] ?? shell.devices).filter(d => d.kind === 'gpu').length
}))))
watch(nodes, rows => {
  if (!rows.some(n => n.id === selected.value)) selected.value = rows[0]?.id ?? ''
}, {immediate:true})
const cards = computed(() => nodes.value.find(n => n.id === selected.value)?.cards ?? 0)
type Override = {capacity_wh?:number; area_m2?:number; normal?:string}
const overrides = reactive<Record<string,Override>>({})
const current = computed(() => overrides[selected.value] ?? {})
function edit(key:keyof Override, event:Event) {
  const value = (event.target as HTMLInputElement).value
  const record = overrides[selected.value] ??= {}
  if (!value) delete record[key]
  else if (key === 'normal') record.normal = value
  else record[key] = Number(value)
}
const settings = reactive({
  initial_soc:80, reserve_soc:60, solar_efficiency:22, pv_efficiency:92, load_efficiency:92.4,
  charge_efficiency:95, discharge_efficiency:95, platform_w:105, host_per_gpu_w:78.75,
  laser_idle_w:15, laser_active_w:70, rf_idle_w:4, rf_active_w:14
})
const labels:Record<keyof typeof settings,[string,string]> = {
  initial_soc:['初始电量','Initial SOC'], reserve_soc:['保留电量','SOC floor'],
  solar_efficiency:['太阳翼效率','Array efficiency'], pv_efficiency:['太阳翼至母线效率','Array to bus'],
  load_efficiency:['母线至负载效率','Bus to load'], charge_efficiency:['充电效率','Charge efficiency'],
  discharge_efficiency:['放电效率','Discharge efficiency'], platform_w:['平台常开','Platform baseline'],
  host_per_gpu_w:['每卡主机分摊','Host per GPU'], laser_idle_w:['单台激光待机','Laser idle'],
  laser_active_w:['单台激光传输','Laser active'], rf_idle_w:['单台射频待机','RF idle'],
  rf_active_w:['单台射频传输','RF active']
}
function payload() {
  const satellites = Object.fromEntries(nodes.value.filter(n => overrides[n.id]).map(({id}) => [id,overrides[id]]))
  return {satellites, ...Object.fromEntries(Object.entries(settings).map(([k,v]) => [k,k.endsWith('_w')?v:v/100]))}
}
defineExpose({payload})
</script>

<template>
  <h2>{{tr('星上能源','Onboard energy')}}</h2>
  <p class="meta">{{tr('按实际执行记录核算，缺电只在报告中提示。','Uses executed events. Shortfalls are reported without changing execution.')}}</p>
  <div v-if="nodes.length" class="editor-stack">
    <label>{{tr('单星配置','Satellite')}} · {{cards}} GPU
      <select v-model="selected"><option v-for="n in nodes" :key="n.id" :value="n.id">{{n.id}} · {{n.cards}} GPU</option></select>
    </label>
    <div class="fields orbital" :key="selected">
      <label>{{tr('太阳翼面积','Array area')}} (m²)
        <input type="number" min="0" max="1000000000" step="any" :value="current.area_m2"
          :placeholder="String(6.58*Math.max(1,cards))" @input="edit('area_m2',$event)">
      </label>
      <label>{{tr('电池容量','Battery capacity')}} (Wh)
        <input type="number" min="0.000001" max="1000000000000" step="any" :value="current.capacity_wh"
          :placeholder="String(2500*Math.max(1,cards))" @input="edit('capacity_wh',$event)">
      </label>
      <label>{{tr('太阳翼法向（星体系）','Panel normal (body)')}}
        <select :value="current.normal ?? '-Z'" @change="edit('normal',$event)">
          <option v-for="axis in ['-Z','+Z','+X','-X','+Y','-Y']" :key="axis">{{axis}}</option>
          <option value="tracking">{{tr('理想跟日','Ideal tracking')}}</option>
        </select>
      </label>
    </div>
    <div class="section-title">
      <span class="meta">{{tr('留空按每卡 6.58 m²、2,500 Wh 估算，无 GPU 按一份计。固定翼随姿态转动。','Blank fields use 6.58 m² and 2,500 Wh per GPU, minimum one unit. Fixed panels rotate with the spacecraft.')}}</span>
      <button type="button" @click="delete overrides[selected]">{{tr('恢复默认','Reset')}}</button>
    </div>
  </div>
  <h3>{{tr('全星座参数','Fleet settings')}}</h3>
  <div class="fields orbital">
    <label v-for="(name,key) in labels" :key="key">{{tr(...name)}} ({{key.endsWith('_w')?'W':'%'}})
      <input type="number" step="any" required v-model.number="settings[key]"
        :min="key.endsWith('efficiency')?0.000001:key==='initial_soc'?settings.reserve_soc:key==='laser_active_w'?settings.laser_idle_w:key==='rf_active_w'?settings.rf_idle_w:0"
        :max="key.endsWith('_w')?1000000000:100">
    </label>
  </div>
  <p class="meta">{{tr('设备页填写的功耗优先。GPU 和终端按活动功率处理，其他常开设备按固定功率计。','Device power entries take precedence. GPU and terminal ratings apply while active. Other always-on devices use fixed power.')}}</p>
</template>
