<script setup lang="ts">
import {computed,reactive,ref,watch} from 'vue'
import {tr} from './locale'
import {energyEditor,type EnergyDefaults} from './energy'
import EnergyInputs from './EnergyInputs.vue'
import StorageSizeField from './StorageSizeField.vue'
import ComputeThroughputField from './ComputeThroughputField.vue'
import {computePresets,type ThroughputPresetChoice} from './computeThroughput'
import {copy,deviceName,family,members,type Device,type FastRoofline,type Shell,type Role} from './sceneEditor'
const p=defineProps<{energyDefaults:EnergyDefaults;shells:Shell[];enabled:Record<Role,boolean>;catalog:Record<string,Device>}>()
const chosen=ref<Role>(['#compute','#energy'].includes(location.hash)?'compute':'remote_sensing'),unit=ref(''),install=ref('camera')
const shell=computed(()=>p.shells.find(s=>s.kind===chosen.value)!)
const nodes=computed(()=>members(shell.value))
watch([chosen,nodes],()=>{if(!nodes.value.includes(unit.value))unit.value=''})
const devices=computed(()=>shell.value.overrides[unit.value]??shell.value.devices)
const throughputChoices=reactive(new WeakMap<Device,ThroughputPresetChoice>())
const energy=energyEditor(p.energyDefaults,throughputChoices)
const supply=computed(()=>energy.supply(devices.value))
const estimate=computed(()=>energy.estimate(devices.value))
function energyPayload(){
  const fleet=p.shells.find(s=>s.kind==='compute')
  if(!fleet||!p.enabled.compute)return null
  const ids=new Set(members(fleet))
  const overrides=Object.entries(fleet.overrides).filter(([id])=>ids.has(id))
  const invalid=[['',fleet.devices] as const,...overrides].find(([,list])=>!energy.valid(list))
  if(invalid){
    chosen.value='compute'
    unit.value=invalid[0]
    throw Error((unit.value||tr('计算星模板','Compute template'))+' · '+
      tr('请检查设备功率、供电参数和电量范围','Check device power, supply and charge settings'))
  }
  const satellites=Object.fromEntries(overrides.map(([id,list])=>[id,energy.payload(list)]))
  return {...energy.payload(fleet.devices),satellites}
}
defineExpose({energyPayload})
watch(chosen,()=>{if(!(install.value in p.catalog))install.value='camera'})
function hasVlmProfile(device:Device){return Boolean(device.hardware_id&&computePresets.gpu.some(preset=>preset.vlmHardwareId===device.hardware_id))}
function defaultHbmPercent(device:Device){return device.hardware_id==='nvidia_h200'?96:100}
function chooseThroughput(device:Device, choice:ThroughputPresetChoice|undefined){
  if(choice) throughputChoices.set(device,choice)
  else throughputChoices.delete(device)
  if(device.kind==='gpu'){
    const hardware=computePresets.gpu.find(preset=>preset.id===choice?.id)?.vlmHardwareId
    if(hardware) device.hardware_id=hardware
    else if(hasVlmProfile(device)) delete device.hardware_id
  }
}
function setRoofline(device:Device,key:keyof FastRoofline,event:Event){
  device.fast_roofline={tensor_percent:70,hbm_percent:defaultHbmPercent(device),...device.fast_roofline,[key]:(event.target as HTMLInputElement).valueAsNumber}
}
function editUnit(){
  const cloned=copy(shell.value.devices)
  shell.value.overrides[unit.value]=cloned
  if(chosen.value==='compute')energy.clone(shell.value.devices,shell.value.overrides[unit.value])
  shell.value.overrides[unit.value].forEach((device,i)=>{
    const choice=throughputChoices.get(shell.value.devices[i])
    if(choice) throughputChoices.set(device,choice)
  })
}
function add(){
  if(install.value==='battery'||install.value==='solar'){
    supply.value[install.value]=true
    install.value='camera'
    return
  }
  const item=copy(p.catalog[install.value])
  const prefix=item.kind.toUpperCase();let index=1
  while(devices.value.some(d=>d.id===prefix+'-'+index))index++
  item.id=prefix+'-'+index;devices.value.push(item)
}
function watts(d:Device,key:'electrical_power_w'|'heat_w',e:Event){
  const v=(e.target as HTMLInputElement).value;d[key]=v===''?null:Number(v)
}
</script>
<template><div class="shell-tabs" :aria-label="tr('星座类型','Constellation types')"><button v-for="s in shells" type="button" :aria-pressed="s.kind===chosen" @click="chosen=s.kind">{{family(s.kind)}}{{tr('星座',' constellation')}} <small>{{enabled[s.kind]?s.planes*s.satellites_per_plane:0}}</small></button></div>
<div class="section-title"><h3>{{family(chosen)}}{{tr('卫星模板',' satellite template')}}</h3>
<label class="inline-check"><input type="checkbox" v-model="enabled[chosen]">{{tr('纳入场景','Include in scene')}}</label></div>
<fieldset class="plain editor-stack" :disabled="!enabled[chosen]"><div class="fields orbital">
<label>{{tr('轨道面数','Orbit planes')}}<input v-model.number="shell.planes" type="number" required min="1"></label>
<label>{{tr('每面卫星数','Satellites per plane')}}<input v-model.number="shell.satellites_per_plane" type="number" required min="1"></label>
<label>{{tr('轨道高度（km）','Altitude (km)')}}<input v-model.number="shell.altitude_km" type="number" required min="0.001" step="any"></label>
<label>{{tr('轨道倾角（°）','Inclination (°)')}}<input v-model.number="shell.inclination_deg" type="number" required min="0" max="180" step="any"></label></div>
<details><summary>{{tr('轨道相位与升交点','Orbital phase and ascending node')}}</summary><div class="fields orbital">
<label>{{tr('Walker 相位 F','Walker phase F')}}<input type="number" required min="0" :max="shell.planes-1" v-model.number="shell.walker_phase"></label>
<label>{{tr('首面升交点赤经（°）','Initial RAAN (°)')}}<input type="number" required step="any" v-model.number="shell.raan0_deg"></label>
<label>{{tr('初始纬度幅角（°）','Initial argument of latitude (°)')}}<input type="number" required step="any" v-model.number="shell.u0_deg"></label></div></details>
<div class="section-title"><h3>{{tr('已安装设备','Installed devices')}}</h3><label><select v-model="unit" :aria-label="tr('设备配置范围','Equipment scope')"><option value="">{{tr('整座模板','Constellation template')}}</option><option v-for="id in nodes" :key="id">{{id}}</option></select></label></div>
<div v-if="unit"><button v-if="!shell.overrides[unit]" type="button" @click="editUnit">{{tr('单独配置此卫星','Customize this satellite')}}</button><button v-else type="button" @click="delete shell.overrides[unit]">{{tr('恢复继承模板','Inherit template again')}}</button></div>
<fieldset class="plain editor-stack" :disabled="!!unit&&!shell.overrides[unit]">
<div class="equipment" v-for="(d,i) in devices" :key="i"><strong>{{deviceName(d.kind)}}</strong>
<label>{{tr('设备编号','Device ID')}}<input v-model.trim="d.id" required></label>
<label v-if="chosen==='compute'&&(d.kind==='cpu'||d.kind==='gpu')">{{tr('参考功率','Reference')}}
  <output class="rated-power">{{energy.rating(d)}} W</output></label>
<label v-else-if="chosen==='compute'&&(d.kind==='camera'||d.kind==='sar')">{{tr('常开功率（W）','Fixed load (W)')}}<input type="number" required min="0" step="any" :value="d.electrical_power_w" @input="watts(d,'electrical_power_w',$event)"></label>
<span v-else aria-hidden="true"></span>
<label>{{tr('产热（W）','Heat (W)')}}<input type="number" min="0" step="any" :placeholder="tr('未指定','Unset')" :value="d.heat_w" @input="watts(d,'heat_w',$event)"></label>
<button type="button" @click="devices.splice(i,1)" :aria-label="tr('卸下','Remove')+' '+d.id">×</button>
<div v-if="chosen==='compute'&&energy.isTerminal(d)" class="fields device-parameters">
<label>{{d.kind==='laser'?'ISL':'GSL'}} {{tr('空闲功率','Idle')}} (W)
  <input type="number" required min="0" step="any" v-model.number="energy.terminal(d).idle_w"></label>
<label>{{d.kind==='laser'?'ISL':'GSL'}} {{tr('忙碌功率','Active')}} (W)
  <input type="number" required :min="energy.terminal(d).idle_w" step="any" v-model.number="energy.terminal(d).active_w"></label>
</div>
<div v-if="d.kind==='camera'" class="fields device-parameters">
<label>{{tr('视场半角（°）','Half field of view (°)')}}<input v-model.number="d.half_fov_deg" type="number" required min="0.001" max="89.999" step="any"></label>
<label>{{tr('每边像元数','Pixels per side')}}<input v-model.number="d.pixels" type="number" required min="2" max="8192" step="2"></label>
<label>{{tr('记录几种光（波段数）','Spectral bands')}}<input v-model.number="d.bands" type="number" required min="1" max="256"></label>
<label>{{tr('每种光用几位记录（bit）','Bits per band sample')}}<input v-model.number="d.bits_per_sample" type="number" required min="1" max="64"></label>
</div>
<ComputeThroughputField v-if="d.kind==='gpu'||d.kind==='cpu'" :key="chosen + '/' + unit + '/' + d.id"
  v-model="d.effective_gops" :kind="d.kind" :preset-choice="throughputChoices.get(d)"
  @update:preset-choice="chooseThroughput(d,$event)"/>
<div v-if="d.kind==='gpu'&&hasVlmProfile(d)" class="fields device-parameters">
<label>{{tr('Fast Mode 算力利用率（%）','Fast Mode tensor utilization (%)')}}
  <input type="number" required min="0.000001" max="100" step="any"
    :value="d.fast_roofline?.tensor_percent ?? 70" @input="setRoofline(d,'tensor_percent',$event)">
</label>
<label>{{tr('Fast Mode 显存带宽利用率（%）','Fast Mode HBM bandwidth utilization (%)')}}
  <input type="number" required min="0.000001" max="100" step="any"
    :value="d.fast_roofline?.hbm_percent ?? defaultHbmPercent(d)" @input="setRoofline(d,'hbm_percent',$event)">
</label>
<label>{{tr('千问 Batch 上限（条/批）','Qwen batch limit (requests)')}}<select :value="d.qwen_max_batch_size??1"
  @change="d.qwen_max_batch_size=Number(($event.target as HTMLSelectElement).value)">
  <option v-for="n in [1,2,3,4]" :key="n" :value="n">{{n}}</option>
</select></label>
<label v-if="(d.qwen_max_batch_size??1)>1">{{tr('千问凑批最长等待（秒）','Qwen batch collection window (s)')}}
  <input type="number" min="0" step="any" placeholder="0.05" :value="d.qwen_batch_wait_s"
    @input="d.qwen_batch_wait_s=($event.target as HTMLInputElement).value===''?undefined:($event.target as HTMLInputElement).valueAsNumber">
</label></div>
<div v-if="d.kind==='storage'" :key="chosen + '/' + unit" class="fields device-parameters storage-parameters">
<StorageSizeField v-model="d.capacity_bytes" :label="tr('容量','Capacity')" :unit-label="tr('容量单位','Capacity unit')"/>
<StorageSizeField v-model="d.block_size_bytes" :label="tr('块大小','Block size')" :unit-label="tr('块大小单位','Block size unit')"
  :max-bytes="d.capacity_bytes ?? 0"/>
<label>{{tr('淘汰策略','Eviction policy')}}<select :value="d.eviction_policy ?? 'lru'" @change="d.eviction_policy='lru'">
  <option value="lru">LRU</option>
</select></label>
</div></div>
<div class="toolbar"><select v-model="install" :aria-label="tr('可安装设备','Device to install')"><option v-for="(_,k) in catalog" :key="k" :value="k">{{deviceName(String(k))}}</option>
<template v-if="chosen==='compute'">
<option value="battery" :disabled="supply.battery">{{tr('电池','Battery')}}{{supply.battery?tr('（已安装）',' (installed)'):''}}</option>
<option value="solar" :disabled="supply.solar">{{tr('太阳翼','Solar array')}}{{supply.solar?tr('（已安装）',' (installed)'):''}}</option>
</template></select>
<button type="button" @click="add">＋ {{tr('安装设备','Install device')}}</button></div>
<EnergyInputs v-if="chosen==='compute'" :s="supply" :estimate="estimate"/>
</fieldset></fieldset></template>
<style scoped>
.rated-power{display:block;padding:8px 0;color:var(--ink);font-weight:600;white-space:nowrap}
</style>
