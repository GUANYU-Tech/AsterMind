<script setup lang="ts">
import type {Supply} from './energy'
import {tr} from './locale'

defineProps<{s:Supply; estimate:{watts:number;host:number;capacity:number;area:number}}>()
</script>
<template>
  <div class="section-title">
    <h3>{{tr('单星供电与功耗','Satellite power')}}</h3>
    <strong>{{tr('平台与设备满载预算','Full load budget')}} {{Number(estimate.watts.toFixed(2))}} W</strong>
  </div>
  <div class="fields">
    <label>{{tr('平台常开功耗','Platform baseline')}} (W)
      <input type="number" required min="0" step="any" v-model.number="s.platform_w"></label>
    <label v-if="estimate.host">{{tr('主机配套功耗（自动估算）','Host power (automatic)')}}
      <output>{{estimate.host}} W</output></label>
  </div>
  <p class="meta">{{tr('平台包含星务、姿控导航、热控和配电控制，每星计一次。满载预算计入主机和全部设备，回放按拍摄、计算和传输时段统计功耗。产热单独记录。','Platform power covers avionics, attitude, navigation, thermal and power control once per satellite. The budget includes host and devices. Replay uses capture, processing and transfer intervals. Heat is separate.')}}</p>
  <template v-if="s.battery">
    <div class="section-title"><h3>{{tr('电池','Battery')}}</h3>
      <button type="button" @click="s.battery=false">{{tr('卸下电池','Remove battery')}}</button></div>
    <div class="fields">
      <label>{{tr('电池容量','Capacity')}} (Wh)
        <input type="number" min="0.000001" max="1000000000000" step="any" v-model.number="s.capacity_wh" :placeholder="String(estimate.capacity)"></label>
      <label>{{tr('初始电量','Initial SOC')}} (%)
        <input type="number" required :min="s.reserve_soc" max="100" step="any" v-model.number="s.initial_soc"></label>
      <label>{{tr('保留电量','Reserve SOC')}} (%)
        <input type="number" required min="0" max="100" step="any" v-model.number="s.reserve_soc"></label>
    </div>
    <p class="meta">{{tr('留空按每卡 2,500 Wh 估算，至少一份。初始储能','Blank capacity uses 2,500 Wh per GPU, minimum one. Initial energy')}} {{Number(((s.capacity_wh||estimate.capacity)*s.initial_soc/100).toFixed(2))}} Wh</p>
  </template>
  <template v-if="s.solar">
    <div class="section-title"><h3>{{tr('太阳翼','Solar array')}}</h3>
      <button type="button" @click="s.solar=false">{{tr('卸下太阳翼','Remove array')}}</button></div>
    <div class="fields">
      <label>{{tr('太阳翼面积','Array area')}} (m²)
        <input type="number" min="0" max="1000000000" step="any" v-model.number="s.area_m2" :placeholder="String(estimate.area)"></label>
      <label>{{tr('光电转换效率','Cell efficiency')}} (%)
        <input type="number" required min="0.000001" max="100" step="any" v-model.number="s.solar_efficiency"></label>
    </div>
    <p class="meta">{{tr('正对太阳时覆盖功率预算需','Normal-incidence area for this budget')}} {{estimate.area}} m²{{tr('。留空自动更新。实际发电随姿态和地影变化，未预留充电余量。','. Leave blank to adapt. Actual generation depends on attitude and eclipse. No recharge margin.')}}</p>
  </template>
</template>
