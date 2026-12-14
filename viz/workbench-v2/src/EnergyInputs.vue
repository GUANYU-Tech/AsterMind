<script setup lang="ts">
import type {Supply} from './energy'
import {tr} from './locale'

defineProps<{s:Supply; estimate:{watts:number;capacity:number;area:number}}>()
</script>
<template>
  <div class="section-title">
    <h3>{{tr('平台功耗 · 每颗计算星','Platform power per compute satellite')}}</h3>
    <strong>{{tr('设备与平台合计','Total budget')}} {{Number(estimate.watts.toFixed(2))}} W</strong>
  </div>
  <div class="fields">
    <label>{{tr('平台常开功耗','Platform baseline')}} (W)
      <input type="number" required min="0" step="any" v-model.number="s.platform_w"></label>
    <label>{{tr('每卡主机分摊','Host per GPU')}} (W)
      <input type="number" required min="0" step="any" v-model.number="s.host_per_gpu_w"></label>
    <label>{{tr('母线至负载效率','Bus to load')}} (%)
      <input type="number" required min="0.000001" max="100" step="any" v-model.number="s.load_efficiency"></label>
  </div>
  <p class="meta">{{tr('平台含星务、姿控导航、热控及配电控制，每星计一次。合计含主机、处理器参考功率、忙碌终端、相机和雷达。H200 推理按实际计算量和访存量核算。','Platform includes avionics, attitude, navigation, thermal and power control once per satellite. Budget includes hosts, processors, busy links, cameras and radar. H200 inference uses compute and memory work.')}}</p>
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
      <label>{{tr('太阳翼至母线效率','Array to bus')}} (%)
        <input type="number" required min="0.000001" max="100" step="any" v-model.number="s.pv_efficiency"></label>
    </div>
    <p class="meta">{{tr('正对太阳时覆盖功率预算需','Normal-incidence area for this budget')}} {{estimate.area}} m²{{tr('。留空自动更新。实际发电随姿态和地影变化，未预留充电余量。','. Leave blank to adapt. Actual generation depends on attitude and eclipse. No recharge margin.')}}</p>
  </template>
</template>
