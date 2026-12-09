<script setup lang="ts">
import {computed,ref,useId} from 'vue'
import {tr} from './locale'
import {computePresets,formatThroughput,gopsPerUnit,throughputUnit,
  type ThroughputPresetChoice,type ThroughputUnit} from './computeThroughput'

const props = defineProps<{kind:'cpu'|'gpu'; presetChoice?:ThroughputPresetChoice}>()
const emit = defineEmits<{'update:presetChoice':[choice:ThroughputPresetChoice|undefined]}>()
const gops = defineModel<number>()
const id = useId()
const unit = ref(throughputUnit(gops.value ?? 10))
const factor = computed(() => gopsPerUnit[unit.value])
const amount = computed(() => gops.value === undefined ? '' : Number((gops.value / factor.value).toPrecision(15)))
const presets = computed(() => computePresets[props.kind])
const preset = computed(() => presets.value.find(item => item.id === props.presetChoice?.id))

function setPreset(choice:ThroughputPresetChoice) {
  const selected = presets.value.find(item => item.id === choice.id)
  if (!selected) return
  emit('update:presetChoice',choice)
  if (selected.peakTflops === undefined) {
    gops.value ??= 10
    unit.value = throughputUnit(gops.value)
  } else {
    gops.value = choice.percent === undefined ? undefined : selected.peakTflops * choice.percent * 10
  }
}

function chooseSource(event:Event) {
  const selected = (event.target as HTMLSelectElement).value
  if (selected) {
    setPreset({id:selected,percent:50})
  } else {
    emit('update:presetChoice',undefined)
    gops.value ??= 10
    unit.value = throughputUnit(gops.value)
  }
}

function setPercent(event:Event) {
  if (!preset.value) return
  const percent = (event.target as HTMLInputElement).valueAsNumber
  setPreset({id:preset.value.id,percent:Number.isFinite(percent) ? percent : undefined})
}

function setAmount(event:Event) {
  const value = (event.target as HTMLInputElement).valueAsNumber
  gops.value = Number.isFinite(value) ? value * factor.value : undefined
}

function setUnit(event:Event) {
  const value = amount.value
  unit.value = (event.target as HTMLSelectElement).value as ThroughputUnit
  if (value !== '') gops.value = value * factor.value
}
</script>

<template>
  <div class="fields device-parameters">
    <label>{{tr('算力设置','Throughput source')}}
      <select :value="preset?.id ?? ''" @change="chooseSource">
        <option value="">{{tr('手填有效算力','Enter effective throughput')}}</option>
        <option v-for="item in presets" :key="item.id" :value="item.id">{{item.name}}</option>
      </select>
    </label>
    <div v-if="preset?.peakTflops===undefined" class="throughput-input">
      <label :for="id">{{tr('有效算力','Effective throughput')}}</label>
      <div class="throughput-quantity">
        <input :id="id" :value="amount" type="number" required step="any"
          :min="1e-6 / factor" :max="1e9 / factor" @input="setAmount">
        <select :value="unit" :aria-label="tr('算力单位','Throughput unit')" @change="setUnit">
          <option v-for="(_, key) in gopsPerUnit" :key="key" :value="key">{{ key }}</option>
        </select>
      </div>
    </div>
    <template v-else>
      <label>{{tr('有效比例（%）','Effective percentage (%)')}}
        <input :value="presetChoice?.percent ?? ''" type="number" required
          min="0.000001" max="100" step="any" @input="setPercent">
      </label>
      <small class="throughput-note">
        {{tr('FP32 峰值','FP32 peak')}} {{preset.peakTflops}} TFLOPS
        <template v-if="gops !== undefined"> · {{tr('估算有效算力','Estimated effective throughput')}} {{formatThroughput(gops)}}</template>
      </small>
    </template>
    <small v-if="preset&&preset.peakTflops===undefined" class="throughput-note">{{tr('有效算力供简化估算使用，VLM 使用该 GPU 的 Fast Mode 画像。','The entered throughput is used for rough estimates. VLM uses this GPU’s Fast Mode profile.')}}</small>
  </div>
</template>

<style scoped>
.throughput-input{display:grid;gap:7px;min-width:0}
.throughput-quantity{display:grid;grid-template-columns:minmax(0,1fr) 5.35rem;gap:6px}
.throughput-note{grid-column:1/-1;color:var(--muted)}
</style>
