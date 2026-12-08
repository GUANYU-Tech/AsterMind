<script setup lang="ts">
import {computed, ref, useId, watch} from 'vue'
import {tr} from './locale'

const props = withDefaults(defineProps<{label:string; unitLabel:string; maxBytes?:number}>(), {
  maxBytes: Number.MAX_SAFE_INTEGER,
})
const bytes = defineModel<number | undefined>()
const id = useId()
const factors = {Byte: 1, KB: 1e3, MB: 1e6, GB: 1e9, TB: 1e12}
type Unit = keyof typeof factors
const largestFirst = (Object.keys(factors) as Unit[]).sort((a,b) => factors[b] - factors[a])
const unit = ref<Unit>('Byte')
const amount = ref<number | ''>('')
const maxAmount = computed(() => Math.floor(props.maxBytes / factors[unit.value]))

function enteredBytes() {
  if (amount.value === '') return undefined
  const value = amount.value * factors[unit.value]
  if (Number.isSafeInteger(amount.value) && Number.isSafeInteger(value) && value > 0) return value
}

watch(bytes, (value) => {
  if (value === enteredBytes()) return
  const selected = value ? largestFirst.find(key => value % factors[key] === 0) ?? 'Byte' : 'Byte'
  unit.value = selected
  amount.value = value === undefined ? '' : value / factors[selected]
}, {immediate: true})

function inputAmount(event:Event) {
  const field = event.target as HTMLInputElement
  amount.value = field.value === '' ? '' : field.valueAsNumber
  bytes.value = enteredBytes()
}
function selectUnit(event:Event) {
  unit.value = (event.target as HTMLSelectElement).value as Unit
  bytes.value = enteredBytes()
}
</script>

<template>
  <div class="storage-size">
    <label :for="id">{{ label }}</label>
    <div class="storage-size-input">
      <input :id="id" :value="amount" type="number" inputmode="numeric" min="1" :max="maxAmount"
        step="1" required @input="inputAmount">
      <select :value="unit" :aria-label="unitLabel" @change="selectUnit">
        <option v-for="(_, key) in factors" :key="key" :value="key">{{ key }}</option>
      </select>
    </div>
  </div>
</template>

<style scoped>
.storage-size{display:grid;gap:5px;min-width:0}
.storage-size-input{display:grid;grid-template-columns:minmax(0,1fr) 5.35rem;gap:6px;min-width:0}
</style>
