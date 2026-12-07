<script setup lang="ts">
import {computed} from 'vue'
import type {Track,TracksModule} from './archive'
import {tr,label} from './locale'
const p=defineProps<{tracks:Track[];api:TracksModule;time:number;selected?:string}>()
defineEmits<{select:[track:Track]}>()
const cells=computed(()=>p.tracks.map(track=>({track,phase:p.api.phaseAt(track,p.time)})))
const counts=computed(()=>{const result:Record<string,number>={};for(const c of cells.value)result[c.phase]=(result[c.phase]??0)+1;return result})
</script>
<template><section class="card fleet"><div class="section-title"><h2>{{tr('全部请求的当前状态','Fleet request activity')}}</h2><code>T + {{time.toFixed(3)}} s</code></div>
<div class="fleet-key"><span v-for="(n,k) in counts" :data-phase="k">{{label(String(k))}} {{n}}</span></div>
<div class="cells"><button v-for="{track,phase} in cells" :key="track.id" :data-phase="phase" :aria-pressed="track.id===selected" :aria-label="track.id+' · '+label(phase)" :title="track.id+' · '+label(phase)" @click="$emit('select',track)">{{track.id.replace(/^OBS-/, '')}}</button></div></section></template>
