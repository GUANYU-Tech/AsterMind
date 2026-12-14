import {reactive} from 'vue'
import type {Device} from './sceneEditor'
import type {ThroughputPresetChoice} from './computeThroughput'

type Terminal = {idle_w:number; active_w:number}
type Settings = {
  platform_w:number; host_per_gpu_w:number; initial_soc:number; reserve_soc:number
  solar_efficiency:number; pv_efficiency:number; load_efficiency:number
  laser_idle_w:number; laser_active_w:number; rf_idle_w:number; rf_active_w:number
}
export type EnergyDefaults = {config:Settings; ratings:Record<string,number>}
export type Supply = {
  platform_w:number; host_per_gpu_w:number; initial_soc:number; reserve_soc:number
  solar_efficiency:number; pv_efficiency:number; load_efficiency:number
  capacity_wh:number|''; area_m2:number|''; battery:boolean; solar:boolean
}

// Keep power metadata outside the physical device list, including when IDs change.
export function energyEditor(defaults:EnergyDefaults, choices:WeakMap<Device,ThroughputPresetChoice>) {
  const cfg = defaults.config
  const supplies = new WeakMap<Device[],Supply>()
  const terminals = new WeakMap<Device,Terminal>()
  function supply(devices:Device[]) {
    if (!supplies.has(devices)) supplies.set(devices,reactive({
      platform_w:cfg.platform_w,host_per_gpu_w:cfg.host_per_gpu_w,
      initial_soc:cfg.initial_soc*100,reserve_soc:cfg.reserve_soc*100,
      solar_efficiency:cfg.solar_efficiency*100,pv_efficiency:cfg.pv_efficiency*100,
      load_efficiency:cfg.load_efficiency*100,
      capacity_wh:'',area_m2:'',battery:true,solar:true
    }))
    return supplies.get(devices)!
  }
  function terminal(d:Device) {
    if (!terminals.has(d)) {
      const laser=d.kind==='laser'
      const active=d.electrical_power_w ?? (laser?cfg.laser_active_w:cfg.rf_active_w)
      terminals.set(d,reactive({idle_w:Math.min(active,laser?cfg.laser_idle_w:cfg.rf_idle_w),active_w:active}))
    }
    return terminals.get(d)!
  }
  const isTerminal=(d:Device)=>d.kind==='laser'||d.kind==='rf'
  function clone(source:Device[], target:Device[]) {
    Object.assign(supply(target),supply(source))
    source.forEach((d,i)=>{if(isTerminal(d)) Object.assign(terminal(target[i]),terminal(d))})
  }
  function rating(d:Device) {
    return defaults.ratings[choices.get(d)?.id ?? d.hardware_id ?? d.kind] ?? defaults.ratings[d.kind]
  }
  function estimate(devices:Device[]) {
    const s=supply(devices)
    let watts=Number(s.platform_w), cards=0
    for (const d of devices) {
      if (d.kind==='cpu'||d.kind==='gpu') watts+=rating(d)
      if (d.kind==='gpu') {cards++; watts+=Number(s.host_per_gpu_w)}
      if (isTerminal(d)) watts+=Number(terminal(d).active_w)
      if (d.kind==='camera'||d.kind==='sar') watts+=Number(d.electrical_power_w??0)
    }
    const flux=1361*(s.solar_efficiency/100)*(s.pv_efficiency/100)*(s.load_efficiency/100)
    return {watts,capacity:2500*Math.max(1,cards),area:flux>0?Math.ceil(100*watts/flux)/100:0}
  }
  // Other constellation tabs and individual overrides are unmounted at submit time.
  function valid(devices:Device[]) {
    const s=supply(devices)
    const range=(v:unknown,min=0,max=1e9)=>typeof v==='number'&&v>=min&&v<=max
    return range(s.platform_w)&&range(s.host_per_gpu_w)&&range(s.load_efficiency,1e-6,100)
      &&(!s.battery||((s.capacity_wh===''||range(s.capacity_wh,1e-6,1e12))
        &&range(s.reserve_soc,0,100)&&range(s.initial_soc,s.reserve_soc,100)))
      &&(!s.solar||((s.area_m2===''||range(s.area_m2))&&range(s.solar_efficiency,1e-6,100)
        &&range(s.pv_efficiency,1e-6,100)))
      &&devices.every(d=>isTerminal(d)?range(terminal(d).idle_w)&&range(terminal(d).active_w,terminal(d).idle_w)
        :d.kind==='camera'||d.kind==='sar'?range(d.electrical_power_w):true)
  }
  function payload(devices:Device[]) {
    const s=supply(devices)
    return {
      platform_w:s.platform_w,host_per_gpu_w:s.host_per_gpu_w,
      initial_soc:s.battery?s.initial_soc/100:0,reserve_soc:s.battery?s.reserve_soc/100:0,
      solar_efficiency:s.solar?s.solar_efficiency/100:cfg.solar_efficiency,
      pv_efficiency:s.solar?s.pv_efficiency/100:cfg.pv_efficiency,
      load_efficiency:s.load_efficiency/100,
      capacity_wh:s.battery?(s.capacity_wh===''?null:s.capacity_wh):0,
      area_m2:s.solar?(s.area_m2===''?null:s.area_m2):0,
      presets:Object.fromEntries(devices.filter(d=>choices.has(d)).map(d=>[d.id,choices.get(d)!.id])),
      terminals:Object.fromEntries(devices.filter(isTerminal).map(d=>[d.id,terminal(d)]))
    }
  }
  return {supply,terminal,isTerminal,clone,rating,estimate,valid,payload}
}
