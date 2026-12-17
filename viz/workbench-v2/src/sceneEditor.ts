import {tr} from './locale'
import type {Station} from './archive'

export type Role='remote_sensing'|'compute'|'communication'
export interface FastRoofline {tensor_percent:number;hbm_percent:number}
export interface Device {id:string;kind:string;electrical_power_w?:number|null;idle_power_w?:number|null;capture_extra_w?:number;capture_duration_s?:number;heat_w?:number|null;capacity_bytes?:number;block_size_bytes?:number;eviction_policy?:'lru';effective_gops?:number;hardware_id?:string|null;fast_roofline?:FastRoofline|null;qwen_max_batch_size?:number;qwen_batch_wait_s?:number;[key:string]:unknown}
export interface Shell {
  kind:Role; planes:number; satellites_per_plane:number; altitude_km:number; inclination_deg:number
  walker_phase:number; raan0_deg:number; u0_deg:number; devices:Device[]; overrides:Record<string,Device[]>
}
export interface Definition {direct_with_backbone:boolean;duration_s:number;step_s:number;dynamic_islsim_pointing_loss:boolean;shells:Shell[];stations:Station[];
  link_rates:{ground_uplink_gbps:number;ground_downlink_gbps:number;optical_terminal_gbps:number}}
export interface EditorData extends Definition {energy_defaults:import('./energy').EnergyDefaults;station_catalog:Station[];china_station_catalog:Station[];device_catalog:Record<string,Device>}
const families:Record<Role,[string,string,string]>={
  remote_sensing:['EO','遥感','Imaging'],compute:['CPU','计算','Compute'],communication:['COM','通信','Relay']
}
export function family(kind:Role){const [,zh,en]=families[kind];return tr(zh,en)}
export const deviceName=(kind:string)=>{
  const names:Record<string,[string,string]>={camera:['光学相机','Optical camera'],gpu:['GPU','GPU'],cpu:['CPU','CPU'],
    laser:['星间激光终端','Laser terminal'],rf:['星地射频终端','RF terminal'],storage:['星上存储','Storage'],
    sar:['合成孔径雷达','SAR imager'],switch:['交换机','Network switch']}
  return names[kind]?tr(...names[kind]):kind
}
export function members(s:Shell){
  const ids:string[]=[]
  if(!Number.isInteger(s.planes)||!Number.isInteger(s.satellites_per_plane)||s.planes<1||s.satellites_per_plane<1
      ||s.planes*s.satellites_per_plane>339999)return ids
  for(let p=1;p<=s.planes;p++)for(let n=1;n<=s.satellites_per_plane;n++)
    ids.push([families[s.kind][0],String(p).padStart(2,'0'),String(n).padStart(2,'0')].join('-'))
  return ids
}
export function copy<T>(v:T):T{return JSON.parse(JSON.stringify(v)) as T}
export async function post<T>(url:string,body:unknown):Promise<T>{
  const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const result=await response.json()
  if(!response.ok||result.error)throw Error(result.error||response.statusText)
  return result as T
}
