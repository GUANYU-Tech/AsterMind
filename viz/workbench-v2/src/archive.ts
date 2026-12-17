export interface EventRow {
  stage: string; time_s: number; path?: string[]; bytes?: number; device?: string; station?: string; reason?: string
  satellite?:string; destination?:string; operation?:string; duration_s?:number
  storage?:{device_id:string;free_bytes?:number;used_blocks:number;total_blocks:number;free_blocks:number}
}
export interface VLMImageInput {model_image_px:number;image_tiles:number;vision_tokens:number;rgb_bands:number[]}
export interface Mission {
  request: {id: string; submitted_s:number; capture_s:number; latest_capture_s?:number|null; delivery_deadline_s?:number|null; processing:string; processing_demo?:{method:'compress'|'vlm'|'detect';duration_s?:number|null}; image_bytes?:number|null; ground_station:string; uplink_station?:string; target?:{name:string;lat_deg:number;lon_deg:number}}
  capture_series?:{id:string;index:number;count:number}
  plan: {status:string; reason?:string; blocking_tasks?:string[]; command?:{satellite:string;camera:string;capture_s?:number;compute_satellite?:string;yaw_pitch_roll_deg?:number[];image_bytes?:number}}
  observation: {status:string;events:EventRow[];original?:{bytes:number;metadata_bytes?:number;metadata?:{format:string;data_bytes:number;width_pixels:number;height_pixels:number;bands:number;bits_per_sample:number};width_pixels?:number;height_pixels?:number;bands?:number;bits_per_sample?:number};product?:{model_id?:string;hardware_id?:string;result_type?:string;bytes:number;processing_method?:'compress'|'vlm'|'detect';estimated_duration_s?:number;effective_gops?:number;phase_durations_s?:Record<string,number>;gpu_batch_id?:string;gpu_batch_size?:number;model_input?:VLMImageInput;fast_roofline?:{tensor_percent:number;hbm_percent:number}};uplink_segments?:{start_s:number;end_s:number;bytes:number;attempt:number}[]}
}
export interface PowerSummary {
  power_samples:[number,number][] // Step changes in total platform and device load, before distribution losses.
  average_power_w:number; peak_power_w:number; total_energy_wh:number
}
export interface SatelliteEnergy extends Partial<PowerSummary> {
  kind?:string
  capacity_wh:number; area_m2:number; normal:string; gpu_count:number; budget_w?:number
  samples:[number,number,number,number,number][] // time (s), battery, bus demand, generation, served (Wh)
  minimum_wh:number; unmet_wh:number; curtailed_wh:number; served_wh:number
  component_wh:Record<string,number>
}
export interface EnergyReport {
  fleet?:PowerSummary & {served_wh:number;unmet_wh:number}
  solar_step_s:number; satellites:Record<string,SatelliteEnergy>
  settings:{reserve_soc:number; initial_soc:number; solar_efficiency:number}
}
export interface Batch {
  energy?:EnergyReport
  id:string;epoch:string;duration_s:number;scenario:string;missions:Mission[];stations:unknown[];counts:Record<string,number>;planning_wall_s:number
  source_batch?:string; faults?:Outage[]; fault_events?:(Outage & {kind:'fault_injected'|'fault_restored';time_s:number})[]
  phase_wall_s?:Record<string,number>; total_wall_s?:number; pointing_rebuilds?:number
}
export interface Outage {target_type:'node'|'link';target_id:string;start_s:number;end_s:number}
export interface Station {ingress_id:string;lat_deg:number;lon_deg:number;min_elevation_deg?:number;terminal_count?:number}
export interface Scene {actors:Record<string,{platform:{kind:string;devices:{id:string;kind:string;capacity_bytes?:number;block_size_bytes?:number}[]};frames:unknown[]}>;stations:Station[]}
export interface Track {
  id:string;mission:Mission;service:{kind:string;start:number;end:number;path:string[]}[]
  intervals:{kind:string;start:number;end:number;path?:string[]}[]
}
export interface TracksModule {
  makeTrack:(m:Mission)=>Track
  phaseAt:(track:Track,time:number)=>string
  activeRoutes:(tracks:Track[],time:number)=>unknown[]
}
export interface Painter {
  paint:(time:number,routes:unknown[],activities:unknown[],m:Mission|undefined,settings:{inspected:string;close:boolean;focused?:boolean;coverage:Set<string>;pick:(id:string)=>void;pickStation?:(id:string)=>void;name?:(id:string)=>string;tracking?:boolean;onFootprint?:(hit:boolean,x?:number,y?:number)=>void})=>void
  dispose:()=>void
}
export const asset = (file:string) => import(/* @vite-ignore */ ('/assets/'+file))
export async function archive<T>(path:string):Promise<T> {
  const res=await fetch(path,{headers:{Accept:'application/json'}})
  if (!res.ok) throw Error(String(res.status))
  const value=await res.json()
  if (value.error || value.detail) throw Error(String(value.error || value.detail))
  return value as T
}
export async function getBatch(id:string|null) {
  const result=await archive<Batch>(id?'/photo-batch/result?'+new URLSearchParams({batch:id}):'/photo-batch/hundred?scenario=global')
  if (!result.id || !Array.isArray(result.missions)) throw Error('Archive unavailable')
  return result
}
export function replayUrl(id:string,task?:string,stage?:string) {
  const query=new URLSearchParams({batch:id})
  if(task) query.set('task',task)
  if(stage) query.set('stage',stage)
  return '/v1.1/replay?'+query
}
