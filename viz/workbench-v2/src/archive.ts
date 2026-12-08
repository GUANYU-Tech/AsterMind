export interface EventRow {
  stage: string; time_s: number; path?: string[]; bytes?: number; device?: string; station?: string; reason?: string
  satellite?:string; destination?:string; operation?:string
  storage?:{device_id:string;used_blocks:number;total_blocks:number;free_blocks:number}
}
export interface Mission {
  request: {id: string; submitted_s:number; capture_s:number; processing:string; processing_demo?:{method:'compress'|'vlm'|'detect';duration_s?:number|null}; image_bytes?:number|null; ground_station:string; uplink_station?:string; target?:{name:string;lat_deg:number;lon_deg:number}}
  plan: {status:string; reason?:string; blocking_tasks?:string[]; command?:{satellite:string;camera:string;compute_satellite?:string;yaw_pitch_roll_deg?:number[];image_bytes?:number}}
  observation: {status:string;events:EventRow[];original?:{bytes:number;width_pixels?:number;height_pixels?:number;bands?:number;bits_per_sample?:number};product?:{model_id?:string;result_type?:string;bytes:number;processing_method?:'compress'|'vlm'|'detect';estimated_duration_s?:number;effective_gops?:number};uplink_segments?:{start_s:number;end_s:number;bytes:number;attempt:number}[]}
}
export interface Batch {
  id:string;epoch:string;duration_s:number;scenario:string;missions:Mission[];stations:unknown[];counts:Record<string,number>;planning_wall_s:number
  source_batch?:string; faults?:Outage[]; fault_events?:(Outage & {kind:'fault_injected'|'fault_restored';time_s:number})[]
}
export interface Outage {target_type:'node'|'link';target_id:string;start_s:number;end_s:number}
export interface Station {ingress_id:string;lat_deg:number;lon_deg:number;min_elevation_deg?:number}
export interface Scene {actors:Record<string,{platform:{kind:string;devices:{id:string;kind:string}[]};frames:unknown[]}>;stations:Station[]}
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
  return '/v2/replay?'+query
}
