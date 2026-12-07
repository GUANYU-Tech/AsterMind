import type { EventRow, Mission, Track } from './archive'

export function pathNodes(path?:string[]) {
  return (path ?? []).map(node=>node.split('/terminal')[0]).filter((id,i,all)=>i===0 || id!==all[i-1])
}

// A submitted request names a station even if no command ever leaves the ground.
// Satellite ownership comes from the assigned platform, transfer path or execution event.
function belongsTo(e:EventRow, m:Mission, node:string) {
  const cmd=m.plan.command, origin=m.request.uplink_station || m.request.ground_station
  if(e.path?.length) return pathNodes(e.path).includes(node)
  switch(e.stage){
    case 'submitted': case 'awaiting_uplink': return node===origin
    case 'rejected': return node===origin || node===m.request.ground_station
    case 'uplink_received': case 'slewing': case 'settling': case 'captured':
    case 'returning': case 'nadir': return node===cmd?.satellite
    case 'received': return node===m.request.ground_station || node===e.satellite
    default: return node===e.satellite || node===e.station
  }
}

export function activityForNode(tracks:Track[], node:string) {
  const missions:Mission[]=[], events:{mission:Mission;event:EventRow}[]=[]
  const spans:{id:string;kind:string;start:number;end:number}[]=[]
  if(!node)return {missions,events,spans}
  for(const track of tracks){
    const m=track.mission,req=m.request,cmd=m.plan.command
    const local=m.observation.events.filter(e=>belongsTo(e,m,node))
    const assigned=[req.uplink_station||req.ground_station,req.ground_station,cmd?.satellite,cmd?.compute_satellite].includes(node)
    if(!assigned && !local.length)continue
    missions.push(m)
    for(const event of local)events.push({mission:m,event})
    for(const s of track.intervals){
      const executor=s.kind==='processing'?(cmd?.compute_satellite||cmd?.satellite):cmd?.satellite
      if(s.path?pathNodes(s.path).includes(node):executor===node)spans.push({id:track.id,kind:s.kind,start:s.start,end:s.end})
    }
  }
  events.sort((a,b)=>a.event.time_s-b.event.time_s)
  return {missions,events,spans}
}
export type NodeActivity=ReturnType<typeof activityForNode>
