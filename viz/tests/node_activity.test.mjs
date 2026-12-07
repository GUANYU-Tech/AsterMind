import test from 'node:test'
import assert from 'node:assert/strict'
import {makeTrack} from '../assets/batch-tracks.js'
import {activityForNode} from '../workbench-v2/src/nodeActivity.ts'

test('node histories distinguish command arrival, remote processing, relays and separate ground endpoints',()=>{
  const mission={request:{id:'OBS-A',submitted_s:0,uplink_station:'GS-A',ground_station:'GS-B'},
    plan:{command:{satellite:'EO',compute_satellite:'CS'}},
    observation:{events:[
      {stage:'submitted',time_s:0,satellite:'EO',station:'GS-A'},
      {stage:'uplink_received',time_s:1,station:'GS-A'},
      {stage:'captured',time_s:3},{stage:'offload',time_s:3,attempt:1,path:['EO/terminal','relay/terminal','CS/terminal']},
      {stage:'input_received',time_s:4,satellite:'CS'},{stage:'processing',time_s:4,satellite:'CS'},
      {stage:'processed',time_s:5,satellite:'CS'},{stage:'received',time_s:8,satellite:'CS'}],
      offload_segments:[{start_s:3,end_s:3.1,bytes:12,attempt:1}]}}
  const track=makeTrack(mission)
  const forNode=id=>activityForNode([track],id)
  const stages=id=>forNode(id).events.map(i=>i.event.stage)
  assert.deepEqual(stages('EO'),['uplink_received','captured','offload'])
  assert.deepEqual(stages('CS'),['offload','input_received','processing','processed','received'])
  assert.deepEqual(stages('GS-A'),['submitted'])
  assert.deepEqual(stages('GS-B'),['received'])
  assert.deepEqual(stages('relay'),['offload'])
  assert.equal(forNode('relay').spans[0].end,3.1)
  assert.equal(forNode('CS').spans.at(-1).kind,'processing')
  assert.equal(forNode('other').missions.length,0)
})

test('rejected requests remain associated with their requested stations without satellite execution',()=>{
  const m={request:{id:'R',submitted_s:0,ground_station:'GS-B',uplink_station:'GS-A'},
    plan:{status:'rejected'},observation:{events:[{stage:'submitted',time_s:0},{stage:'rejected',time_s:0}]}}
  const tracks=[makeTrack(m)]
  assert.equal(activityForNode(tracks,'GS-A').missions.length,1)
  assert.deepEqual(activityForNode(tracks,'GS-B').events.map(i=>i.event.stage),['rejected'])
  assert.deepEqual(activityForNode(tracks,'EO'),{missions:[],events:[],spans:[]})
})
