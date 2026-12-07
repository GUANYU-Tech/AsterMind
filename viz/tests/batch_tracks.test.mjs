import {test} from 'node:test';
import assert from 'node:assert/strict';
import {makeTrack,phaseAt,activeRoutes,firstAction} from '../assets/batch-tracks.js';

const mission=(id,events,segments=[])=>({request:{id,submitted_s:0},observation:{events,offload_segments:segments}});
const event=(stage,time_s,extra={})=>({stage,time_s,...extra});
test('shared link counts both requests only during actual service; never spans a gap or includes rejected work',()=>{
    const path=['EO/terminal','CPU/terminal'];
    const events=[event('submitted',0),event('captured',2),event('offload',2,{path,attempt:1}),
        event('input_received',3.2),event('processing',3.2),event('processed',3.3),event('received',4)];
    const tracks=['A','B'].map(id=>makeTrack(mission(id,events,[
        {start_s:2,end_s:2.2,bytes:1,attempt:1},{start_s:2.8,end_s:3,bytes:1,attempt:1}])));
    const rejected=makeTrack(mission('C',[event('submitted',0),event('rejected',0)]));
    assert.equal(phaseAt(rejected,0),'rejected');
    assert.equal(phaseAt(tracks[0],2),'captured');
    assert.deepEqual(activeRoutes([...tracks,rejected],2.1),[{kind:'offload',nodes:['EO','CPU'],ids:['A','B']}]);
    assert.deepEqual(activeRoutes(tracks,2.2),[]);
    assert.equal(phaseAt(tracks[0],3.2),'processing');
    assert.equal(phaseAt(tracks[0],4),'received');
    assert.equal(firstAction(tracks,'offload').t,2.1);
});
