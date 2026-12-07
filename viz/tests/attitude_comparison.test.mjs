import test from 'node:test';
import assert from 'node:assert/strict';
import {linkIntervals,linkStats,terminalAngles} from '../assets/attitude-comparison.js';

test('losses count departures from UP, excluding preview end and repeated failure reasons',()=>{
    const events=[
        {time_s:0,state:'SETTING_UP'}, {time_s:2,state:'UP'},
        {time_s:3.25,state:'DOWN',reason:'pointing_limit'},
        {time_s:3.5,state:'DOWN',reason:'outside_capture_cone'},
        {time_s:5.25,state:'SETTING_UP'}, {time_s:7.25,state:'UP'},
        {time_s:10,state:'DOWN',reason:'horizon_end'}
    ];
    assert.deepEqual(linkStats(linkIntervals(events,10)),{up:4,losses:1});
    assert.deepEqual(linkStats(linkIntervals(events.slice(0,2),120)),{up:118,losses:0});
    assert.deepEqual(linkStats(linkIntervals([],120)),{up:0,losses:0});
});

test('simultaneous updates do not create an outage with zero duration',()=>{
    const events=[{time_s:0,state:'UP'},{time_s:1,state:'DOWN'},{time_s:1,state:'UP'}];
    assert.deepEqual(linkIntervals(events,4),[{state:'UP',start:0,end:4}]);
});

test('alignment uses both aperture offsets, body axes and opposite lines of sight',()=>{
    const body_to_itrs=[[0,-1,0],[1,0,0],[0,0,1]];
    const frame={a:{position_itrs_km:[0,0,0],body_to_itrs},b:{position_itrs_km:[0,1,0],body_to_itrs}};
    const ends=[
        {id:'a',device:{mount:{axis:[1,0,0],position_m:[0,0,0]}}},
        {id:'b',device:{mount:{axis:[-1,0,0],position_m:[0,1000,0]}}}
    ];
    const angles=terminalAngles(frame,ends);
    assert(angles.every(angle=>Math.abs(angle-45)<1e-9));
});
