import assert from 'node:assert/strict';
import test from 'node:test';
import {Quaternion,Scene,Vector3} from '../assets/three.core.js';
import {coverageLayer} from '../assets/photo-globe-layers.js';
import {cameraFootprint,orbitCircle} from '../assets/photo-view-geometry.js';

const radius=6928.137, camera={mount:{position_m:[0,0,-.6],axis:[0,0,-1]},half_fov_deg:4};
const pose={position:new Vector3(radius,0,0),rotation:new Quaternion().setFromAxisAngle(new Vector3(0,1,0),Math.PI/2)};
const onEarth=p=>Math.abs((p.x*p.x+p.y*p.y)/6378.137**2+p.z*p.z/6356.752314245**2-1)<1e-8;

test('the footprint label follows the rendered ground patch and clears with its geometry',()=>{
    const scene=new Scene(),show=coverageLayer(scene),origin=new Vector3(radius*.001,0,0);
    const nadir=show(cameraFootprint(pose,camera),origin);
    assert.ok(Math.abs(nadir.x-6.378137)<.001 && Math.abs(nadir.z)<1e-6);
    const tilted={...pose,rotation:pose.rotation.clone().multiply(new Quaternion().setFromAxisAngle(new Vector3(1,0,0),.2))};
    assert.ok(nadir.distanceTo(show(cameraFootprint(tilted,camera),origin))>.1);
    assert.equal(show([],origin),null);
    assert.ok(scene.children.every(layer=>!layer.visible));
});

test('displayed guide spans a revolution and stays in the orbital plane during a roll',()=>{
    const body=[[0,0,-1],[1,0,0],[0,-1,0]],rolled=[[0,-1,0],[1,0,0],[0,0,1]];
    const frames=[{time_s:0,position:[radius,0,0],body,body_to_orbit_xyzw:[0,0,0,1]},
        {time_s:1,position:[radius,0,0],body:rolled,body_to_orbit_xyzw:[Math.SQRT1_2,0,0,Math.SQRT1_2]}];
    for(const t of [0,1]){
        const circle=orbitCircle(frames,t);
        assert.ok(circle.every(p=>Math.abs(p.z)<1e-9&&Math.abs(p.length()-radius)<1e-9));
        assert.ok(circle[0].x>radius-1e-9&&circle[circle.length/2].x < -radius+1e-9);
    }
});

test('mounted camera footprint follows actual roll and half FOV on WGS84',()=>{
    const nadir=cameraFootprint(pose,camera);
    assert.ok(nadir.every(onEarth));assert.ok(nadir.length>=4);
    assert.ok(Math.abs(Math.max(...nadir.map(p=>p.y))-550*Math.tan(4*Math.PI/180))<.1);
    const tilted={...pose,rotation:pose.rotation.clone().multiply(new Quaternion().setFromAxisAngle(new Vector3(1,0,0),.2))};
    assert.ok(cameraFootprint(tilted,camera).every(p=>p.y>50&&onEarth(p)));
    assert.deepEqual(cameraFootprint(pose,{...camera,mount:{...camera.mount,axis:[0,0,1]}}),[]);
});

test('a camera straddling the horizon retains only its visible footprint',()=>{
    const tilted={...pose,rotation:pose.rotation.clone().multiply(new Quaternion().setFromAxisAngle(new Vector3(1,0,0),67*Math.PI/180))};
    const ring=cameraFootprint(tilted,camera);
    assert.ok(ring.length>3&&ring.every(onEarth));
    assert.ok(ring.every(p=>p.x*radius/6378.137**2>=1-2e-6));
});
