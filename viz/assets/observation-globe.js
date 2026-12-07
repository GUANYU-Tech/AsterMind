import * as T from '/assets/three.module.js';
import {createGlobe,createSatelliteMeshes} from './globe-models.js';
import {pickGlobeNode} from './globe_picking.js';
import {cameraFootprint,orbitCircle,replayPose,scenePoint} from './photo-view-geometry.js';
import {coverageLayer,orbitLine} from './photo-globe-layers.js';

const vector=([x,y,z])=>new T.Vector3(x,z,-y);
const point=a=>vector(a).multiplyScalar(.001);
const frameMatrix=frame=>new T.Matrix4().makeBasis(...[0,1,2].map(i=>vector(frame.body.map(row=>row[i]))));
const quat=frame=>new T.Quaternion().setFromRotationMatrix(frameMatrix(frame));
const axes=new T.Vector3(6.378137,6.356752314,6.378137);
function groundHit(origin,direction){
    const p=origin.clone().divide(axes), d=direction.clone().divide(axes);
    const a=d.lengthSq(),b=d.dot(p),disc=b*b-a*(p.lengthSq()-1);
    if(disc<0)return null;
    const s=(-b-Math.sqrt(disc))/a;
    return s>0?origin.clone().addScaledVector(direction,s):null;
}

export function missionGlobe(canvas,labels,inspect){
    const {renderer,scene,camera,controls,sunlight}=createGlobe(canvas,draw);
    controls.enableDamping=false;controls.minDistance=.75;
    const {body,wings}=createSatelliteMeshes(scene,1);
    body.frustumCulled=wings.frustumCulled=false;
    const computeMeshes=createSatelliteMeshes(scene,1),computePosition=new T.Vector3();
    computeMeshes.body.material.color.setHex(0xff8840);
    for(const mesh of Object.values(computeMeshes)){mesh.visible=false;mesh.frustumCulled=false;}
    const dot=(color,radius)=>{
        const mesh=new T.Mesh(new T.SphereGeometry(radius,16,12),new T.MeshBasicMaterial({color}));
        scene.add(mesh);return mesh;
    };
    const target=dot(0xffca75,.016),station=dot(0x69f2da,.018),packet=dot(0x96ffef,.012);
    const uplinkSite=dot(0xfc72ba,.019);uplinkSite.visible=false;
    const line=(color,n,segments=false)=>{
        const geometry=new T.BufferGeometry();
        geometry.setAttribute('position',new T.BufferAttribute(new Float32Array(n*3),3));
        const obj=segments?new T.LineSegments(geometry,new T.LineBasicMaterial({color})):
            new T.Line(geometry,new T.LineBasicMaterial({color}));
        obj.frustumCulled=false;scene.add(obj);return obj;
    };
    const trail=orbitLine(scene,0x53738c),computeTrail=orbitLine(scene,0x987d66),aim=line(0xffe36a,2);
    const coverage=coverageLayer(scene);
    const nadir=line(0xffffff,2);
    nadir.material=new T.LineDashedMaterial({color:0xe5edf9,dashSize:.019,gapSize:.012});
    const forward=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),.12,0xb8c4ec,.034,.022);
    scene.add(forward);
    const shafts=[],flowColors={uplink:0xff38ae,offload:0xff912d,downlink:0x00e9ed};
    function drawRoute(points,color,t){
        while(shafts.length<points.length-1){
            const material=new T.MeshBasicMaterial();
            const shaft=new T.Mesh(new T.CylinderGeometry(.006,.006,1,8),material);
            const head=new T.Mesh(new T.ConeGeometry(.022,.055,12),material);
            shafts.push({shaft,head,material});scene.add(shaft,head);
        }
        for(const [i,{shaft,head,material}] of shafts.entries()){
            shaft.visible=head.visible=i+1<points.length;
            if(!shaft.visible)continue;
            const a=points[i],b=points[i+1],direction=b.clone().sub(a);
            shaft.position.copy(a).lerp(b,.5);shaft.scale.y=direction.length();
            shaft.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),direction.normalize());
            head.position.copy(a).lerp(b,.65);head.quaternion.copy(shaft.quaternion);material.color.setHex(color);
        }
        packet.visible=points.length>1;
        if(packet.visible){
            const progress=(t*1.2)%(points.length-1),leg=Math.floor(progress);
            packet.material.color.setHex(color);packet.position.copy(points[leg]).lerp(points[leg+1],progress-leg);
        }
    }
    let data=null, satellite=new T.Vector3(),cameraDevice=null,computeFrames=[],orbitSec=-1;
    function vertices(obj,pts){
        const attr=obj.geometry.attributes.position;
        pts.forEach((p,i)=>attr.setXYZ(i,p.x,p.y,p.z));attr.needsUpdate=true;
    }
    function draw(){
        const w=canvas.clientWidth,h=canvas.clientHeight;
        if(!w||!h)return;
        renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();camera.updateMatrixWorld();
        if(data)for(const [el,p] of [[labels.sat,satellite],[labels.target,target.position],[labels.station,station.position],[labels.compute,computePosition]]){
            const v=p.clone().project(camera);
            el.hidden=(el===labels.compute&&!data.compute_platform)||(el===labels.target&&!data.target_itrs_km)||v.z>1||Math.abs(v.x)>1||Math.abs(v.y)>1||
                (el!==labels.sat&&camera.position.clone().sub(p).dot(p)<0);
            const x=(v.x+1)*w/2,y=(1-v.y)*h/2;
            if((el===labels.sat||el===labels.compute)&&data.compute_platform){
                const other=(el===labels.sat?computePosition:satellite).clone().project(camera);
                const left=x+(v.x<other.x?-el.offsetWidth-8:8);
                el.style.transform='none';
                el.style.left=Math.max(2,Math.min(w-el.offsetWidth-2,left))+'px';
                el.style.top=(y+(el===labels.sat?9:-el.offsetHeight-9))+'px';
            }else{
                el.style.transform='';el.style.left=x+'px';el.style.top=y+'px';
            }
        }
        renderer.render(scene,camera);
    }
    function reset(){
        if(!data)return;
        const mid=Math.min(data.frames.length-2,Math.max(1,data.frames.findIndex(f=>f.time_s>=data.duration_s/2)));
        const nadir=point(data.frames[mid].position).normalize();
        const along=point(data.frames[mid+1].position).sub(point(data.frames[mid-1].position)).normalize();
        const side=new T.Vector3().crossVectors(nadir,along).normalize();
        controls.target.copy(nadir).multiplyScalar(6.48);
        camera.up.copy(new T.Vector3(0,1,0).addScaledVector(nadir,-nadir.y).normalize());
        camera.position.copy(controls.target).addScaledVector(nadir,1.76).addScaledVector(side,1.30).addScaledVector(along,-.44);
        sunlight.position.copy(nadir).multiplyScalar(30).addScaledVector(side,10);
        controls.update();draw();
    }
    controls.addEventListener('change',draw);
    let down;
    canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
    canvas.addEventListener('pointerup',e=>{
        if(!data||!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;
        const r=canvas.getBoundingClientRect(),id=data.platform.id;
        const hit=pickGlobeNode({THREE:T,camera,positions:new Map([[id,satellite]]),nodes:[{node_id:id}],
            pointer:{x:e.clientX-r.left,y:e.clientY-r.top},width:r.width,height:r.height,radius:15});
        if(hit)inspect();
    });
    new ResizeObserver(draw).observe(canvas);
    return {reset,load(d){
        data=d;cameraDevice=d.platform.devices.find(dev=>dev.id===d.task.camera);
        computeFrames=d.compute_platform?d.frames.map(f=>({...f.compute,time_s:f.time_s})):[];
        computeTrail.visible=Boolean(computeFrames.length);orbitSec=-1;
        target.visible=Boolean(d.target_itrs_km);
        if(target.visible)target.position.copy(point(d.target_itrs_km)).multiplyScalar(1.0003);
        station.position.copy(point(d.station_itrs_km)).multiplyScalar(1.0003);
        labels.station.textContent=d.station.ingress_id;
        labels.target.textContent=d.task.target?.name||'拍摄目标';
        uplinkSite.position.copy(point(d.uplink_itrs_km||d.station_itrs_km)).multiplyScalar(1.0003);
        uplinkSite.visible=Boolean(d.uplink_station && d.uplink_station.ingress_id!==d.station.ingress_id);
        labels.sat.textContent=d.platform.id;labels.compute.textContent=d.compute_platform?.id||'';
        for(const mesh of Object.values(computeMeshes))mesh.visible=Boolean(d.compute_platform);
        reset();
    },paint(t,stage,segment,leg,route,showCoverage){
        if(Math.floor(t)!==orbitSec){
            orbitSec=Math.floor(t);
            trail.geometry.setFromPoints(orbitCircle(data.frames,orbitSec).map(scenePoint));
            if(computeFrames.length)computeTrail.geometry.setFromPoints(orbitCircle(computeFrames,orbitSec).map(scenePoint));
        }
        const frames=data.frames,i=frames.findLastIndex((f,j)=>(f.time_s??j)<=t);
        const f=frames[i],next=frames[Math.min(i+1,frames.length-1)];
        const start=f.time_s??i,end=next.time_s??i+1,fraction=end>start?(t-start)/(end-start):0;
        satellite.copy(point(f.position)).lerp(point(next.position),fraction);
        const q=quat(f).slerp(quat(next),fraction),matrix=new T.Matrix4().compose(satellite,q,new T.Vector3(2.7,2.7,2.7));
        for(const mesh of [body,wings]){mesh.setMatrixAt(0,matrix);mesh.instanceMatrix.needsUpdate=true;}
        if(f.compute){
            computePosition.copy(point(f.compute.position)).lerp(point(next.compute.position),fraction);
            const cq=quat(f.compute).slerp(quat(next.compute),fraction);
            matrix.compose(computePosition,cq,new T.Vector3(2.2,2.2,2.2));
            for(const mesh of Object.values(computeMeshes)){mesh.setMatrixAt(0,matrix);mesh.instanceMatrix.needsUpdate=true;}
        }
        let axis=cameraDevice.mount.axis;
        const head=data.observation.camera_head_samples?.findLast(row=>row.time_s<=t);
        if(head)axis=head.axis_body;
        const origin=new T.Vector3(...cameraDevice.mount.position_m).multiplyScalar(1e-6).applyQuaternion(q).add(satellite);
        const a=new T.Vector3(...axis).normalize();
        const dir=a.clone().applyQuaternion(q),hit=groundHit(origin,dir);
        const imaging=stage==='exposing'||(stage==='captured'&&data.task.mode==='fixed_photo');
        const timed=data.task.mode==='fixed_photo';
        aim.visible=timed||!!hit&&(imaging||stage==='searching'||stage==='settling');
        if(aim.visible)vertices(aim,[origin,hit||origin.clone().addScaledVector(dir,.58)]);
        nadir.visible=forward.visible=timed;
        if(timed){
            const down=satellite.clone().normalize().negate();
            vertices(nadir,[satellite,groundHit(satellite,down)]);nadir.computeLineDistances();
            forward.position.copy(satellite);forward.setDirection(new T.Vector3(1,0,0).applyQuaternion(q));
        }
        coverage(showCoverage?cameraFootprint(replayPose(frames,t),cameraDevice,head):[],origin);
        const owners=[[data.platform.id,satellite],[data.station.ingress_id,station.position]];
        if(uplinkSite.visible)owners.push([data.uplink_station.ingress_id,uplinkSite.position]);
        if(data.compute_platform)owners.push([data.compute_platform.id,computePosition]);
        const path=(route||[]).map(node=>owners.find(([id])=>node===id||node.startsWith(id+'/'))?.[1])
            .filter((p,i,all)=>p&&p!==all[i-1]);
        if(segment&&!route)path.push(...(leg==='uplink'?[uplinkSite.position,satellite]:[satellite,station.position]));
        drawRoute(segment?path:[],flowColors[leg],t);
        draw();
    }};
}
