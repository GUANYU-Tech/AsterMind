import * as T from '/assets/three.module.js';
import {createGlobe,createSatelliteMeshes} from './globe-models.js';
import {phases} from './batch-tracks.js';
import {cameraFootprint,orbitCircle,replayPose,scenePoint,sceneRotation} from './photo-view-geometry.js';
import {coverageLayer,orbitLine} from './photo-globe-layers.js';

const vector=([x,y,z])=>new T.Vector3(x,z,-y);
const point=p=>vector(p).multiplyScalar(.001);

export function batchOrbit(canvas,labels,data){
    const actors=Object.entries(data.actors).map(([id,a])=>({id,kind:a.platform.kind,devices:a.platform.devices,
        frames:a.frames}));
    const station=point(data.station_itrs_km),global=data.stations?.length>1;
    const sites=new Map((data.stations||[]).map(s=>[s.ingress_id,point(s.position)]));
    sites.set(data.station,station);const nodes=new Map(sites);
    const pins=new Map();labels.replaceChildren();
    for(const {id,kind} of [...actors,...Array.from(sites.keys(),id=>({id,kind:'ground'}))]){
        const pin=document.createElement('span');pin.textContent=id;pin.dataset.kind=kind;
        pin.hidden=true;labels.append(pin);pins.set(id,pin);
    }
    const world=createGlobe(canvas,()=>draw());
    const {renderer,scene,camera,controls,sunlight}=world;
    controls.enableDamping=false;controls.minDistance=.6;
    const objects=[],arrows=[],scale=new T.Vector3();
    let options={},lastOrbit=-1,nearId='',hover='',followed='',footprintCenter=null;
    const shownPins=new Set();
    for(const actor of actors){
        const meshes=createSatelliteMeshes(scene,1);
        meshes.body.material.emissive.setHex(0x654e2e);meshes.body.material.emissiveIntensity=.6;
        meshes.wings.material.emissive.setHex(0x254e78);meshes.wings.material.emissiveIntensity=.55;
        for(const m of Object.values(meshes))m.frustumCulled=false;
        if(actor.kind==='compute')meshes.body.material.color.setHex(0xff8e49);
        if(actor.kind==='communication')meshes.body.material.color.setHex(0xc59aff);
        const ring=new T.Mesh(new T.RingGeometry(.028,.035,24),new T.MeshBasicMaterial({side:T.DoubleSide}));
        const ray=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),
            new T.LineBasicMaterial({color:phases.captured[1]}));
        ring.visible=ray.visible=false;ray.frustumCulled=false;scene.add(ring,ray);
        const trail=orbitLine(scene,actor.kind==='compute'?0x967e64:0x617f98);
        const cameras=actor.devices.filter(d=>d.kind==='camera').map(device=>({device,show:coverageLayer(scene)}));
        objects.push({meshes,ring,ray,trail,cameras});
    }
    const marks=new T.Points(new T.BufferGeometry().setFromPoints([...sites.values()].map(p=>p.clone().multiplyScalar(1.0005))),
        new T.PointsMaterial({color:0x5ef3c1,size:global?3:5,sizeAttenuation:false}));scene.add(marks);
    const target=new T.Mesh(new T.RingGeometry(.022,.032,22),new T.MeshBasicMaterial({color:0xffdf65,side:T.DoubleSide}));
    target.visible=false;scene.add(target);let focused='';
    const nadir=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),
        new T.LineDashedMaterial({color:0xedf4fa,dashSize:.018,gapSize:.012}));
    nadir.frustumCulled=false;scene.add(nadir);
    const up=station.clone().normalize(),middle=actors[0].frames,mid=Math.floor(middle.length/2);
    const along=point(middle[Math.min(mid+1,middle.length-1)].position).sub(point(middle[Math.max(0,mid-1)].position)).normalize();
    const side=new T.Vector3().crossVectors(up,along).normalize();
    controls.target.copy(station).addScaledVector(up,.28);
    camera.position.copy(controls.target).addScaledVector(up,1.85).addScaledVector(side,1.05);
    camera.up.copy(up).addScaledVector(side,-.7).normalize();sunlight.position.copy(up).multiplyScalar(25);
    if(global){controls.target.set(0,0,0);controls.minDistance=7;camera.up.set(0,1,0);camera.position.set(10,10,15);}
    controls.update();
    function draw(){
        const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
        if(w!==canvas._w || h!==canvas._h){
            canvas._w=w;canvas._h=h;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
        }
        camera.updateMatrixWorld();
        if(options.onFootprint){
            const p=footprintCenter;
            const visible=p&&p.dot(camera.position.clone().sub(p))>0;
            const screen=visible?p.clone().project(camera):null;
            if(screen&&screen.z>=-1&&screen.z<=1&&Math.abs(screen.x)<=1&&Math.abs(screen.y)<=1)
                options.onFootprint(true,(screen.x+1)*w/2,(1-screen.y)*h/2);
            else options.onFootprint(Boolean(p));
        }
        const placed=[];
        for(const id of shownPins)pins.get(id).hidden=true;
        shownPins.clear();
        for(const id of new Set([options.inspected,hover])){
            const pin=pins.get(id),p=nodes.get(id);if(!pin||!p)continue;
            const v=p.clone().project(camera);
            const x=(v.x+1)*w/2,y=(1-v.y)*h/2;
            pin.hidden=v.z>1||v.z< -1||x<0||x>w||y<0||y>h||p.dot(camera.position.clone().sub(p))<0;
            if(pin.hidden)continue;
            shownPins.add(id);pin.textContent=options.name?.(id)||id;
            const left=Math.max(1,Math.min(w-pin.offsetWidth-1,x+7));
            let top=Math.min(h-18,Math.max(1,y-20));
            for(const other of placed.sort((a,b)=>a.top-b.top)){
                if(left<other.right && left+pin.offsetWidth>other.left && Math.abs(top-other.top)<19)top=other.top+19;
            }
            placed.push({left,right:left+pin.offsetWidth,top});
            pin.style.transform='translate('+left+'px,'+top+'px)';
        }
        for(const {ring} of objects)ring.quaternion.copy(camera.quaternion);
        renderer.render(scene,camera);
    }
    controls.addEventListener('change',draw);
    function picked(event){
        const rect=canvas.getBoundingClientRect();let best=12,match='';
        for(const [id,p] of nodes){
            if(sites.has(id)&&!options.pickStation)continue;
            if(p.dot(camera.position.clone().sub(p))<0)continue;
            const v=p.clone().project(camera);
            if(v.z < -1 || v.z > 1)continue;
            const d=Math.hypot(event.clientX-rect.left-(v.x+1)*rect.width/2,event.clientY-rect.top-(1-v.y)*rect.height/2);
            if(d<best){best=d;match=id;}
        }
        return match;
    }
    canvas.onpointermove=e=>{if(e.buttons)return;const id=picked(e);if(id!==hover){hover=id;draw();}};
    canvas.onpointerleave=()=>{hover='';draw();};
    canvas.onclick=e=>{const id=picked(e);if(sites.has(id))options.pickStation?.(id);else if(id)options.pick?.(id);};
    const resize=new ResizeObserver(draw);resize.observe(canvas);
    return {paint(t,routes,activities,mission,settings){
        options=settings;
        if(mission&&focused!==mission.request.id){
            focused=mission.request.id;
            const origin=mission.request.uplink_station||mission.request.ground_station;
            const look=sites.get(origin);
            if(global&&look&&!options.close&&!options.tracking){camera.position.copy(look).normalize().multiplyScalar(20);sunlight.position.copy(camera.position);controls.update();}
            const site=mission.request.target;
            target.visible=Boolean(site);
            if(site){
                const lat=site.lat_deg*Math.PI/180,lon=site.lon_deg*Math.PI/180,n=6.378137/Math.sqrt(1-.00669438*Math.sin(lat)**2);
                target.position.copy(vector([n*Math.cos(lat)*Math.cos(lon),n*Math.cos(lat)*Math.sin(lon),n*(1-.00669438)*Math.sin(lat)])).multiplyScalar(1.001);
                target.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),target.position.clone().normalize());
            }
        }
        if(!mission){target.visible=false;focused='';}
        const poses=actors.map(actor=>replayPose(actor.frames,t));
        const index=actors.findIndex(a=>a.id===options.inspected);
        if(options.close&&index>=0){
            const position=scenePoint(poses[index].position);
            if(nearId!==options.inspected){
                const radial=position.clone().normalize(),side=new T.Vector3().crossVectors(radial,camera.up).normalize();
                controls.minDistance=.22;camera.position.copy(position).addScaledVector(radial,.95).addScaledVector(side,1.2);
            }else camera.position.add(position.clone().sub(controls.target));
            nearId=options.inspected;controls.target.copy(position);controls.update();
        }else if(nearId){
            const radial=controls.target.clone().normalize();
            nearId='';controls.target.set(0,0,0);controls.minDistance=7;camera.position.copy(radial).multiplyScalar(20);controls.update();
        }
        const focusId=options.tracking?options.inspected:'';
        if(global&&focusId&&focusId!==followed&&!options.close){
            const p=index>=0?scenePoint(poses[index].position):sites.get(focusId);
            if(p){
                const look=p.clone().normalize();
                if(index>=0&&options.coverage.has(focusId)){
                    // Give the exaggerated spacecraft icon and its footprint separate screen positions.
                    const axis=Math.abs(look.y)<.95?new T.Vector3(0,1,0):new T.Vector3(1,0,0);
                    const tangent=new T.Vector3().crossVectors(look,axis).normalize();
                    look.addScaledVector(tangent,.65).normalize();
                }
                controls.target.set(0,0,0);camera.position.copy(look).multiplyScalar(20);sunlight.position.copy(camera.position);controls.update();
            }
        }
        followed=focusId;
        nadir.visible=options.close&&index>=0&&options.coverage.has(options.inspected);
        if(nadir.visible){
            const p=scenePoint(poses[index].position),norm=Math.hypot(p.x/6.378137,p.y/6.356752314245,p.z/6.378137);
            nadir.geometry.setFromPoints([p,p.clone().divideScalar(norm)]);nadir.computeLineDistances();
        }
        footprintCenter=null;
        actors.forEach((actor,i)=>{
            const pose=poses[i],p=scenePoint(pose.position),q=sceneRotation.clone().multiply(pose.rotation);
            nodes.set(actor.id,p);
            const {meshes,ring,ray,trail,cameras}=objects[i];
            if(lastOrbit!==Math.floor(t))trail.geometry.setFromPoints(orbitCircle(actor.frames,Math.floor(t)).map(scenePoint));
            const chosen=options.inspected===actor.id;
            const width=chosen?(options.close?57:19):11;
            const worldPerPixel=2*camera.position.distanceTo(p)*Math.tan(camera.fov*Math.PI/360)/Math.max(1,canvas.clientHeight);
            const matrix=new T.Matrix4().compose(p,q,scale.setScalar(Math.max(1.5,Math.min(12,width*worldPerPixel/.12))));
            for(const m of Object.values(meshes)){m.setMatrixAt(0,matrix);m.instanceMatrix.needsUpdate=true;}
            const work=activities.find(a=>a.node===actor.id);ring.visible=Boolean(work);ray.visible=false;
            for(const {device,show} of cameras){
                const enabled=options.coverage.has(actor.id);
                const origin=enabled?scenePoint(new T.Vector3(...device.mount.position_m).multiplyScalar(.001).applyQuaternion(pose.rotation).add(pose.position)):p;
                const center=show(enabled?cameraFootprint(pose,device):[],origin);
                if(chosen&&center&&!footprintCenter)footprintCenter=center;
            }
            if(work){
                ring.position.copy(p);ring.material.color.set(phases[work.kind][1]);
                const cameraDevice=work.kind==='captured'&&actor.devices.find(d=>d.id===work.camera);
                if(cameraDevice){
                    const dir=new T.Vector3(...cameraDevice.mount.axis).normalize().applyQuaternion(q);
                    const axes=new T.Vector3(6.378137,6.356752314,6.378137),o=p.clone().divide(axes),d=dir.clone().divide(axes);
                    const b=o.dot(d),disc=b*b-d.lengthSq()*(o.lengthSq()-1);
                    const distance=disc>=0?(-b-Math.sqrt(disc))/d.lengthSq():-1;
                    if(distance>0){ray.visible=true;ray.geometry.setFromPoints([p,p.clone().addScaledVector(dir,distance)]);}
                }
            }
        });
        lastOrbit=Math.floor(t);
        let used=0;
        for(const route of routes)for(let i=1;i<route.nodes.length;i++){
            const a=nodes.get(route.nodes[i-1]),b=nodes.get(route.nodes[i]);if(!a||!b)continue;
            const dir=b.clone().sub(a),len=dir.length();if(!len)continue;
            if(!arrows[used]){
                const arrow=new T.ArrowHelper();arrows.push(arrow);scene.add(arrow);
            }
            const arrow=arrows[used++];arrow.visible=true;arrow.position.copy(a);arrow.setDirection(dir.normalize());
            arrow.setLength(len,Math.min(.046,len*.28),Math.min(.025,len*.13));arrow.setColor(phases[route.kind][1]);
        }
        for(const arrow of arrows.slice(used))arrow.visible=false;
        draw();
    },dispose(){
        resize.disconnect();controls.dispose();renderer.dispose();
        scene.traverse(o=>{o.geometry?.dispose();o.material?.map?.dispose();o.material?.dispose();});
    }};
}
