import * as T from '/assets/three.module.js';
import {createGlobe,createSatelliteMeshes,createNodeMarkers,linkColors} from './globe-models.js';
import {createTopologyLinkLayers,updateTopologyLinkLayers} from './globe_links.js';
import {attachOrbitPlanes} from './globe_orbits.js';
import {pickGlobeNode} from './globe_picking.js';

const vector = ([x,y,z]) => new T.Vector3(x,z,-y);
const axesColors = [0xff8c72,0x73ddab,0x78b6ff,0xffce69];

export function createOrbitView(canvas,onSelect) {
    const {renderer,scene,camera,controls,sunlight}=createGlobe(canvas,draw);
    controls.enableDamping=false;
    const links=createTopologyLinkLayers({THREE:T,scene,colors:{communication_isl:linkColors.communication_isl}});
    const orbit=attachOrbitPlanes(T,scene,canvas,document.createElement('span'),{data:{}});
    // The lab supports at most two satellites. Reuse their GPU resources across runs.
    const {body,wings}=createSatelliteMeshes(scene,2);
    body.frustumCulled=wings.frustumCulled=false;
    const markers=createNodeMarkers(scene,[]);
    const anchors=Array.from({length:2},()=>{
        const arrows=axesColors.map((color,j)=>{
            const arrow=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),j===3?.75:.40,color,.08,.04);
            scene.add(arrow);return arrow;
        });
        const label=document.createElement('button');
        label.className='satellite-label';label.hidden=true;label.setAttribute('aria-haspopup','dialog');
        label.onclick=()=>onSelect(label.dataset.nodeId);
        canvas.parentElement.append(label);
        return {arrows,label};
    });
    let catalog=[],positions=new Map(),data=null,snapshot=null,selection=null;
    function draw(){
        const width=canvas.clientWidth,height=canvas.clientHeight;
        if(!width||!height)return;
        renderer.setSize(width,height,false);
        camera.aspect=width/height;camera.updateProjectionMatrix();camera.updateMatrixWorld();
        if(snapshot)orbit({orbitSnapshot:snapshot},true);
        for(const [i,node] of catalog.entries()){
            const {label}=anchors[i];
            const projected=positions.get(node.node_id).clone().project(camera);
            const x=(1+projected.x)*width/2,y=(1-projected.y)*height/2;
            label.hidden=x<0||x>width||y<0||y>height||!pickGlobeNode({
                THREE:T,camera,positions,nodes:[node],pointer:{x,y},width,height
            });
            label.style.left=(canvas.offsetLeft+x)+'px';label.style.top=(canvas.offsetTop+y)+'px';
            label.setAttribute('aria-pressed',String(node.node_id===selection));
        }
        renderer.render(scene,camera);
    }
    let down;
    canvas.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY};});
    canvas.addEventListener('pointerup',e=>{
        if(!down||Math.hypot(e.clientX-down.x,e.clientY-down.y)>5)return;
        const r=canvas.getBoundingClientRect();
        const id=pickGlobeNode({THREE:T,camera,positions,nodes:catalog,
            pointer:{x:e.clientX-r.left,y:e.clientY-r.top},width:r.width,height:r.height,radius:14});
        if(id)onSelect(id);
    });
    controls.addEventListener('change',draw);
    new ResizeObserver(draw).observe(canvas);
    return (result,t,chosen,selectedDevice,event)=>{
        const changed=data!==result;
        if(changed)orbit({},false);
        data=result;selection=chosen;snapshot=null;positions=new Map();
        catalog=(data?.platforms??[]).map(p=>({node_id:p.id,role:p.kind==='compute'?'compute':'communication',plane:0,shell_id:'lab'}));
        body.count=wings.count=catalog.length;
        for(const [i,{arrows,label}] of anchors.entries()){
            const node=catalog[i];
            if(!node){label.hidden=true;for(const arrow of arrows)arrow.visible=false;continue;}
            const id=node.node_id,frame=data.frames[t][id],p=vector(frame.position_itrs_km).divideScalar(1000);
            positions.set(id,p);Object.assign(node,frame);
            const axes=[0,1,2].map(j=>vector(frame.body_to_itrs.map(row=>row[j])));
            const basis=new T.Matrix4().makeBasis(...axes);
            const model=basis.clone().scale(new T.Vector3().setScalar(node.role==='compute'?2.1:1)).setPosition(p);
            body.setMatrixAt(i,model);wings.setMatrixAt(i,model);
            const devices=data.platforms[i].devices;
            const device=i===0?devices.find(d=>d.id===selectedDevice):devices.find(d=>d.kind==='laser');
            for(const [j,arrow] of arrows.entries()){
                arrow.visible=j<3||Boolean(device?.mount);
                if(!arrow.visible)continue;
                arrow.position.copy(p);
                if(j<3)arrow.setDirection(axes[j]);
                else{
                    const head=frame.laser_head;
                    const axis=head?.device_id===device.id?head.axis_body:device.mount.axis;
                    arrow.setDirection(new T.Vector3(...axis).transformDirection(basis));
                    arrow.position.add(new T.Vector3(...device.mount.position_m).applyMatrix4(basis).multiplyScalar(1e-6));
                }
            }
            if(label.dataset.nodeId!==id){
                label.textContent=id;label.dataset.nodeId=id;label.setAttribute('aria-label','查看卫星配置 · '+id);
            }
        }
        body.instanceMatrix.needsUpdate=wings.instanceMatrix.needsUpdate=true;
        for(const marker of markers){
            const points=catalog.filter(n=>n.role===marker.role).flatMap(n=>positions.get(n.node_id).toArray());
            marker.geometry.setAttribute('position',new T.Float32BufferAttribute(points,3));
            marker.geometry.computeBoundingSphere();
        }
        const [a,b]=data?.endpoints??[];
        const edges=b&&event?[{kind:'communication_isl',state:event.state,endpoint_a:a,endpoint_b:b}]:[];
        updateTopologyLinkLayers(T,links,{links:edges},positions);
        if(data){
            snapshot={time_s:t,nodes:catalog};
            if(changed){
                const direction=[...positions.values()].reduce((sum,p)=>sum.add(p.clone().normalize()),new T.Vector3());
                if(direction.lengthSq()<1e-8)direction.copy(positions.get(a));
                // An oblique view separates the orbital plane from its chord between neighbors.
                const node=catalog[0],r=node.position_itrs_km,[vx,vy,vz]=node.velocity_itrs_km_s;
                const normal=vector(r).cross(vector([vx-7.292115e-5*r[1],vy+7.292115e-5*r[0],vz])).normalize();
                direction.normalize().addScaledVector(normal,.65).normalize();
                controls.target.set(0,0,0);camera.position.copy(direction).multiplyScalar(19);
                // Studio lighting for inspection only. It is independent of spacecraft attitude.
                sunlight.position.copy(direction).addScaledVector(normal,.9).normalize().multiplyScalar(24);
                controls.update();
            }
        }
        draw();
    };
}
