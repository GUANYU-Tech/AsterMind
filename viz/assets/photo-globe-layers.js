import * as T from './three.core.js';
import {scenePoint} from './photo-view-geometry.js';

export function orbitLine(scene,color){
    const line=new T.LineLoop(new T.BufferGeometry(),new T.LineBasicMaterial({color,transparent:true,opacity:.62}));
    line.frustumCulled=false;scene.add(line);return line;
}
export function coverageLayer(scene){
    const line=orbitLine(scene,0xd2b6ff);
    const surface=new T.Mesh(new T.BufferGeometry(),new T.MeshBasicMaterial({
        color:0xb99aff,transparent:true,opacity:.38,depthWrite:false,side:T.DoubleSide}));
    const rays=new T.LineSegments(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xc9b3fb,transparent:true,opacity:.6}));
    scene.add(surface,rays);surface.frustumCulled=rays.frustumCulled=false;
    return (footprint,origin)=>{
        line.visible=surface.visible=rays.visible=footprint.length>=3;
        if(!line.visible)return null;
        const ring=footprint.map(p=>scenePoint(p).multiplyScalar(1.0001));
        const center=ring.reduce((sum,p)=>sum.add(p),new T.Vector3()).divideScalar(ring.length);
        const scale=Math.hypot(center.x/6.378137,center.y/6.356752314245,center.z/6.378137);
        center.multiplyScalar(1.0001/scale);
        // A clipped footprint can change vertex count between frames.
        function update(obj,vertices){
            const attr=obj.geometry.getAttribute('position');
            if(!attr||attr.count<vertices.length){
                obj.geometry.dispose();obj.geometry=new T.BufferGeometry().setFromPoints(vertices);
            }else{vertices.forEach((p,i)=>attr.setXYZ(i,p.x,p.y,p.z));attr.needsUpdate=true;}
            obj.geometry.setDrawRange(0,vertices.length);
        }
        update(line,ring);
        update(surface,ring.flatMap((p,i)=>[center,p,ring[(i+1)%ring.length]]));
        update(rays,[0,1,2,3].flatMap(i=>[origin,ring[Math.floor(i*ring.length/4)]]));
        return center;
    };
}
