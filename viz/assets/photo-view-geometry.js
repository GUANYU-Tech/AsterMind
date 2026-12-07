import {Euler,Matrix4,Quaternion,Vector3} from './three.core.js';
import {motionNormal} from './orbit_planes.js';

// Replay geometry uses ITRS kilometres. Mesh magnification belongs only to the renderer.
const radii=new Vector3(6378.137,6378.137,6356.752314245);
const xAxis=new Vector3(1,0,0), yAxis=new Vector3(0,1,0);
const vec=a=>new Vector3(...a);
export const scenePoint=p=>new Vector3(p.x,p.z,-p.y).multiplyScalar(.001);
export const sceneRotation=new Quaternion().setFromAxisAngle(xAxis,-Math.PI/2);
const timeAt=(rows,i)=>rows[i].time_s??i;
function bracket(rows,t){
    let lo=0,hi=rows.length-1;
    while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(timeAt(rows,mid)<=t)lo=mid;else hi=mid-1;}
    const next=Math.min(lo+1,rows.length-1),dt=timeAt(rows,next)-timeAt(rows,lo);
    return [lo,next,dt>0?Math.min(1,Math.max(0,(t-timeAt(rows,lo))/dt)):0];
}
function bodyQuaternion(frame){
    const m=frame.body;
    return new Quaternion().setFromRotationMatrix(new Matrix4().set(
        ...m[0],0,...m[1],0,...m[2],0,0,0,0,1));
}
export function replayPose(rows,t){
    const [i,j,f]=bracket(rows,t),a=rows[i],b=rows[j];
    const relative=a.body_to_orbit_xyzw&&b.body_to_orbit_xyzw?
        new Quaternion(...a.body_to_orbit_xyzw).slerp(new Quaternion(...b.body_to_orbit_xyzw),f):null;
    return {position:vec(a.position).lerp(vec(b.position),f),rotation:bodyQuaternion(a).slerp(bodyQuaternion(b),f),relative};
}
export function rollPitch(pose){
    if(!pose.relative)return '';
    const angles=new Euler().setFromQuaternion(pose.relative,'ZYX');
    return '滚转 '+(angles.x*180/Math.PI).toFixed(2)+'° · 俯仰 '+(angles.y*180/Math.PI).toFixed(2)+'°';
}
export function orbitCircle(rows,t){
    const pose=replayPose(rows,t),p=pose.position,r=p.length(),u=p.clone().normalize();
    let normal;
    if(pose.relative){
        // The platform model defines orbit Y as the transverse plane normal.
        normal=yAxis.clone().applyQuaternion(pose.relative.invert()).applyQuaternion(pose.rotation);
    }else{
        const i=bracket(rows,t)[0],j=i+1<rows.length?i+1:i-1;
        if(j<0)return [];
        const n=motionNormal({position_itrs_km:rows[i].position},{position_itrs_km:rows[j].position},timeAt(rows,j)-timeAt(rows,i));
        if(!n||Math.hypot(...n)<1e-7)return [];
        normal=vec(n);
    }
    const v=normal.cross(u).normalize();
    return Array.from({length:180},(_,i)=>{
        const a=i*2*Math.PI/180;
        return u.clone().multiplyScalar(r*Math.cos(a)).addScaledVector(v,r*Math.sin(a));
    });
}
export function lonLat(p){
    const e2=1-(radii.z/radii.x)**2,xy=Math.hypot(p.x,p.y);
    let lat=Math.atan2(p.z,xy*(1-e2));
    for(let i=0;i<4;i++){const s=Math.sin(lat);lat=Math.atan2(p.z+e2*radii.x*s/Math.sqrt(1-e2*s*s),xy);}
    return [Math.atan2(p.y,p.x)*180/Math.PI,lat*180/Math.PI];
}
function intersect(origin,ray){
    const o=origin.clone().divide(radii),d=ray.clone().divide(radii);
    const b=o.dot(d),disc=b*b-d.lengthSq()*(o.lengthSq()-1);
    if(b>=0||disc<0)return null;
    return origin.clone().addScaledVector(ray,(-b-Math.sqrt(disc))/d.lengthSq());
}
// Rectangular detector from observation.detector_axes, clipped to the visible WGS84 limb.
export function cameraFootprint(pose,camera,head){
    const origin=vec(camera.mount.position_m).multiplyScalar(.001).applyQuaternion(pose.rotation).add(pose.position);
    const a=vec(head?.axis_body??camera.mount.axis).normalize();
    const reference=Math.abs(a.x)<.95?xAxis:yAxis;
    const right=head?.right_body?vec(head.right_body):reference.clone().addScaledVector(a,-reference.dot(a)).normalize();
    const up=a.clone().cross(right).applyQuaternion(pose.rotation);
    a.applyQuaternion(pose.rotation);right.applyQuaternion(pose.rotation);
    const k=Math.tan(camera.half_fov_deg*Math.PI/180),points=[];
    const ray=(x,y)=>a.clone().addScaledVector(right,k*x).addScaledVector(up,k*y);
    const corners=[[-1,-1],[1,-1],[1,1],[-1,1]];
    const clipped=corners.some(([x,y])=>!intersect(origin,ray(x,y)));
    for(let i=0;i<4;i++){
        const [x,y]=corners[i],[ex,ey]=corners[(i+1)%4];
        const at=f=>{const u=x+(ex-x)*f,v=y+(ey-y)*f;return {u,v,p:intersect(origin,ray(u,v))};};
        let prev=at(0);
        for(let j=1;j<=8;j++){
            const next=at(j/8);
            if(prev.p)points.push(prev);
            if(Boolean(next.p)!==Boolean(prev.p)){
                let lo=(j-1)/8,hi=j/8;
                for(let n=0;n<25;n++){const mid=(lo+hi)/2;if(Boolean(at(mid).p)===Boolean(prev.p))lo=mid;else hi=mid;}
                points.push(at(prev.p?lo:hi));
            }
            prev=next;
        }
    }
    if(clipped){
        // Scaling the ellipsoid to a unit sphere makes its apparent limb a circle.
        const o=origin.clone().divide(radii),len=o.length(),axis=o.normalize(),center=axis.clone().multiplyScalar(1/len);
        const u=axis.clone().cross(Math.abs(axis.x)<.9?xAxis:yAxis).normalize(),v=axis.clone().cross(u);
        const radius=Math.sqrt(1-1/(len*len));
        for(let i=0;i<180;i++){
            const phi=i*Math.PI/90,p=center.clone().addScaledVector(u,radius*Math.cos(phi)).addScaledVector(v,radius*Math.sin(phi)).multiply(radii);
            const d=p.clone().sub(origin),depth=d.dot(a),x=d.dot(right)/(depth*k),y=d.dot(up)/(depth*k);
            if(depth>0&&Math.abs(x)<=1&&Math.abs(y)<=1)points.push({u:x,v:y,p});
        }
    }
    if(points.length<3)return [];
    const cx=points.reduce((s,h)=>s+h.u,0)/points.length,cy=points.reduce((s,h)=>s+h.v,0)/points.length;
    points.sort((l,r)=>Math.atan2(l.v-cy,l.u-cx)-Math.atan2(r.v-cy,r.u-cx));
    const start=points.reduce((best,h,i)=>h.u+h.v<points[best].u+points[best].v?i:best,0);
    return points.slice(start).concat(points.slice(0,start)).map(s=>s.p);
}
