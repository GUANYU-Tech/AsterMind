import {phases} from './batch-tracks.js';
import {cameraFootprint,lonLat,orbitCircle,replayPose} from './photo-view-geometry.js';
export function globalMap(canvas,labels,data,missions){
    const ctx=canvas.getContext('2d'),texture=new Image(),actors=Object.entries(data.actors);
    const sites=new Map(data.stations.map(s=>[s.ingress_id,[s.lon_deg,s.lat_deg]]));
    const traces=actors.map(([id,a])=>({id,kind:a.platform.kind,frames:a.frames,cameras:a.platform.devices.filter(d=>d.kind==='camera')}));
    const targets=missions.filter(m=>m.request.target).map(m=>m.request.target);
    let t=0,routes=[],activities=[],chosen=null,inspected=null,hitPoints=[],options={};
    const caption=document.createElement('span');caption.className='world-key';labels.replaceChildren(caption);
    const background=document.createElement('canvas');let backingWidth=0,backingHeight=0;
    let center=[0,0],zoom=1;
    const xy=(ll,w,h)=>[w/2+(((ll[0]-center[0]+540)%360)-180)*w*zoom/360,h/2-(ll[1]-center[1])*h*zoom/180];
    function segment(c,a,b,w){
        let dx=b[0]-a[0];if(dx>w/2)dx-=w;if(dx< -w/2)dx+=w;
        for(const shift of [-w,0,w]){c.moveTo(a[0]+shift,a[1]);c.lineTo(a[0]+shift+dx,b[1]);}
    }
    function backdrop(w,h,dpr){
        background.width=Math.round(w*dpr);background.height=Math.round(h*dpr);
        const c=background.getContext('2d');c.scale(dpr,dpr);
        c.fillStyle='#10212f';c.fillRect(0,0,w,h);
        if(texture.complete&&texture.naturalWidth){c.drawImage(texture,0,0,w,h);c.fillStyle='#07132290';c.fillRect(0,0,w,h);}
        c.lineWidth=.6;c.strokeStyle='#e4e7ed40';c.beginPath();
        for(let i=1;i<12;i++){c.moveTo(w*i/12,0);c.lineTo(w*i/12,h);}
        for(let i=1;i<6;i++){c.moveTo(0,h*i/6);c.lineTo(w,h*i/6);}c.stroke();
        backingWidth=w;backingHeight=h;
    }
    function draw(){
        const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
        const dpr=Math.min(devicePixelRatio,2);
        if(backingWidth!==w||backingHeight!==h){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);backdrop(w,h,dpr);}
        const req=chosen?.request,cmd=chosen?.plan.command,focus=req?.target,origin=req?.uplink_station||req?.ground_station;
        const relevant=options.focused?new Set([origin,req?.ground_station,cmd?.satellite,cmd?.compute_satellite,
            options.inspected,...routes.flatMap(r=>r.nodes)]):null;
        const displayed=relevant?traces.filter(a=>relevant.has(a.id)):traces;
        const visibleSites=relevant?[...sites].filter(([id])=>relevant.has(id)):sites;
        const visibleTargets=relevant?(focus?[focus]:[]):targets;
        const poses=new Map(displayed.map(a=>[a.id,replayPose(a.frames,t)]));
        zoom=options.close&&poses.has(options.inspected)?24:1;
        center=zoom===1?[0,0]:lonLat(poses.get(options.inspected).position);
        const wrap=w*zoom,left=w/2-(center[0]+180)*wrap/360,top=h/2-(90-center[1])*h*zoom/180;
        ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#10212f';ctx.fillRect(0,0,w,h);
        for(const dx of [-wrap,0,wrap])ctx.drawImage(background,left+dx,top,wrap,h*zoom);
        const epoch=Math.floor(t);
        for(const a of displayed){
            if(a.epoch!==epoch){a.trail=orbitCircle(a.frames,epoch).map(lonLat);a.epoch=epoch;}
            ctx.strokeStyle=a.id===options.inspected?'#8fcced':a.kind==='compute'?'#876e51':'#435f76';ctx.lineWidth=.8;ctx.beginPath();
            for(let i=0;i<a.trail.length;i++)segment(ctx,xy(a.trail[i],w,h),xy(a.trail[(i+1)%a.trail.length],w,h),wrap);
            ctx.stroke();
        }
        let footprintAnchor=null;
        for(const a of displayed)if(options.coverage?.has(a.id))for(const camera of a.cameras){
            const ring=cameraFootprint(poses.get(a.id),camera).map(p=>xy(lonLat(p),w,h));
            if(!ring.length)continue;
            for(let i=1;i<ring.length;i++)ring[i][0]+=wrap*Math.round((ring[i-1][0]-ring[i][0])/wrap);
            if(a.id===options.inspected&&!footprintAnchor){
                const x=ring.reduce((sum,p)=>sum+p[0],0)/ring.length;
                const y=ring.reduce((sum,p)=>sum+p[1],0)/ring.length;
                footprintAnchor=[x+wrap*Math.round((w/2-x)/wrap),y];
            }
            for(const dx of [-wrap,0,wrap]){
                ctx.beginPath();ring.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo'](x+dx,y));ctx.closePath();
                ctx.fillStyle='#b696ff50';ctx.strokeStyle='#d1b7ff';ctx.lineWidth=1.6;ctx.fill();ctx.stroke();
            }
        }
        if(options.onFootprint){
            const [x,y]=footprintAnchor||[];
            if(x>=0&&x<=w&&y>=0&&y<=h)options.onFootprint(true,x,y);
            else options.onFootprint(Boolean(footprintAnchor));
        }
        ctx.fillStyle='#75ecc2';
        for(const [,ll] of visibleSites){const [x,y]=xy(ll,w,h);ctx.beginPath();ctx.moveTo(x,y-3.6);ctx.lineTo(x-3.3,y+2.9);ctx.lineTo(x+3.3,y+2.9);ctx.fill();}
        ctx.strokeStyle='#ffe679';ctx.lineWidth=1.2;
        for(const a of visibleTargets){const [x,y]=xy([a.lon_deg,a.lat_deg],w,h);ctx.beginPath();ctx.moveTo(x-2.2,y);ctx.lineTo(x+2.2,y);ctx.moveTo(x,y-2.2);ctx.lineTo(x,y+2.2);ctx.stroke();}
        const nodes=new Map(visibleSites);
        for(const a of displayed){const ll=lonLat(poses.get(a.id).position);nodes.set(a.id,ll);const [x,y]=xy(ll,w,h);
            ctx.fillStyle=a.kind==='compute'?'#ffad66':a.kind==='communication'?'#c59aff':'#9cdcff';ctx.strokeStyle='#04101b';ctx.lineWidth=1;
            const r=a.id===options.inspected?5.5:4;ctx.beginPath();
            if(a.kind==='compute')ctx.rect(x-r,y-r,2*r,2*r);
            else if(a.kind==='communication'){ctx.moveTo(x,y-r);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r,y);ctx.closePath();}
            else ctx.arc(x,y,r,0,2*Math.PI);
            ctx.fill();ctx.stroke();}
        for(const route of routes)for(let i=1;i<route.nodes.length;i++){
            const ll=nodes.get(route.nodes[i-1]),to=nodes.get(route.nodes[i]);if(!ll||!to)continue;
            const a=xy(ll,w,h),b=xy(to,w,h);ctx.strokeStyle=phases[route.kind][1];ctx.lineWidth=2.5;
            ctx.beginPath();segment(ctx,a,b,wrap);ctx.stroke();
            ctx.beginPath();ctx.arc(...a,5.5,0,2*Math.PI);ctx.stroke();
            let dx=b[0]-a[0];if(dx>wrap/2)dx-=wrap;if(dx< -wrap/2)dx+=wrap;
            const angle=Math.atan2(b[1]-a[1],dx);ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();
            ctx.moveTo(...b);for(const sign of [-1,1])ctx.lineTo(b[0]-6*Math.cos(angle+sign*.46),b[1]-6*Math.sin(angle+sign*.46));ctx.fill();
        }
        function ring(ll,color,r){if(!ll)return;const p=xy(ll,w,h);ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.beginPath();ctx.arc(...p,r,0,2*Math.PI);ctx.stroke();}
        ring(nodes.get(origin),'#fc72ba',7);
        for(const action of activities)ring(nodes.get(action.node),phases[action.kind][1],7);
        if(options.tracking)ring(nodes.get(options.inspected),'#f6ffff',8.5);
        if(focus)ring([focus.lon_deg,focus.lat_deg],'#ffe679',8);
        const active=routes.find(r=>r.kind==='uplink'&&r.ids.includes(req?.id));
        if(active){
            const ll=nodes.get(active.nodes.at(-1));
            if(ll){
                ring(ll,'#fff3fb',6);
                const name=id=>options.name?.(id)||id;
                const [x,y]=xy(ll,w,h),label=name(active.nodes[0])+' → '+name(active.nodes.at(-1));
                ctx.font='600 11px ui-monospace, monospace';const width=ctx.measureText(label).width+10;
                const left=Math.max(2,Math.min(w-width-2,x+7)),top=Math.max(2,Math.min(h-20,y-24));
                ctx.fillStyle='#361b30';ctx.fillRect(left,top,width,17);ctx.fillStyle='#ffc9e7';ctx.fillText(label,left+5,top+12);
            }
        }
        const selectable=options.pickStation?[...nodes]:[...nodes,...visibleTargets.map(a=>[a.name,[a.lon_deg,a.lat_deg]])];
        hitPoints=selectable.map(([id,ll])=>({id,ll,p:xy(ll,w,h)}));
        caption.textContent=inspected?inspected.id+' · '+inspected.ll[1].toFixed(2)+'°, '+inspected.ll[0].toFixed(2)+'°':'';
    }
    canvas.onclick=e=>{const r=canvas.getBoundingClientRect();let near=9;inspected=null;
        for(const p of hitPoints){const d=Math.hypot(e.clientX-r.left-p.p[0],e.clientY-r.top-p.p[1]);if(d<near){near=d;inspected=p;}}
        if(inspected&&sites.has(inspected.id))options.pickStation?.(inspected.id);
        else if(inspected&&data.actors[inspected.id])options.pick?.(inspected.id);
        draw();};
    texture.onload=()=>{backingWidth=0;draw();};texture.src='/assets/earth.jpg';
    const resize=new ResizeObserver(draw);resize.observe(canvas);
    return {paint(time,links,actions,mission,settings){t=time;routes=links;activities=actions;chosen=mission;options=settings;draw();},
        dispose(){resize.disconnect();texture.onload=null;canvas.onclick=null;}};
}
