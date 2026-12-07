import {makeTrack,phaseAt,activeRoutes,firstAction,phases} from './batch-tracks.js';
import {replayPose,rollPitch} from './photo-view-geometry.js';
const $=id=>document.getElementById(id);

export function batchVisual(batch,choose,seek){
    const tracks=batch.missions.map(makeTrack),cells=[],counts=new Map();
    const grid=$('stateGrid'),plot=$('waterfall'),left=46,right=12,top=24;
    let time=0,selected='',orbit=null,closed=false,lastRoute='',lastActive='',graphWidth=0;
    let actors=null,taskSatellite='',inspected='',close=false;
    const coverage=new Set(),satellite=$('inspectSat'),footprint=$('showCoverage'),near=$('closeOrbit');
    $('orbitTools').hidden=true;
    function pick(id){
        if(!actors?.[id])return;
        inspected=id;satellite.value=id;paint(time,selected);
    }
    satellite.onchange=()=>pick(satellite.value);
    footprint.onchange=()=>{if(footprint.checked)coverage.add(inspected);else coverage.delete(inspected);paint(time,selected);};
    near.onclick=()=>{close=!close;near.textContent=close?'返回全景':'近看卫星';near.setAttribute('aria-pressed',String(close));paint(time,selected);};
    near.textContent='近看卫星';near.setAttribute('aria-pressed','false');
    grid.replaceChildren();$('phaseLegend').replaceChildren();$('jumpActions').replaceChildren();
    $('orbitLabels').replaceChildren();$('orbitCount').textContent='轨迹加载中';
    // Each replay owns its WebGL canvas and context.
    function newCanvas(){const old=$('orbitCanvas'),canvas=old.cloneNode(false);old.replaceWith(canvas);return canvas;}
    for(const track of tracks){
        const b=document.createElement('button');b.type='button';b.textContent=track.id.replace(/^OBS-0*/,'')||track.id;
        b.onclick=()=>choose(track.id);grid.append(b);cells.push(b);
    }
    for(const [kind,[title,color]] of Object.entries(phases)){
        const entry=document.createElement('span'),swatch=document.createElement('i'),count=document.createElement('b');
        swatch.style.background=color;entry.append(swatch,title+' ',count);$('phaseLegend').append(entry);counts.set(kind,count);
    }
    const shortcuts={};
    for(const [kind,title] of [['uplink','看上注'],['captured','看拍摄'],['offload','看跨星传输'],['processing','看处理'],['downlink','看下传']]){
        const point=firstAction(tracks,kind),button=document.createElement('button');
        button.type='button';button.textContent=title;button.disabled=!point;
        button.onclick=()=>{const own=tracks.find(tr=>tr.id===selected);
            const event=own&&firstAction([own],kind)||point;choose(event.id);seek(event.t);};$('jumpActions').append(button);shortcuts[kind]=point;
    }
    const initial=shortcuts.uplink||shortcuts.captured||shortcuts.downlink;
    const rowHeight=Math.max(4,Math.min(14,Math.floor(470/tracks.length)));
    function graph(){
        const w=plot.clientWidth;if(!w)return;
        graphWidth=w;
        const h=top+tracks.length*rowHeight+6, dpr=Math.min(2,devicePixelRatio);
        plot.style.height=h+'px';plot.width=Math.round(w*dpr);plot.height=Math.round(h*dpr);
        const ctx=plot.getContext('2d');ctx.scale(dpr,dpr);ctx.font='10px monospace';
        ctx.fillStyle='#0b151e';ctx.fillRect(0,0,w,h);
        const x=t=>left+(w-left-right)*t/batch.duration_s;
        for(let i=0;i<=6;i++){
            const t=batch.duration_s*i/6;ctx.fillStyle='#283946';ctx.fillRect(x(t),top,1,h-top);
            ctx.textAlign=i===6?'right':'center';ctx.fillStyle='#b5c8d5';ctx.fillText(Math.round(t*100)/100+' s',x(t),13);
        }
        const barHeight=Math.max(2,rowHeight-1);
        tracks.forEach((tr,i)=>{
            const y=top+i*rowHeight,end=tr.terminal?.time_s??batch.duration_s;
            if(tr.id===selected){ctx.fillStyle='#344350';ctx.fillRect(0,y,w,rowHeight);}
            if(i===0 || (i+1)%(rowHeight>10?1:10)===0){
                ctx.textAlign='right';ctx.fillStyle='#afbfcb';ctx.fillText(String(i+1),left-8,Math.max(top+6,y+rowHeight-1));
            }
            ctx.fillStyle='#324351';ctx.fillRect(x(tr.submitted),y,Math.max(1,x(end)-x(tr.submitted)),barHeight);
            for(const step of tr.intervals){
                ctx.fillStyle=phases[step.kind][1];ctx.fillRect(x(step.start),y,Math.max(1,x(step.end)-x(step.start)),barHeight);
            }
            if(tr.captured!=null){ctx.fillStyle=phases.captured[1];ctx.fillRect(x(tr.captured)-1,y,2,barHeight);}
            if(tr.terminal){ctx.fillStyle=phases[tr.terminal.stage][1];ctx.fillRect(x(end),y,3,barHeight);}
        });
        cursor();
    }
    function cursor(){$('plotCursor').style.left=(left+(graphWidth-left-right)*time/batch.duration_s)+'px';}
    plot.onclick=e=>{
        const box=plot.getBoundingClientRect(),idx=Math.floor((e.clientY-box.top-top)/rowHeight);
        if(tracks[idx])choose(tracks[idx].id);
        seek(Math.min(batch.duration_s,Math.max(0,(e.clientX-box.left-left)/(box.width-left-right)*batch.duration_s)));
    };
    const resize=new ResizeObserver(()=>{if(graphWidth!==plot.clientWidth)graph();});resize.observe(plot);
    function paint(t,id){
        time=t;
        const totals={},activities=[];
        tracks.forEach((tr,i)=>{
            const kind=phaseAt(tr,t),cell=cells[i];
            totals[kind]=(totals[kind]||0)+1;
            if(kind==='captured'||kind==='processing'){
                const cmd=tr.mission.plan.command;
                activities.push({kind,id:tr.id,node:kind==='captured'?cmd.satellite:cmd.compute_satellite||cmd.satellite,camera:cmd.camera});
            }
            if(cell.dataset.phase!==kind){
                cell.dataset.phase=kind;cell.style.setProperty('--phase',phases[kind][1]);
                cell.title=tr.id+' · '+phases[kind][0];cell.setAttribute('aria-label',cell.title);
            }
            if(id!==selected)cell.setAttribute('aria-pressed',String(tr.id===id));
        });
        if(id!==selected){selected=id;graph();}
        for(const [kind,node] of counts){
            const value=String(totals[kind]||0);if(node.textContent!==value)node.textContent=value;
        }
        const label=tracks.length+' 条请求';if($('boardCount').textContent!==label)$('boardCount').textContent=label;
        const routes=activeRoutes(tracks,t),key=JSON.stringify(routes);
        if(key!==lastRoute){
            lastRoute=key;$('routeNow').replaceChildren();
            for(const r of routes){
                const line=document.createElement('div');line.style.color=phases[r.kind][1];
                line.textContent=r.nodes.join(' → ')+' · '+phases[r.kind][0]+' · '+r.ids.join('、');$('routeNow').append(line);
            }
            if(!routes.length)$('routeNow').textContent='此刻没有数据正在传输';
        }
        const active=activities.map(a=>a.id+' '+a.node+' '+phases[a.kind][0]).join(' · ');
        if(active!==lastActive){lastActive=active;$('activeNow').textContent=active;}
        const mission=tracks.find(tr=>tr.id===id)?.mission;
        if(actors){
            if(taskSatellite!==id){
                taskSatellite=id;
                const chosen=mission?.plan.command?.satellite;
                if(chosen&&actors[chosen])inspected=chosen;
            }
            satellite.value=inspected;footprint.checked=coverage.has(inspected);
            footprint.disabled=!actors[inspected]?.platform.devices.some(d=>d.kind==='camera');
            const info=rollPitch(replayPose(actors[inspected].frames,t));
            if($('satAngles').textContent!==info)$('satAngles').textContent=info;
            orbit?.paint(t,routes,activities,mission,{inspected,close,coverage,pick});
        }
        cursor();
    }
    $('activeNow').textContent='';
    const controller=new AbortController();
    const global=batch.scenario==='global-photo-v1';
    const selector=$('worldView');selector.hidden=true;selector.value='globe';selector.onchange=null;
    fetch('/photo-batch/scene?'+new URLSearchParams({batch:batch.id}),{signal:controller.signal})
        .then(r=>{if(!r.ok)throw Error('未找到本批次轨迹');return r.json();})
        .then(async data=>{
            if(closed)return;
            async function change(){
                const mode=selector.value,map=mode==='map';
                const view=map?await import('./global-photo-map.js'):await import('./batch-orbit.js');
                if(closed||mode!==selector.value)return;
                orbit?.dispose();orbit=null;
                try {
                    orbit=map?view.globalMap(newCanvas(),$('orbitLabels'),data,batch.missions):view.batchOrbit(newCanvas(),$('orbitLabels'),data);
                }catch(err){
                    if(map)throw err;
                    selector.value='map';selector.options[1].disabled=true;
                    selector.title='当前浏览器未提供 WebGL，显示全球地图';return change();
                }
                paint(time,selected);
            }
            actors=data.actors;
            const values=Object.values(actors),compute=values.filter(a=>a.platform.kind==='compute').length;
            $('orbitCount').textContent=(values.length-compute)+' 遥感星 · '+compute+' 算力星 · '+(data.stations?.length||1)+(global?' 仿真地面站':' 地面站');
            satellite.replaceChildren(...Object.keys(actors).sort().map(s=>new Option(s,s)));
            inspected=tracks.find(tr=>tr.id===selected)?.mission.plan.command?.satellite||Object.keys(actors).find(id=>actors[id].platform.devices.some(d=>d.kind==='camera'))||satellite.value;
            if(actors[inspected].platform.devices.some(d=>d.kind==='camera'))coverage.add(inspected);
            $('orbitTools').hidden=false;
            selector.hidden=false;selector.options[1].disabled=false;selector.title='';selector.onchange=change;
            await change();
        }).catch(e=>{if(!closed)$('orbitCount').textContent='轨道视图加载失败 · '+e.message;});
    return {initial,paint,dispose(){closed=true;controller.abort();resize.disconnect();orbit?.dispose();}};
}
