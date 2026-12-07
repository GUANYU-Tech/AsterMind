const FIELD_GROUPS = [
    ['机械行程（°）', 'gimbal', [
        ['azimuth_deg', '方位下限', -180, 180, 0], ['azimuth_deg', '方位上限', -180, 180, 1],
        ['elevation_deg', '俯仰下限', -90, 90, 0], ['elevation_deg', '俯仰上限', -90, 90, 1]]],
    ['最大跟踪速度（°/s）', 'gimbal', [
        ['azimuth_rate_deg_s','方位转速',0], ['elevation_rate_deg_s','俯仰转速',0]]],
    ['初始指向（°）', 'gimbal', [
        ['initial_az_el_deg','初始方位',-180,180,0], ['initial_az_el_deg','初始俯仰',-90,90,1]]],
    ['俯仰极轴 · 本体系单位向量', 'gimbal', [
        ['elevation_pole_body','X',-1,1,0], ['elevation_pole_body','Y',-1,1,1], ['elevation_pole_body','Z',-1,1,2]]],
    ['精跟踪（µrad）','fine_pointing', [
        ['coarse_error_urad','粗指向误差',0], ['acquisition_half_angle_urad','捕获半角',0],
        ['correction_range_urad','精跟踪修正范围',0], ['residual_error_urad','闭环残差',0],
        ['allowed_error_urad','容许残差',0]]],
];
const CONE = ['capture_deg','track_deg','max_track_deg_s'];
const POSITIVE = new Set(['azimuth_rate_deg_s','elevation_rate_deg_s','acquisition_half_angle_urad','allowed_error_urad','max_track_deg_s']);
const legacy = d => !d.gimbal && !d.fine_pointing && CONE.some(k=>d[k]!=null);

export function setLaserField(d, group, key, index, value) {
    const dst=group?(d[group]??={}):d;
    if(index==null){
        if(value==null)delete dst[key];else dst[key]=value;
    }else{
        const parts=[...(dst[key]??Array(key==='elevation_pole_body'?3:2).fill(null))];
        parts[index]=value;
        if(parts.every(v=>v==null))delete dst[key];else dst[key]=parts;
    }
    if(group&&!Object.keys(dst).length&&d.kind!=='camera')delete d[group];
}

export function laserInputError(d) {
    const g=d.gimbal;
    if(!g)return '';
    for(const [key,i,limit] of [['azimuth_deg',0,180],['elevation_deg',1,90]]){
        const [lo,hi]=g[key]??[];
        if(lo!=null&&hi!=null&&lo>=hi)return '下限必须小于上限';
        const initial=g.initial_az_el_deg?.[i];
        if(initial!=null&&(initial<(lo??-limit)||initial>(hi??limit)))return '初始指向超出机械行程';
    }
    const pole=g.elevation_pole_body;
    if(pole&&(pole.some(v=>v==null)||Math.abs(Math.hypot(...pole)-1)>5e-7||
              Math.abs(pole.reduce((sum,x,i)=>sum+x*d.mount.axis[i],0))>1e-6)){
        return '俯仰极轴须为与视轴垂直的单位向量，或全部留空';
    }
    return '';
}

export function renderLaserSettings(host,d,changed) {
    host.replaceChildren();
    if(d?.kind!=='laser')return;
    const note=document.createElement('p');note.className='caption';
    const fixed=legacy(d);
    note.textContent=fixed?'此设备使用已保存的固定圆锥参数。':'留空时初始指向邻星，机械行程和转速不限。';
    host.append(note);
    const actions=document.createElement('div');actions.className='laser-actions';
    function action(text,apply){
        const b=document.createElement('button');b.type='button';b.textContent=text;
        b.onclick=()=>{apply();renderLaserSettings(host,d,changed);changed();};actions.append(b);
    }
    action('恢复宽松默认',()=>{for(const k of [...CONE,'gimbal','fine_pointing'])delete d[k];});
    action('填入 CONDOR Mk3 行程',()=>{
        for(const k of CONE)delete d[k];
        Object.assign(d.gimbal??={},{azimuth_deg:[-175,175],elevation_deg:[-60,85]});
    });
    host.append(actions);
    const groups=fixed?[['固定圆锥','',[['capture_deg','捕获半角（°）',0,180],['track_deg','跟踪半角（°）',0,180],
        ['max_track_deg_s','最大跟踪速度（°/s）',0]]]]:FIELD_GROUPS;
    renderFields(host,d,groups,()=>{
        if(legacy(d)!==fixed)renderLaserSettings(host,d,changed);
        changed();
    });
}

export function renderCameraSettings(host,d,changed){
    host.replaceChildren();
    if(d?.kind!=='camera')return;
    const toggle=document.createElement('select'),label=document.createElement('label');
    toggle.add(new Option('固定安装','fixed'));toggle.add(new Option('两轴转台','gimbal'));
    label.textContent='相机安装方式';label.append(toggle);host.append(label);
    toggle.value=d.gimbal?'gimbal':'fixed';
    toggle.onchange=()=>{if(toggle.value==='gimbal')d.gimbal={};else delete d.gimbal;
        renderCameraSettings(host,d,changed);changed();};
    renderFields(host,d,[['成像参数','',[['half_fov_deg','视场半角（°）',0.001,89.999],
        ['pixels','每边像元数',2,8192]]],...(d.gimbal?FIELD_GROUPS.filter(([,key])=>key==='gimbal'):[])],changed);
}

function renderFields(host,d,groups,changed){
    for(const [title,group,fields] of groups){
        const fieldset=document.createElement('fieldset'),legend=document.createElement('legend'),grid=document.createElement('div');
        legend.textContent=title;grid.className='fields';fieldset.append(legend,grid);host.append(fieldset);
        for(const [key,labelText,min,max,index] of fields){
            const label=document.createElement('label'),input=document.createElement('input');
            label.textContent=labelText;input.type='number';input.step='any';input.min=min;
            if(max!=null)input.max=max;
            input.dataset.field=key+(index==null?'':'-'+index);
            const values=(group?d[group]:d)?.[key];
            input.value=(index==null?values:values?.[index])??'';
            input.placeholder=key==='initial_az_el_deg'?'指向邻星':key==='elevation_pole_body'?'自动':
                (group==='fine_pointing'&&!['acquisition_half_angle_urad','allowed_error_urad'].includes(key)?'0':'不限');
            if(key==='half_fov_deg')input.placeholder='4';
            if(key==='pixels'){input.placeholder='1024';input.step=2;}
            if(d.kind==='camera'&&key==='initial_az_el_deg')input.placeholder='指向目标';
            input.onchange=()=>{
                const n=input.valueAsNumber;
                input.setCustomValidity(POSITIVE.has(key)&&n<=0?'数值必须大于零':'');
                if(!input.reportValidity())return;
                setLaserField(d,group,key,index,input.value===''?null:n);
                changed();
            };
            input.oninput=()=>input.setCustomValidity('');
            label.append(input);grid.append(label);
        }
    }
}
