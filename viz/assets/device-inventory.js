export const deviceNames={laser:'激光终端',rf:'射频终端',camera:'光学相机',sar:'SAR',cpu:'CPU',gpu:'GPU',storage:'存储器',switch:'交换机',terminal:'通信终端'};

// Archived v1 scenes can store network hardware separately from the assembly.
export function installedDevices(node,config,network){
    const id=node.node_id,physical=config?.physical;
    const assembly=physical?.satellites?.find(s=>s.id===id);
    const platform=node.platform??network?.nodes?.find(n=>n.node_id===id)?.platform;
    const installed=new Map();
    for(const device of [...(platform?.devices??[]),...(assembly?.devices??[])])
        installed.set(device.id,{...installed.get(device.id),...device});
    const endpoints=physical?.devices?.filter(d=>d.satellite===id)??[];
    const legacy=new Set(endpoints.filter(d=>!d.device_id).map(d=>d.id));
    for(const device of endpoints){
        const short=device.id.startsWith(id+'/')?device.id.slice(id.length+1):device.id;
        const key=device.device_id||(!short||legacy.has(short)?device.id:short);
        if(!installed.has(key))installed.set(key,{...device,id:key});
    }
    return installed.size||Array.isArray(assembly?.devices)||Array.isArray(platform?.devices)
        ? [...installed.values()] : null;
}

export function renderInventory(host,id,devices){
    host.replaceChildren();
    if(!id){host.textContent='运行预演后，点击卫星查看设备。';return;}
    if(!devices?.length){
        host.textContent=id+(devices?' · 未安装设备':' · 此场景没有装机记录');
        return;
    }
    const table=document.createElement('table');
    table.setAttribute('aria-label',id+' 装机清单');
    const head=table.createTHead().insertRow();
    for(const title of ['设备 ID','类型','功耗（W）','产热（W）']){
        const th=document.createElement('th');th.scope='col';th.textContent=title;head.append(th);
    }
    const body=table.createTBody();
    for(const d of devices){
        const row=body.insertRow();
        const type=d.kind==='gpu'&&d.hardware_id?'GPU · '+d.hardware_id:deviceNames[d.kind]??d.kind;
        for(const value of [d.id,type,d.electrical_power_w??'未填写',d.heat_w??'未填写'])
            row.insertCell().textContent=String(value);
    }
    host.append(table);
}
