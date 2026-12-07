import * as THREE from '/assets/three.module.js';
import {OrbitControls} from '/assets/OrbitControls.js';

export const linkColors = {
    communication_isl: 0x45cfff, sgl: 0xffa42f, cross_layer: 0xf1a1ff,
    cell_isl: 0xbb8aff, inter_cell: 0xf47fbd
};

export function createGlobe(canvas, onTextureReady) {
    const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:false});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x02050b);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, .02, 500);
    camera.position.set(13, 8, 15);
    const controls = new OrbitControls(camera, renderer.domElement);
    Object.assign(controls, {enableDamping:true, dampingFactor:.07, minDistance:6.6, maxDistance:60, autoRotateSpeed:.35});
    const sunlight = new THREE.DirectionalLight(0xfff5e5, 3.2);
    sunlight.position.set(20, 10, 10);
    scene.add(sunlight, new THREE.AmbientLight(0x7caddb, .18));
    const texture = new THREE.TextureLoader().load('/assets/earth.jpg', onTextureReady);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const earth = new THREE.Mesh(new THREE.SphereGeometry(6.378137, 96, 64),
        new THREE.MeshStandardMaterial({map:texture, roughness:.86, metalness:.02}));
    earth.scale.y = 6356.752314 / 6378.137;
    scene.add(earth);
    const rim = new THREE.ShaderMaterial({
        uniforms:{color:{value:new THREE.Color(0x3289ec)}},
        vertexShader:'varying vec3 n; varying vec3 v; void main(){vec4 p=modelViewMatrix*vec4(position,1.0);n=normalize(normalMatrix*normal);v=normalize(-p.xyz);gl_Position=projectionMatrix*p;}',
        fragmentShader:'uniform vec3 color; varying vec3 n; varying vec3 v; void main(){float edge=pow(1.0-max(dot(normalize(n),normalize(v)),0.0),4.0);gl_FragColor=vec4(color,edge*0.5);}',
        transparent:true, side:THREE.FrontSide, depthWrite:false, blending:THREE.AdditiveBlending
    });
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(6.49, 72, 48), rim));
    let seed = 1729;
    function random() {
        seed = (seed*1664525 + 1013904223) >>> 0;
        return seed / 4294967296;
    }
    const stars = new Float32Array(6000);
    for (let i=0; i<stars.length; i+=3) {
        const z=random()*2-1, angle=random()*Math.PI*2, radius=110;
        stars[i]=Math.sqrt(1-z*z)*Math.cos(angle)*radius;
        stars[i+1]=z*radius;
        stars[i+2]=Math.sqrt(1-z*z)*Math.sin(angle)*radius;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(stars, 3));
    scene.add(new THREE.Points(geometry, new THREE.PointsMaterial({
        color:0xb9d7ff, size:.13, sizeAttenuation:true, transparent:true, opacity:.7, depthWrite:false
    })));
    return {renderer, scene, camera, controls, sunlight, earth};
}

export function createSatelliteMeshes(scene, count) {
    const body = new THREE.InstancedMesh(new THREE.BoxGeometry(.035, .023, .025),
        new THREE.MeshStandardMaterial({color:0xe8bb63, metalness:.72, roughness:.3}), count);
    const canvas = document.createElement('canvas');
    canvas.width=256; canvas.height=64;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#173973'; ctx.fillRect(0, 0, 256, 64);
    ctx.strokeStyle='#82a4ce'; ctx.lineWidth=1;
    for (let x=2; x<256; x+=16) {
        ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,64); ctx.stroke();
    }
    for (let y=2; y<64; y+=16) {
        ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(256,y); ctx.stroke();
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const wings = new THREE.InstancedMesh(new THREE.BoxGeometry(.12, .003, .034),
        new THREE.MeshStandardMaterial({color:0xffffff, map:texture, metalness:.48, roughness:.35,
            emissive:0x082247, emissiveIntensity:.25}), count);
    scene.add(body,wings);
    return {body,wings};
}

export function createNodeMarkers(scene, catalog) {
    const types = [['communication',0x54d8ff,6], ['compute',0xd99cff,10], ['ground',0xffbe47,19]];
    return types.map(([role,color,size]) => {
        const canvas = document.createElement('canvas');
        canvas.width=canvas.height=64;
        const ctx=canvas.getContext('2d');
        ctx.fillStyle='#fff'; ctx.beginPath();
        if (role==='ground') {
            ctx.moveTo(32,3); ctx.lineTo(61,58); ctx.lineTo(3,58); ctx.closePath();
        } else if (role==='compute') {
            ctx.rect(8,8,48,48);
        } else {
            ctx.arc(32,32,24,0,Math.PI*2);
        }
        ctx.fill();
        const geometry = new THREE.BufferGeometry();
        const mesh = new THREE.Points(geometry, new THREE.PointsMaterial({color, size, sizeAttenuation:false,
            map:new THREE.CanvasTexture(canvas), transparent:true, alphaTest:.2, depthWrite:false}));
        const nodes=catalog.filter(node=>node.role===role);
        mesh.userData.nodes=nodes;
        scene.add(mesh);
        return {nodes,geometry,mesh,role};
    });
}
