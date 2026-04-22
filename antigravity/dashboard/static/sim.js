/**
 * antigravity/dashboard/static/sim.js
 * 
 * Three.js Web Simulation Renderer and WebSocket Client.
 * Renders a procedural cyberpunk city, Ego vehicle, and database-driven NPC objects.
 * Features a Chase Camera and an Audi-style Digital Cockpit UI.
 */

// ─── Constants & State ───────────────────────────────────────────────────────

const CONFIG = {
    colors: {
        bg: 0x050505,
        grid: 0x00e5ff,
        ego: 0x00e5ff,       // Cyan for Ego
        npc: 0xff2a2a,       // Neon Red
        pedestrian: 0xffb400,// Neon Yellow
        road: 0x111111,
        building: 0x0a0a0c,
        neonBlue: 0x00e5ff,
        neonPink: 0xff0055
    },
    wsUrl: `ws://${window.location.host}/ws/sim`,
    camera: {
        distance: 12.0,
        height: 6.0,
        lookAtHeight: 1.5,
        lerpSpeed: 0.1
    }
};

let scene, camera, renderer, controls, composer;
const dynamicMeshes = new Map(); // Store Three.js meshes by DB ID
let egoMesh = null;
let lastTickTime = Date.now();


// ─── Three.js Setup ──────────────────────────────────────────────────────────

function initThreeJS() {
    const container = document.getElementById('canvas-container');

    // Scene setup with dense cyberpunk fog
    scene = new THREE.Scene();
    scene.background = new THREE.Color(CONFIG.colors.bg);
    scene.fog = new THREE.FogExp2(CONFIG.colors.bg, 0.02);

    // Camera setup (Will be controlled by Chase Cam logic)
    camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 1000);

    // Renderer setup with anti-aliasing and post-processing readiness
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    
    // Shadow map setup
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    
    container.appendChild(renderer.domElement);

    // Setup EffectComposer for UnrealBloomPass
    const renderScene = new THREE.RenderPass(scene, camera);
    const bloomPass = new THREE.UnrealBloomPass(
        new THREE.Vector2(window.innerWidth, window.innerHeight),
        1.5, // intensity
        0.4, // radius
        0.8  // threshold
    );

    composer = new THREE.EffectComposer(renderer);
    composer.addPass(renderScene);
    composer.addPass(bloomPass);

    // OrbitControls (still useful for manual override, but we will auto-update target)
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxPolarAngle = Math.PI / 2 - 0.05; 
    controls.enabled = false; // Disable default mouse controls in "Cockpit Mode"

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.1);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xffffff, 0.5);
    dirLight.position.set(50, 100, -50);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.width = 2048;
    dirLight.shadow.mapSize.height = 2048;
    scene.add(dirLight);

    buildEnvironment();

    // Window resize handler
    window.addEventListener('resize', onWindowResize, false);
    
    // Check for user interaction to re-enable OrbitControls if they want to look around
    container.addEventListener('mousedown', () => { controls.enabled = true; });
    container.addEventListener('mouseup', () => { setTimeout(() => {controls.enabled = false;}, 5000) }); // Auto snap back after 5s

    animate();
}

function buildEnvironment() {
    // 1. Ground Plane (Asphalt)
    const groundGeo = new THREE.PlaneGeometry(1000, 1000);
    const groundMat = new THREE.MeshStandardMaterial({ 
        color: CONFIG.colors.road,
        roughness: 0.9,
        metalness: 0.1
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    // 1.5 Dashed Lane Lines
    const lineGeo = new THREE.PlaneGeometry(2, 0.15);
    const lineMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    for (let x = -500; x < 500; x += 4) {
        // Divider for Left Lane (DB y = -1.75 -> Z = 1.75)
        const lineL = new THREE.Mesh(lineGeo, lineMat);
        lineL.rotation.x = -Math.PI / 2;
        lineL.position.set(x, 0.03, 1.75);
        scene.add(lineL);

        // Divider for Right Lane (DB y = 1.75 -> Z = -1.75)
        const lineR = new THREE.Mesh(lineGeo, lineMat);
        lineR.rotation.x = -Math.PI / 2;
        lineR.position.set(x, 0.03, -1.75);
        scene.add(lineR);
    }

    // 1.6 Crosswalk at x=150
    const cwGeo = new THREE.PlaneGeometry(3, 0.8);
    for (let z = -6; z <= 6; z += 1.5) {
        const stripe = new THREE.Mesh(cwGeo, lineMat);
        stripe.rotation.x = -Math.PI / 2;
        stripe.position.set(150, 0.04, z);
        scene.add(stripe);
    }


    // 2. High-Tech Grid Overlay
    const gridHelper = new THREE.GridHelper(1000, 200, CONFIG.colors.grid, 0x111111);
    gridHelper.position.y = 0.02;
    gridHelper.material.opacity = 0.15;
    gridHelper.material.transparent = true;
    scene.add(gridHelper);

    // 3. Procedural City Blocks (Refined for realism)
    const buildingGeo = new THREE.BoxGeometry(1, 1, 1);
    const numBlocks = 12;
    const blockSize = 100;
    const roadWidth = 20;

    for (let i = -numBlocks/2; i < numBlocks/2; i++) {
        for (let j = -numBlocks/2; j < numBlocks/2; j++) {
            if (i===0 && j===0) continue; // Keep center clear for spawn

            const blockX = i * blockSize + (blockSize/2);
            const blockZ = j * blockSize + (blockSize/2);
            
            const numB = 2 + Math.random() * 4;
            for(let b=0; b<numB; b++) {
                const height = 15 + Math.random() * 50;
                const width = 15 + Math.random() * 20;
                const depth = 15 + Math.random() * 20;
                
                const x = blockX + (Math.random() - 0.5) * (blockSize - roadWidth - width);
                const z = blockZ + (Math.random() - 0.5) * (blockSize - roadWidth - depth);
                
                const bMat = new THREE.MeshStandardMaterial({
                    color: CONFIG.colors.building,
                    roughness: 0.3,
                    metalness: 0.9,
                });
                
                const building = new THREE.Mesh(buildingGeo, bMat);
                building.position.set(x, height/2, z);
                building.scale.set(width, height, depth);
                building.castShadow = true;
                building.receiveShadow = true;
                scene.add(building);
                
                // Add glowing window accents
                if (Math.random() > 0.5) {
                    const stripGeo = new THREE.BoxGeometry(width + 0.1, 0.5, depth + 0.1);
                    const isCyan = Math.random() > 0.5;
                    const stripMat = new THREE.MeshBasicMaterial({ 
                        color: isCyan ? CONFIG.colors.neonBlue : CONFIG.colors.neonPink 
                    });
                    const strip = new THREE.Mesh(stripGeo, stripMat);
                    strip.position.set(x, height * (0.2 + Math.random()*0.6), z);
                    scene.add(strip);
                }
            }
        }
    }
}

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
}

function animate() {
    requestAnimationFrame(animate);
    
    // Animate pedestrians (bobbing effect based on time)
    const time = Date.now() * 0.005;
    dynamicMeshes.forEach((mesh, id) => {
        if (mesh.userData.isPedestrian) {
            mesh.position.y = 0.9 + Math.abs(Math.sin(time + id)) * 0.2;
            mesh.rotation.y += Math.sin(time*0.5 + id)*0.01; // slight sway
        }
    });

    // Update camera smoothly if in chase mode
    if (!controls.enabled && egoMesh) {
        updateChaseCamera();
    } else {
        controls.update();
    }

    composer.render();
}

// ─── Camera Logic ────────────────────────────────────────────────────────────

function updateChaseCamera() {
    if (!egoMesh) return;

    // The desired camera position relative to the car
    const relativeCameraOffset = new THREE.Vector3(0, CONFIG.camera.height, CONFIG.camera.distance);
    
    // Transform offset to world coordinates attached to ego vehicle
    const cameraOffset = relativeCameraOffset.applyMatrix4(egoMesh.matrixWorld);

    // Lerp current camera position towards the target offset for smooth trailing
    camera.position.lerp(cameraOffset, CONFIG.camera.lerpSpeed);

    // Constantly look at the car (slightly above it)
    const lookAtPos = new THREE.Vector3(egoMesh.position.x, egoMesh.position.y + CONFIG.camera.lookAtHeight, egoMesh.position.z);
    
    // We lerp the target to prevent jitter
    controls.target.lerp(lookAtPos, 0.2); 
    camera.lookAt(controls.target);
}


// ─── Object Management ───────────────────────────────────────────────────────

function createVehicleMesh(colorHex, isEgo = false) {
    const group = new THREE.Group();
    
    // Sleek Main Body
    const bodyGeo = new THREE.BoxGeometry(2.0, 1.2, 4.5); // Width, Height, Length
    const bodyMat = new THREE.MeshStandardMaterial({ 
        color: colorHex,
        emissive: colorHex,
        emissiveIntensity: 0.2,
        roughness: 0.1,
        metalness: 0.9,
        clearcoat: 1.0
    });
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    body.position.y = 0.8;
    body.castShadow = true;
    body.receiveShadow = true;
    group.add(body);

    // Wheels
    const wGeo = new THREE.CylinderGeometry(0.4, 0.4, 0.3, 16);
    wGeo.rotateZ(Math.PI / 2);
    const wMat = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.9 });
    
    const wPos = [[1.1, 0.4, 1.5], [-1.1, 0.4, 1.5], [1.1, 0.4, -1.5], [-1.1, 0.4, -1.5]];
    wPos.forEach(p => {
        const w = new THREE.Mesh(wGeo, wMat);
        w.position.set(...p);
        group.add(w);
    });

    // Tail Lights
    const tGeo = new THREE.BoxGeometry(1.8, 0.2, 0.1);
    const tMat = new THREE.MeshBasicMaterial({ color: 0xff0000 }); // Always red back
    const tailLights = new THREE.Mesh(tGeo, tMat);
    tailLights.position.set(0, 1.0, 2.25);
    group.add(tailLights);

    // Head Lights
    const hGeo = new THREE.BoxGeometry(1.8, 0.2, 0.1);
    const hMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const headLights = new THREE.Mesh(hGeo, hMat);
    headLights.position.set(0, 0.8, -2.25);
    group.add(headLights);

    if (isEgo) {
        const spotLight = new THREE.SpotLight(0xffffff, 4, 100, Math.PI/5, 0.5, 1);
        spotLight.position.set(0, 0.8, -2.5);
        spotLight.target.position.set(0, 0, -10);
        spotLight.castShadow = true;
        group.add(spotLight);
        group.add(spotLight.target);
    }

    return group;
}

function createPedestrianMesh() {
    const group = new THREE.Group();
    const geo = new THREE.CylinderGeometry(0.25, 0.25, 1.6, 12);
    const mat = new THREE.MeshStandardMaterial({ 
        color: CONFIG.colors.pedestrian,
        emissive: CONFIG.colors.pedestrian,
        emissiveIntensity: 0.5
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.y = 0.8;
    mesh.castShadow = true;
    group.add(mesh);
    // Add hitbox indicator
    const hbGeo = new THREE.TorusGeometry(0.5, 0.05, 8, 24);
    const hbMat = new THREE.MeshBasicMaterial({ color: CONFIG.colors.pedestrian });
    const hb = new THREE.Mesh(hbGeo, hbMat);
    hb.rotation.x = Math.PI/2;
    hb.position.y = 0.1;
    group.add(hb);
    
    group.userData.isPedestrian = true;
    return group;
}

function syncObjects(objectsData) {
    const currentIds = new Set(objectsData.map(o => o.id));

    // Remove meshes that are no longer in DB
    for (const [id, mesh] of dynamicMeshes.entries()) {
        if (!currentIds.has(id)) {
            scene.remove(mesh);
            dynamicMeshes.delete(id);
        }
    }

    objectsData.forEach(obj => {
        let mesh = dynamicMeshes.get(obj.id);
        
        const tX = obj.x;
        const tZ = obj.y; 
        const tRot = -obj.yaw - Math.PI/2; // Orient cars along negative Z

        if (!mesh) {
            if (obj.cls === 'VEHICLE') {
                mesh = createVehicleMesh(CONFIG.colors.npc);
            } else {
                mesh = createPedestrianMesh();
            }
            scene.add(mesh);
            dynamicMeshes.set(obj.id, mesh);
            
            mesh.position.set(tX, 0, tZ);
            mesh.rotation.y = tRot;
        } else {
            // Smooth lerp for state sync (20Hz)
            mesh.position.lerp(new THREE.Vector3(tX, mesh.position.y, tZ), 0.4);
            mesh.rotation.y += (tRot - mesh.rotation.y) * 0.4;
        }
    });
}

function syncEgo(egoData) {
    const tX = egoData.x;
    const tZ = egoData.y;
    const tRot = -egoData.yaw - Math.PI/2; // Drive towards -Z in Three.js

    if (!egoMesh) {
        egoMesh = createVehicleMesh(CONFIG.colors.ego, true);
        scene.add(egoMesh);
        egoMesh.position.set(tX, 0, tZ);
        egoMesh.rotation.y = tRot;
    } else {
        egoMesh.position.lerp(new THREE.Vector3(tX, 0, tZ), 0.5);
        egoMesh.rotation.y += (tRot - egoMesh.rotation.y) * 0.5;
    }
}


// ─── UI / HUD Controllers ────────────────────────────────────────────────────

function updateDashboard(payload) {
    // 1. Convert Speed from m/s to km/h (~3.6 multiplier)
    const egoSpeedKmh = Math.abs(payload.ego.speed * 3.6);
    const targetSpeedKmh = Math.abs(payload.decision.target_speed * 3.6);
    
    // 2. Left Dial (Speedometer)
    // Map speed (0-160) to circular dashoffset (max 565 -> 0)
    // 270 degree sweep = total dash is ~565
    document.getElementById('val-speed').innerText = Math.round(egoSpeedKmh);
    const speedPercent = Math.min(egoSpeedKmh / 160, 1.0);
    const speedOffset = 565 - (565 * speedPercent * 0.75); // 0.75 caps at 270 deg
    document.getElementById('speed-progress').style.strokeDashoffset = speedOffset;

    // Throttle/Brake styling
    if (payload.ego.brake > 0.1) {
        document.getElementById('speed-progress').style.stroke = 'var(--accent-red)';
        document.getElementById('val-gear').innerText = 'BRAKING';
        document.getElementById('val-gear').style.color = 'var(--accent-red)';
    } else {
        document.getElementById('speed-progress').style.stroke = 'var(--text-main)';
        document.getElementById('val-gear').innerText = 'DRIVING';
        document.getElementById('val-gear').style.color = 'var(--text-muted)';
    }

    // 3. Right Dial (Target and State)
    document.getElementById('val-target').innerText = Math.round(targetSpeedKmh);
    const targetPercent = Math.min(targetSpeedKmh / 160, 1.0);
    const targetOffset = 565 - (565 * targetPercent * 0.75);
    document.getElementById('target-progress').style.strokeDashoffset = targetOffset;

    const ruleText = payload.decision.rule.toUpperCase().replace('_', ' ');
    document.getElementById('val-rule').innerText = ruleText;

    // 4. Center ADAS Console (Lane Assist & Radar)
    const banner = document.getElementById('warning-banner');
    banner.innerText = payload.decision.reason.toUpperCase();
    
    // Styling the banner based on urgency
    banner.className = 'warning-banner active';
    if (payload.decision.state === 'EMERGENCY_BRAKE' || payload.decision.state === 'STOP') {
        banner.classList.add('danger');
    } else if (payload.decision.state === 'TRAFFIC_JAM' || payload.ego.brake > 0) {
        banner.classList.add('warning');
    } else {
        banner.classList.add('info');
    }

    // Lane UI Effects
    document.querySelector('.lane-line.left').className = `lane-line left ${Math.abs(payload.ego.steer) > 0.1 ? 'active' : ''}`;
    document.querySelector('.lane-line.right').className = `lane-line right ${Math.abs(payload.ego.steer) > 0.1 ? 'active' : ''}`;

    // Turn Signals
    const tsLeft = document.getElementById('ts-left');
    const tsRight = document.getElementById('ts-right');
    if (payload.decision.state === 'LANE_CHANGE_LEFT') {
        tsLeft.classList.add('blink');
        tsRight.classList.remove('blink');
    } else if (payload.decision.state === 'LANE_CHANGE_RIGHT') {
        tsRight.classList.add('blink');
        tsLeft.classList.remove('blink');
    } else {
        tsLeft.classList.remove('blink');
        tsRight.classList.remove('blink');
    }

    // Ego Vehicle Position on UI (y axis in DB is lateral. Negate if standard, but let's just use y * 12px)
    const egoUI = document.querySelector('.adas-ego');
    let egoOffsetX = -payload.ego.y * 12; // amplify for visual effect
    egoUI.style.left = `calc(50% + ${egoOffsetX}px)`;
    egoUI.style.transform = `translateX(-50%) rotate(${payload.ego.yaw * 30}deg)`; // tiny tilt when steering

    // Lead Vehicle Radar Display
    const leadCarEl = document.getElementById('adas-lead');
    const distValEl = document.getElementById('dist-val');
    
    if (payload.decision.lead_distance !== null) {
        leadCarEl.style.opacity = '1';
        distValEl.style.display = 'block';
        distValEl.innerText = `${payload.decision.lead_distance.toFixed(1)}m`;
        
        // Map distance (0-100m) to px bottom map (50px to 180px height inside container)
        // Closer distance -> lower Y (closer to Ego)
        const radarY = 50 + (payload.decision.lead_distance * 1.3);
        leadCarEl.style.bottom = `${Math.min(radarY, 180)}px`;
        distValEl.style.bottom = `${Math.min(radarY + 60, 240)}px`;
        
        // Place lead car roughly in same lane for simple visual
        leadCarEl.style.left = `calc(50% + ${egoOffsetX}px)`;
    } else {
        leadCarEl.style.opacity = '0';
        distValEl.style.display = 'none';
    }

    // Active Signs / Icons (Updated IDs)
    document.getElementById('speed-limit').innerText = Math.round(payload.decision.speed_limit * 3.6);
    document.getElementById('ped-warning').style.opacity = (ruleText.includes('PEDESTRIAN')) ? '1' : '0';
}


// ─── Interactive Controls API ────────────────────────────────────────────────

window.simControls = {
    ws: null,
    
    startEngine() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ action: "START_ENGINE" }));
            document.getElementById('btn-engine').style.display = 'none';
            document.getElementById('gear-selector').style.display = 'flex';
        }
    },
    
    drive() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ action: "ENGAGE_DRIVE" }));
            document.getElementById('controls-overlay').classList.add('hidden');
        }
    },
    
    park() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ action: "PARK" }));
        }
    }
};

// Bind UI Events
document.getElementById('btn-engine').addEventListener('click', () => {
    window.simControls.startEngine();
});

// ─── WebSocket Client ────────────────────────────────────────────────────────

function connectWebSocket() {
    const ws = new WebSocket(CONFIG.wsUrl);
    window.simControls.ws = ws; // Make available to controls
    
    const badge = document.getElementById('connection-status');
    const badgeText = document.getElementById('status-text');

    ws.onopen = () => {
        console.log("WebSocket Connected");
        badge.className = 'status-badge';
        badgeText.innerText = 'VEHICLE LIVE';
    };

    ws.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        syncEgo(payload.ego);
        syncObjects(payload.objects);
        updateDashboard(payload);
    };

    ws.onclose = () => {
        badge.className = 'status-badge disconnected';
        badgeText.innerText = 'OFFLINE';
        // Show start screen again if offline
        document.getElementById('controls-overlay').classList.remove('hidden');
        document.getElementById('btn-engine').style.display = 'block';
        document.getElementById('gear-selector').style.display = 'none';
        
        setTimeout(connectWebSocket, 2000);
    };
    
    ws.onerror = (err) => { ws.close(); };
}

// ─── Boot ────────────────────────────────────────────────────────────────────

window.onload = () => {
    initThreeJS();
    connectWebSocket();
};
