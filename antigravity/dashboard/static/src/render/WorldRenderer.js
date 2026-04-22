import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/**
 * render/WorldRenderer.js
 * Handles the Three.js 3D scene, environment, vehicle meshes, and post-processing.
 * Produces a cinematic cyberpunk aesthetic with ADAS-style bounding boxes.
 */

export class WorldRenderer {
    constructor(canvasContainer) {
        this.container = canvasContainer;
        this.meshes = {};
        this.bboxes = {};
        this.egoMesh = null;
        this.streetLights = [];

        this._initScene();
        this._initCamera();
        this._initRenderer();
        this._initLighting();
        this._buildEnvironment();
        this._initPostProcessing(); // Must come after renderer is ready
        this._bindResize();
    }

    // ─── INIT ──────────────────────────────────────────────────────────────────

    _initScene() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x02040a);
        this.scene.fog = new THREE.FogExp2(0x02040a, 0.012);
    }

    _initCamera() {
        this.camera = new THREE.PerspectiveCamera(
            58,
            window.innerWidth / window.innerHeight,
            0.1,
            1200
        );
        this.camera.position.set(0, 8, 20);
        // Camera smoothing state
        this._camTarget = new THREE.Vector3();
        this._camLookAt = new THREE.Vector3();
    }

    _initRenderer() {
        this.renderer = new THREE.WebGLRenderer({
            antialias: true,
            powerPreference: 'high-performance',
            alpha: false,
        });
        this.renderer.setSize(window.innerWidth, window.innerHeight);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
        this.renderer.toneMappingExposure = 1.1;
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.container.appendChild(this.renderer.domElement);
    }

    _initPostProcessing() {
        this.composer = new EffectComposer(this.renderer);

        const renderPass = new RenderPass(this.scene, this.camera);
        this.composer.addPass(renderPass);

        const bloomPass = new UnrealBloomPass(
            new THREE.Vector2(window.innerWidth, window.innerHeight),
            0.9,  // strength — keep subtle, not overdone
            0.5,  // radius
            0.2   // threshold
        );
        this.composer.addPass(bloomPass);

        // OutputPass ensures correct color space output
        const outputPass = new OutputPass();
        this.composer.addPass(outputPass);
    }

    _initLighting() {
        // Ambient: cool blue night tone
        const ambient = new THREE.AmbientLight(0x0d1a30, 2.5);
        this.scene.add(ambient);

        // Moon-like directional light
        const moon = new THREE.DirectionalLight(0x8899cc, 1.2);
        moon.position.set(80, 150, -100);
        moon.castShadow = true;
        moon.shadow.mapSize.set(2048, 2048);
        moon.shadow.camera.near = 1;
        moon.shadow.camera.far = 500;
        moon.shadow.camera.left = -150;
        moon.shadow.camera.right = 150;
        moon.shadow.camera.top = 150;
        moon.shadow.camera.bottom = -150;
        this.scene.add(moon);
    }

    _buildEnvironment() {
        // 1. Ground — wet asphalt look
        const groundGeo = new THREE.PlaneGeometry(1200, 1200);
        const groundMat = new THREE.MeshStandardMaterial({
            color: 0x141820,
            roughness: 0.6,
            metalness: 0.3,
        });
        const ground = new THREE.Mesh(groundGeo, groundMat);
        ground.rotation.x = -Math.PI / 2;
        ground.receiveShadow = true;
        this.scene.add(ground);

        // 2. Road surface (main road, 500m long)
        const roadGeo = new THREE.PlaneGeometry(500, 14);
        const roadMat = new THREE.MeshStandardMaterial({ color: 0x1a1f28, roughness: 0.9 });
        const road = new THREE.Mesh(roadGeo, roadMat);
        road.rotation.x = -Math.PI / 2;
        road.position.y = 0.01;
        road.receiveShadow = true;
        this.scene.add(road);

        // 3. Lane and road markings
        this._buildLaneMarkings();

        // 4. Glowing grid overlay
        const grid = new THREE.GridHelper(1200, 240, 0x00d2ff, 0x0d1a2a);
        grid.position.y = 0.02;
        grid.material.opacity = 0.1;
        grid.material.transparent = true;
        this.scene.add(grid);

        // 5. Active lane glow
        const laneGlowMat = new THREE.MeshBasicMaterial({ color: 0x00d2ff, transparent: true, opacity: 0.07 });
        this.activeLaneGlow = new THREE.Mesh(new THREE.PlaneGeometry(120, 3.5), laneGlowMat);
        this.activeLaneGlow.rotation.x = -Math.PI / 2;
        this.activeLaneGlow.position.y = 0.03;
        this.scene.add(this.activeLaneGlow);

        // 6. Buildings / city skyline
        this._buildCity();

        // 7. Street lights
        this._buildStreetLights();
    }

    _buildLaneMarkings() {
        const whiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
        const yellowMat = new THREE.MeshBasicMaterial({ color: 0xffec6e });

        // Solid edge lines (yellow, outer)
        [-7, 7].forEach(z => {
            const edge = new THREE.Mesh(new THREE.PlaneGeometry(500, 0.2), yellowMat);
            edge.rotation.x = -Math.PI / 2;
            edge.position.set(0, 0.04, z);
            this.scene.add(edge);
        });

        // Dashed center divider + lane dividers
        for (let x = -250; x < 250; x += 8) {
            // Center dash (yellow center)
            const dash = new THREE.Mesh(new THREE.PlaneGeometry(5, 0.15), yellowMat);
            dash.rotation.x = -Math.PI / 2;
            dash.position.set(x, 0.04, 0);
            this.scene.add(dash);

            // White lane dashes
            [-3.5, 3.5].forEach(z => {
                const wd = new THREE.Mesh(new THREE.PlaneGeometry(3.5, 0.12), whiteMat);
                wd.rotation.x = -Math.PI / 2;
                wd.position.set(x, 0.04, z);
                this.scene.add(wd);
            });
        }

        // Crosswalk at x=150
        const cwMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 });
        for (let z = -6; z <= 6; z += 1.8) {
            const stripe = new THREE.Mesh(new THREE.PlaneGeometry(3, 0.9), cwMat);
            stripe.rotation.x = -Math.PI / 2;
            stripe.position.set(150, 0.05, z);
            this.scene.add(stripe);
        }
    }

    _buildCity() {
        const rng = (min, max) => min + Math.random() * (max - min);
        const SIDES = [-1, 1];
        const neonColors = [0x00d2ff, 0xff3355, 0x7c3aed, 0x059669, 0xf59e0b];

        for (let xi = -6; xi <= 6; xi++) {
            SIDES.forEach(side => {
                const numBuildings = Math.floor(rng(1, 4));
                for (let b = 0; b < numBuildings; b++) {
                    const h = rng(20, 70);
                    const w = rng(10, 25);
                    const d = rng(10, 22);
                    const x = xi * 90 + rng(-20, 20);
                    const z = side * rng(22, 55);

                    const mat = new THREE.MeshStandardMaterial({
                        color: 0x0a0d14,
                        roughness: 0.15,
                        metalness: 0.85,
                    });
                    const building = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
                    building.position.set(x, h / 2, z);
                    building.castShadow = true;
                    this.scene.add(building);

                    // Neon accent strips on 60% of buildings
                    if (Math.random() > 0.4) {
                        const nColor = neonColors[Math.floor(Math.random() * neonColors.length)];
                        const stripMat = new THREE.MeshBasicMaterial({ color: nColor });
                        const stripH = rng(0.3, 0.6);
                        const strip = new THREE.Mesh(new THREE.BoxGeometry(w + 0.2, stripH, d + 0.2), stripMat);
                        strip.position.set(x, rng(h * 0.3, h * 0.9), z);
                        this.scene.add(strip);
                    }
                }
            });
        }
    }

    _buildStreetLights() {
        const lightMat = new THREE.MeshBasicMaterial({ color: 0xffd966 });
        const poleMat = new THREE.MeshStandardMaterial({ color: 0x222233, roughness: 0.9 });

        for (let x = -200; x <= 200; x += 40) {
            [1, -1].forEach(side => {
                // Pole
                const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 7, 6), poleMat);
                pole.position.set(x, 3.5, side * 8.5);
                this.scene.add(pole);

                // Light head
                const head = new THREE.Mesh(new THREE.SphereGeometry(0.4, 8, 8), lightMat);
                head.position.set(x, 7.2, side * 8.5);
                this.scene.add(head);

                // Point light (low intensity to not kill perf)
                const light = new THREE.PointLight(0xffeebb, 1.5, 35);
                light.position.set(x, 7.0, side * 8.5);
                this.scene.add(light);
                this.streetLights.push(light);
            });
        }
    }

    // ─── VEHICLE FACTORIES ─────────────────────────────────────────────────────

    _createVehicleMesh(bodyColor, isEgo = false) {
        const group = new THREE.Group();

        const bodyMat = new THREE.MeshStandardMaterial({
            color: bodyColor,
            emissive: bodyColor,
            emissiveIntensity: isEgo ? 0.25 : 0.1,
            roughness: 0.15,
            metalness: 0.9,
        });

        // Main body
        const body = new THREE.Mesh(new THREE.BoxGeometry(4.5, 1.2, 2.0), bodyMat);
        body.position.y = 0.8;
        body.castShadow = true;
        group.add(body);

        // Cabin
        const cabinMat = new THREE.MeshStandardMaterial({
            color: bodyColor,
            emissive: bodyColor,
            emissiveIntensity: 0.05,
            roughness: 0.2,
            metalness: 0.6,
            transparent: true,
            opacity: 0.7,
        });
        const cabin = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.9, 1.8), cabinMat);
        cabin.position.set(-0.2, 1.75, 0);
        cabin.castShadow = true;
        group.add(cabin);

        // Wheels
        const wMat = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.9 });
        const wGeo = new THREE.CylinderGeometry(0.38, 0.38, 0.3, 14);
        wGeo.rotateZ(Math.PI / 2);
        [[-1.6, 0.38, 0.85], [-1.6, 0.38, -0.85], [1.6, 0.38, 0.85], [1.6, 0.38, -0.85]].forEach(p => {
            const w = new THREE.Mesh(wGeo, wMat);
            w.position.set(...p);
            group.add(w);
        });

        // Tail lights
        const tlMat = new THREE.MeshBasicMaterial({ color: isEgo ? 0xff2244 : 0xff0000 });
        const tl = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.2, 1.6), tlMat);
        tl.position.set(2.25, 0.9, 0);
        group.add(tl);

        // Headlights
        const hlMat = new THREE.MeshBasicMaterial({ color: 0xfff8e0 });
        const hl = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.2, 1.5), hlMat);
        hl.position.set(-2.25, 0.8, 0);
        group.add(hl);

        if (isEgo) {
            // Actual headlight beams
            const hL1 = new THREE.SpotLight(0xfff8e0, 6, 60, Math.PI / 8, 0.4, 1.5);
            hL1.position.set(-2.3, 0.9, 0.7);
            hL1.target.position.set(-15, 0, 0.7);
            hL1.castShadow = false;
            group.add(hL1);
            group.add(hL1.target);

            const hL2 = new THREE.SpotLight(0xfff8e0, 6, 60, Math.PI / 8, 0.4, 1.5);
            hL2.position.set(-2.3, 0.9, -0.7);
            hL2.target.position.set(-15, 0, -0.7);
            group.add(hL2);
            group.add(hL2.target);

            // Cyan glow under car (underglow)
            const underglow = new THREE.PointLight(0x00d2ff, 1.5, 8);
            underglow.position.set(0, -0.2, 0);
            group.add(underglow);
        }

        return group;
    }

    _createPedestrianMesh() {
        const group = new THREE.Group();
        const mat = new THREE.MeshStandardMaterial({
            color: 0xffcc00,
            emissive: 0xffcc00,
            emissiveIntensity: 0.4,
        });
        const body = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 1.65, 10), mat);
        body.position.y = 0.82;
        body.castShadow = true;
        group.add(body);

        const head = new THREE.Mesh(new THREE.SphereGeometry(0.22, 10, 10), mat);
        head.position.y = 1.8;
        group.add(head);

        // Glow ring
        const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.5, 0.04, 6, 20),
            new THREE.MeshBasicMaterial({ color: 0xffcc00 })
        );
        ring.rotation.x = Math.PI / 2;
        ring.position.y = 0.1;
        group.add(ring);

        group.userData.isPedestrian = true;
        return group;
    }

    _createBoundingBox(color, w = 4.8, h = 2.0, d = 2.2) {
        const group = new THREE.Group();
        const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
        const line = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 })
        );
        group.add(line);

        // Transparent fill
        const fill = new THREE.Mesh(
            new THREE.BoxGeometry(w, h, d),
            new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.05, side: THREE.BackSide })
        );
        group.add(fill);

        return group;
    }

    // ─── FRAME RENDER ──────────────────────────────────────────────────────────

    renderFrame(state, deltaTime) {
        if (!state || !state.ego) {
            this.composer.render();
            return;
        }

        const ego = state.ego;
        const egoX = ego.x;
        const egoZ = ego.y;  // DB y → Three.js Z
        const egoYaw = -ego.yaw; // Three.js Y-rotation is CCW

        // 1. Update Ego vehicle
        if (!this.egoMesh) {
            this.egoMesh = this._createVehicleMesh(0x00d2ff, true);
            this.scene.add(this.egoMesh);
        }
        this.egoMesh.position.set(egoX, 0, egoZ);
        this.egoMesh.rotation.y = egoYaw;

        // 2. Active lane glow follows ego Z-lane smoothly
        const laneZ = Math.round(egoZ / 3.5) * 3.5;
        this.activeLaneGlow.position.x = egoX;
        this.activeLaneGlow.position.z += (laneZ - this.activeLaneGlow.position.z) * 0.08;

        // 3. Chase camera — smooth follow
        const followDist = 12;
        const followHeight = 5.5;
        const targetCamX = egoX + followDist * Math.cos(Math.PI - egoYaw);
        const targetCamZ = egoZ + followDist * Math.sin(Math.PI - egoYaw);

        this._camTarget.set(targetCamX, followHeight, targetCamZ);
        this._camLookAt.set(egoX + 4 * Math.cos(-egoYaw), 0.8, egoZ + 4 * Math.sin(-egoYaw));

        this.camera.position.lerp(this._camTarget, 0.08);
        this.camera.lookAt(this._camLookAt);

        // 4. Update dynamic objects (NPC vehicles, pedestrians)
        const currentIds = new Set(state.objects.map(o => o.id));

        state.objects.forEach(obj => {
            const isVehicle = obj.cls === 'VEHICLE';
            const isPedestrian = obj.cls === 'PEDESTRIAN';

            if (!this.meshes[obj.id]) {
                const color = isVehicle ? 0xff3355 : 0xffcc00;
                this.meshes[obj.id] = isVehicle
                    ? this._createVehicleMesh(color, false)
                    : this._createPedestrianMesh();
                this.scene.add(this.meshes[obj.id]);

                const bboxColor = isVehicle ? 0x00ff66 : 0xffcc00;
                const bW = isVehicle ? 4.8 : 0.6;
                const bH = isVehicle ? 2.0 : 1.8;
                const bD = isVehicle ? 2.2 : 0.6;
                this.bboxes[obj.id] = this._createBoundingBox(bboxColor, bW, bH, bD);
                this.scene.add(this.bboxes[obj.id]);
            }

            const mesh = this.meshes[obj.id];
            const bbox = this.bboxes[obj.id];
            const py = isPedestrian ? 0.82 : 0;

            // Smooth lerp NPC positions
            mesh.position.lerp(new THREE.Vector3(obj.x, py, obj.y), 0.35);
            mesh.rotation.y += (-obj.yaw - mesh.rotation.y) * 0.35;

            bbox.position.copy(mesh.position);
            bbox.position.y = isVehicle ? 1.0 : 0.9;
            bbox.rotation.y = mesh.rotation.y;

            // Pedestrian bobbing
            if (isPedestrian) {
                mesh.position.y = py + Math.abs(Math.sin(Date.now() * 0.004 + obj.id)) * 0.08;
            }
        });

        // Cleanup stale objects
        Object.keys(this.meshes).forEach(id => {
            if (!currentIds.has(Number(id))) {
                this.scene.remove(this.meshes[id]);
                this.scene.remove(this.bboxes[id]);
                delete this.meshes[id];
                delete this.bboxes[id];
            }
        });

        this.composer.render();
    }

    renderEmpty() {
        this.composer.render();
    }

    // ─── RESIZE ────────────────────────────────────────────────────────────────

    _bindResize() {
        window.addEventListener('resize', () => {
            this.camera.aspect = window.innerWidth / window.innerHeight;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(window.innerWidth, window.innerHeight);
            this.composer.setSize(window.innerWidth, window.innerHeight);
        });
    }
}
