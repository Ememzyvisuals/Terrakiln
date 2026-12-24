import * as THREE from 'three';
import { MapControls } from 'three/addons/controls/MapControls.js';
import { Sky } from 'three/addons/objects/Sky.js';
import type { BuildOutput, Pack } from '../worker/build';
import { applyPackTextures, makeOpenings, makeProps } from './detail';

export type Light = 'day' | 'sunset' | 'night';
export type CameraView = 'top' | 'angled' | 'street';

const MOVE_KEYS = ['w', 'a', 's', 'd', 'q', 'e', 'r', 'f', 'shift', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright', 'pageup', 'pagedown'];

export interface ViewerStats { triangles: number; calls: number; fps: number }

export class Viewer {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: THREE.PerspectiveCamera;
  controls: MapControls;
  place = new THREE.Group();
  extras = new THREE.Group();
  private sky = new Sky();
  private dome = new THREE.Mesh(
    new THREE.SphereGeometry(40000, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: { top: { value: new THREE.Color() }, mid: { value: new THREE.Color() }, bottom: { value: new THREE.Color() } },
      vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
      fragmentShader: 'uniform vec3 top; uniform vec3 mid; uniform vec3 bottom; varying vec3 vP; void main(){ float h = vP.y; vec3 c = h > 0.0 ? mix(mid, top, pow(clamp(h,0.0,1.0),0.55)) : mix(mid, bottom, clamp(-h*4.0,0.0,1.0)); gl_FragColor = vec4(c,1.0);\n#include <colorspace_fragment>\n}',
    }),
  );
  private sun = new THREE.DirectionalLight(0xffffff, 3);
  private hemi = new THREE.HemisphereLight(0xdfe9ff, 0x6b5a45, 0.8);
  private pmrem: THREE.PMREMGenerator;
  private envRT: THREE.WebGLRenderTarget | null = null;
  private size: [number, number] = [1000, 1000];
  private frames = 0; private last = performance.now(); fps = 0;
  private raf = 0;
  private mats: Record<string, THREE.MeshStandardMaterial>;
  private litGlass: THREE.MeshStandardMaterial | null = null;
  private lodUpdate: ((eye: THREE.Vector3) => void) | null = null;
  private lodAt = 0;
  private propUpdate: ((eye: THREE.Vector3, force?: boolean) => void) | null = null;
  windowsForExport: (() => THREE.Group) | null = null;
  private keys = new Set<string>();
  private lastT = performance.now();
  /** Called when the scene's layers change (after the models load), with each top-level name. */
  onLayers?: (names: string[]) => void;
  light: Light = 'day';
  autoRotate = false;
  onStats?: (s: ViewerStats) => void;
  /** Called every frame before render; the film player drives the camera through it. */
  beforeRender?: (t: number) => void;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.6;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(this.renderer.domElement);
    this.camera = new THREE.PerspectiveCamera(42, 1, 1, 60000);
    this.controls = new MapControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.screenSpacePanning = false;
    // like any 3D viewer: drag to turn, right drag to slide, scroll or pinch to zoom towards the cursor
    this.controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    this.controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
    this.controls.zoomToCursor = true;
    this.controls.minDistance = 2; this.controls.maxDistance = 20000;
    const typing = (e: KeyboardEvent) => { const t = e.target as HTMLElement; return t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable); };
    window.addEventListener('keydown', (e) => { if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return; const k = e.key.toLowerCase(); if (MOVE_KEYS.includes(k)) { this.keys.add(k); if (k.startsWith('arrow') || k === ' ') e.preventDefault(); } });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener('blur', () => this.keys.clear());
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.sky.scale.setScalar(45000);
    this.dome.renderOrder = -1; this.dome.frustumCulled = false;
    this.scene.add(this.dome, this.sun, this.sun.target, this.hemi, this.place, this.extras);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.6;
    const std = (o: THREE.MeshStandardMaterialParameters) => new THREE.MeshStandardMaterial({ vertexColors: true, ...o });
    this.mats = {
      ground: std({ roughness: 1 }),
      wall: std({ roughness: 0.9 }),
      plain: std({ roughness: 0.9 }),
      roof: std({ roughness: 0.62, metalness: 0.25 }),
      roof_rust: std({ roughness: 0.7, metalness: 0.35 }),
      roof_galv: std({ roughness: 0.45, metalness: 0.6 }),
      roof_flat: std({ roughness: 0.92 }),
      sand: std({ roughness: 1, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }),
      road: std({ roughness: 0.92, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
      rail: std({ roughness: 0.8, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3 }),
      paved: std({ roughness: 0.95, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }),
      green: std({ roughness: 1, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }),
      water: std({ roughness: 0.08, metalness: 0.2, envMapIntensity: 1.4 }),
      base: std({ roughness: 0.9 }),
    };
    for (const [k, m] of Object.entries(this.mats)) m.name = k;
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.setLight('day');
    this.camera.position.set(600, 700, 900);
    this.loop();
  }

  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%'; this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  private scan: THREE.Mesh | null = null;
  private riseStart = 0;

  /** While data loads: a glowing survey grid over the area with a sweep running across it. */
  showScan(size: [number, number]) {
    this.hideScan();
    this.clear(this.place);
    this.size = size;
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      uniforms: { t: { value: 0 }, size: { value: new THREE.Vector2(size[0], size[1]) } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
      fragmentShader: `uniform float t; uniform vec2 size; varying vec2 vUv;
        void main(){
          vec2 m = vUv * size;
          vec2 g = abs(fract(m / 25.0 - 0.5) - 0.5) / fwidth(m / 25.0);
          float grid = 1.0 - min(min(g.x, g.y), 1.0);
          vec2 g2 = abs(fract(m / 100.0 - 0.5) - 0.5) / fwidth(m / 100.0);
          float major = 1.0 - min(min(g2.x, g2.y), 1.0);
          float sweep = fract(t * 0.35);
          float band = exp(-pow((vUv.y - sweep) * 14.0, 2.0));
          float edge = max(step(vUv.x, 0.004) + step(0.996, vUv.x), step(vUv.y, 0.004) + step(0.996, vUv.y));
          vec3 col = vec3(1.0, 0.55, 0.2);
          float a = grid * 0.16 + major * 0.32 + band * 0.28 * (0.4 + major + grid) + edge * 0.9;
          gl_FragColor = vec4(col * a, a);
        }`,
    });
    mat.extensions = { derivatives: true } as never;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(size[0], size[1]), mat);
    m.rotation.x = -Math.PI / 2; m.position.y = 0.5;
    this.scan = m; this.scene.add(m);
    this.view('angled');
  }
  hideScan() {
    if (!this.scan) return;
    this.scene.remove(this.scan); this.scan.geometry.dispose(); (this.scan.material as THREE.Material).dispose(); this.scan = null;
  }

  private version = 0;
  out: BuildOutput | null = null;
  setPlace(out: BuildOutput, rise = true, resetView = rise, pack: Pack | null = null) {
    this.hideScan();
    this.clear(this.place);
    const version = ++this.version;
    this.out = out;
    applyPackTextures(this.mats, pack);
    if (rise) { this.riseStart = performance.now(); this.place.scale.y = 0.001; }
    this.size = out.size;
    for (const l of out.layers) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(l.mesh.positions, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(l.mesh.normals, 3));
      g.setAttribute('color', new THREE.BufferAttribute(l.mesh.colors, 3));
      g.setAttribute('uv', new THREE.BufferAttribute(l.mesh.uvs, 2));
      g.computeBoundingSphere();
      const m = new THREE.Mesh(g, this.mats[l.material]);
      m.name = l.name;
      m.castShadow = ['wall', 'roof', 'base'].includes(l.material) || l.name === 'Roads';
      m.receiveShadow = true;
      this.place.add(m);
    }
    if (out.trees.length) this.place.add(this.makeTrees(out.trees));
    const op = makeOpenings(out.openings, pack);
    this.litGlass = op?.litGlass || null;
    this.lodUpdate = op?.update || null; this.lodAt = 0;
    this.windowsForExport = op?.full || null;
    if (op) this.place.add(op.group);
    const names = () => this.place.children.map((c) => c.name);
    this.onLayers?.(names());
    this.propUpdate = null;
    makeProps(out.props).then(({ groups, update, full }) => {
      if (version !== this.version) return;
      for (const g of groups) { g.userData.full = full; this.place.add(g); }
      this.propUpdate = update; update(this.camera.position, true);
      this.onLayers?.(names());
    });
    const span = Math.max(out.size[0], out.size[1]);
    const cam = this.sun.shadow.camera;
    cam.left = cam.bottom = -span * 0.75; cam.right = cam.top = span * 0.75;
    cam.near = 1; cam.far = span * 4; cam.updateProjectionMatrix();
    this.scene.fog = new THREE.Fog(0xcfe0ef, span * 2.2, span * 7);
    this.setLight(this.light);
    if (resetView) this.view('angled');
  }

  private makeTrees(t: Float32Array) {
    const n = t.length / 4;
    const group = new THREE.Group(); group.name = 'Trees';
    const trunkG = new THREE.CylinderGeometry(0.18, 0.28, 3, 6); trunkG.translate(0, 1.5, 0);
    const crownG = new THREE.IcosahedronGeometry(2.4, 1); crownG.scale(1, 0.85, 1); crownG.translate(0, 4.2, 0);
    const trunk = new THREE.InstancedMesh(trunkG, new THREE.MeshStandardMaterial({ color: 0x5a4636, roughness: 1 }), n);
    const crown = new THREE.InstancedMesh(crownG, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, flatShading: true }), n);
    trunk.name = 'Tree trunks'; crown.name = 'Tree crowns';
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3(), c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const k = t[i * 4 + 3];
      q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), i * 2.39);
      s.set(k, k * (0.9 + (i % 5) * 0.06), k); p.set(t[i * 4], t[i * 4 + 1], t[i * 4 + 2]);
      m.compose(p, q, s); trunk.setMatrixAt(i, m); crown.setMatrixAt(i, m);
      c.setHSL(0.24 + (i % 7) * 0.012, 0.42, 0.24 + (i % 4) * 0.035); crown.setColorAt(i, c);
    }
    for (const x of [trunk, crown]) { x.castShadow = true; x.receiveShadow = true; group.add(x); }
    return group;
  }

  setLight(l: Light) {
    this.light = l;
    const u = this.sky.material.uniforms;
    const elev = l === 'day' ? 48 : l === 'sunset' ? 4 : -8;
    const az = l === 'day' ? 140 : 250;
    const phi = THREE.MathUtils.degToRad(90 - elev), theta = THREE.MathUtils.degToRad(az);
    const dir = new THREE.Vector3().setFromSphericalCoords(1, phi, theta);
    u.sunPosition.value.copy(dir);
    u.turbidity.value = l === 'sunset' ? 6 : 1.6; u.rayleigh.value = l === 'sunset' ? 2.6 : 3.2;
    u.mieCoefficient.value = l === 'sunset' ? 0.006 : 0.003; u.mieDirectionalG.value = 0.8;
    const span = Math.max(this.size[0], this.size[1]);
    if (l === 'night') {
      this.sun.position.set(-0.4, 0.8, 0.3).multiplyScalar(span);
      this.sun.color.set(0x9fb4e0); this.sun.intensity = 0.7;
      this.hemi.color.set(0x4a5d92); this.hemi.groundColor.set(0x2a2018); this.hemi.intensity = 1.3;
      this.renderer.toneMappingExposure = 1.0;
      if (this.litGlass) this.litGlass.emissiveIntensity = 2.2;
      this.setDome(0x0a1124, 0x1a2440, 0x0c1120); this.scene.background = null;
    } else {
      const sp = dir.clone(); if (sp.y < 0.06) sp.y = 0.06;
      this.sun.position.copy(sp.normalize().multiplyScalar(span * 1.2));
      this.sun.color.set(l === 'sunset' ? 0xffb072 : 0xfff4e5); this.sun.intensity = l === 'sunset' ? 3.6 : 4.6;
      this.hemi.color.set(l === 'sunset' ? 0xffc9a0 : 0xdfe9ff); this.hemi.groundColor.set(0x6b5a45); this.hemi.intensity = l === 'sunset' ? 0.8 : 1.15;
      this.renderer.toneMappingExposure = l === 'sunset' ? 0.72 : 0.6;
      if (this.litGlass) this.litGlass.emissiveIntensity = 0;
      if (l === 'sunset') this.setDome(0x34416e, 0xf2a774, 0xb98a72); else this.setDome(0x3f7fcf, 0xcfe0ef, 0xaebccb);
      this.scene.background = null;
    }
    // light the materials from the sky itself
    this.envRT?.dispose();
    const envScene = new THREE.Scene();
    if (l === 'night') envScene.background = new THREE.Color(0x10162a); else envScene.add(this.sky);
    this.envRT = this.pmrem.fromScene(envScene, 0, 1, 60000);
    envScene.remove(this.sky);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = l === 'night' ? 0.5 : 0.8;
  }

  private setDome(top: number, mid: number, bottom: number) {
    const u = (this.dome.material as THREE.ShaderMaterial).uniforms;
    u.top.value.set(top); u.mid.value.set(mid); u.bottom.value.set(bottom);
    if (this.scene.fog) (this.scene.fog as THREE.Fog).color.set(mid);
  }

  view(v: CameraView) {
    const span = Math.max(this.size[0], this.size[1]);
    const t = new THREE.Vector3(0, 0, 0);
    if (v === 'top') this.camera.position.set(0, span * 1.25, 0.01);
    else if (v === 'angled') this.camera.position.set(span * 0.55, span * 0.55, span * 0.75);
    else {
      const at = (x: number, z: number) => {
        const hit = new THREE.Raycaster(new THREE.Vector3(x, 5000, z), new THREE.Vector3(0, -1, 0)).intersectObjects(this.place.children.filter((c) => c.name === 'Ground'), true)[0];
        return hit ? hit.point.y : 0;
      };
      const x = span * 0.18, z = span * 0.22;
      this.camera.position.set(x, at(x, z) + 22, z);
      t.set(0, at(0, 0) + 8, 0);
    }
    this.controls.target.copy(t);
    this.controls.update();
  }

  addModel(obj: THREE.Object3D) { this.extras.add(obj); }

  get canvas() { return this.renderer.domElement; }
  get span() { return Math.max(this.size[0], this.size[1]); }

  /** Renders one frame from a given camera, at a fixed size, for the film recorder. */
  renderShot(pos: THREE.Vector3, target: THREE.Vector3, w: number, h: number) {
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.camera.position.copy(pos); this.camera.lookAt(target);
    this.lodUpdate?.(pos); this.propUpdate?.(pos);
    this.renderer.render(this.scene, this.camera);
  }
  endShots() {
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    this.resize();
  }
  paused = false;

  private clear(g: THREE.Group) {
    for (const c of [...g.children]) {
      g.remove(c);
      c.traverse((o) => { if ((o as THREE.Mesh).geometry) (o as THREE.Mesh).geometry.dispose(); });
    }
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    if (this.paused) return;
    if (this.scan) (this.scan.material as THREE.ShaderMaterial).uniforms.t.value = now / 1000;
    if (this.riseStart) {
      const k = Math.min(1, (now - this.riseStart) / 1600);
      this.place.scale.y = 1 - Math.pow(1 - k, 3);
      if (k >= 1) { this.riseStart = 0; this.place.scale.y = 1; }
    }
    const dt = Math.min(0.1, (now - this.lastT) / 1000); this.lastT = now;
    if (this.keys.size && !this.beforeRender) this.fly(dt);
    this.beforeRender?.(now);
    if (this.autoRotate) {
      const a = 0.0016;
      const p = this.camera.position.clone().sub(this.controls.target);
      p.applyAxisAngle(new THREE.Vector3(0, 1, 0), a);
      this.camera.position.copy(this.controls.target).add(p);
    }
    this.controls.update();
    if (now - this.lodAt > 250) { this.lodAt = now; this.lodUpdate?.(this.camera.position); this.propUpdate?.(this.camera.position); }
    this.renderer.render(this.scene, this.camera);
    this.frames++;
    if (now - this.last > 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.last));
      this.frames = 0; this.last = now;
      this.onStats?.({ triangles: this.renderer.info.render.triangles, calls: this.renderer.info.render.calls, fps: this.fps });
    }
  };

  /** One frame on demand (tests and stills): refreshes the near detail, then draws. */
  renderOnce() {
    this.controls.update();
    this.lodUpdate?.(this.camera.position); this.propUpdate?.(this.camera.position, true);
    if (this.riseStart) { this.riseStart = 0; this.place.scale.y = 1; }
    this.renderer.render(this.scene, this.camera);
  }

  /** WASD or arrows move, Q and E turn, R and F go up and down; Shift goes faster. */
  private fly(dt: number) {
    const k = this.keys, c = this.camera, t = this.controls.target;
    const dist = c.position.distanceTo(t);
    const speed = Math.max(12, dist * 0.9) * (k.has('shift') ? 3 : 1) * dt;
    const fwd = new THREE.Vector3().subVectors(t, c.position).setY(0);
    if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1).applyQuaternion(c.quaternion).setY(0);
    fwd.normalize();
    const right = new THREE.Vector3(-fwd.z, 0, fwd.x);
    const mv = new THREE.Vector3();
    if (k.has('w') || k.has('arrowup')) mv.add(fwd);
    if (k.has('s') || k.has('arrowdown')) mv.sub(fwd);
    if (k.has('d') || k.has('arrowright')) mv.add(right);
    if (k.has('a') || k.has('arrowleft')) mv.sub(right);
    if (k.has('r') || k.has('pageup')) mv.y += 1;
    if (k.has('f') || k.has('pagedown')) mv.y -= 1;
    if (mv.lengthSq()) { mv.normalize().multiplyScalar(speed); c.position.add(mv); t.add(mv); }
    const turn = (k.has('q') ? 1 : 0) - (k.has('e') ? 1 : 0);
    if (turn) { const off = c.position.clone().sub(t).applyAxisAngle(new THREE.Vector3(0, 1, 0), turn * 1.4 * dt); c.position.copy(t).add(off); }
    if (c.position.y < t.y + 1.5) c.position.y = t.y + 1.5;
  }

  dispose() { cancelAnimationFrame(this.raf); this.renderer.dispose(); }
}
