import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { TypewriterController } from './typewriter/TypewriterController';
import { CottageEnvironment } from './scene/CottageEnvironment';
import { NightSkySystem } from './scene/NightSkySystem';
import { AtmosphericEffects, createNightCottageEnvironment } from './scene/CinematicLighting';
import { getDeviceProfile } from './utils/deviceProfile';

const CinematicGradeShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
    uResolution: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uTime;
    uniform vec2 uResolution;
    varying vec2 vUv;

    float rand2(vec2 co) {
      vec3 p3 = fract(vec3(co.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    void main() {
      vec2 centered = vUv - 0.5;
      float dist2 = dot(centered, centered);

      vec2 caOffset = centered * dist2 * 0.0018;
      float r = texture2D(tDiffuse, vUv + caOffset).r;
      float g = texture2D(tDiffuse, vUv).g;
      float b = texture2D(tDiffuse, vUv - caOffset).b;
      vec3 col = vec3(r, g, b);

      // Aspect-corrected radial focus gradient centered on the typewriter subject (balanced cinematic vignette)
      float aspect = uResolution.x / max(uResolution.y, 1.0);
      vec2 focusDelta = (vUv - vec2(0.5, 0.42)) * vec2(mix(1.0, aspect, 0.24), 1.08);
      float focusDist = length(focusDelta);
      float focusMask = pow(smoothstep(0.95, 0.28, focusDist), 1.15);
      col *= mix(0.32, 1.04, focusMask);

      // Full-scene 35mm screen-space film grain (fine pixel + coarse emulsion clump at 24 fps)
      float frameSeed = floor(uTime * 24.0) * 19.73;
      float gFine = rand2(gl_FragCoord.xy + vec2(frameSeed, frameSeed * 0.618));
      float gClump = rand2(floor(gl_FragCoord.xy * 0.65) + vec2(frameSeed * 1.37, frameSeed * 0.41));
      float filmNoise = (gFine * 0.55 + gClump * 0.45) - 0.5;
      float luma = dot(col, vec3(0.299, 0.587, 0.114));
      float grain = filmNoise * 0.105 * (1.0 - luma * 0.18);
      col = clamp(col + grain, 0.0, 1.0);

      gl_FragColor = vec4(col, 1.0);
    }
  `,
};

const profile = getDeviceProfile();
const canvas = document.getElementById('scene') as HTMLCanvasElement;
const pixelRatio = Math.min(window.devicePixelRatio || 1, profile.maxPixelRatio);
let viewW = window.innerWidth;
let viewH = window.innerHeight;

const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: profile.isMobile ? 'default' : 'high-performance',
});
renderer.setPixelRatio(pixelRatio);
renderer.setSize(viewW, viewH);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = profile.isMobile ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
if (!profile.shadowAutoUpdate) {
  renderer.shadowMap.autoUpdate = false;
}

const scene = new THREE.Scene();
scene.background = new THREE.Color('#09111f');
scene.fog = new THREE.FogExp2('#152236', 0.0255);

scene.environment = createNightCottageEnvironment(renderer);
scene.environmentIntensity = 0.65;

const getActiveFov = (w: number, h: number): number =>
  profile.isMobile && w / Math.max(h, 1) < 0.85 ? profile.portraitFov : 44;

const camera = new THREE.PerspectiveCamera(
  getActiveFov(viewW, viewH),
  viewW / viewH,
  0.1,
  150
);
if (profile.isMobile && viewW / Math.max(viewH, 1) < 0.85) {
  camera.position.set(0.0, 2.75, 6.60);
} else {
  camera.position.set(0.0, 2.15, 4.25);
}

const controls = new OrbitControls(camera, canvas);
controls.target.set(0.0, 1.24, -0.45);
controls.enableDamping = true;
controls.dampingFactor = profile.isMobile ? 0.09 : 0.065;
if (profile.isMobile) {
  controls.rotateSpeed = 0.72;
}
controls.enablePan = false;
controls.minDistance = profile.minDistance;
controls.maxDistance = profile.maxDistance;
controls.minAzimuthAngle = -profile.maxAzimuth;
controls.maxAzimuthAngle = profile.maxAzimuth;
controls.minPolarAngle = Math.PI * 0.14;
controls.maxPolarAngle = Math.PI * 0.46;

const updateMobileOrbitBounds = (): void => {
  const dist = Math.max(camera.position.distanceTo(controls.target), 0.1);
  const safeAz = Math.min(profile.maxAzimuth, Math.asin(Math.min(1, 4.35 / dist)));
  controls.minAzimuthAngle = -safeAz;
  controls.maxAzimuthAngle = safeAz;

  const maxCosPolar = Math.min(Math.cos(Math.PI * 0.14), (5.85 - controls.target.y) / dist);
  controls.minPolarAngle = Math.acos(Math.max(0.1, Math.min(1, maxCosPolar)));
};

if (profile.isMobile) {
  updateMobileOrbitBounds();
}
controls.update();

const hemiLight = new THREE.HemisphereLight('#5c7eb2', '#331e10', 0.50);
scene.add(hemiLight);

const warmKeyLight = new THREE.DirectionalLight('#ffb66e', 2.0);
warmKeyLight.position.set(-2.8, 4.2, 3.0);
warmKeyLight.castShadow = true;
warmKeyLight.shadow.mapSize.set(profile.shadowMapSize, profile.shadowMapSize);
warmKeyLight.shadow.camera.near = 1.0;
warmKeyLight.shadow.camera.far = 14.0;
warmKeyLight.shadow.camera.left = -4.4;
warmKeyLight.shadow.camera.right = 4.4;
warmKeyLight.shadow.camera.top = 4.4;
warmKeyLight.shadow.camera.bottom = -4.4;
warmKeyLight.shadow.bias = -0.0002;
warmKeyLight.shadow.normalBias = 0.025;
scene.add(warmKeyLight);

const lunarRimLight = new THREE.DirectionalLight('#9bc4ff', 1.25);
lunarRimLight.position.set(2.6, 5.2, -7.5);
scene.add(lunarRimLight);

const nightSky = new NightSkySystem(scene, pixelRatio, profile);
const atmosphere = new AtmosphericEffects(scene, profile.dustCount);

const maxAniso = renderer.capabilities.getMaxAnisotropy();
const typewriter = new TypewriterController(maxAniso, profile);
const cottage = new CottageEnvironment();

// Conditional rendering pipeline:
// - Desktop: full HalfFloat MSAA EffectComposer (UnrealBloom + ACES Output + Vignette/Grain/CA)
// - Mobile: direct WebGLRender single pass + lightweight clip-space radial vignette quad
let composer: EffectComposer | null = null;
let bloomPass: UnrealBloomPass | null = null;
let gradePass: ShaderPass | null = null;
let mobileVignetteMat: THREE.ShaderMaterial | null = null;

if (profile.usePostProcessing) {
  const renderTarget = new THREE.WebGLRenderTarget(
    window.innerWidth * pixelRatio,
    window.innerHeight * pixelRatio,
    {
      type: THREE.HalfFloatType,
      samples: renderer.capabilities.isWebGL2 ? 4 : 0,
    }
  );
  composer = new EffectComposer(renderer, renderTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(window.innerWidth, window.innerHeight);

  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  bloomPass = new UnrealBloomPass(
    new THREE.Vector2(Math.floor(window.innerWidth * 0.5), Math.floor(window.innerHeight * 0.5)),
    0.13,
    0.35,
    1.35
  );
  composer.addPass(bloomPass);

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  gradePass = new ShaderPass(CinematicGradeShader);
  gradePass.uniforms.uResolution.value.set(
    window.innerWidth * pixelRatio,
    window.innerHeight * pixelRatio
  );
  composer.addPass(gradePass);
} else {
  mobileVignetteMat = new THREE.ShaderMaterial({
    uniforms: {
      uAspect: { value: window.innerWidth / Math.max(window.innerHeight, 1) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uAspect;
      varying vec2 vUv;
      void main() {
        vec2 focusDelta = (vUv - vec2(0.5, 0.42)) * vec2(mix(1.0, uAspect, 0.24), 1.08);
        float focusDist = length(focusDelta);
        float focusMask = pow(smoothstep(0.95, 0.28, focusDist), 1.15);
        float darkAlpha = (1.0 - focusMask) * 0.68;
        gl_FragColor = vec4(0.0, 0.0, 0.0, darkAlpha);
      }
    `,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
    toneMapped: false,
  });
  const vigMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mobileVignetteMat);
  vigMesh.frustumCulled = false;
  vigMesh.renderOrder = 999;
  scene.add(vigMesh);
}

const renderFrame = (): void => {
  if (composer) {
    composer.render();
  } else {
    renderer.render(scene, camera);
  }
};

const unlockAudio = (): void => {
  typewriter.unlockAudio();
};
for (const ev of ['pointerdown', 'touchstart', 'touchend', 'click', 'keydown'] as const) {
  window.addEventListener(ev, unlockAudio, { capture: true, passive: true });
}
document.addEventListener('visibilitychange', () => {
  typewriter.onVisibilityChange(document.visibilityState === 'visible');
});

window.addEventListener('keydown', (e) => typewriter.onKeyDown(e));
window.addEventListener('keyup', (e) => typewriter.onKeyUp(e));

// Throttled 3D raycast click & hover feedback (zero raycasting during touch/mouse drag)
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let pointerDownPos = { x: 0, y: 0 };
let pointerMoved = false;
let isPointerDown = false;
const tapDistSq = profile.isMobile ? 64 : 36;

canvas.addEventListener('pointerdown', (e) => {
  isPointerDown = true;
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

canvas.addEventListener('pointercancel', () => {
  isPointerDown = false;
});

canvas.addEventListener('pointerup', (e) => {
  isPointerDown = false;
  const dx = e.clientX - pointerDownPos.x;
  const dy = e.clientY - pointerDownPos.y;
  if (dx * dx + dy * dy > tapDistSq) return;

  pointerNDC.x = (e.clientX / viewW) * 2 - 1;
  pointerNDC.y = -(e.clientY / viewH) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);

  if (typewriter.isReadingPage()) {
    const readHits = raycaster.intersectObjects(typewriter.getReadingInteractables(), false);
    typewriter.handleReadingClick(readHits.length > 0 ? readHits[0].object : null);
    return;
  }

  const hits = raycaster.intersectObjects(typewriter.getInteractables(), true);
  if (hits.length > 0) {
    typewriter.handleRaycastClick(hits[0].object);
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (profile.isMobile || e.pointerType === 'touch' || isPointerDown || e.buttons !== 0) {
    return;
  }
  pointerNDC.x = (e.clientX / viewW) * 2 - 1;
  pointerNDC.y = -(e.clientY / viewH) * 2 + 1;
  pointerMoved = true;
});

canvas.addEventListener(
  'wheel',
  (e) => {
    if (typewriter.isReadingPage()) {
      e.preventDefault();
      typewriter.stepReadingPage(e.deltaY > 0 ? 1 : -1);
    }
  },
  { passive: false }
);

window.addEventListener('resize', () => {
  viewW = window.innerWidth;
  viewH = window.innerHeight;
  const dpr = renderer.getPixelRatio();
  camera.fov = getActiveFov(viewW, viewH);
  camera.aspect = viewW / viewH;
  camera.updateProjectionMatrix();
  renderer.setSize(viewW, viewH);
  if (composer && bloomPass && gradePass) {
    composer.setSize(viewW, viewH);
    bloomPass.setSize(Math.floor(viewW * 0.5), Math.floor(viewH * 0.5));
    gradePass.uniforms.uResolution.value.set(viewW * dpr, viewH * dpr);
  }
  if (mobileVignetteMat) {
    mobileVignetteMat.uniforms.uAspect.value = viewW / Math.max(viewH, 1);
  }
});

let lastTime = performance.now();
let smoothDt = 1 / 60;
let wasMechanicallyActive = false;
let shadowFrameSkip = 0;

function animate(now: number): void {
  requestAnimationFrame(animate);
  const rawDt = Math.min(0.05, Math.max(0.0001, (now - lastTime) * 0.001));
  smoothDt = smoothDt * 0.35 + rawDt * 0.65;
  const elapsed = now * 0.001;
  lastTime = now;

  if (pointerMoved) {
    pointerMoved = false;
    raycaster.setFromCamera(pointerNDC, camera);
    if (typewriter.isReadingPage()) {
      const readHits = raycaster.intersectObjects(typewriter.getReadingInteractables(), false);
      const hitObj = readHits.length > 0 ? readHits[0].object : null;
      typewriter.handleHoverObject(hitObj);
      canvas.style.cursor = 'pointer';
    } else {
      const hits = raycaster.intersectObjects(typewriter.getInteractables(), true);
      const hitObj = hits.length > 0 ? hits[0].object : null;
      const actionable = typewriter.handleHoverObject(hitObj);
      canvas.style.cursor = actionable ? 'pointer' : 'grab';
    }
  }

  typewriter.update(smoothDt, camera);
  cottage.update(smoothDt, elapsed);
  nightSky.update(smoothDt, elapsed);
  atmosphere.update(elapsed);
  if (gradePass) {
    gradePass.uniforms.uTime.value = elapsed;
  }

  if (!profile.shadowAutoUpdate) {
    const isMech = typewriter.isMechanicallyActive();
    if (isMech) {
      if (shadowFrameSkip === 0) {
        renderer.shadowMap.needsUpdate = true;
      }
      shadowFrameSkip = (shadowFrameSkip + 1) & 1;
    } else if (wasMechanicallyActive) {
      renderer.shadowMap.needsUpdate = true;
      shadowFrameSkip = 0;
    }
    wasMechanicallyActive = isMech;
  }

  if (profile.isMobile) {
    updateMobileOrbitBounds();
  }
  controls.update();
  renderFrame();
}

const loaderEl = document.getElementById('loader');
const loaderFill = document.getElementById('loader-fill');
const setLoadProgress = (pct: number): void => {
  if (loaderFill) loaderFill.style.width = `${pct}%`;
};

async function initApp(): Promise<void> {
  setLoadProgress(20);
  const sharedDraco = new DRACOLoader();
  sharedDraco.setDecoderPath('/draco/');
  sharedDraco.setWorkerLimit(profile.dracoWorkerLimit);

  await Promise.all([
    typewriter.load(scene, renderer, sharedDraco),
    cottage.load(scene, maxAniso, profile, sharedDraco),
  ]);
  sharedDraco.dispose();
  setLoadProgress(65);

  typewriter.bindEnvironment(
    scene,
    cottage.getSparePaperMesh(),
    cottage.getSparePaperAnchor(),
    (reading) => {
      controls.enabled = !reading;
    }
  );

  // Precompile shaders & warm up render targets behind the loader before revealing the scene
  const rWithCompile = renderer as THREE.WebGLRenderer & {
    compileAsync?: (s: THREE.Scene, c: THREE.Camera) => Promise<void>;
  };
  if (typeof rWithCompile.compileAsync === 'function') {
    await rWithCompile.compileAsync(scene, camera);
  } else {
    renderer.compile(scene, camera);
  }
  setLoadProgress(88);

  typewriter.update(1 / 60, camera);
  cottage.update(1 / 60, 0);
  nightSky.update(1 / 60, 0);
  atmosphere.update(0);
  controls.update();
  renderer.shadowMap.needsUpdate = true;
  for (let i = 0; i < profile.warmupFrames; i++) {
    renderFrame();
  }
  setLoadProgress(100);

  lastTime = performance.now();
  requestAnimationFrame(animate);

  if (loaderEl) {
    loaderEl.classList.add('is-hidden');
    window.setTimeout(() => loaderEl.remove(), 520);
  }
}

void initApp();
