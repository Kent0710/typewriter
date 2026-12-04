import * as THREE from 'three';
import type { DeviceProfile } from '../utils/deviceProfile';

const SKY_VERT = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldDir = normalize(wp.xyz);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uMoonDir;
  varying vec3 vWorldDir;

  float hash31(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    #ifdef MOBILE_SKY
      const int OCTAVES = 3;
    #else
      const int OCTAVES = 5;
    #endif
    for (int i = 0; i < OCTAVES; i++) {
      v += a * noise2(p);
      p = rot * p * 2.05;
      a *= 0.5;
    }
    return v;
  }

  float starGrid(vec3 dir, float scale, float threshold) {
    vec3 p = dir * scale;
    vec3 id = floor(p);
    vec3 f = fract(p) - 0.5;
    float rnd = hash31(id);
    if (rnd < threshold) return 0.0;
    vec3 offset = (vec3(hash31(id + 1.3), hash31(id + 2.7), hash31(id + 4.1)) - 0.5) * 0.55;
    float d = length(f - offset);
    float twinkle = 0.72 + 0.28 * sin(uTime * (1.8 + rnd * 4.5) + rnd * 40.0);
    return smoothstep(0.16, 0.01, d) * twinkle * smoothstep(threshold, 1.0, rnd);
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float elev = clamp(dir.y, -0.2, 1.0);

    // Deep midnight indigo sky gradient so stars & Milky Way pop vividly
    vec3 zenith = vec3(0.005, 0.010, 0.030);
    vec3 midSky = vec3(0.014, 0.028, 0.068);
    vec3 horizon = vec3(0.032, 0.055, 0.108);
    vec3 sky = mix(horizon, midSky, smoothstep(-0.02, 0.20, elev));
    sky = mix(sky, zenith, smoothstep(0.18, 0.72, elev));

    // Lunar Mie atmospheric scattering halo
    float moonCos = max(0.0, dot(dir, normalize(uMoonDir)));
    float haloWide = pow(moonCos, 8.0) * 0.12;
    float haloCore = pow(moonCos, 46.0) * 0.36;
    sky += vec3(0.28, 0.44, 0.74) * haloWide + vec3(0.75, 0.86, 1.0) * haloCore;

    // Tilted Milky Way galactic band sweeping diagonally across the window sky
    vec3 galAxis = normalize(vec3(0.65, 0.68, -0.34));
    float galDist = abs(dot(dir, galAxis));
    float galBand = exp(-galDist * galDist * 11.0) * smoothstep(-0.05, 0.10, elev);
    vec2 skyUv = dir.xy / (abs(dir.z) + 0.45);
    float mwCloud = fbm(skyUv * 3.4 + vec2(1.4, -0.8));
    float dustRift = smoothstep(0.36, 0.64, fbm(skyUv * 6.8 + vec2(4.2, 2.1)));
    vec3 mwCol = mix(vec3(0.10, 0.17, 0.36), vec3(0.34, 0.28, 0.46), mwCloud) * (1.0 - dustRift * 0.65);
    sky += mwCol * galBand * (0.75 + 1.25 * mwCloud);

    // Multi-tier pinpoint background stars
    float s1 = starGrid(dir, 90.0, 0.956);
    float s2 = starGrid(dir, 165.0, 0.968);
    sky += vec3(0.90, 0.95, 1.0) * s1 * 1.55;
    sky += vec3(1.0, 0.94, 0.82) * s2 * 1.10;
    #ifndef MOBILE_SKY
      float s3 = starGrid(dir, 250.0, 0.976) * (0.5 + galBand * 1.6);
      sky += vec3(0.82, 0.90, 1.0) * s3 * 0.78;
    #endif

    // Drifting translucent moonlit night clouds
    vec2 cloudUv = dir.xz / (max(0.18, dir.y + 0.22)) * 0.85 + vec2(uTime * 0.008, uTime * 0.004);
    float cl = fbm(cloudUv * 2.4);
    float cloudDensity = smoothstep(0.56, 0.84, cl) * smoothstep(-0.02, 0.16, elev) * 0.32;
    vec3 cloudLit = mix(vec3(0.03, 0.05, 0.10), vec3(0.42, 0.55, 0.78), pow(moonCos, 3.0) * 0.85 + 0.15);
    sky = mix(sky, cloudLit, cloudDensity);

    // Distant night-smog horizon haze matching scene FogExp2('#152236') linear color
    float horizonSmog = smoothstep(0.16, -0.06, elev);
    sky = mix(sky, vec3(0.0075, 0.016, 0.037), horizonSmog * 0.92);

    gl_FragColor = vec4(sky, 1.0);
  }
`;

const STAR_VERT = /* glsl */ `
  attribute float aSize;
  attribute float aPhase;
  attribute vec3 aColor;
  uniform float uTime;
  uniform float uPixelRatio;
  varying vec3 vColor;
  varying float vTwinkle;

  void main() {
    vColor = aColor;
    vTwinkle = 0.62 + 0.38 * sin(uTime * (1.4 + mod(aPhase, 3.5)) + aPhase * 12.0);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * uPixelRatio * (72.0 / -mvPos.z);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const STAR_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vTwinkle;

  void main() {
    vec2 uv = gl_PointCoord - 0.5;
    float d = length(uv);
    if (d > 0.5) discard;
    float core = exp(-d * d * 42.0);
    float spike = max(
      exp(-abs(uv.x) * 28.0) * exp(-abs(uv.y) * 6.0),
      exp(-abs(uv.y) * 28.0) * exp(-abs(uv.x) * 6.0)
    ) * 0.45;
    float alpha = (core + spike) * vTwinkle;
    gl_FragColor = vec4(vColor * (1.15 + core * 0.65), alpha);
  }
`;

export class NightSkySystem {
  private readonly skyUniforms: {
    uTime: { value: number };
    uMoonDir: { value: THREE.Vector3 };
  };
  private readonly starUniforms: {
    uTime: { value: number };
    uPixelRatio: { value: number };
  };

  private moonMesh: THREE.Mesh | null = null;
  private meteorLine: THREE.Line | null = null;
  private meteorPos: Float32Array | null = null;
  private meteorMat: THREE.LineBasicMaterial | null = null;
  private meteorTimer = 3.5;
  private meteorActive = false;
  private meteorElapsed = 0;
  private meteorStart = new THREE.Vector3();
  private meteorDir = new THREE.Vector3();

  constructor(scene: THREE.Scene, pixelRatio: number, profile: DeviceProfile) {
    // Positioned cleanly inside the upper-right arched window panes from default camera (0, 2.15, 4.25), behind extended valley
    const moonPos = new THREE.Vector3(13.90, 10.07, -68.00);
    const moonDir = moonPos.clone().normalize();

    this.skyUniforms = {
      uTime: { value: 0 },
      uMoonDir: { value: moonDir },
    };
    this.starUniforms = {
      uTime: { value: 0 },
      uPixelRatio: { value: pixelRatio },
    };

    const skyFrag = profile.skyLowCost ? `#define MOBILE_SKY\n${SKY_FRAG}` : SKY_FRAG;

    // 1. Deep-space procedural dome (Milky Way + clouds + atmospheric Mie glow + horizon smog)
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(95, 32, 24),
      new THREE.ShaderMaterial({
        uniforms: this.skyUniforms,
        vertexShader: SKY_VERT,
        fragmentShader: skyFrag,
        side: THREE.BackSide,
        depthWrite: false,
        fog: false,
      })
    );
    scene.add(dome);

    // 2. Hero Spectral Twinkling Stars
    this.createStarfield(scene, profile.starCount);

    // 3. Detailed Procedural Full Moon + Corona
    this.createDetailedMoon(scene, moonPos, profile);

    // 4. Periodic Shooting Star
    this.createMeteor(scene);
  }

  private createStarfield(scene: THREE.Scene, count: number): void {
    const positions = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    const phases = new Float32Array(count);
    const colors = new Float32Array(count * 3);

    const palette = [
      new THREE.Color('#b6d4ff'), // O/B blue-white
      new THREE.Color('#eef4ff'), // A pure white
      new THREE.Color('#fff5dc'), // F/G warm cream
      new THREE.Color('#ffd39e'), // K soft amber
    ];

    for (let i = 0; i < count; i++) {
      const u = Math.random();
      const v = Math.random();
      const theta = u * Math.PI * 2;
      const phi = Math.acos(0.02 + v * 0.98); // Upper sky hemisphere
      const r = 85.0;

      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.cos(phi);
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);

      const mag = Math.pow(Math.random(), 3.2);
      sizes[i] = 2.2 + mag * 8.5;
      phases[i] = Math.random() * 10.0;

      const c = palette[Math.floor(Math.random() * palette.length)];
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geom.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
    geom.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));

    const stars = new THREE.Points(
      geom,
      new THREE.ShaderMaterial({
        uniforms: this.starUniforms,
        vertexShader: STAR_VERT,
        fragmentShader: STAR_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        fog: false,
      })
    );
    scene.add(stars);
  }

  private createDetailedMoon(scene: THREE.Scene, moonPos: THREE.Vector3, profile: DeviceProfile): void {
    const size = profile.moonTexSize;
    const sScale = size / 1024;
    const albedoCanvas = document.createElement('canvas');
    albedoCanvas.width = size;
    albedoCanvas.height = size;
    const actx = albedoCanvas.getContext('2d')!;

    const buildBump = !profile.isMobile;
    const bumpCanvas = buildBump ? document.createElement('canvas') : null;
    if (bumpCanvas) {
      bumpCanvas.width = size;
      bumpCanvas.height = size;
    }
    const bctx = bumpCanvas ? bumpCanvas.getContext('2d')! : null;

    // Highland base regolith
    actx.fillStyle = '#dad7cf';
    actx.fillRect(0, 0, size, size);
    if (bctx) {
      bctx.fillStyle = '#808080';
      bctx.fillRect(0, 0, size, size);
    }

    // Dark basaltic Lunar Maria (multi-lobe organic basins)
    const mariaSpots = [
      [340, 320, 155, 0.42],
      [440, 380, 130, 0.38],
      [270, 440, 115, 0.36],
      [600, 350, 120, 0.40],
      [680, 450, 95, 0.35],
      [510, 520, 110, 0.32],
      [390, 560, 88, 0.28],
      [740, 330, 72, 0.34],
    ];
    for (const [rx, ry, rr, alpha] of mariaSpots) {
      const mx = rx * sScale;
      const my = ry * sScale;
      const mr = rr * sScale;
      const grad = actx.createRadialGradient(mx, my, mr * 0.15, mx, my, mr);
      grad.addColorStop(0.0, `rgba(74, 78, 86, ${alpha})`);
      grad.addColorStop(0.65, `rgba(92, 95, 102, ${alpha * 0.72})`);
      grad.addColorStop(1.0, 'rgba(130, 130, 130, 0)');
      actx.fillStyle = grad;
      actx.beginPath();
      actx.arc(mx, my, mr, 0, Math.PI * 2);
      actx.fill();

      if (bctx) {
        const bgrad = bctx.createRadialGradient(mx, my, 0, mx, my, mr);
        bgrad.addColorStop(0.0, 'rgba(65, 65, 65, 0.45)');
        bgrad.addColorStop(1.0, 'rgba(128, 128, 128, 0)');
        bctx.fillStyle = bgrad;
        bctx.beginPath();
        bctx.arc(mx, my, mr, 0, Math.PI * 2);
        bctx.fill();
      }
    }

    // Fine regolith stipple
    for (let i = 0; i < profile.moonStipples; i++) {
      const x = Math.random() * size;
      const y = Math.random() * size;
      const r = Math.max(1, (1 + Math.random() * 4) * sScale);
      const light = i % 2 === 0;
      actx.fillStyle = light ? 'rgba(246, 244, 238, 0.08)' : 'rgba(65, 66, 72, 0.09)';
      actx.fillRect(x, y, r, r);
      if (bctx) {
        bctx.fillStyle = light ? 'rgba(210, 210, 210, 0.10)' : 'rgba(55, 55, 55, 0.10)';
        bctx.fillRect(x, y, r, r);
      }
    }

    // Multi-scale impact craters with bright rims & shadowed interiors
    const craterMargin = 60 * sScale;
    const majorThreshold = Math.round(12 * (profile.moonCraters / 95));
    for (let i = 0; i < profile.moonCraters; i++) {
      const cx = craterMargin + Math.random() * (size - craterMargin * 2);
      const cy = craterMargin + Math.random() * (size - craterMargin * 2);
      const cr = (i < majorThreshold ? 16 + Math.random() * 26 : 3 + Math.random() * 11) * sScale;

      const cg = actx.createRadialGradient(cx - cr * 0.18, cy - cr * 0.18, cr * 0.1, cx, cy, cr);
      cg.addColorStop(0.0, 'rgba(72, 74, 80, 0.42)');
      cg.addColorStop(0.72, 'rgba(105, 106, 110, 0.25)');
      cg.addColorStop(0.90, 'rgba(248, 246, 240, 0.45)');
      cg.addColorStop(1.0, 'rgba(248, 246, 240, 0)');
      actx.fillStyle = cg;
      actx.beginPath();
      actx.arc(cx, cy, cr, 0, Math.PI * 2);
      actx.fill();

      if (bctx) {
        const bg = bctx.createRadialGradient(cx, cy, cr * 0.1, cx, cy, cr);
        bg.addColorStop(0.0, 'rgba(38, 38, 38, 0.72)');
        bg.addColorStop(0.80, 'rgba(110, 110, 110, 0.35)');
        bg.addColorStop(0.93, 'rgba(235, 235, 235, 0.65)');
        bg.addColorStop(1.0, 'rgba(128, 128, 128, 0)');
        bctx.fillStyle = bg;
        bctx.beginPath();
        bctx.arc(cx, cy, cr, 0, Math.PI * 2);
        bctx.fill();
      }
    }

    // Tycho-style bright impact crater with radial ejecta rays
    const tx = 485 * sScale;
    const ty = 690 * sScale;
    actx.save();
    actx.strokeStyle = 'rgba(248, 248, 244, 0.22)';
    for (let rIdx = 0; rIdx < 16; rIdx++) {
      const ang = (rIdx / 16) * Math.PI * 2 + (rIdx % 2) * 0.14;
      const len = (110 + (rIdx % 3) * 85) * sScale;
      actx.lineWidth = Math.max(0.8, (1.5 + (rIdx % 3) * 1.4) * sScale);
      actx.beginPath();
      actx.moveTo(tx + Math.cos(ang) * 10 * sScale, ty + Math.sin(ang) * 10 * sScale);
      actx.lineTo(tx + Math.cos(ang) * len, ty + Math.sin(ang) * len);
      actx.stroke();
    }
    actx.fillStyle = 'rgba(255, 253, 248, 0.85)';
    actx.beginPath();
    actx.arc(tx, ty, 11 * sScale, 0, Math.PI * 2);
    actx.fill();
    actx.restore();

    const moonAlbedo = new THREE.CanvasTexture(albedoCanvas);
    moonAlbedo.colorSpace = THREE.SRGBColorSpace;
    const moonBump = bumpCanvas ? new THREE.CanvasTexture(bumpCanvas) : moonAlbedo;

    const moonMat = new THREE.MeshStandardMaterial({
      map: moonAlbedo,
      bumpMap: moonBump,
      bumpScale: bumpCanvas ? 0.08 : 0.05,
      emissive: new THREE.Color('#dce8ff'),
      emissiveMap: moonAlbedo,
      emissiveIntensity: 1.45,
      roughness: 0.92,
      metalness: 0.0,
      fog: false,
    });

    const [segW, segH] = profile.moonSegments;
    const moon = new THREE.Mesh(new THREE.SphereGeometry(4.14, segW, segH), moonMat);
    moon.position.copy(moonPos);
    moon.rotation.y = -Math.PI * 0.55;
    scene.add(moon);
    this.moonMesh = moon;

    // Soft additive Lunar Atmospheric Corona Sprite
    const coronaCanvas = document.createElement('canvas');
    coronaCanvas.width = 256;
    coronaCanvas.height = 256;
    const cctx = coronaCanvas.getContext('2d')!;
    const cgrad = cctx.createRadialGradient(128, 128, 24, 128, 128, 128);
    cgrad.addColorStop(0.0, 'rgba(235, 244, 255, 0.55)');
    cgrad.addColorStop(0.28, 'rgba(165, 198, 245, 0.24)');
    cgrad.addColorStop(0.65, 'rgba(110, 152, 220, 0.06)');
    cgrad.addColorStop(1.0, 'rgba(80, 120, 200, 0.0)');
    cctx.fillStyle = cgrad;
    cctx.fillRect(0, 0, 256, 256);

    const coronaSprite = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: new THREE.CanvasTexture(coronaCanvas),
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        fog: false,
      })
    );
    coronaSprite.position.copy(moonPos).multiplyScalar(1.01);
    coronaSprite.scale.set(25.3, 25.3, 1);
    scene.add(coronaSprite);
  }

  private createMeteor(scene: THREE.Scene): void {
    const pos = new Float32Array(6);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.LineBasicMaterial({
      color: '#dceeff',
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    const line = new THREE.Line(geom, mat);
    line.frustumCulled = false;
    scene.add(line);
    this.meteorLine = line;
    this.meteorPos = pos;
    this.meteorMat = mat;
  }

  public update(dt: number, elapsed: number): void {
    const clampedDt = Math.min(dt, 0.05);
    this.skyUniforms.uTime.value = elapsed;
    this.starUniforms.uTime.value = elapsed;

    if (this.moonMesh) {
      this.moonMesh.rotation.y += clampedDt * 0.002;
    }

    // Periodic shooting star streaking across visible window sky
    if (!this.meteorActive) {
      this.meteorTimer -= clampedDt;
      if (this.meteorTimer <= 0) {
        this.meteorActive = true;
        this.meteorElapsed = 0;
        const startX = -12.0 + Math.random() * 20.0;
        const startY = 14.0 + Math.random() * 8.0;
        this.meteorStart.set(startX, startY, -72.0);
        this.meteorDir.set(1.2 + Math.random() * 0.6, -0.75 - Math.random() * 0.3, 0.0).normalize();
      }
    } else if (this.meteorPos && this.meteorLine && this.meteorMat) {
      this.meteorElapsed += clampedDt;
      const dur = 0.72;
      const u = this.meteorElapsed / dur;
      if (u >= 1.0) {
        this.meteorActive = false;
        this.meteorMat.opacity = 0;
        this.meteorTimer = 6.5 + Math.random() * 5.0;
      } else {
        const dist = u * 32.0;
        const tailLen = 5.2 * Math.sin(u * Math.PI);
        const hx = this.meteorStart.x + this.meteorDir.x * dist;
        const hy = this.meteorStart.y + this.meteorDir.y * dist;
        const hz = this.meteorStart.z;
        this.meteorPos[0] = hx;
        this.meteorPos[1] = hy;
        this.meteorPos[2] = hz;
        this.meteorPos[3] = hx - this.meteorDir.x * tailLen;
        this.meteorPos[4] = hy - this.meteorDir.y * tailLen;
        this.meteorPos[5] = hz;
        (this.meteorLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
        this.meteorMat.opacity = Math.sin(u * Math.PI) * 0.9;
      }
    }
  }
}
