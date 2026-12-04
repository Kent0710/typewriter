import * as THREE from 'three';

const FLAME_VERT = /* glsl */ `
  varying vec2 vUv;
  uniform float uTime;
  uniform float uScale;
  uniform float uSway;
  uniform float uStretch;

  void main() {
    vUv = uv;
    vec3 worldCenter = (modelMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 toCam = normalize(cameraPosition - worldCenter);
    vec3 camUp = normalize(vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]));
    vec3 upVec = normalize(mix(vec3(0.0, 1.0, 0.0), camUp, 0.18));
    vec3 rightVec = normalize(cross(upVec, toCam));
    upVec = cross(toCam, rightVec);

    float h = position.y;
    float wScale = 0.25 * uScale;
    float hScale = 0.37 * uScale * uStretch;

    float microBend = sin(uTime * 8.4 + h * 5.2) * 0.018 + sin(uTime * 15.1 + h * 9.0) * 0.009;
    float latOffset = position.x * wScale + (uSway * 0.095 + microBend * uScale) * (h * h);
    float vertOffset = h * hScale;

    vec3 worldPos = worldCenter + rightVec * latOffset + upVec * vertOffset;
    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
  }
`;

const FLAME_FRAG = /* glsl */ `
  varying vec2 vUv;
  uniform float uTime;
  uniform float uSeed;
  uniform float uIntensity;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float vnoise(vec2 p) {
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
    v += 0.55 * vnoise(p);
    v += 0.30 * vnoise(p * 2.07 + 1.3);
    v += 0.15 * vnoise(p * 4.19 - 2.1);
    return v;
  }

  void main() {
    float u = (vUv.x - 0.5) * 2.0;
    float v = vUv.y;

    float tFlow = uTime * 3.6 + uSeed * 7.1;
    float rise1 = fbm(vec2(u * 2.6 + uSeed, v * 3.8 - tFlow));
    float rise2 = fbm(vec2(u * 5.2 + 3.1, v * 6.8 - tFlow * 1.65));
    float warp = (rise1 - 0.5) * 0.26 + (rise2 - 0.5) * 0.12;
    float uWarped = u + warp * smoothstep(0.05, 0.90, v) * 0.72;

    // Anatomical teardrop flame silhouette
    float hNorm = clamp((v - 0.02) / 0.92, 0.0, 1.0);
    float env = sin(pow(hNorm, 0.52) * 3.14159265) * (1.0 - 0.26 * hNorm);
    float maxW = max(0.015, env * 0.56);
    float rNorm = abs(uWarped) / maxW;

    float bodyMask = smoothstep(1.06, 0.36, rNorm)
                   * smoothstep(0.01, 0.08, v)
                   * smoothstep(0.98, 0.74, v);

    // 1. Wick tip ember
    float emberDist = length(vec2(u * 7.2, (v - 0.05) * 18.0));
    float ember = smoothstep(1.0, 0.0, emberDist);

    // 2. Dark unburned vapor hollow just above wick
    float hollow = smoothstep(0.04, 0.11, v)
                 * smoothstep(0.30, 0.14, v)
                 * smoothstep(0.52, 0.05, rNorm);

    // 3. Electric sapphire-blue oxygenation cradle along lower perimeter
    float blueRim = smoothstep(0.01, 0.07, v)
                  * smoothstep(0.28, 0.09, v)
                  * smoothstep(0.18, 0.68, rNorm)
                  * smoothstep(1.08, 0.52, rNorm);

    // 4. White-yellow blackbody core & golden-orange outer convective mantle
    float coreDist = length(vec2(uWarped / max(maxW * 0.56, 0.01), (v - 0.43) * 2.15));
    float hotCore = smoothstep(1.05, 0.15, coreDist) * smoothstep(0.09, 0.25, v);

    vec3 outerCol = mix(
      vec3(1.42, 0.48, 0.045),
      vec3(0.78, 0.15, 0.012),
      smoothstep(0.42, 0.90, v)
    );
    vec3 innerCol = vec3(2.15, 1.78, 1.08);
    vec3 blueCol = vec3(0.12, 0.44, 1.48);
    vec3 emberCol = vec3(1.65, 0.36, 0.04);

    vec3 fireCol = outerCol * (bodyMask * (0.74 + 0.34 * rise1) * (1.0 - hollow * 0.78));
    fireCol = mix(fireCol, innerCol, hotCore * (1.0 - hollow * 0.85) * 0.86);
    fireCol += blueCol * blueRim * 1.15;
    fireCol += emberCol * ember * 0.80;
    fireCol *= uIntensity;

    float alpha = clamp(
      bodyMask * (1.0 - hollow * 0.42) + blueRim * 0.68 + ember * 0.55,
      0.0,
      1.0
    );
    gl_FragColor = vec4(fireCol * alpha, alpha);
  }
`;

const CORONA_VERT = /* glsl */ `
  varying vec2 vUv;
  uniform float uScale;
  uniform float uSway;

  void main() {
    vUv = uv;
    vec3 worldCenter = (modelMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
    vec3 toCam = normalize(cameraPosition - worldCenter);
    vec3 camUp = normalize(vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]));
    vec3 rightVec = normalize(cross(camUp, toCam));
    vec3 upVec = cross(toCam, rightVec);

    float size = 0.78 * uScale;
    vec3 anchor = worldCenter + vec3(uSway * 0.025, 0.15 * uScale, 0.0);
    vec3 worldPos = anchor + rightVec * (position.x * size) + upVec * ((position.y - 0.5) * size);
    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
  }
`;

const CORONA_FRAG = /* glsl */ `
  varying vec2 vUv;
  uniform float uIntensity;

  void main() {
    vec2 d = vUv - 0.5;
    float r = length(d) * 2.0;
    float falloff = exp(-r * r * 5.2) * smoothstep(1.0, 0.35, r);
    vec3 glow = vec3(0.82, 0.34, 0.05) * falloff * 0.22 * uIntensity;
    gl_FragColor = vec4(glow, falloff * 0.22);
  }
`;

export interface FlameTickResult {
  intensity: number;
  swayX: number;
  swayZ: number;
}

export class ProceduralCandleFlame {
  private static sharedGeom: THREE.PlaneGeometry | null = null;

  public readonly group: THREE.Group;
  private readonly seed: number;
  private readonly flameMat: THREE.ShaderMaterial;
  private readonly coronaMat: THREE.ShaderMaterial;
  private readonly tickResult: FlameTickResult = { intensity: 1, swayX: 0, swayZ: 0 };

  private static getGeometry(): THREE.PlaneGeometry {
    if (!ProceduralCandleFlame.sharedGeom) {
      const geom = new THREE.PlaneGeometry(1.0, 1.0, 12, 22);
      geom.translate(0, 0.5, 0);
      ProceduralCandleFlame.sharedGeom = geom;
    }
    return ProceduralCandleFlame.sharedGeom;
  }

  constructor(origin: THREE.Vector3, scale = 1.0, seed = 1.0) {
    this.seed = seed;
    this.group = new THREE.Group();
    this.group.position.copy(origin);
    this.group.matrixAutoUpdate = false;
    this.group.updateMatrix();
    this.group.updateMatrixWorld(true);

    const geom = ProceduralCandleFlame.getGeometry();

    this.coronaMat = new THREE.ShaderMaterial({
      uniforms: {
        uScale: { value: scale },
        uSway: { value: 0 },
        uIntensity: { value: 1 },
      },
      vertexShader: CORONA_VERT,
      fragmentShader: CORONA_FRAG,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
      side: THREE.DoubleSide,
    });
    const coronaMesh = new THREE.Mesh(geom, this.coronaMat);
    coronaMesh.frustumCulled = false;
    coronaMesh.renderOrder = 5;

    this.flameMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uSeed: { value: seed },
        uScale: { value: scale },
        uSway: { value: 0 },
        uStretch: { value: 1 },
        uIntensity: { value: 1 },
      },
      vertexShader: FLAME_VERT,
      fragmentShader: FLAME_FRAG,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
      side: THREE.DoubleSide,
    });
    const flameMesh = new THREE.Mesh(geom, this.flameMat);
    flameMesh.frustumCulled = false;
    flameMesh.renderOrder = 6;

    this.group.add(coronaMesh, flameMesh);
  }

  public update(elapsed: number): FlameTickResult {
    const s = this.seed;
    const draft =
      Math.sin(elapsed * 2.9 + s * 1.7) * 0.45 +
      Math.sin(elapsed * 6.3 + s * 3.1) * 0.35 +
      Math.sin(elapsed * 13.7 + s * 0.9) * 0.20;
    const flutter =
      1.0 +
      Math.sin(elapsed * 7.1 + s * 2.2) * 0.065 +
      Math.sin(elapsed * 14.3 + s * 0.7) * 0.045 +
      Math.sin(elapsed * 23.9 + s * 4.1) * 0.025;

    const sway = draft * 0.65;
    const stretch = 1.0 + (flutter - 1.0) * 1.35 + Math.abs(draft) * 0.04;

    this.flameMat.uniforms.uTime.value = elapsed;
    this.flameMat.uniforms.uSway.value = sway;
    this.flameMat.uniforms.uStretch.value = stretch;
    this.flameMat.uniforms.uIntensity.value = flutter;

    this.coronaMat.uniforms.uSway.value = sway;
    this.coronaMat.uniforms.uIntensity.value = flutter;

    this.tickResult.intensity = flutter;
    this.tickResult.swayX = sway;
    this.tickResult.swayZ = Math.cos(elapsed * 4.1 + s) * 0.35;
    return this.tickResult;
  }
}
