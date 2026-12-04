import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { ProceduralCandleFlame } from './ProceduralCandleFlame';
import type { DeviceProfile } from '../utils/deviceProfile';

const CLEAN_GLASS_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const CLEAN_GLASS_FRAG = /* glsl */ `
  varying vec2 vUv;
  void main() {
    float edgeVignette = smoothstep(0.0, 0.14, vUv.x) * smoothstep(1.0, 0.86, vUv.x)
                       * smoothstep(0.0, 0.12, vUv.y) * smoothstep(1.0, 0.88, vUv.y);
    float bevel = (1.0 - edgeVignette) * 0.18;
    vec3 tint = mix(vec3(0.05, 0.09, 0.16), vec3(0.32, 0.48, 0.72), bevel);
    float alpha = clamp(0.032 + bevel * 0.38, 0.03, 0.14);
    gl_FragColor = vec4(tint, alpha);
  }
`;

interface SteamParticle {
  sprite: THREE.Sprite;
  age: number;
  life: number;
  baseX: number;
  baseZ: number;
  driftX: number;
}

interface SmokeParticle {
  sprite: THREE.Sprite;
  age: number;
  life: number;
  origin: THREE.Vector3;
  driftX: number;
}

interface SmogLayer {
  mesh: THREE.Mesh;
  baseX: number;
  speed: number;
  amp: number;
  phase: number;
}

export class CottageEnvironment {
  public root: THREE.Object3D | null = null;
  private foliageWindUniform = { value: 0 };
  private candleWaxGlowUniform = { value: 1.0 };
  private flameMain: THREE.Object3D | null = null;
  private flameSill: THREE.Object3D | null = null;
  private procFlameMain: ProceduralCandleFlame | null = null;
  private procFlameSill: ProceduralCandleFlame | null = null;
  private lightMain: THREE.PointLight | null = null;
  private lightSill: THREE.PointLight | null = null;
  private readonly lightMainBasePos = new THREE.Vector3();
  private readonly lightSillBasePos = new THREE.Vector3();
  private villageGlowMat: THREE.MeshStandardMaterial | null = null;
  private lanternGlowMat: THREE.MeshStandardMaterial | null = null;
  private lampHalos: THREE.Sprite[] = [];
  private lampPositions: THREE.Vector3[] = [];
  private smogLayers: SmogLayer[] = [];
  private sparePaperMesh: THREE.Mesh | null = null;
  private sparePaperTopAnchor = new THREE.Vector3(3.48, 0.095, -1.72);
  private readonly sparePaperRotY = 0.05;

  private rainLines: THREE.LineSegments | null = null;
  private rainPositions: Float32Array | null = null;
  private rainCount = 260;

  private steamParticles: SteamParticle[] = [];
  private smokeParticles: SmokeParticle[] = [];
  private chimneyOrigins: THREE.Vector3[] = [];
  private mugTopPos = new THREE.Vector3(-3.2, 0.60, 1.38);

  public async load(
    scene: THREE.Scene,
    maxAnisotropy: number,
    profile: DeviceProfile,
    sharedDracoLoader?: DRACOLoader
  ): Promise<void> {
    const dracoLoader = sharedDracoLoader ?? new DRACOLoader();
    if (!sharedDracoLoader) {
      dracoLoader.setDecoderPath('/draco/');
    }
    const loader = new GLTFLoader();
    loader.setDRACOLoader(dracoLoader);

    const gltf = await loader.loadAsync('/models/cottage_scene.glb');
    const root = gltf.scene;
    this.root = root;
    this.rainCount = profile.rainCount;

    const glassMat = new THREE.ShaderMaterial({
      vertexShader: CLEAN_GLASS_VERT,
      fragmentShader: CLEAN_GLASS_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    const maxAniso = Math.min(profile.maxAnisoCap, maxAnisotropy);
    const configuredMats = new Set<THREE.Material>();
    let grassTemplate: THREE.Mesh | null = null;
    let groundMat: THREE.MeshStandardMaterial | null = null;
    const origHouses: THREE.Object3D[] = [];
    const origTrees: THREE.Object3D[] = [];
    const origPlants: THREE.Object3D[] = [];

    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;

        if (mesh.name === 'Grass_Tuft_Template') {
          grassTemplate = mesh;
          mesh.visible = false;
          return;
        }

        if (mesh.name === 'Window_Glass') {
          mesh.material = glassMat;
          mesh.castShadow = false;
          mesh.receiveShadow = false;
          return;
        }

        const isExterior =
          mesh.name.startsWith('Exterior_') ||
          mesh.name.startsWith('Outside_Tree_') ||
          mesh.name.startsWith('Outside_House_') ||
          mesh.name.startsWith('Outside_Lamp_');
        mesh.castShadow = !isExterior && !mesh.name.startsWith('Cottage_Plaster');
        mesh.receiveShadow = !isExterior;

        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m) continue;
          const std = m as THREE.MeshStandardMaterial;
          if (std.map) std.map.anisotropy = maxAniso;
          if (std.roughnessMap) std.roughnessMap.anisotropy = maxAniso;
          if (std.normalMap) std.normalMap.anisotropy = maxAniso;

          if (mesh.name === 'Exterior_Ground' && !groundMat) {
            groundMat = std;
          }

          if (m.name === 'Mat_Village_Window_Glow') {
            this.villageGlowMat = std;
          } else if (m.name === 'Mat_Lantern_Glass_Glow') {
            this.lanternGlowMat = std;
          } else if (m.name === 'Mat_Tree_Foliage' && !configuredMats.has(m)) {
            configuredMats.add(m);
            std.alphaTest = 0.45;
            std.transparent = false;
            std.depthWrite = true;
            std.side = THREE.DoubleSide;
            std.emissive = new THREE.Color('#0d1b26');
            std.emissiveIntensity = 0.24;
            std.onBeforeCompile = (shader) => {
              shader.uniforms.uWindTime = this.foliageWindUniform;
              shader.vertexShader =
                'uniform float uWindTime;\n' +
                shader.vertexShader.replace(
                  '#include <begin_vertex>',
                  `#include <begin_vertex>
                   vec3 treeSeed = vec3(0.0);
                   #ifdef USE_INSTANCING
                     treeSeed = instanceMatrix[3].xyz;
                   #endif
                   float windWeight = clamp((position.y - 0.8) * 0.22, 0.0, 1.0);
                   float gust = sin(uWindTime * 1.7 + treeSeed.x * 0.45 + treeSeed.z * 0.35 + position.x * 1.1) * 0.065;
                   float flutter = sin(uWindTime * 5.0 + treeSeed.z * 0.9 + position.x * 5.5 + position.y * 4.2) * 0.018;
                   transformed.x += (gust + flutter) * windWeight;
                   transformed.z += (gust * 0.6 - flutter) * windWeight;`
                );
            };
            std.needsUpdate = true;
          } else if (
            (m.name === 'Mat_Plant_Fern_Foliage' ||
              m.name === 'Mat_Plant_Bush_Foliage' ||
              m.name === 'Mat_Plant_Grass_Foliage') &&
            !configuredMats.has(m)
          ) {
            configuredMats.add(m);
            std.alphaTest = 0.42;
            std.transparent = false;
            std.depthWrite = true;
            std.side = THREE.DoubleSide;
            std.fog = false;
            std.emissive = new THREE.Color('#102812');
            std.emissiveIntensity = 0.24;
            std.onBeforeCompile = (shader) => {
              shader.uniforms.uWindTime = this.foliageWindUniform;
              shader.vertexShader =
                'uniform float uWindTime;\n' +
                shader.vertexShader.replace(
                  '#include <begin_vertex>',
                  `#include <begin_vertex>
                   vec3 plantSeed = vec3(0.0);
                   #ifdef USE_INSTANCING
                     plantSeed = instanceMatrix[3].xyz;
                   #endif
                   float tipWeight = clamp(abs(position.y - 0.24) * 1.4, 0.0, 1.0);
                   float draft = sin(uWindTime * 1.6 + plantSeed.x * 2.1 + position.x * 5.0 + position.z * 4.0) * 0.008;
                   transformed.x += draft * tipWeight;
                   transformed.z += draft * 0.6 * tipWeight;`
                );
            };
            std.needsUpdate = true;
          } else if (m.name === 'Mat_Beeswax_Real' && !configuredMats.has(m)) {
            configuredMats.add(m);
            std.fog = false;
            std.onBeforeCompile = (shader) => {
              shader.uniforms.uCandleGlow = this.candleWaxGlowUniform;
              shader.fragmentShader =
                'uniform float uCandleGlow;\n' +
                shader.fragmentShader.replace(
                  '#include <emissivemap_fragment>',
                  `#include <emissivemap_fragment>
                   #ifdef USE_MAP
                     float sssZone = smoothstep(0.56, 0.02, vMapUv.y);
                     float rimGlow = pow(sssZone, 1.75);
                     totalEmissiveRadiance += vec3(0.95, 0.38, 0.06) * rimGlow * uCandleGlow;
                   #endif`
                );
            };
            std.needsUpdate = true;
          } else if (
            m.name === 'Mat_Plant_Pot_Slate' ||
            m.name === 'Mat_Plant_Soil' ||
            m.name === 'Mat_Plant_Stem' ||
            m.name === 'Mat_Parchment_Aged' ||
            m.name === 'Mat_Mug_Ceramic' ||
            m.name === 'Mat_Mug_Liquid' ||
            m.name === 'Mat_Wick_Charred' ||
            m.name === 'Mat_Brass_Antique_Real'
          ) {
            std.fog = false;
          }
        }
      }

      if (obj.name === 'Candle_Flame_Main') {
        this.flameMain = obj;
        if ((obj as THREE.Mesh).isMesh) obj.visible = false;
      } else if (obj.name === 'Candle_Flame_Sill') {
        this.flameSill = obj;
        if ((obj as THREE.Mesh).isMesh) obj.visible = false;
      } else if (/^Outside_House_\d+$/.test(obj.name)) {
        origHouses.push(obj);
      } else if (/^Outside_Tree_\d+$/.test(obj.name)) {
        origTrees.push(obj);
      } else if (/^Sill_Plant_\d+$/.test(obj.name)) {
        origPlants.push(obj);
      } else if (obj.name.startsWith('Chimney_Smoke_')) {
        obj.updateWorldMatrix(true, false);
        const wp = new THREE.Vector3();
        obj.getWorldPosition(wp);
        this.chimneyOrigins.push(wp);
      } else if (obj.name.startsWith('Lamp_Glow_')) {
        obj.updateWorldMatrix(true, false);
        const wp = new THREE.Vector3();
        obj.getWorldPosition(wp);
        this.lampPositions.push(wp);
      } else if (obj.name === 'Stoneware_Mug') {
        obj.updateWorldMatrix(true, false);
        const wp = new THREE.Vector3();
        obj.getWorldPosition(wp);
        this.mugTopPos.set(wp.x, wp.y + 0.56, wp.z);
      } else if (obj.name === 'Spare_Paper_Stack' && (obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry.center();
        mesh.position.set(3.48, 0.045, -1.72);
        mesh.rotation.set(0, this.sparePaperRotY, 0);
        mesh.scale.set(2.16 / 1.75, 1.0, 2.80 / 2.25);
        mesh.updateMatrix();
        this.sparePaperMesh = mesh;
        this.sparePaperTopAnchor.set(3.48, 0.095, -1.72);
      } else if (
        obj.name === 'Brass_Inkwell' ||
        obj.name === 'Quill_Feather' ||
        obj.name === 'Parchment_Scroll' ||
        obj.name === 'Scroll_Wax_Seal'
      ) {
        obj.position.x += 1.65;
        obj.updateMatrix();
      }
    });

    scene.add(root);
    root.updateMatrixWorld(true);

    // Freeze transforms on all static objects for faster traversal
    root.traverse((obj) => {
      if (obj.name !== 'Candle_Flame_Main' && obj.name !== 'Candle_Flame_Sill') {
        obj.matrixAutoUpdate = false;
      }
    });

    if (this.flameMain) {
      const p = new THREE.Vector3();
      this.flameMain.getWorldPosition(p);
      this.procFlameMain = new ProceduralCandleFlame(p, 1.0, 1.7);
      scene.add(this.procFlameMain.group);

      this.lightMain = new THREE.PointLight('#ff9638', 2.85, 9.5, 1.5);
      this.lightMain.position.set(p.x, p.y + 0.14, p.z);
      this.lightMainBasePos.copy(this.lightMain.position);
      scene.add(this.lightMain);
    }

    if (this.flameSill) {
      const p = new THREE.Vector3();
      this.flameSill.getWorldPosition(p);
      this.procFlameSill = new ProceduralCandleFlame(p, 0.78, 4.3);
      scene.add(this.procFlameSill.group);

      this.lightSill = new THREE.PointLight('#ffa246', 1.35, 6.2, 1.7);
      this.lightSill.position.set(p.x, p.y + 0.10, p.z);
      this.lightSillBasePos.copy(this.lightSill.position);
      scene.add(this.lightSill);
    }

    this.createDistantTerrain(scene, groundMat);
    const houseCenters = this.createExtendedVillage(scene, origHouses, profile);
    this.createExtendedForest(scene, origTrees, houseCenters, profile);
    this.createSillPlants(scene, origPlants);
    this.createWallInscriptions(scene, profile);
    this.createValleySmogLayers(scene);
    if (grassTemplate) {
      this.createMeadowGrass(scene, grassTemplate, maxAniso, profile);
    }
    this.createRainCurtain(scene);
    this.createSteamWisps(scene, profile);
    this.createChimneySmoke(scene, profile);
    this.createStreetlampHalos(scene);

    if (!sharedDracoLoader) {
      dracoLoader.dispose();
    }
  }

  public getSparePaperMesh(): THREE.Mesh | null {
    return this.sparePaperMesh;
  }

  public getSparePaperAnchor(): { position: THREE.Vector3; rotY: number } {
    return {
      position: this.sparePaperTopAnchor.clone(),
      rotY: this.sparePaperRotY,
    };
  }

  private getValleyHeight(x: number, z: number): number {
    if (z >= -24.0) return -0.26;
    const depthT = Math.min(1.0, Math.max(0.0, (-z - 24.0) / 38.0));
    const slope = -0.26 + depthT * 4.4;
    const hills = (Math.sin(x * 0.14 + 0.6) * 0.85 + Math.cos(x * 0.08 - z * 0.07) * 0.65) * depthT;
    const moonX = 4.67 + Math.max(0.0, (-z - 20.0) / 48.0) * 9.23;
    const moonDx = x - moonX;
    const moonDip = Math.exp(-(moonDx * moonDx) / 28.0) * 1.65 * depthT;
    return slope + hills - moonDip;
  }

  private isNearMoonCorridor(x: number, z: number): boolean {
    if (z >= -16.0) return false;
    const t = (4.25 - z) / 72.25;
    const xRay = 13.9 * t;
    return Math.abs(x - xRay) < 3.8;
  }

  private makePlacementMatrix(
    x: number,
    y: number,
    z: number,
    rotY: number,
    scale: number
  ): THREE.Matrix4 {
    return new THREE.Matrix4().compose(
      new THREE.Vector3(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, rotY, 0)),
      new THREE.Vector3(scale, scale, scale)
    );
  }

  private createInstancedFromTemplate(
    scene: THREE.Scene,
    templateNode: THREE.Object3D,
    worldMatrices: THREE.Matrix4[]
  ): void {
    if (worldMatrices.length === 0) return;

    templateNode.updateMatrixWorld(true);
    const templateInv = templateNode.matrixWorld.clone().invert();
    const primitives: Array<{ mesh: THREE.Mesh; localMatrix: THREE.Matrix4 }> = [];

    templateNode.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        const localMatrix = templateInv.clone().multiply(mesh.matrixWorld);
        primitives.push({ mesh, localMatrix });
      }
    });

    const instanceMat = new THREE.Matrix4();
    for (const { mesh, localMatrix } of primitives) {
      const inst = new THREE.InstancedMesh(mesh.geometry, mesh.material, worldMatrices.length);
      for (let i = 0; i < worldMatrices.length; i++) {
        instanceMat.copy(worldMatrices[i]).multiply(localMatrix);
        inst.setMatrixAt(i, instanceMat);
      }
      inst.instanceMatrix.needsUpdate = true;
      inst.castShadow = false;
      inst.receiveShadow = false;
      inst.frustumCulled = false;
      inst.matrixAutoUpdate = false;
      scene.add(inst);
    }
  }

  private createDistantTerrain(
    scene: THREE.Scene,
    groundMat: THREE.MeshStandardMaterial | null
  ): void {
    const geom = new THREE.PlaneGeometry(120, 56, 44, 24);
    geom.rotateX(-Math.PI / 2);

    const pos = geom.getAttribute('position') as THREE.BufferAttribute;
    const centerZ = -49.0;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const worldZ = pos.getZ(i) + centerZ;
      let y = this.getValleyHeight(x, worldZ);
      if (worldZ > -25.0) {
        const lipT = Math.min(1.0, (worldZ + 25.0) / 4.0);
        y = THREE.MathUtils.lerp(y, -0.52, lipT);
      }
      pos.setY(i, y);
    }
    geom.computeVertexNormals();

    let mat: THREE.MeshStandardMaterial;
    if (groundMat) {
      mat = groundMat.clone();
      const repeatTex = (tex: THREE.Texture | null): THREE.Texture | null => {
        if (!tex) return null;
        const cloned = tex.clone();
        cloned.wrapS = THREE.RepeatWrapping;
        cloned.wrapT = THREE.RepeatWrapping;
        cloned.repeat.set(11, 6);
        cloned.needsUpdate = true;
        return cloned;
      };
      mat.map = repeatTex(groundMat.map);
      mat.roughnessMap = repeatTex(groundMat.roughnessMap);
      mat.normalMap = repeatTex(groundMat.normalMap);
      mat.color.set('#556b5e');
    } else {
      mat = new THREE.MeshStandardMaterial({ color: '#1b2620', roughness: 0.92 });
    }

    const terrain = new THREE.Mesh(geom, mat);
    terrain.position.set(0, 0, centerZ);
    terrain.castShadow = false;
    terrain.receiveShadow = false;
    terrain.matrixAutoUpdate = false;
    terrain.updateMatrix();
    scene.add(terrain);
  }

  private createExtendedVillage(
    scene: THREE.Scene,
    origHouses: THREE.Object3D[],
    profile: DeviceProfile
  ): Array<{ x: number; z: number }> {
    const houseCenters: Array<{ x: number; z: number }> = [];
    const byName = new Map<string, THREE.Object3D>();
    for (const h of origHouses) {
      byName.set(h.name, h);
    }

    const templateCottage = byName.get('Outside_House_0');
    const templateTower = byName.get('Outside_House_1');
    const templateTownhouse = byName.get('Outside_House_2');
    const templateGable = byName.get('Outside_House_3');
    if (!templateCottage || !templateTower || !templateTownhouse || !templateGable) {
      return houseCenters;
    }

    const varietyTemplates: Array<{ template: THREE.Object3D; origNames: string[] }> = [
      { template: templateCottage, origNames: ['Outside_House_0', 'Outside_House_6', 'Outside_House_7'] },
      { template: templateTower, origNames: ['Outside_House_1', 'Outside_House_9'] },
      { template: templateTownhouse, origNames: ['Outside_House_2', 'Outside_House_4'] },
      { template: templateGable, origNames: ['Outside_House_3', 'Outside_House_5', 'Outside_House_8'] },
    ];

    const buckets: THREE.Matrix4[][] = [[], [], [], []];
    const tmpPos = new THREE.Vector3();
    for (let v = 0; v < varietyTemplates.length; v++) {
      for (const name of varietyTemplates[v].origNames) {
        const node = byName.get(name);
        if (!node) continue;
        node.updateMatrixWorld(true);
        buckets[v].push(node.matrixWorld.clone());
        tmpPos.setFromMatrixPosition(node.matrixWorld);
        houseCenters.push({ x: tmpPos.x, z: tmpPos.z });
      }
    }

    // 24 extended village houses (0: Cottage, 1: Tower, 2: Townhouse, 3: Gable)
    const extendedSpecs: Array<[number, number, number, number, number]> = [
      // 6 mid-flank infill houses widening the courtyard hamlet
      [0, -13.8, -16.5, 0.48, 0.96],
      [2, -11.2, -23.0, 0.25, 1.00],
      [1, -4.5, -24.5, 0.14, 0.92],
      [3, 4.4, -24.0, -0.18, 0.95],
      [2, 12.6, -16.2, -0.45, 0.98],
      [0, 14.5, -22.5, -0.32, 1.02],

      // 10 mid-distance terraced valley houses (z in [-36.5, -26.5])
      [0, -17.5, -29.0, 0.38, 1.04],
      [3, -13.0, -33.5, 0.22, 1.08],
      [2, -8.2, -28.0, 0.18, 1.02],
      [1, -5.0, -35.5, 0.10, 0.98],
      [0, -1.2, -31.0, -0.05, 1.04],
      [3, 2.8, -33.0, -0.12, 1.06],
      [0, 10.6, -29.0, -0.24, 0.96],
      [2, 14.8, -32.5, -0.34, 1.05],
      [3, 18.2, -28.5, -0.42, 1.08],
      [1, 17.5, -36.5, -0.28, 1.00],

      // 8 far ridge houses dissolved progressively into atmospheric night smog (z in [-54, -39])
      [3, -23.0, -43.5, 0.34, 1.18],
      [1, -16.5, -48.5, 0.20, 1.14],
      [2, -10.8, -42.5, 0.16, 1.14],
      [0, -5.6, -51.5, 0.08, 1.22],
      [2, -0.4, -46.5, -0.04, 1.16],
      [3, 4.6, -53.5, -0.12, 1.24],
      [0, 15.8, -45.5, -0.26, 1.15],
      [2, 22.5, -41.5, -0.38, 1.20],
    ];

    const activeSpecs =
      profile.extendedHouseLimit >= extendedSpecs.length
        ? extendedSpecs
        : extendedSpecs.slice(0, profile.extendedHouseLimit);

    for (const [vIdx, x, z, rotY, scale] of activeSpecs) {
      const y = Math.max(-0.26, this.getValleyHeight(x, z)) - 0.18;
      buckets[vIdx].push(this.makePlacementMatrix(x, y, z, rotY, scale));
      houseCenters.push({ x, z });
    }

    for (let v = 0; v < varietyTemplates.length; v++) {
      this.createInstancedFromTemplate(scene, varietyTemplates[v].template, buckets[v]);
    }

    for (const h of origHouses) {
      h.visible = false;
    }

    return houseCenters;
  }

  private createExtendedForest(
    scene: THREE.Scene,
    origTrees: THREE.Object3D[],
    houseCenters: Array<{ x: number; z: number }>,
    profile: DeviceProfile
  ): void {
    const byName = new Map<string, THREE.Object3D>();
    for (const t of origTrees) {
      byName.set(t.name, t);
    }

    const templateOak = byName.get('Outside_Tree_0');
    const templateBirch = byName.get('Outside_Tree_1');
    const templateTall = byName.get('Outside_Tree_2');
    if (!templateOak || !templateBirch || !templateTall) return;

    const varieties = [
      {
        template: templateOak,
        origNames: ['Outside_Tree_0', 'Outside_Tree_5', 'Outside_Tree_8', 'Outside_Tree_12', 'Outside_Tree_15', 'Outside_Tree_18'],
      },
      {
        template: templateBirch,
        origNames: ['Outside_Tree_1', 'Outside_Tree_4', 'Outside_Tree_6', 'Outside_Tree_10', 'Outside_Tree_13', 'Outside_Tree_16', 'Outside_Tree_19'],
      },
      {
        template: templateTall,
        origNames: ['Outside_Tree_2', 'Outside_Tree_3', 'Outside_Tree_7', 'Outside_Tree_9', 'Outside_Tree_11', 'Outside_Tree_14', 'Outside_Tree_17'],
      },
    ];

    const buckets: THREE.Matrix4[][] = [[], [], []];
    const placedTrees: Array<{ x: number; z: number }> = [];
    const tmpPos = new THREE.Vector3();

    for (let v = 0; v < varieties.length; v++) {
      for (const name of varieties[v].origNames) {
        const node = byName.get(name);
        if (!node) continue;
        node.updateMatrixWorld(true);
        buckets[v].push(node.matrixWorld.clone());
        tmpPos.setFromMatrixPosition(node.matrixWorld);
        placedTrees.push({ x: tmpPos.x, z: tmpPos.z });
      }
    }

    // Curated visible hillside anchor trees through left, center-top, and right window panes
    const curatedTrees: Array<[number, number, number, number, number]> = [
      [2, -14.8, -19.5, 0.4, 1.26],
      [0, -7.2, -26.5, 1.1, 1.24],
      [1, -3.2, -28.5, -0.7, 1.18],
      [2, 2.2, -27.5, 0.9, 1.22],
      [0, 12.2, -21.0, -1.2, 1.20],
      [2, -12.0, -38.5, 2.0, 1.48],
      [1, -6.4, -40.0, -1.6, 1.38],
      [2, -1.4, -39.0, 0.6, 1.46],
      [0, 3.8, -42.5, 2.4, 1.52],
      [2, 15.8, -38.0, -0.5, 1.44],
      [1, -18.5, -52.0, 1.4, 1.65],
      [2, -9.2, -55.0, -2.1, 1.72],
      [0, -2.5, -56.5, 0.3, 1.68],
      [2, 3.4, -57.0, 1.8, 1.74],
      [1, 19.2, -52.5, -1.0, 1.64],
    ];

    for (const [vIdx, x, z, rotY, scale] of curatedTrees) {
      const y = Math.max(-0.26, this.getValleyHeight(x, z)) - 0.12;
      buckets[vIdx].push(this.makePlacementMatrix(x, y, z, rotY, scale));
      placedTrees.push({ x, z });
    }

    let seed = 4242;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    const tryAddTree = (
      xMin: number,
      xMax: number,
      zMin: number,
      zMax: number,
      scMin: number,
      scMax: number
    ): boolean => {
      for (let attempt = 0; attempt < 24; attempt++) {
        const x = xMin + rand() * (xMax - xMin);
        const z = zMin + rand() * (zMax - zMin);

        if (z > -12.8 && z < -7.8) continue;
        if (this.isNearMoonCorridor(x, z)) continue;

        let blocked = false;
        for (const h of houseCenters) {
          const dx = x - h.x;
          const dz = z - h.z;
          if (dx * dx + dz * dz < 6.76) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        for (const pt of placedTrees) {
          const dx = x - pt.x;
          const dz = z - pt.z;
          if (dx * dx + dz * dz < 3.6) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        const vIdx = Math.floor(rand() * 3) % 3;
        const sc = scMin + rand() * (scMax - scMin);
        const rotY = rand() * Math.PI * 2;
        const y = Math.max(-0.26, this.getValleyHeight(x, z)) - 0.12;
        buckets[vIdx].push(this.makePlacementMatrix(x, y, z, rotY, sc));
        placedTrees.push({ x, z });
        return true;
      }
      return false;
    };

    // 43 more procedural woodland trees (15 curated + 43 procedural = 58 new -> 78 total)
    const zones: Array<[number, number, number, number, number, number, number]> = [
      [9, -19.0, 19.0, -24.0, -12.5, 1.02, 1.28],
      [17, -25.0, 25.0, -38.0, -25.0, 1.15, 1.45],
      [17, -32.0, 32.0, -60.0, -40.0, 1.35, 1.85],
    ];

    for (const [rawCount, xMin, xMax, zMin, zMax, scMin, scMax] of zones) {
      const targetCount =
        profile.extendedTreeScale >= 1
          ? rawCount
          : Math.max(3, Math.round(rawCount * profile.extendedTreeScale));
      let added = 0;
      let guard = 0;
      while (added < targetCount && guard < 120) {
        guard++;
        if (tryAddTree(xMin, xMax, zMin, zMax, scMin, scMax)) added++;
      }
    }

    for (let v = 0; v < varieties.length; v++) {
      this.createInstancedFromTemplate(scene, varieties[v].template, buckets[v]);
    }

    for (const t of origTrees) {
      t.visible = false;
    }
  }

  private createSillPlants(scene: THREE.Scene, origPlants: THREE.Object3D[]): void {
    if (origPlants.length === 0) return;

    const byName = new Map<string, THREE.Object3D>();
    for (const p of origPlants) {
      byName.set(p.name, p);
    }

    const templateFern = byName.get('Sill_Plant_0');
    const templateVine = byName.get('Sill_Plant_1');
    const templateGrass = byName.get('Sill_Plant_2');
    if (!templateFern || !templateVine || !templateGrass) return;

    const groups: Array<{ template: THREE.Object3D; names: string[] }> = [
      { template: templateFern, names: ['Sill_Plant_0', 'Sill_Plant_3', 'Sill_Plant_6', 'Sill_Plant_9'] },
      { template: templateVine, names: ['Sill_Plant_1', 'Sill_Plant_4', 'Sill_Plant_7', 'Sill_Plant_10'] },
      { template: templateGrass, names: ['Sill_Plant_2', 'Sill_Plant_5', 'Sill_Plant_8'] },
    ];

    for (const { template, names } of groups) {
      const matrices: THREE.Matrix4[] = [];
      for (const name of names) {
        const node = byName.get(name);
        if (!node) continue;
        node.updateMatrixWorld(true);
        matrices.push(node.matrixWorld.clone());
      }
      this.createInstancedFromTemplate(scene, template, matrices);
    }

    for (const p of origPlants) {
      p.visible = false;
    }
  }

  private createWallInscriptions(scene: THREE.Scene, profile: DeviceProfile): void {
    const inscriptions: Array<{ lines: string[]; x: number; y: number; z: number; tilt: number }> = [
      {
        lines: ['Write what', 'your soul', 'refuses to', 'forget.'],
        x: -4.44,
        y: 2.08,
        z: -3.275,
        tilt: -0.022,
      },
      {
        lines: ['One quiet', 'page at', 'a time.'],
        x: 4.44,
        y: 2.08,
        z: -3.275,
        tilt: 0.020,
      },
    ];

    const geom = new THREE.PlaneGeometry(0.96, 1.24);
    const cw = Math.round(512 * profile.wallInscriptionScale);
    const ch = Math.round(640 * profile.wallInscriptionScale);
    for (const spec of inscriptions) {
      const canvas = document.createElement('canvas');
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext('2d')!;
      ctx.clearRect(0, 0, cw, ch);
      ctx.save();
      ctx.scale(profile.wallInscriptionScale, profile.wallInscriptionScale);

      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = 'italic 600 48px Georgia, "Times New Roman", serif';

      const lineH = 78;
      const startY = 640 * 0.5 - ((spec.lines.length - 1) * lineH) * 0.5;

      for (let i = 0; i < spec.lines.length; i++) {
        const ly = startY + i * lineH;
        const lx = 512 * 0.5 + Math.sin(i * 1.4) * 5;
        ctx.fillStyle = 'rgba(12, 8, 5, 0.72)';
        ctx.fillText(spec.lines[i], lx + 3, ly + 4);
        ctx.fillStyle = 'rgba(236, 217, 182, 0.92)';
        ctx.fillText(spec.lines[i], lx, ly);
      }

      // Subtle hand-drawn underline flourish
      const fy = startY + (spec.lines.length - 0.35) * lineH;
      ctx.strokeStyle = 'rgba(222, 194, 145, 0.72)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(512 * 0.28, fy);
      ctx.quadraticCurveTo(512 * 0.5, fy + 14, 512 * 0.72, fy - 4);
      ctx.stroke();
      ctx.restore();

      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(4, profile.maxAnisoCap);

      const mat = new THREE.MeshStandardMaterial({
        map: tex,
        emissive: new THREE.Color('#c9b086'),
        emissiveMap: tex,
        emissiveIntensity: 1.75,
        transparent: true,
        depthWrite: false,
        roughness: 0.94,
        metalness: 0.0,
        fog: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
      });

      const plaque = new THREE.Mesh(geom, mat);
      plaque.position.set(spec.x, spec.y, spec.z);
      plaque.rotation.z = spec.tilt;
      plaque.matrixAutoUpdate = false;
      plaque.updateMatrix();
      scene.add(plaque);
    }
  }

  private createValleySmogLayers(scene: THREE.Scene): void {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 256, 128);

    const gradV = ctx.createLinearGradient(0, 0, 0, 128);
    gradV.addColorStop(0.0, 'rgba(36, 56, 86, 0.0)');
    gradV.addColorStop(0.28, 'rgba(36, 56, 86, 0.52)');
    gradV.addColorStop(0.62, 'rgba(32, 50, 78, 0.78)');
    gradV.addColorStop(1.0, 'rgba(26, 42, 68, 0.0)');
    ctx.fillStyle = gradV;
    ctx.fillRect(0, 0, 256, 128);

    const lobes = [
      [38, 68, 42, 0.35],
      [92, 58, 52, 0.42],
      [152, 72, 48, 0.38],
      [210, 62, 46, 0.36],
    ];
    for (const [cx, cy, r, a] of lobes) {
      const rg = ctx.createRadialGradient(cx, cy, 4, cx, cy, r);
      rg.addColorStop(0.0, `rgba(60, 88, 124, ${a})`);
      rg.addColorStop(1.0, 'rgba(32, 50, 78, 0.0)');
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;

    const specs = [
      { z: -24.5, y: 2.6, w: 56, h: 11, opacity: 0.14, speed: 0.11, amp: 1.4, phase: 0.0 },
      { z: -38.0, y: 4.0, w: 78, h: 14, opacity: 0.22, speed: 0.08, amp: 2.1, phase: 2.1 },
      { z: -51.5, y: 5.8, w: 98, h: 18, opacity: 0.30, speed: 0.06, amp: 2.8, phase: 4.3 },
    ];

    for (const s of specs) {
      const mat = new THREE.MeshBasicMaterial({
        map: tex,
        color: '#20324d',
        transparent: true,
        opacity: s.opacity,
        depthWrite: false,
        fog: false,
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(s.w, s.h), mat);
      mesh.position.set(0, s.y, s.z);
      scene.add(mesh);
      this.smogLayers.push({ mesh, baseX: 0, speed: s.speed, amp: s.amp, phase: s.phase });
    }
  }

  private createMeadowGrass(
    scene: THREE.Scene,
    template: THREE.Mesh,
    maxAniso: number,
    profile: DeviceProfile
  ): void {
    const srcMat = (
      Array.isArray(template.material) ? template.material[0] : template.material
    ) as THREE.MeshStandardMaterial;

    const grassMat = srcMat.clone();
    grassMat.alphaTest = 0.42;
    grassMat.transparent = false;
    grassMat.depthWrite = true;
    grassMat.side = THREE.DoubleSide;
    grassMat.emissive = new THREE.Color('#0a1814');
    grassMat.emissiveIntensity = 0.28;
    if (grassMat.map) grassMat.map.anisotropy = maxAniso;
    if (grassMat.roughnessMap) grassMat.roughnessMap.anisotropy = maxAniso;
    if (grassMat.normalMap) grassMat.normalMap.anisotropy = maxAniso;

    // GPU rolling wind shader using world instance position
    grassMat.onBeforeCompile = (shader) => {
      shader.uniforms.uWindTime = this.foliageWindUniform;
      shader.vertexShader =
        'uniform float uWindTime;\n' +
        shader.vertexShader.replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
           vec3 instPos = vec3(0.0);
           #ifdef USE_INSTANCING
             instPos = instanceMatrix[3].xyz;
           #endif
           float bladeH = clamp(position.y / 0.58, 0.0, 1.0);
           float bend = bladeH * bladeH;
           float wave = sin(uWindTime * 2.1 + instPos.x * 0.55 + instPos.z * 0.45) * 0.11
                      + sin(uWindTime * 4.4 + instPos.x * 1.4) * 0.035;
           transformed.x += wave * bend;
           transformed.z += wave * 0.5 * bend;`
        );
    };
    grassMat.needsUpdate = true;

    const count = profile.grassCount;
    const inst = new THREE.InstancedMesh(template.geometry, grassMat, count);
    inst.castShadow = false;
    inst.receiveShadow = false;
    inst.frustumCulled = false;

    const dummy = new THREE.Object3D();
    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    let idx = 0;
    const fgCount = Math.floor(count * 0.35);
    while (idx < count) {
      let x: number;
      let z: number;

      if (idx < fgCount) {
        // 35% concentrated in visible foreground courtyard strip & near lane verge
        x = (rand() - 0.5) * 18.0;
        z = rand() < 0.52 ? -6.9 - rand() * 1.4 : -12.3 - rand() * 1.5;
      } else {
        // 65% spread across the hillside meadow, skipping paved wet cobblestone lane band [-12.35, -8.15]
        x = (rand() - 0.5) * 28.0;
        z = -12.4 - rand() * 13.6;
      }

      // Follow Exterior_Ground elevation (-0.95 front courtyard -> -0.25 rear hillside)
      const y = z < -17.0 ? -0.26 : -0.96;

      dummy.position.set(x, y, z);
      dummy.rotation.set(
        (rand() - 0.5) * 0.12,
        rand() * Math.PI * 2,
        (rand() - 0.5) * 0.12
      );
      const sx = 0.85 + rand() * 0.87;
      const sy = 0.80 + rand() * 0.98;
      dummy.scale.set(sx, sy, sx);
      dummy.updateMatrix();
      inst.setMatrixAt(idx++, dummy.matrix);
    }

    inst.instanceMatrix.needsUpdate = true;
    inst.matrixAutoUpdate = false;
    scene.add(inst);
  }

  private createStreetlampHalos(scene: THREE.Scene): void {
    if (this.lampPositions.length === 0) return;

    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
    grad.addColorStop(0.0, 'rgba(255, 224, 150, 0.72)');
    grad.addColorStop(0.28, 'rgba(255, 168, 68, 0.34)');
    grad.addColorStop(0.65, 'rgba(235, 125, 40, 0.10)');
    grad.addColorStop(1.0, 'rgba(220, 110, 30, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);

    const tex = new THREE.CanvasTexture(canvas);
    for (const pos of this.lampPositions) {
      const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: tex,
          transparent: true,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          opacity: 0.78,
        })
      );
      sprite.position.copy(pos);
      sprite.scale.set(2.1, 2.1, 1);
      scene.add(sprite);
      this.lampHalos.push(sprite);
    }

    const courtyardLight = new THREE.PointLight('#ffaa44', 2.4, 14.5, 1.7);
    courtyardLight.position.set(0.0, 2.2, -9.8);
    scene.add(courtyardLight);
  }

  private createChimneySmoke(scene: THREE.Scene, profile: DeviceProfile): void {
    if (this.chimneyOrigins.length === 0) return;

    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
    grad.addColorStop(0.0, 'rgba(185, 200, 224, 0.28)');
    grad.addColorStop(0.5, 'rgba(155, 175, 205, 0.12)');
    grad.addColorStop(1.0, 'rgba(140, 160, 190, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);

    const tex = new THREE.CanvasTexture(canvas);
    const count = profile.chimneySmokePerOrigin;
    for (const origin of this.chimneyOrigins) {
      for (let i = 0; i < count; i++) {
        const mat = new THREE.SpriteMaterial({
          map: tex,
          transparent: true,
          opacity: 0,
          depthWrite: false,
        });
        const sprite = new THREE.Sprite(mat);
        sprite.position.copy(origin);
        sprite.scale.set(0.55, 0.55, 1);
        scene.add(sprite);
        this.smokeParticles.push({
          sprite,
          age: (i / count) * 4.5,
          life: 4.5,
          origin: origin.clone(),
          driftX: -0.45 - Math.random() * 0.25,
        });
      }
    }
  }

  private createRainCurtain(scene: THREE.Scene): void {
    const positions = new Float32Array(this.rainCount * 2 * 3);
    for (let i = 0; i < this.rainCount; i++) {
      const x = (Math.random() - 0.5) * 11.2;
      const y = Math.random() * 8.0 - 0.5;
      const z = -4.5 - Math.random() * 7.2;
      const idx = i * 6;
      positions[idx] = x;
      positions[idx + 1] = y;
      positions[idx + 2] = z;
      positions[idx + 3] = x - 0.045;
      positions[idx + 4] = y - 0.34;
      positions[idx + 5] = z;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const mat = new THREE.LineBasicMaterial({
      color: '#9ec0ea',
      transparent: true,
      opacity: 0.15,
      depthWrite: false,
    });

    this.rainPositions = positions;
    this.rainLines = new THREE.LineSegments(geom, mat);
    this.rainLines.frustumCulled = false;
    scene.add(this.rainLines);
  }

  private createSteamWisps(scene: THREE.Scene, profile: DeviceProfile): void {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
    grad.addColorStop(0.0, 'rgba(245, 236, 224, 0.35)');
    grad.addColorStop(0.5, 'rgba(240, 230, 215, 0.12)');
    grad.addColorStop(1.0, 'rgba(240, 230, 215, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);

    const tex = new THREE.CanvasTexture(canvas);
    const count = profile.steamCount;
    for (let i = 0; i < count; i++) {
      const mat = new THREE.SpriteMaterial({
        map: tex,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      const baseX = this.mugTopPos.x + (Math.random() - 0.5) * 0.14;
      const baseZ = this.mugTopPos.z + (Math.random() - 0.5) * 0.14;
      sprite.position.set(baseX, this.mugTopPos.y, baseZ);
      sprite.scale.set(0.24, 0.24, 1);
      scene.add(sprite);
      this.steamParticles.push({
        sprite,
        age: (i / count) * 2.4,
        life: 2.4,
        baseX,
        baseZ,
        driftX: (Math.random() - 0.5) * 0.12,
      });
    }
  }

  public update(dt: number, elapsed: number): void {
    const clampedDt = Math.min(dt, 0.05);
    this.foliageWindUniform.value = elapsed;

    // 1. Procedural volumetric candle flames, synchronized lights & subsurface wax glow
    if (this.procFlameMain) {
      const res = this.procFlameMain.update(elapsed);
      this.candleWaxGlowUniform.value = 0.85 * res.intensity;
      if (this.lightMain) {
        this.lightMain.intensity = 2.85 * res.intensity;
        this.lightMain.position.set(
          this.lightMainBasePos.x + res.swayX * 0.028,
          this.lightMainBasePos.y,
          this.lightMainBasePos.z + res.swayZ * 0.028
        );
      }
    }

    if (this.procFlameSill) {
      const res2 = this.procFlameSill.update(elapsed);
      if (this.lightSill) {
        this.lightSill.intensity = 1.35 * res2.intensity;
        this.lightSill.position.set(
          this.lightSillBasePos.x + res2.swayX * 0.02,
          this.lightSillBasePos.y,
          this.lightSillBasePos.z + res2.swayZ * 0.02
        );
      }
    }

    // 2. Gentle lateral drift on layered distant valley smog curtains (trees sway via GPU wind shader)
    for (let i = 0; i < this.smogLayers.length; i++) {
      const layer = this.smogLayers[i];
      layer.mesh.position.x = layer.baseX + Math.sin(elapsed * layer.speed + layer.phase) * layer.amp;
    }

    // 3. Falling 3D rain curtain outside window
    if (this.rainPositions && this.rainLines) {
      const pos = this.rainPositions;
      const vx = -1.55 * clampedDt;
      const vy = -11.8 * clampedDt;
      for (let i = 0; i < this.rainCount; i++) {
        const idx = i * 6;
        let x = pos[idx] + vx;
        let y = pos[idx + 1] + vy;
        if (y < -0.5) {
          y += 8.5;
          x = (Math.random() - 0.5) * 11.2;
        }
        pos[idx] = x;
        pos[idx + 1] = y;
        pos[idx + 3] = x - 0.045;
        pos[idx + 4] = y - 0.34;
      }
      (this.rainLines.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    }

    // 4. Village hearthlight, lantern shimmer, chimney smoke & tea steam
    if (this.villageGlowMat) {
      this.villageGlowMat.emissiveIntensity =
        3.5 + Math.sin(elapsed * 4.1) * 0.22 + Math.sin(elapsed * 9.3 + 0.8) * 0.14;
    }

    if (this.lanternGlowMat) {
      this.lanternGlowMat.emissiveIntensity =
        5.0 + Math.sin(elapsed * 5.6 + 0.4) * 0.32 + Math.sin(elapsed * 11.8) * 0.16;
    }

    for (let i = 0; i < this.lampHalos.length; i++) {
      const s = 2.0 + Math.sin(elapsed * 4.2 + i * 1.4) * 0.12;
      this.lampHalos[i].scale.set(s, s, 1);
    }

    for (const sp of this.smokeParticles) {
      sp.age += clampedDt;
      if (sp.age >= sp.life) sp.age -= sp.life;
      const u = sp.age / sp.life;
      sp.sprite.position.set(
        sp.origin.x + sp.driftX * u + Math.sin(elapsed * 0.9 + sp.age) * 0.12,
        sp.origin.y + u * 2.4,
        sp.origin.z + Math.cos(elapsed * 0.7 + sp.age) * 0.10
      );
      const s = 0.45 + u * 1.35;
      sp.sprite.scale.set(s, s, 1);
      (sp.sprite.material as THREE.SpriteMaterial).opacity = Math.sin(u * Math.PI) * 0.24;
    }

    for (const p of this.steamParticles) {
      p.age += clampedDt;
      if (p.age >= p.life) p.age -= p.life;
      const u = p.age / p.life;
      p.sprite.position.set(
        p.baseX + Math.sin(elapsed * 1.8 + p.age * 2.5) * 0.05 + p.driftX * u,
        this.mugTopPos.y + u * 0.72,
        p.baseZ + Math.cos(elapsed * 1.4 + p.age * 2.0) * 0.04
      );
      const s = 0.22 + u * 0.36;
      p.sprite.scale.set(s, s, 1);
      (p.sprite.material as THREE.SpriteMaterial).opacity = Math.sin(u * Math.PI) * 0.28;
    }
  }
}
