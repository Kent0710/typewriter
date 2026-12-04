import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import rawConfig from '../data/typewriterConfig.json';
import { createKeycapAtlasTexture } from './KeycapAtlas';
import { PaperSystem, type InkColor } from './PaperSystem';
import { PaperStackManager } from './PaperStackManager';
import { SoundEngine } from './SoundEngine';
import type { KeyConfig, TypewriterConfig } from './types';
import type { DeviceProfile } from '../utils/deviceProfile';

const CONFIG = rawConfig as TypewriterConfig;

interface KeyAnimState {
  config: KeyConfig;
  object: THREE.Object3D;
  restY: number;
  pressAmount: number; // 0..1
  heldPhysical: boolean;
  tapTimer: number;
}

interface TypebarAnimState {
  object: THREE.Object3D;
  phase: 'idle' | 'strike' | 'dwell' | 'return';
  elapsed: number;
  pendingStamp: {
    line: number;
    col: number;
    advanceCol: number;
    char: string;
    ink: InkColor;
  } | null;
}

export class TypewriterController {
  private readonly cfg = CONFIG.constants;
  private readonly sound = new SoundEngine();
  private readonly profile: DeviceProfile;
  private readonly paper: PaperSystem;
  private readonly paperStack: PaperStackManager;
  private mechanicallyActive = false;
  private wasReading = false;

  public root: THREE.Object3D | null = null;
  private activeCamera: THREE.Camera | null = null;
  private readonly keysByCode = new Map<string, KeyAnimState>();
  private readonly keyByChar = new Map<string, { code: string; needsShift: boolean }>();
  private readonly typebars: TypebarAnimState[] = [];
  private readonly interactables: THREE.Object3D[] = [];
  private readonly readingInteractables: THREE.Object3D[] = [];
  private readonly interactableTag = new WeakMap<
    THREE.Object3D,
    { kind: string; code?: string; pageIndex?: number }
  >();
  private hasTypedOnCurrentSheet = false;

  private carriage: THREE.Object3D | null = null;
  private platen: THREE.Object3D | null = null;
  private vibrator: THREE.Object3D | null = null;
  private vibratorRestY = 0;
  private spoolLeft: THREE.Object3D | null = null;
  private spoolRight: THREE.Object3D | null = null;
  private returnLever: THREE.Object3D | null = null;
  private returnLeverRestY = 0;
  private inkLever: THREE.Object3D | null = null;
  private typeBasket: THREE.Object3D | null = null;
  private typeBasketRestY = 0;

  // Typewriter logical state
  private col = 0;
  private line = 0;
  private inkColor: InkColor = 'black';
  private shiftLeftHeld = false;
  private shiftRightHeld = false;
  private capsLockOn = false;

  // Smooth mechanical targets & actuals
  private carriageX = 0;
  private targetCarriageX = 0;
  private feedLength: number;
  private targetFeedLength: number;
  private spoolAngle = 0;
  private targetSpoolAngle = 0;
  private vibratorLift = 0;
  private vibratorPeak = 0.10;
  private returnLeverAnim = 0;
  private inkLeverAngle = -0.18;
  private targetInkLeverAngle = -0.18;
  private basketShift = 0;

  constructor(maxAnisotropy: number, profile: DeviceProfile) {
    this.profile = profile;
    const cappedAniso = Math.min(profile.maxAnisoCap, maxAnisotropy);
    this.paper = new PaperSystem(this.cfg, cappedAniso, {
      canvasScale: profile.paperCanvasScale,
      skipFallbackTexture: profile.isMobile,
    });
    this.paperStack = new PaperStackManager(this.paper, this.sound, cappedAniso);
    this.feedLength = this.cfg.initialFeed;
    this.targetFeedLength = this.cfg.initialFeed;
    this.carriageX = this.computeCarriageX(0);
    this.targetCarriageX = this.carriageX;

    for (const k of CONFIG.keys) {
      if (k.isPrintable) {
        this.keyByChar.set(k.primary, { code: k.code, needsShift: false });
        if (k.shifted) {
          this.keyByChar.set(k.shifted, { code: k.code, needsShift: true });
        }
      }
    }
  }

  private computeCarriageX(col: number): number {
    return this.cfg.paperWidth * 0.5 - this.cfg.marginX - col * this.cfg.charPitch;
  }

  public async load(
    scene: THREE.Scene,
    renderer: THREE.WebGLRenderer,
    sharedDracoLoader?: DRACOLoader
  ): Promise<void> {
    const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();
    this.paper.bindRenderer(renderer);

    const dracoLoader = sharedDracoLoader ?? new DRACOLoader();
    if (!sharedDracoLoader) {
      dracoLoader.setDecoderPath('/draco/');
    }

    const loader = new GLTFLoader();
    loader.setDRACOLoader(dracoLoader);

    const gltf = await loader.loadAsync('/models/typewriter.glb');
    const root = gltf.scene;
    this.root = root;

    const maxAniso = Math.min(this.profile.maxAnisoCap, maxAnisotropy);
    const keycapTex = createKeycapAtlasTexture(
      CONFIG.keys,
      maxAniso,
      this.profile.keycapAtlasSize
    );
    const enhancedMats = new Set<THREE.Material>();

    const keyConfigMap = new Map<string, KeyConfig>();
    for (const k of CONFIG.keys) {
      keyConfigMap.set(`Key_${k.code}`, k);
    }

    const typebarTemp = new Map<number, THREE.Object3D>();

    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;

        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m || enhancedMats.has(m)) continue;
          enhancedMats.add(m);
          const std = m as THREE.MeshStandardMaterial;
          std.fog = false;
          if (std.map) std.map.anisotropy = maxAniso;
          if (std.roughnessMap) std.roughnessMap.anisotropy = maxAniso;
          if (std.normalMap) std.normalMap.anisotropy = maxAniso;

          if (m.name === 'Mat_Keycap_Face') {
            const phys = m as THREE.MeshPhysicalMaterial;
            phys.map = keycapTex;
            phys.color.setHex(0xeae2d2);
            phys.roughness = 0.46;
            phys.clearcoat = 0.06;
            phys.clearcoatRoughness = 0.40;
            phys.needsUpdate = true;
          }
        }
      }

      if (obj.name === 'Carriage_Group') {
        this.carriage = obj;
      } else if (obj.name === 'Platen_Assembly') {
        this.platen = obj;
      } else if (obj.name === 'Ribbon_Vibrator') {
        this.vibrator = obj;
        this.vibratorRestY = obj.position.y;
      } else if (obj.name === 'Spool_Left') {
        this.spoolLeft = obj;
      } else if (obj.name === 'Spool_Right') {
        this.spoolRight = obj;
      } else if (obj.name === 'Return_Lever_Pivot') {
        this.returnLever = obj;
        this.returnLeverRestY = obj.rotation.y;
      } else if (obj.name === 'Return_Lever') {
        this.registerInteractable(obj, { kind: 'return' });
      } else if (obj.name === 'Ink_Selector_Lever') {
        this.inkLever = obj;
      } else if (obj.name === 'Ink_Selector_Handle' || obj.name === 'Ink_Selector_Base') {
        this.registerInteractable(obj, { kind: 'ink' });
      } else if (obj.name === 'Platen_Knob_Right') {
        this.registerInteractable(obj, { kind: 'feedDown' });
      } else if (obj.name === 'Platen_Knob_Left') {
        this.registerInteractable(obj, { kind: 'feedUp' });
      } else if (obj.name === 'Type_Basket_Segment') {
        this.typeBasket = obj;
        this.typeBasketRestY = obj.position.y;
      } else if (obj.name === 'Paper_Sheet' && (obj as THREE.Mesh).isMesh) {
        this.paper.bindMesh(obj as THREE.Mesh);
      } else if (keyConfigMap.has(obj.name)) {
        const kcfg = keyConfigMap.get(obj.name)!;
        this.keysByCode.set(kcfg.code, {
          config: kcfg,
          object: obj,
          restY: obj.position.y,
          pressAmount: 0,
          heldPhysical: false,
          tapTimer: 0,
        });
        this.registerInteractable(obj, { kind: 'key', code: kcfg.code });
      } else if (obj.name.startsWith('Typebar_') && !obj.name.startsWith('Typebar_Pivot_') && !obj.name.startsWith('Typebar_Rest')) {
        const idx = parseInt(obj.name.replace('Typebar_', ''), 10);
        if (!Number.isNaN(idx)) {
          typebarTemp.set(idx, obj);
        }
      }
    });

    // Populate ordered typebar array
    const maxIdx = Math.max(...typebarTemp.keys(), -1);
    for (let i = 0; i <= maxIdx; i++) {
      const tbObj = typebarTemp.get(i);
      if (tbObj) {
        this.typebars[i] = {
          object: tbObj,
          phase: 'idle',
          elapsed: 0,
          pendingStamp: null,
        };
      }
    }

    if (this.carriage) {
      this.carriage.position.x = this.carriageX;
    }

    scene.add(root);
    if (!sharedDracoLoader) {
      dracoLoader.dispose();
    }
  }

  private registerInteractable(
    obj: THREE.Object3D,
    tag: { kind: string; code?: string; pageIndex?: number }
  ): void {
    this.interactables.push(obj);
    this.interactableTag.set(obj, tag);
  }

  private unregisterInteractable(obj: THREE.Object3D): void {
    const idx = this.interactables.indexOf(obj);
    if (idx >= 0) {
      this.interactables.splice(idx, 1);
    }
    this.interactableTag.delete(obj);
  }

  public bindEnvironment(
    scene: THREE.Scene,
    sparePaperMesh: THREE.Mesh | null,
    spareAnchor: { position: THREE.Vector3; rotY: number },
    onReadingChange: (reading: boolean) => void
  ): void {
    if (sparePaperMesh) {
      const rawMat = Array.isArray(sparePaperMesh.material)
        ? sparePaperMesh.material[0]
        : sparePaperMesh.material;
      if (rawMat && (rawMat as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
        this.paper.applyParchmentMaterial(rawMat as THREE.MeshStandardMaterial);
      }
      this.registerInteractable(sparePaperMesh, { kind: 'spareStack' });
    }
    this.paperStack.bindScene(scene, sparePaperMesh, spareAnchor, {
      onRegisterPage: (mesh, pageIndex) => {
        this.registerInteractable(mesh, { kind: 'finishedPage', pageIndex });
      },
      onUnregisterPage: (mesh) => {
        this.unregisterInteractable(mesh);
      },
      onReadingChange,
    });

    const { prev, next } = this.paperStack.getReadingArrowMeshes();
    this.readingInteractables.length = 0;
    this.readingInteractables.push(prev, next);
    this.interactableTag.set(prev, { kind: 'readPrev' });
    this.interactableTag.set(next, { kind: 'readNext' });
  }

  public isReadingPage(): boolean {
    return this.paperStack.isReading();
  }

  public unlockAudio(): void {
    this.sound.unlock();
  }

  public onVisibilityChange(visible: boolean): void {
    if (visible) {
      this.sound.handleVisibilityReturn();
    }
  }

  public closeReadingPage(): void {
    this.paperStack.closeReading();
  }

  public stepReadingPage(delta: number): void {
    if (this.activeCamera) {
      this.paperStack.stepReadingPage(delta, this.activeCamera);
    }
  }

  public getReadingInteractables(): THREE.Object3D[] {
    return this.readingInteractables.filter((obj) => obj.visible);
  }

  public handleReadingClick(hitObject: THREE.Object3D | null): void {
    let cur = hitObject;
    while (cur) {
      const tag = this.interactableTag.get(cur);
      if (tag) {
        if (tag.kind === 'readPrev') {
          this.stepReadingPage(-1);
          return;
        }
        if (tag.kind === 'readNext') {
          this.stepReadingPage(1);
          return;
        }
      }
      cur = cur.parent;
    }
    this.paperStack.closeReading();
  }

  public handleHoverObject(hitObject: THREE.Object3D | null): boolean {
    if (this.paperStack.isReading()) {
      let dir: -1 | 0 | 1 = 0;
      let cur = hitObject;
      while (cur) {
        const tag = this.interactableTag.get(cur);
        if (tag?.kind === 'readPrev') {
          dir = -1;
          break;
        }
        if (tag?.kind === 'readNext') {
          dir = 1;
          break;
        }
        cur = cur.parent;
      }
      this.paperStack.setHoveredReadingArrow(dir);
      return true;
    }

    let kind: 'none' | 'spare' | 'finished' = 'none';
    let hoveredIdx: number | null = null;
    let actionable = false;
    let cur = hitObject;

    while (cur) {
      const tag = this.interactableTag.get(cur);
      if (tag) {
        if (tag.kind === 'spareStack') {
          kind = 'spare';
          actionable = this.hasTypedOnCurrentSheet;
        } else if (tag.kind === 'finishedPage' && tag.pageIndex !== undefined) {
          kind = 'finished';
          hoveredIdx = tag.pageIndex;
          actionable = true;
        } else {
          actionable = true;
        }
        break;
      }
      cur = cur.parent;
    }

    this.paperStack.setHoverTarget(kind, hoveredIdx, this.hasTypedOnCurrentSheet);
    return actionable;
  }

  public getInteractables(): THREE.Object3D[] {
    return this.interactables;
  }

  public handleRaycastClick(hitObject: THREE.Object3D): void {
    if (this.paperStack.isReading()) {
      this.handleReadingClick(hitObject);
      return;
    }
    if (this.paperStack.isSwapping()) return;

    let cur: THREE.Object3D | null = hitObject;
    while (cur) {
      const tag = this.interactableTag.get(cur);
      if (tag) {
        if (tag.kind === 'key' && tag.code) {
          this.triggerVirtualKey(tag.code);
        } else if (tag.kind === 'return') {
          this.carriageReturn();
        } else if (tag.kind === 'ink') {
          this.toggleInkColor();
        } else if (tag.kind === 'feedDown') {
          this.stepLine(1);
        } else if (tag.kind === 'feedUp') {
          this.stepLine(-1);
        } else if (tag.kind === 'spareStack') {
          if (this.hasTypedOnCurrentSheet) {
            this.finishAndReloadPage(true);
          }
        } else if (tag.kind === 'finishedPage' && tag.pageIndex !== undefined && this.activeCamera) {
          this.paperStack.openPageForReading(tag.pageIndex, this.activeCamera);
        }
        return;
      }
      cur = cur.parent;
    }
  }

  public onKeyDown(e: KeyboardEvent): void {
    if (this.paperStack.isReading()) {
      if (e.code === 'Escape') {
        e.preventDefault();
        this.paperStack.closeReading();
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        this.stepReadingPage(-1);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        this.stepReadingPage(1);
      }
      return;
    }

    if ((e.ctrlKey || e.metaKey) && e.code === 'Enter') {
      e.preventDefault();
      this.finishAndReloadPage(true);
      return;
    }

    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (this.paperStack.isSwapping()) return;

    // Prevent browser defaults for typewriter keys
    if (
      e.code === 'Space' ||
      e.code === 'Backspace' ||
      e.code === 'Tab' ||
      e.code === 'Enter' ||
      e.code === 'Slash' ||
      e.code === 'Quote'
    ) {
      e.preventDefault();
    }

    if (e.repeat && (e.code === 'ShiftLeft' || e.code === 'ShiftRight' || e.code === 'CapsLock')) {
      return;
    }

    if (e.code === 'ShiftLeft') {
      this.shiftLeftHeld = true;
      this.setKeyHeld('ShiftLeft', true);
      this.sound.playShift(true);
      return;
    }
    if (e.code === 'ShiftRight') {
      this.shiftRightHeld = true;
      this.setKeyHeld('ShiftRight', true);
      this.sound.playShift(true);
      return;
    }
    if (e.code === 'CapsLock') {
      this.capsLockOn = !this.capsLockOn;
      this.setKeyHeld('CapsLock', this.capsLockOn);
      this.sound.playShift(this.capsLockOn);
      return;
    }

    if (e.code === 'Space') {
      this.setKeyHeld('Space', true);
      this.pressSpace();
      return;
    }
    if (e.code === 'Backspace') {
      this.setKeyHeld('Backspace', true);
      this.pressBackspace();
      return;
    }
    if (e.code === 'Tab') {
      this.setKeyHeld('Tab', true);
      this.pressTab();
      return;
    }
    if (e.code === 'Enter') {
      this.setKeyHeld('Enter', true);
      this.carriageReturn();
      return;
    }

    // Printable character via physical key code or fallback char lookup
    const keyState = this.keysByCode.get(e.code);
    if (keyState && keyState.config.isPrintable) {
      this.setKeyHeld(e.code, true);
      const char = this.resolvePrintableChar(keyState.config, e.key);
      this.strikePrintable(keyState.config, char);
      return;
    }

    if (e.key && e.key.length === 1) {
      const mapped = this.keyByChar.get(e.key);
      if (mapped) {
        const mappedState = this.keysByCode.get(mapped.code);
        if (mappedState) {
          this.tapKeyVisual(mapped.code);
          this.strikePrintable(mappedState.config, e.key);
        }
      }
    }
  }

  public onKeyUp(e: KeyboardEvent): void {
    if (e.code === 'ShiftLeft') {
      this.shiftLeftHeld = false;
      this.setKeyHeld('ShiftLeft', false);
      return;
    }
    if (e.code === 'ShiftRight') {
      this.shiftRightHeld = false;
      this.setKeyHeld('ShiftRight', false);
      return;
    }
    if (e.code === 'CapsLock') return;

    this.setKeyHeld(e.code, false);
  }

  private resolvePrintableChar(kcfg: KeyConfig, eventKey?: string): string {
    if (eventKey && eventKey.length === 1) {
      return eventKey;
    }
    const shifted = this.shiftLeftHeld || this.shiftRightHeld;
    if (/^[a-z]$/.test(kcfg.primary)) {
      return (shifted !== this.capsLockOn) ? kcfg.shifted : kcfg.primary;
    }
    return shifted ? kcfg.shifted : kcfg.primary;
  }

  private triggerVirtualKey(code: string): void {
    if (code === 'ShiftLeft' || code === 'ShiftRight') {
      this.capsLockOn = !this.capsLockOn;
      this.setKeyHeld(code, this.capsLockOn);
      this.sound.playShift(this.capsLockOn);
      return;
    }
    if (code === 'CapsLock') {
      this.capsLockOn = !this.capsLockOn;
      this.setKeyHeld('CapsLock', this.capsLockOn);
      this.sound.playShift(this.capsLockOn);
      return;
    }
    this.tapKeyVisual(code);
    if (code === 'Space') {
      this.pressSpace();
    } else if (code === 'Backspace') {
      this.pressBackspace();
    } else if (code === 'Tab') {
      this.pressTab();
    } else if (code === 'Enter') {
      this.carriageReturn();
    } else {
      const state = this.keysByCode.get(code);
      if (state && state.config.isPrintable) {
        const char = this.resolvePrintableChar(state.config);
        this.strikePrintable(state.config, char);
      }
    }
  }

  private setKeyHeld(code: string, held: boolean): void {
    const state = this.keysByCode.get(code);
    if (state) {
      state.heldPhysical = held;
    }
  }

  private tapKeyVisual(code: string): void {
    const state = this.keysByCode.get(code);
    if (state) {
      state.tapTimer = 0.085;
    }
  }

  private strikePrintable(kcfg: KeyConfig, char: string): void {
    if (this.paperStack.isSwapping() || this.paperStack.isReading()) return;

    if (this.col >= this.cfg.maxCols) {
      this.carriageReturn();
      if (this.paperStack.isSwapping()) return;
    }

    if (char.trim().length > 0) {
      this.hasTypedOnCurrentSheet = true;
    }
    const tbIdx = kcfg.typebarIndex;
    const tb = this.typebars[tbIdx];
    const stampCol = this.col;
    const stampLine = this.line;

    if (tb) {
      // If re-struck mid-flight, flush any pending stamp immediately
      if (tb.pendingStamp) {
        this.paper.stampChar(
          tb.pendingStamp.line,
          tb.pendingStamp.col,
          tb.pendingStamp.char,
          tb.pendingStamp.ink
        );
      }
      tb.phase = 'strike';
      tb.elapsed = 0;
      tb.pendingStamp = {
        line: stampLine,
        col: stampCol,
        advanceCol: stampCol + 1,
        char,
        ink: this.inkColor,
      };
    } else {
      this.paper.stampChar(stampLine, stampCol, char, this.inkColor);
      this.targetCarriageX = this.computeCarriageX(stampCol + 1);
    }

    // Peak lift scales with ink band; envelope is driven smoothly by typebars
    this.vibratorPeak = this.inkColor === 'red' ? 0.135 : 0.10;
    this.targetSpoolAngle += 0.085;
    this.col++;

    // Sound effects
    this.sound.playKeyStrike(tbIdx >= 0 ? tbIdx : char.charCodeAt(0));
    if (this.col === this.cfg.maxCols - 6) {
      this.sound.playMarginBell();
    }
  }

  private pressSpace(): void {
    if (this.paperStack.isSwapping() || this.paperStack.isReading()) return;
    if (this.col >= this.cfg.maxCols) {
      this.carriageReturn();
      return;
    }
    this.col++;
    this.targetCarriageX = this.computeCarriageX(this.col);
    this.sound.playSpacebar();
    if (this.col === this.cfg.maxCols - 6) {
      this.sound.playMarginBell();
    }
  }

  private pressBackspace(): void {
    if (this.paperStack.isSwapping() || this.paperStack.isReading()) return;
    if (this.col > 0) {
      this.col--;
      this.targetCarriageX = this.computeCarriageX(this.col);
    }
    this.sound.playBackspace();
  }

  private pressTab(): void {
    if (this.paperStack.isSwapping() || this.paperStack.isReading()) return;
    const nextStop = Math.min(this.cfg.maxCols, Math.floor(this.col / 4 + 1) * 4);
    this.col = nextStop;
    this.targetCarriageX = this.computeCarriageX(this.col);
    this.sound.playSpacebar();
  }

  public finishAndReloadPage(archiveCurrent = this.hasTypedOnCurrentSheet): void {
    if (!this.hasTypedOnCurrentSheet || this.paperStack.isSwapping() || this.paperStack.isReading()) {
      return;
    }

    // Flush any mid-flight typebar stamps before snapshotting finished page
    for (const tb of this.typebars) {
      if (tb.pendingStamp) {
        this.paper.stampChar(
          tb.pendingStamp.line,
          tb.pendingStamp.col,
          tb.pendingStamp.char,
          tb.pendingStamp.ink
        );
        tb.pendingStamp = null;
      }
    }

    const startCarriageX = this.carriageX;
    const homeCarriageX = this.computeCarriageX(0);
    const startFeed = this.feedLength;

    this.col = 0;
    this.line = 0;
    this.hasTypedOnCurrentSheet = false;
    this.targetCarriageX = archiveCurrent ? startCarriageX : homeCarriageX;
    this.targetFeedLength = startFeed;
    this.returnLeverAnim = 1.0;

    this.paperStack.startPageCycle(
      startCarriageX,
      homeCarriageX,
      startFeed,
      this.cfg,
      archiveCurrent
    );
  }

  private carriageReturn(): void {
    if (this.paperStack.isSwapping() || this.paperStack.isReading()) return;

    if (this.line >= this.cfg.maxLines - 1) {
      if (this.hasTypedOnCurrentSheet) {
        this.finishAndReloadPage(true);
      } else {
        this.col = 0;
        this.targetCarriageX = this.computeCarriageX(0);
        this.returnLeverAnim = 1.0;
        this.sound.playCarriageReturn();
      }
      return;
    }

    this.col = 0;
    this.targetCarriageX = this.computeCarriageX(0);
    this.returnLeverAnim = 1.0;
    this.line++;
    this.targetFeedLength = this.cfg.initialFeed + this.line * this.cfg.linePitch;
    this.paper.triggerFlutter(0.065);
    this.sound.playCarriageReturn();
  }

  private stepLine(delta: number): void {
    this.line = Math.max(0, Math.min(this.cfg.maxLines - 1, this.line + delta));
    this.targetFeedLength = this.cfg.initialFeed + this.line * this.cfg.linePitch;
    this.paper.triggerFlutter(0.025 * Math.sign(delta));
    this.sound.playLineFeed();
  }

  private toggleInkColor(): void {
    this.inkColor = this.inkColor === 'black' ? 'red' : 'black';
    this.targetInkLeverAngle = this.inkColor === 'black' ? -0.18 : 0.22;
    this.sound.playInkToggle();
  }

  public isMechanicallyActive(): boolean {
    return this.mechanicallyActive;
  }

  public update(dt: number, camera?: THREE.Camera): void {
    if (camera) {
      this.activeCamera = camera;
    }
    const clampedDt = Math.min(dt, 0.05);
    let active = false;

    // 1. Keycap depression & release (frame-rate-independent exponential smoothing)
    for (const key of this.keysByCode.values()) {
      if (key.tapTimer > 0) {
        key.tapTimer = Math.max(0, key.tapTimer - clampedDt);
      }
      if (key.heldPhysical || key.tapTimer > 0 || key.pressAmount > 0.005) {
        active = true;
      }
      const targetPress = key.heldPhysical || key.tapTimer > 0 ? 1 : 0;
      const speed = targetPress > key.pressAmount ? 38 : 22;
      key.pressAmount += (targetPress - key.pressAmount) * (1 - Math.exp(-speed * clampedDt));
      key.object.position.y = key.restY - key.pressAmount * 0.062;
    }

    // 2. Basket shift animation
    const shiftActive = this.shiftLeftHeld || this.shiftRightHeld || this.capsLockOn;
    const targetBasket = shiftActive ? -0.026 : 0;
    if (Math.abs(targetBasket - this.basketShift) > 0.001) {
      active = true;
    }
    this.basketShift += (targetBasket - this.basketShift) * (1 - Math.exp(-24 * clampedDt));
    if (this.typeBasket) {
      this.typeBasket.position.y = this.typeBasketRestY + this.basketShift;
    }

    // 3. Ballistic typebars + continuous strike-envelope tracking for flicker-free ribbon lift
    const strikeDur = 0.036;
    const dwellDur = 0.012;
    const returnDur = 0.095;
    const restX = this.cfg.typebarRestRotX;
    const strikeX = this.cfg.typebarStrikeRotX;
    let maxStrikeLift = 0;

    for (const tb of this.typebars) {
      if (tb.phase === 'idle') continue;
      active = true;
      tb.elapsed += clampedDt;

      if (tb.phase === 'strike') {
        const u = Math.min(1, tb.elapsed / strikeDur);
        const eased = u * u * (2.2 - 1.2 * u);
        tb.object.rotation.x = restX + (strikeX - restX) * eased;
        maxStrikeLift = Math.max(maxStrikeLift, eased);
        if (u >= 1) {
          if (tb.pendingStamp) {
            this.paper.stampChar(
              tb.pendingStamp.line,
              tb.pendingStamp.col,
              tb.pendingStamp.char,
              tb.pendingStamp.ink
            );
            this.targetCarriageX = this.computeCarriageX(tb.pendingStamp.advanceCol);
            tb.pendingStamp = null;
          }
          tb.phase = 'dwell';
          tb.elapsed = 0;
        }
      } else if (tb.phase === 'dwell') {
        tb.object.rotation.x = strikeX;
        maxStrikeLift = 1;
        if (tb.elapsed >= dwellDur) {
          tb.phase = 'return';
          tb.elapsed = 0;
        }
      } else if (tb.phase === 'return') {
        const u = Math.min(1, tb.elapsed / returnDur);
        const bounce = Math.sin(u * Math.PI) * 0.04 * (1 - u);
        const eased = 1 - Math.pow(1 - u, 2.5);
        tb.object.rotation.x = strikeX + (restX - strikeX) * eased - bounce;
        maxStrikeLift = Math.max(maxStrikeLift, 1 - eased);
        if (u >= 1) {
          tb.object.rotation.x = restX;
          tb.phase = 'idle';
          tb.elapsed = 0;
        }
      }
    }

    // 4. Smooth continuous Ribbon Vibrator (no abrupt timer discontinuity)
    const targetVibLift = this.vibratorPeak * maxStrikeLift;
    this.vibratorLift += (targetVibLift - this.vibratorLift) * (1 - Math.exp(-34 * clampedDt));
    if (this.vibrator) {
      this.vibrator.position.y = this.vibratorRestY + this.vibratorLift;
    }

    // 5. Spools
    this.spoolAngle += (this.targetSpoolAngle - this.spoolAngle) * (1 - Math.exp(-18 * clampedDt));
    if (this.spoolLeft) this.spoolLeft.rotation.y = this.spoolAngle;
    if (this.spoolRight) this.spoolRight.rotation.y = this.spoolAngle;

    const wasSwapping = this.paperStack.isSwapping();
    if (this.activeCamera) {
      this.paperStack.update(clampedDt, this.activeCamera);
    }
    const nowSwapping = this.paperStack.isSwapping();
    if (nowSwapping && !this.paperStack.isRollingOut()) {
      this.targetCarriageX = this.computeCarriageX(0);
    } else if (wasSwapping && !nowSwapping) {
      this.feedLength = this.cfg.initialFeed;
      this.targetFeedLength = this.cfg.initialFeed;
    }

    // 6. Carriage X & Return Lever
    if (Math.abs(this.targetCarriageX - this.carriageX) > 0.001) {
      active = true;
    }
    this.carriageX += (this.targetCarriageX - this.carriageX) * (1 - Math.exp(-22 * clampedDt));
    if (this.carriage) {
      this.carriage.position.x = this.carriageX;
    }

    if (this.returnLeverAnim > 0) {
      active = true;
      this.returnLeverAnim = Math.max(0, this.returnLeverAnim - clampedDt * 4.5);
    }
    if (this.returnLever) {
      const pull = Math.sin(this.returnLeverAnim * Math.PI);
      this.returnLever.rotation.y = this.returnLeverRestY - pull * 0.42;
    }

    // 7. Ink selector lever
    if (Math.abs(this.targetInkLeverAngle - this.inkLeverAngle) > 0.001) {
      active = true;
    }
    this.inkLeverAngle += (this.targetInkLeverAngle - this.inkLeverAngle) * (1 - Math.exp(-20 * clampedDt));
    if (this.inkLever) {
      this.inkLever.rotation.x = this.inkLeverAngle;
    }

    // 8. Platen rotation & Paper feed
    const controlledFeed = this.paperStack.getControlledFeedLength();
    if (controlledFeed !== null) {
      active = true;
      this.feedLength = controlledFeed;
      this.targetFeedLength = controlledFeed;
    } else {
      if (Math.abs(this.targetFeedLength - this.feedLength) > 0.001) {
        active = true;
      }
      this.feedLength += (this.targetFeedLength - this.feedLength) * (1 - Math.exp(-18 * clampedDt));
    }
    this.paper.setFeedLength(this.feedLength);
    this.paper.update(clampedDt);

    if (this.platen) {
      const deltaFeed = this.feedLength - this.cfg.initialFeed;
      this.platen.rotation.x = -deltaFeed / this.cfg.platenR;
    }

    if (this.paperStack.isSwapping()) {
      active = true;
    }
    const readingNow = this.paperStack.isReading();
    if (readingNow !== this.wasReading) {
      active = true;
      this.wasReading = readingNow;
    }
    this.mechanicallyActive = active;
  }
}
