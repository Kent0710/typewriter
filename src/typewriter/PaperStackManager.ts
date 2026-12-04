import * as THREE from 'three';
import type { PaperSystem } from './PaperSystem';
import type { SoundEngine } from './SoundEngine';
import type { TypewriterConstants } from './types';

interface StoredPage {
  index: number;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  texture: THREE.CanvasTexture;
  restPos: THREE.Vector3;
  restQuat: THREE.Quaternion;
  hoverOffset: number;
}

type SwapStage = 'idle' | 'swapping';
type ReadStage = 'idle' | 'lifting' | 'open' | 'sliding' | 'returning';
export type HoverTargetKind = 'none' | 'spare' | 'finished';

const SHEET_W = 2.16;
const SHEET_H = 2.80;
const MAX_STORED_PAGES = 24;
const FINISHED_STACK_POS = new THREE.Vector3(3.62, 0.015, 1.12);
const FINISHED_STACK_BASE_ROT_Y = -0.06;

export class PaperStackManager {
  private readonly maxAniso: number;
  private readonly paper: PaperSystem;
  private readonly sound: SoundEngine;

  private scene: THREE.Scene | null = null;
  private onRegisterPage: ((mesh: THREE.Mesh, pageIndex: number) => void) | null = null;
  private onUnregisterPage: ((mesh: THREE.Mesh) => void) | null = null;
  private onReadingChange: ((reading: boolean) => void) | null = null;

  private readonly flatGeom: THREE.PlaneGeometry;
  private readonly flexGeom: THREE.PlaneGeometry;
  private readonly flexRestY: Float32Array;
  private readonly blankSheetMesh: THREE.Mesh;
  private readonly blankTexture: THREE.CanvasTexture;

  private readonly pages: StoredPage[] = [];
  private nextPageId = 0;
  private spareAnchorPos = new THREE.Vector3(3.48, 0.095, -1.72);
  private spareAnchorRotY = 0.05;
  private sparePaperMesh: THREE.Mesh | null = null;
  private readonly spareRestPos = new THREE.Vector3(3.48, 0.045, -1.72);
  private spareHoverLift = 0;

  // Diegetic 3D hover badges (zero HTML DOM)
  private readonly spareHoverBadge: THREE.Sprite;
  private readonly readHoverBadge: THREE.Sprite;
  private readonly readBadgeCanvas: HTMLCanvasElement;
  private readonly readBadgeTex: THREE.CanvasTexture;
  private hoveredKind: HoverTargetKind = 'none';
  private hoveredPageIndex: number | null = null;
  private hoveredCanSwap = false;
  private spareBadgeOpacity = 0;
  private readBadgeOpacity = 0;
  private badgeClock = 0;

  // Reading mode 3D arrow controls & page counter (zero HTML DOM)
  private readonly prevArrowMesh: THREE.Mesh;
  private readonly nextArrowMesh: THREE.Mesh;
  private readonly counterSprite: THREE.Sprite;
  private readonly counterCanvas: HTMLCanvasElement;
  private readonly counterTex: THREE.CanvasTexture;
  private hoveredArrowDir: -1 | 0 | 1 = 0;
  private prevArrowScale = 1;
  private nextArrowScale = 1;

  // 4-phase swap animation state (1. Roll-Out -> 2. Eject Flight -> 3. Blank Glide -> 4. Roll-In)
  private swapStage: SwapStage = 'idle';
  private swapElapsed = 0;
  private swapArchive = false;
  private swapStartFeed = 0.36;
  private swapEjectClearFeed = 2.8685;
  private swapIntakeStartFeed = -0.6164;
  private swapInitialFeed = 0.36;
  private rollOutDur = 0;
  private ejectFlightStart = 0;
  private ejectFlightEnd = 0;
  private reloadStart = 0;
  private reloadEnd = 0;
  private rollInEnd = 0;

  private ejectStarted = false;
  private swapHasReset = false;
  private swapReloadSoundPlayed = false;
  private swapRollInStarted = false;
  private swapCarriageX = 0;
  private swapPlatenThreeY = 1.02;
  private swapPlatenThreeZ = -1.04;
  private swapExitFeedOffsetY = 1.292;
  private swapExitFeedOffsetZ = -0.574;
  private pendingArchivePage: StoredPage | null = null;

  private readonly ejectMesh: THREE.Mesh;
  private readonly ejectStartPos = new THREE.Vector3();
  private readonly ejectCtrlPos = new THREE.Vector3();
  private readonly ejectEndPos = new THREE.Vector3();
  private readonly ejectStartQuat = new THREE.Quaternion();
  private readonly ejectEndQuat = new THREE.Quaternion();

  private readonly reloadP0 = new THREE.Vector3();
  private readonly reloadP1 = new THREE.Vector3();
  private readonly reloadP2 = new THREE.Vector3();
  private readonly reloadP3 = new THREE.Vector3();
  private readonly reloadStartQuat = new THREE.Quaternion();
  private readonly reloadEndQuat = new THREE.Quaternion();

  // Reading mode state & directional slide transitions (dedicated display meshes prevent desk flicker)
  private readonly readActiveMesh: THREE.Mesh;
  private readonly readOutgoingMesh: THREE.Mesh;
  private readStage: ReadStage = 'idle';
  private readElapsed = 0;
  private readingPageIndex = -1;
  private liftedDeskIndex = -1;
  private slideDir: -1 | 1 = 1;
  private readVisHalfW = 1.72;
  private readSlideOffset = 2.65;
  private readonly readAnimStartPos = new THREE.Vector3();
  private readonly readAnimStartQuat = new THREE.Quaternion();
  private readonly readAnimStartScale = new THREE.Vector3(1, 1, 1);
  private readonly readOutStartPos = new THREE.Vector3();
  private readonly readOutStartQuat = new THREE.Quaternion();
  private readonly readOutStartScale = new THREE.Vector3(0.58, 0.58, 0.58);
  private readOutStartEmissive = 0.26;
  private readonly readCamTargetPos = new THREE.Vector3();
  private readonly readCamTargetQuat = new THREE.Quaternion();
  private readonly readCamTargetScale = new THREE.Vector3(0.58, 0.58, 0.58);

  private readonly unitScale = new THREE.Vector3(1, 1, 1);
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpTiltQuat = new THREE.Quaternion();
  private readonly tmpYAxis = new THREE.Vector3(0, 1, 0);

  constructor(paper: PaperSystem, sound: SoundEngine, maxAnisotropy: number) {
    this.paper = paper;
    this.sound = sound;
    this.maxAniso = Math.min(8, maxAnisotropy);

    this.flatGeom = new THREE.PlaneGeometry(SHEET_W, SHEET_H, 1, 1);
    this.flexGeom = new THREE.PlaneGeometry(SHEET_W, SHEET_H, 10, 14);
    const flexPos = this.flexGeom.getAttribute('position') as THREE.BufferAttribute;
    this.flexRestY = new Float32Array(flexPos.count);
    for (let i = 0; i < flexPos.count; i++) {
      this.flexRestY[i] = flexPos.getY(i);
    }

    this.blankTexture = new THREE.CanvasTexture(this.paper.getBaseCanvas());
    this.blankTexture.flipY = true;
    this.blankTexture.colorSpace = THREE.SRGBColorSpace;
    this.blankTexture.generateMipmaps = false;
    this.blankTexture.minFilter = THREE.LinearFilter;
    this.blankTexture.magFilter = THREE.LinearFilter;
    this.blankTexture.anisotropy = this.maxAniso;
    this.blankTexture.needsUpdate = true;

    const blankMat = this.createSheetMaterial(this.blankTexture, 0.0);
    this.blankSheetMesh = new THREE.Mesh(this.flexGeom, blankMat);
    this.blankSheetMesh.visible = false;
    this.blankSheetMesh.castShadow = true;
    this.blankSheetMesh.receiveShadow = false;
    this.blankSheetMesh.frustumCulled = false;

    const ejectMat = this.createSheetMaterial(this.blankTexture, 0.0);
    this.ejectMesh = new THREE.Mesh(this.flexGeom, ejectMat);
    this.ejectMesh.visible = false;
    this.ejectMesh.castShadow = true;
    this.ejectMesh.receiveShadow = false;
    this.ejectMesh.frustumCulled = false;

    const readActiveMat = this.createSheetMaterial(this.blankTexture, 0.0);
    this.readActiveMesh = new THREE.Mesh(this.flatGeom, readActiveMat);
    this.readActiveMesh.visible = false;
    this.readActiveMesh.castShadow = false;
    this.readActiveMesh.receiveShadow = false;
    this.readActiveMesh.frustumCulled = false;
    this.readActiveMesh.matrixAutoUpdate = false;

    const readOutMat = this.createSheetMaterial(this.blankTexture, 0.0);
    this.readOutgoingMesh = new THREE.Mesh(this.flatGeom, readOutMat);
    this.readOutgoingMesh.visible = false;
    this.readOutgoingMesh.castShadow = false;
    this.readOutgoingMesh.receiveShadow = false;
    this.readOutgoingMesh.frustumCulled = false;
    this.readOutgoingMesh.matrixAutoUpdate = false;

    // 3D Hover Badges
    const spareBadgeCanvas = document.createElement('canvas');
    spareBadgeCanvas.width = 512;
    spareBadgeCanvas.height = 128;
    this.drawPillBadge(spareBadgeCanvas, '↻  NEW PAPER');
    const spareBadgeTex = new THREE.CanvasTexture(spareBadgeCanvas);
    spareBadgeTex.colorSpace = THREE.SRGBColorSpace;
    spareBadgeTex.minFilter = THREE.LinearFilter;
    this.spareHoverBadge = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: spareBadgeTex,
        transparent: true,
        opacity: 0,
        depthTest: false,
        depthWrite: false,
        fog: false,
        toneMapped: false,
      })
    );
    this.spareHoverBadge.scale.set(1.16, 0.29, 1);
    this.spareHoverBadge.renderOrder = 20;
    this.spareHoverBadge.visible = false;

    this.readBadgeCanvas = document.createElement('canvas');
    this.readBadgeCanvas.width = 512;
    this.readBadgeCanvas.height = 128;
    this.drawPillBadge(this.readBadgeCanvas, 'READ PAPER');
    this.readBadgeTex = new THREE.CanvasTexture(this.readBadgeCanvas);
    this.readBadgeTex.colorSpace = THREE.SRGBColorSpace;
    this.readBadgeTex.minFilter = THREE.LinearFilter;
    this.readHoverBadge = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: this.readBadgeTex,
        transparent: true,
        opacity: 0,
        depthTest: false,
        depthWrite: false,
        fog: false,
        toneMapped: false,
      })
    );
    this.readHoverBadge.scale.set(1.16, 0.29, 1);
    this.readHoverBadge.renderOrder = 20;
    this.readHoverBadge.visible = false;

    // 3D Reading Navigation Arrows + Counter
    const arrowGeom = new THREE.CircleGeometry(0.115, 32);
    this.prevArrowMesh = this.createArrowMesh(arrowGeom, '‹');
    this.nextArrowMesh = this.createArrowMesh(arrowGeom, '›');

    this.counterCanvas = document.createElement('canvas');
    this.counterCanvas.width = 256;
    this.counterCanvas.height = 80;
    this.drawPillBadge(this.counterCanvas, '1 / 1', 26, 36);
    this.counterTex = new THREE.CanvasTexture(this.counterCanvas);
    this.counterTex.colorSpace = THREE.SRGBColorSpace;
    this.counterTex.minFilter = THREE.LinearFilter;
    this.counterSprite = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: this.counterTex,
        transparent: true,
        opacity: 0,
        depthTest: false,
        depthWrite: false,
        fog: false,
        toneMapped: false,
      })
    );
    this.counterSprite.scale.set(0.36, 0.112, 1);
    this.counterSprite.renderOrder = 25;
    this.counterSprite.visible = false;
  }

  private drawPillBadge(
    canvas: HTMLCanvasElement,
    label: string,
    fontSize = 36,
    radius = 52
  ): void {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, w, h);

    const pad = 10;
    const rw = w - pad * 2;
    const rh = h - pad * 2;
    ctx.beginPath();
    ctx.roundRect(pad, pad, rw, rh, radius);
    ctx.fillStyle = 'rgba(13, 17, 27, 0.88)';
    ctx.fill();
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(222, 176, 94, 0.92)';
    ctx.stroke();

    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx.fillStyle = '#f8f1e2';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, w * 0.5, h * 0.5 + 1);
  }

  private createArrowMesh(geom: THREE.CircleGeometry, symbol: string): THREE.Mesh {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 256, 256);

    ctx.beginPath();
    ctx.arc(128, 128, 114, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(13, 17, 27, 0.90)';
    ctx.fill();
    ctx.lineWidth = 8;
    ctx.strokeStyle = 'rgba(222, 176, 94, 0.94)';
    ctx.stroke();

    ctx.font = '600 142px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.fillStyle = '#faf3e4';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const xShift = symbol === '‹' ? -6 : 6;
    ctx.fillText(symbol, 128 + xShift, 124);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;

    const mesh = new THREE.Mesh(
      geom,
      new THREE.MeshBasicMaterial({
        map: tex,
        transparent: true,
        opacity: 0,
        depthTest: false,
        depthWrite: false,
        fog: false,
        toneMapped: false,
      })
    );
    mesh.renderOrder = 25;
    mesh.visible = false;
    return mesh;
  }

  private updateReadBadgeLabel(): void {
    const n = this.pages.length;
    const label = n <= 1 ? 'READ PAPER' : `READ PAPERS (${n})`;
    this.drawPillBadge(this.readBadgeCanvas, label);
    this.readBadgeTex.needsUpdate = true;
  }

  private updateCounterLabel(): void {
    const n = this.pages.length;
    const cur = this.readingPageIndex >= 0 ? this.readingPageIndex + 1 : 1;
    this.drawPillBadge(this.counterCanvas, `${cur} / ${n}`, 32, 34);
    this.counterTex.needsUpdate = true;
  }

  private applyParchmentProps(mat: THREE.MeshStandardMaterial): void {
    mat.color.copy(this.paper.parchmentColor);
    mat.roughnessMap = this.paper.parchmentRoughnessMap;
    mat.roughness = this.paper.parchmentRoughness;
    mat.metalness = 0.0;
    if (this.paper.parchmentNormalMap) {
      mat.normalMap = this.paper.parchmentNormalMap;
      mat.normalScale.copy(this.paper.parchmentNormalScale);
      mat.bumpMap = null;
    } else {
      mat.bumpMap = this.paper.bumpTexture;
      mat.bumpScale = 0.0035;
    }
    mat.fog = false;
    mat.needsUpdate = true;
  }

  public syncParchmentMaterials(): void {
    this.blankTexture.needsUpdate = true;
    this.applyParchmentProps(this.blankSheetMesh.material as THREE.MeshStandardMaterial);
    this.applyParchmentProps(this.ejectMesh.material as THREE.MeshStandardMaterial);
    this.applyParchmentProps(this.readActiveMesh.material as THREE.MeshStandardMaterial);
    this.applyParchmentProps(this.readOutgoingMesh.material as THREE.MeshStandardMaterial);
  }

  private createSheetMaterial(
    tex: THREE.CanvasTexture,
    emissiveIntensity: number
  ): THREE.MeshStandardMaterial {
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive: new THREE.Color('#f0d8b2'),
      emissiveMap: tex,
      emissiveIntensity,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    this.applyParchmentProps(mat);
    return mat;
  }

  public bindScene(
    scene: THREE.Scene,
    sparePaperMesh: THREE.Mesh | null,
    spareAnchor: { position: THREE.Vector3; rotY: number },
    callbacks: {
      onRegisterPage: (mesh: THREE.Mesh, pageIndex: number) => void;
      onUnregisterPage: (mesh: THREE.Mesh) => void;
      onReadingChange: (reading: boolean) => void;
    }
  ): void {
    this.scene = scene;
    this.sparePaperMesh = sparePaperMesh;
    if (sparePaperMesh) {
      this.spareRestPos.copy(sparePaperMesh.position);
    }
    this.spareAnchorPos.copy(spareAnchor.position);
    this.spareAnchorRotY = spareAnchor.rotY;
    this.onRegisterPage = callbacks.onRegisterPage;
    this.onUnregisterPage = callbacks.onUnregisterPage;
    this.onReadingChange = callbacks.onReadingChange;

    this.syncParchmentMaterials();

    scene.add(this.blankSheetMesh);
    scene.add(this.ejectMesh);
    scene.add(this.readActiveMesh);
    scene.add(this.readOutgoingMesh);
    scene.add(this.spareHoverBadge);
    scene.add(this.readHoverBadge);
    scene.add(this.prevArrowMesh);
    scene.add(this.nextArrowMesh);
    scene.add(this.counterSprite);
  }

  public getReadingArrowMeshes(): { prev: THREE.Mesh; next: THREE.Mesh } {
    return { prev: this.prevArrowMesh, next: this.nextArrowMesh };
  }

  public isSwapping(): boolean {
    return this.swapStage !== 'idle';
  }

  public isRollingOut(): boolean {
    return this.swapStage === 'swapping' && this.swapArchive && this.swapElapsed < this.rollOutDur;
  }

  public isReading(): boolean {
    return this.readStage !== 'idle';
  }

  public setHoverTarget(kind: HoverTargetKind, pageIndex: number | null, canSwapPaper: boolean): void {
    if (this.readStage !== 'idle' || this.swapStage !== 'idle') {
      this.hoveredKind = 'none';
      this.hoveredPageIndex = null;
      this.hoveredCanSwap = false;
      return;
    }
    this.hoveredKind = kind;
    this.hoveredPageIndex = pageIndex;
    this.hoveredCanSwap = canSwapPaper;
  }

  public setHoveredReadingArrow(dir: -1 | 0 | 1): void {
    this.hoveredArrowDir = dir;
  }

  public getControlledFeedLength(): number | null {
    if (this.swapStage !== 'swapping') return null;

    const t = this.swapElapsed;
    if (this.swapArchive && t <= this.rollOutDur) {
      const u = Math.min(1, t / Math.max(0.001, this.rollOutDur));
      const ease = u * u * (3 - 2 * u);
      return THREE.MathUtils.lerp(this.swapStartFeed, this.swapEjectClearFeed, ease);
    }

    if (t < this.reloadEnd) {
      return this.swapIntakeStartFeed;
    }

    const u = Math.min(1, (t - this.reloadEnd) / Math.max(0.001, this.rollInEnd - this.reloadEnd));
    const ease = 1 - Math.pow(1 - u, 3);
    return THREE.MathUtils.lerp(this.swapIntakeStartFeed, this.swapInitialFeed, ease);
  }

  private makeFlatDeskQuat(rotY: number): THREE.Quaternion {
    const qFlat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
    const qYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY);
    return qYaw.multiply(qFlat);
  }

  private capturePageTexture(): THREE.CanvasTexture {
    const src = this.paper.getInkCanvas();
    const snap = document.createElement('canvas');
    snap.width = 768;
    snap.height = 990;
    const ctx = snap.getContext('2d')!;
    ctx.drawImage(src, 0, 0, snap.width, snap.height);

    const tex = new THREE.CanvasTexture(snap);
    tex.flipY = true;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.generateMipmaps = false;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = this.maxAniso;
    tex.needsUpdate = true;
    return tex;
  }

  private createRestPage(tex: THREE.CanvasTexture): StoredPage {
    if (this.pages.length >= MAX_STORED_PAGES) {
      const oldest = this.pages.shift()!;
      if (this.onUnregisterPage) this.onUnregisterPage(oldest.mesh);
      oldest.mesh.removeFromParent();
      oldest.material.dispose();
      oldest.texture.dispose();
    }

    const idx = this.nextPageId++;
    const stackLayer = this.pages.length;
    const jitterAngle = Math.sin(idx * 2.37 + 0.8) * 0.04;
    const jitterX = Math.sin(idx * 1.91) * 0.03;
    const jitterZ = Math.cos(idx * 2.13) * 0.03;

    const restPos = new THREE.Vector3(
      FINISHED_STACK_POS.x + jitterX,
      FINISHED_STACK_POS.y + stackLayer * 0.009,
      FINISHED_STACK_POS.z + jitterZ
    );
    const restQuat = this.makeFlatDeskQuat(FINISHED_STACK_BASE_ROT_Y + jitterAngle);

    const material = this.createSheetMaterial(tex, 0.0);
    const mesh = new THREE.Mesh(this.flatGeom, material);
    mesh.position.copy(restPos);
    mesh.quaternion.copy(restQuat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.matrixAutoUpdate = false;
    mesh.updateMatrix();
    mesh.updateMatrixWorld(true);

    const page: StoredPage = {
      index: idx,
      mesh,
      material,
      texture: tex,
      restPos,
      restQuat,
      hoverOffset: 0,
    };
    this.pages.push(page);
    this.updateReadBadgeLabel();
    return page;
  }

  public startPageCycle(
    carriageX: number,
    homeCarriageX: number,
    startFeed: number,
    cfg: TypewriterConstants,
    archiveCurrent: boolean
  ): void {
    if (!this.scene || this.swapStage !== 'idle' || this.readStage !== 'idle') return;

    this.hoveredKind = 'none';
    this.hoveredPageIndex = null;

    const arcAbove = (cfg.leaveTheta - cfg.strikeTheta) * cfg.paperR;
    const arcBelow = (cfg.strikeTheta - cfg.rearTheta) * cfg.paperR;
    const midD = cfg.paperLength * 0.5;

    this.swapArchive = archiveCurrent;
    this.swapStartFeed = startFeed;
    this.swapEjectClearFeed = cfg.paperLength + arcAbove;
    this.swapIntakeStartFeed = -arcBelow;
    this.swapInitialFeed = cfg.initialFeed;
    this.swapCarriageX = carriageX;
    this.swapPlatenThreeY = cfg.platenZ;
    this.swapPlatenThreeZ = -cfg.platenY;

    this.swapExitFeedOffsetY =
      cfg.paperR * Math.sin(cfg.leaveTheta) +
      Math.cos(cfg.leaveTheta) * midD -
      0.015 * midD * midD;
    this.swapExitFeedOffsetZ =
      cfg.paperR * Math.cos(cfg.leaveTheta) -
      Math.sin(cfg.leaveTheta) * midD -
      0.032 * midD * midD;

    const rearMidY = cfg.paperR * Math.sin(cfg.rearTheta) - Math.cos(cfg.rearTheta) * midD;
    const rearMidZ = cfg.paperR * Math.cos(cfg.rearTheta) + Math.sin(cfg.rearTheta) * midD;

    this.rollOutDur = archiveCurrent
      ? Math.max(0.16, Math.min(0.38, (this.swapEjectClearFeed - startFeed) / 3.2))
      : 0.0;
    this.ejectFlightStart = this.rollOutDur;
    this.ejectFlightEnd = this.ejectFlightStart + (archiveCurrent ? 0.68 : 0.0);
    this.reloadStart = archiveCurrent ? this.rollOutDur + 0.22 : 0.0;
    this.reloadEnd = this.reloadStart + 0.76;
    this.rollInEnd = this.reloadEnd + 0.48;

    this.swapStage = 'swapping';
    this.swapElapsed = 0;
    this.ejectStarted = false;
    this.swapHasReset = false;
    this.swapReloadSoundPlayed = false;
    this.swapRollInStarted = false;
    this.pendingArchivePage = null;

    if (archiveCurrent) {
      this.paper.setVisible(true);
      this.sound.playPaperEject();
    } else {
      this.paper.setVisible(false);
    }

    this.reloadP0.copy(this.spareAnchorPos);
    this.reloadP1.set(2.85, 3.65, -2.15);
    const intakeCenterY = this.swapPlatenThreeY + rearMidY;
    const intakeCenterZ = this.swapPlatenThreeZ + rearMidZ;
    this.reloadP2.set(homeCarriageX, intakeCenterY + 0.866 * 1.08, intakeCenterZ - 0.50 * 1.08);
    this.reloadP3.set(homeCarriageX, intakeCenterY, intakeCenterZ);
    this.reloadStartQuat.copy(this.makeFlatDeskQuat(this.spareAnchorRotY));
    this.reloadEndQuat.setFromEuler(new THREE.Euler(-Math.PI / 6, 0, 0));

    this.blankSheetMesh.position.copy(this.reloadP0);
    this.blankSheetMesh.quaternion.copy(this.reloadStartQuat);
    this.blankSheetMesh.visible = false;
  }

  private parkPageAtRest(page: StoredPage): void {
    page.hoverOffset = 0;
    page.mesh.position.copy(page.restPos);
    page.mesh.quaternion.copy(page.restQuat);
    page.mesh.scale.copy(this.unitScale);
    page.material.emissiveIntensity = 0.0;
    page.mesh.updateMatrix();
    page.mesh.updateMatrixWorld(true);
  }

  private setDisplayMeshTexture(
    mesh: THREE.Mesh,
    tex: THREE.CanvasTexture,
    emissiveIntensity: number
  ): void {
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = tex;
    mat.emissiveMap = tex;
    mat.emissiveIntensity = emissiveIntensity;
  }

  public openPageForReading(pageId: number, camera: THREE.Camera): void {
    if (this.swapStage !== 'idle' || this.pages.length === 0) return;

    const targetArrayIdx = this.pages.findIndex((p) => p.index === pageId);
    const clampedIdx = targetArrayIdx >= 0 ? targetArrayIdx : this.pages.length - 1;
    const page = this.pages[clampedIdx];
    if (!page) return;

    if (this.liftedDeskIndex >= 0 && this.liftedDeskIndex !== clampedIdx) {
      const prevLifted = this.pages[this.liftedDeskIndex];
      if (prevLifted) {
        this.parkPageAtRest(prevLifted);
        prevLifted.mesh.visible = true;
      }
    }

    this.liftedDeskIndex = clampedIdx;
    this.readingPageIndex = clampedIdx;
    this.hoveredKind = 'none';
    this.hoveredPageIndex = null;
    this.hoveredArrowDir = 0;
    this.readStage = 'lifting';
    this.readElapsed = 0;

    this.readAnimStartPos.copy(page.mesh.position);
    this.readAnimStartQuat.copy(page.mesh.quaternion);
    this.readAnimStartScale.copy(page.mesh.scale);

    // Hide only the lifted desk sheet; transfer its visuals cleanly to readActiveMesh
    page.mesh.visible = false;
    this.setDisplayMeshTexture(this.readActiveMesh, page.texture, 0.0);
    this.readActiveMesh.position.copy(this.readAnimStartPos);
    this.readActiveMesh.quaternion.copy(this.readAnimStartQuat);
    this.readActiveMesh.scale.copy(this.readAnimStartScale);
    this.readActiveMesh.updateMatrix();
    this.readActiveMesh.updateMatrixWorld(true);
    this.readActiveMesh.visible = true;
    this.readOutgoingMesh.visible = false;

    this.computeCameraReadingPose(camera);
    this.updateCounterLabel();

    this.sound.playPaperFlip();
    if (this.onReadingChange) this.onReadingChange(true);
  }

  public closeReading(): void {
    if (this.readStage === 'idle' || this.readStage === 'returning') return;

    this.readOutgoingMesh.visible = false;

    const liftedPage = this.pages[this.liftedDeskIndex];
    if (!liftedPage) {
      this.readActiveMesh.visible = false;
      this.readStage = 'idle';
      this.readingPageIndex = -1;
      this.liftedDeskIndex = -1;
      if (this.onReadingChange) this.onReadingChange(false);
      return;
    }

    this.hoveredArrowDir = 0;
    this.readStage = 'returning';
    this.readElapsed = 0;
    this.readAnimStartPos.copy(this.readActiveMesh.position);
    this.readAnimStartQuat.copy(this.readActiveMesh.quaternion);
    this.readAnimStartScale.copy(this.readActiveMesh.scale);
    this.sound.playPaperFlip();
  }

  public stepReadingPage(delta: number, camera: THREE.Camera): void {
    if (this.pages.length <= 1 || this.readStage === 'idle' || this.readStage === 'returning') return;

    this.computeCameraReadingPose(camera);

    const n = this.pages.length;
    const prevIdx = this.readingPageIndex;
    const nextIdx = ((prevIdx + delta) % n + n) % n;
    const prevPage = this.pages[prevIdx];
    const incoming = this.pages[nextIdx];
    if (!incoming) return;

    this.slideDir = delta > 0 ? 1 : -1;
    this.readingPageIndex = nextIdx;
    this.readStage = 'sliding';
    this.readElapsed = 0;

    // Transfer current active sheet pose/texture onto dedicated outgoing mesh (zero pop)
    this.readOutStartPos.copy(this.readActiveMesh.position);
    this.readOutStartQuat.copy(this.readActiveMesh.quaternion);
    this.readOutStartScale.copy(this.readActiveMesh.scale);
    const activeMat = this.readActiveMesh.material as THREE.MeshStandardMaterial;
    this.readOutStartEmissive = activeMat.emissiveIntensity;

    const outTex = prevPage ? prevPage.texture : (activeMat.map as THREE.CanvasTexture);
    this.setDisplayMeshTexture(this.readOutgoingMesh, outTex, this.readOutStartEmissive);
    this.readOutgoingMesh.position.copy(this.readOutStartPos);
    this.readOutgoingMesh.quaternion.copy(this.readOutStartQuat);
    this.readOutgoingMesh.scale.copy(this.readOutStartScale);
    this.readOutgoingMesh.updateMatrix();
    this.readOutgoingMesh.updateMatrixWorld(true);
    this.readOutgoingMesh.visible = true;

    // Pre-position incoming sheet strictly off-screen BEFORE showing it (zero 1-frame flicker)
    this.setDisplayMeshTexture(this.readActiveMesh, incoming.texture, 0.26);
    this.readActiveMesh.position
      .copy(this.readCamTargetPos)
      .addScaledVector(this.tmpRight, this.slideDir * this.readSlideOffset);
    this.tmpTiltQuat.setFromAxisAngle(this.tmpYAxis, this.slideDir * 0.14);
    this.readActiveMesh.quaternion.copy(this.readCamTargetQuat).multiply(this.tmpTiltQuat);
    this.readActiveMesh.scale.setScalar(this.readCamTargetScale.x * 0.90);
    this.readActiveMesh.updateMatrix();
    this.readActiveMesh.updateMatrixWorld(true);
    this.readActiveMesh.visible = true;

    this.updateCounterLabel();
    this.sound.playPaperFlip();
  }

  private computeCameraReadingPose(camera: THREE.Camera): void {
    camera.updateMatrixWorld(true);
    this.tmpFwd.set(0, 0, -1).applyQuaternion(camera.quaternion);
    this.tmpUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
    this.tmpRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
    this.readCamTargetPos
      .copy(camera.position)
      .addScaledVector(this.tmpFwd, 2.40)
      .addScaledVector(this.tmpUp, -0.02);
    this.readCamTargetQuat.copy(camera.quaternion);
    let visHalfW = 1.72;
    let fitScale = 0.58;
    if (camera instanceof THREE.PerspectiveCamera) {
      visHalfW = 2.40 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * camera.aspect;
      fitScale = Math.min(0.58, (visHalfW * 0.86) / (SHEET_W * 0.5));
    }
    this.readVisHalfW = visHalfW;
    const pageHalfW = SHEET_W * 0.5 * fitScale;
    this.readSlideOffset = visHalfW + pageHalfW + 0.32;
    this.readCamTargetScale.set(fitScale, fitScale, fitScale);
  }

  private evalQuadBezier(
    out: THREE.Vector3,
    p0: THREE.Vector3,
    p1: THREE.Vector3,
    p2: THREE.Vector3,
    t: number
  ): void {
    const u = 1 - t;
    out.set(
      u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x,
      u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y,
      u * u * p0.z + 2 * u * t * p1.z + t * t * p2.z
    );
  }

  private evalCubicBezier(
    out: THREE.Vector3,
    p0: THREE.Vector3,
    p1: THREE.Vector3,
    p2: THREE.Vector3,
    p3: THREE.Vector3,
    t: number
  ): void {
    const u = 1 - t;
    const u2 = u * u;
    const t2 = t * t;
    const b0 = u2 * u;
    const b1 = 3 * u2 * t;
    const b2 = 3 * u * t2;
    const b3 = t2 * t;
    out.set(
      b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
      b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
      b0 * p0.z + b1 * p1.z + b2 * p2.z + b3 * p3.z
    );
  }

  private applyFlightCurl(amp: number, phase: number): void {
    const pos = this.flexGeom.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      const normY = y / (SHEET_H * 0.5);
      const bend = Math.sin(normY * Math.PI * 0.85 + phase) * amp * (0.35 + 0.65 * Math.abs(normY));
      pos.setZ(i, bend);
      pos.setY(i, this.flexRestY[i]);
    }
    pos.needsUpdate = true;
    this.flexGeom.computeVertexNormals();
  }

  private updateHoverBadges(dt: number): void {
    const showSpare =
      this.hoveredKind === 'spare' &&
      this.hoveredCanSwap &&
      this.swapStage === 'idle' &&
      this.readStage === 'idle';
    const targetSpareOp = showSpare ? 0.94 : 0;
    this.spareBadgeOpacity += (targetSpareOp - this.spareBadgeOpacity) * (1 - Math.exp(-14 * dt));
    const spareMat = this.spareHoverBadge.material as THREE.SpriteMaterial;
    spareMat.opacity = this.spareBadgeOpacity;
    this.spareHoverBadge.visible = this.spareBadgeOpacity > 0.01;
    if (this.spareHoverBadge.visible) {
      const bob = Math.sin(this.badgeClock * 3.2) * 0.018;
      this.spareHoverBadge.position.set(
        this.spareAnchorPos.x,
        this.spareAnchorPos.y + 0.54 + bob,
        this.spareAnchorPos.z
      );
    }

    if (this.sparePaperMesh) {
      const targetLift = showSpare ? 0.022 : 0;
      if (Math.abs(targetLift - this.spareHoverLift) > 0.0004) {
        this.spareHoverLift += (targetLift - this.spareHoverLift) * (1 - Math.exp(-16 * dt));
        this.sparePaperMesh.position.y = this.spareRestPos.y + this.spareHoverLift;
        this.sparePaperMesh.updateMatrix();
        this.sparePaperMesh.updateMatrixWorld(true);
      } else if (this.spareHoverLift !== 0 && targetLift === 0) {
        this.spareHoverLift = 0;
        this.sparePaperMesh.position.y = this.spareRestPos.y;
        this.sparePaperMesh.updateMatrix();
        this.sparePaperMesh.updateMatrixWorld(true);
      }
    }

    const showRead =
      this.hoveredKind === 'finished' &&
      this.pages.length > 0 &&
      this.swapStage === 'idle' &&
      this.readStage === 'idle';
    const targetReadOp = showRead ? 0.94 : 0;
    this.readBadgeOpacity += (targetReadOp - this.readBadgeOpacity) * (1 - Math.exp(-14 * dt));
    const readMat = this.readHoverBadge.material as THREE.SpriteMaterial;
    readMat.opacity = this.readBadgeOpacity;
    this.readHoverBadge.visible = this.readBadgeOpacity > 0.01;
    if (this.readHoverBadge.visible) {
      const bob = Math.sin(this.badgeClock * 3.2) * 0.018;
      const topY = FINISHED_STACK_POS.y + (this.pages.length - 1) * 0.009;
      this.readHoverBadge.position.set(
        FINISHED_STACK_POS.x,
        topY + 0.52 + bob,
        FINISHED_STACK_POS.z
      );
    }
  }

  private updateReadingHud(dt: number, camera: THREE.Camera): void {
    const showArrows =
      (this.readStage === 'lifting' || this.readStage === 'open' || this.readStage === 'sliding') &&
      this.pages.length > 1;

    const targetOp = showArrows ? 0.94 : 0;
    const prevMat = this.prevArrowMesh.material as THREE.MeshBasicMaterial;
    const nextMat = this.nextArrowMesh.material as THREE.MeshBasicMaterial;
    const ctrMat = this.counterSprite.material as THREE.SpriteMaterial;

    const nextOp = prevMat.opacity + (targetOp - prevMat.opacity) * (1 - Math.exp(-16 * dt));
    prevMat.opacity = nextOp;
    nextMat.opacity = nextOp;
    ctrMat.opacity = nextOp;

    const vis = nextOp > 0.01;
    this.prevArrowMesh.visible = vis;
    this.nextArrowMesh.visible = vis;
    this.counterSprite.visible = vis;
    if (!vis) return;

    this.computeCameraReadingPose(camera);

    const tPrevScale = this.hoveredArrowDir === -1 ? 1.18 : 1.0;
    const tNextScale = this.hoveredArrowDir === 1 ? 1.18 : 1.0;
    this.prevArrowScale += (tPrevScale - this.prevArrowScale) * (1 - Math.exp(-18 * dt));
    this.nextArrowScale += (tNextScale - this.nextArrowScale) * (1 - Math.exp(-18 * dt));

    const arrowOffsetX = Math.min(
      0.80,
      Math.max(SHEET_W * 0.5 * this.readCamTargetScale.x + 0.04, this.readVisHalfW - 0.14)
    );
    const counterOffsetY = -(SHEET_H * 0.5 * this.readCamTargetScale.x + 0.08);

    this.prevArrowMesh.position
      .copy(camera.position)
      .addScaledVector(this.tmpFwd, 2.34)
      .addScaledVector(this.tmpRight, -arrowOffsetX)
      .addScaledVector(this.tmpUp, -0.02);
    this.prevArrowMesh.quaternion.copy(camera.quaternion);
    this.prevArrowMesh.scale.setScalar(this.prevArrowScale);
    this.prevArrowMesh.updateMatrix();
    this.prevArrowMesh.updateMatrixWorld(true);

    this.nextArrowMesh.position
      .copy(camera.position)
      .addScaledVector(this.tmpFwd, 2.34)
      .addScaledVector(this.tmpRight, arrowOffsetX)
      .addScaledVector(this.tmpUp, -0.02);
    this.nextArrowMesh.quaternion.copy(camera.quaternion);
    this.nextArrowMesh.scale.setScalar(this.nextArrowScale);
    this.nextArrowMesh.updateMatrix();
    this.nextArrowMesh.updateMatrixWorld(true);

    this.counterSprite.position
      .copy(camera.position)
      .addScaledVector(this.tmpFwd, 2.34)
      .addScaledVector(this.tmpUp, counterOffsetY);
  }

  public update(dt: number, camera: THREE.Camera): void {
    const clampedDt = Math.min(dt, 0.05);
    this.badgeClock += clampedDt;

    // 1. 4-Phase Mechanical Page Swap Cycle
    if (this.swapStage === 'swapping') {
      this.swapElapsed += clampedDt;
      const t = this.swapElapsed;

      if (this.swapArchive && !this.ejectStarted && t >= this.ejectFlightStart) {
        this.ejectStarted = true;
        const pageTex = this.capturePageTexture();
        const page = this.createRestPage(pageTex);
        page.mesh.visible = false;
        this.scene?.add(page.mesh);
        if (this.onRegisterPage) {
          this.onRegisterPage(page.mesh, page.index);
        }
        this.pendingArchivePage = page;

        const ejectMat = this.ejectMesh.material as THREE.MeshStandardMaterial;
        ejectMat.map = pageTex;
        ejectMat.emissiveMap = pageTex;
        ejectMat.emissiveIntensity = 0.0;
        ejectMat.needsUpdate = true;

        this.ejectStartPos.set(
          this.swapCarriageX,
          this.swapPlatenThreeY + this.swapExitFeedOffsetY,
          this.swapPlatenThreeZ + this.swapExitFeedOffsetZ
        );
        this.ejectCtrlPos.set(this.swapCarriageX + 1.85, 3.25, -0.70);
        this.ejectEndPos.copy(page.restPos);
        this.ejectStartQuat.setFromEuler(new THREE.Euler(-Math.PI / 6, 0, 0));
        this.ejectEndQuat.copy(page.restQuat);

        this.ejectMesh.position.copy(this.ejectStartPos);
        this.ejectMesh.quaternion.copy(this.ejectStartQuat);
        this.ejectMesh.visible = true;
        this.paper.setVisible(false);
      }

      if (this.swapArchive && this.ejectStarted && t <= this.ejectFlightEnd) {
        const u = Math.min(
          1,
          (t - this.ejectFlightStart) / Math.max(0.001, this.ejectFlightEnd - this.ejectFlightStart)
        );
        const ease = u * u * (3 - 2 * u);
        this.evalQuadBezier(this.tmpPos, this.ejectStartPos, this.ejectCtrlPos, this.ejectEndPos, ease);
        this.ejectMesh.position.copy(this.tmpPos);
        this.ejectMesh.quaternion.slerpQuaternions(this.ejectStartQuat, this.ejectEndQuat, ease);
        this.applyFlightCurl(Math.sin(u * Math.PI) * 0.14, u * 4.5);
      } else if (this.swapArchive && t > this.ejectFlightEnd && this.ejectMesh.visible) {
        this.ejectMesh.visible = false;
        if (this.pendingArchivePage) {
          this.pendingArchivePage.mesh.visible = true;
        }
      }

      if (!this.swapHasReset && t >= this.reloadStart + 0.15) {
        this.swapHasReset = true;
        this.paper.resetSheetImmediate(this.swapIntakeStartFeed);
      }

      if (t >= this.reloadStart && t <= this.reloadEnd) {
        if (!this.swapReloadSoundPlayed) {
          this.swapReloadSoundPlayed = true;
          this.sound.playPaperLoad();
        }
        this.blankSheetMesh.visible = true;
        const u = Math.min(1, (t - this.reloadStart) / Math.max(0.001, this.reloadEnd - this.reloadStart));
        const ease = u * u * (3 - 2 * u);
        this.evalCubicBezier(
          this.tmpPos,
          this.reloadP0,
          this.reloadP1,
          this.reloadP2,
          this.reloadP3,
          ease
        );
        this.blankSheetMesh.position.copy(this.tmpPos);

        const rotEase = Math.min(1, u / 0.78);
        const rotSmooth = rotEase * rotEase * (3 - 2 * rotEase);
        this.blankSheetMesh.quaternion.slerpQuaternions(
          this.reloadStartQuat,
          this.reloadEndQuat,
          rotSmooth
        );

        const curlEnvelope = u < 0.85 ? Math.sin((u / 0.85) * Math.PI) : 0;
        this.applyFlightCurl(curlEnvelope * 0.15, u * 5.2);
      } else if (t > this.reloadEnd && !this.swapRollInStarted) {
        this.swapRollInStarted = true;
        this.blankSheetMesh.visible = false;
        this.applyFlightCurl(0, 0);
        this.paper.setFeedLength(this.swapIntakeStartFeed);
        this.paper.setVisible(true);
        this.sound.playLineFeed();
      }

      if (t >= this.rollInEnd) {
        this.swapStage = 'idle';
        this.swapElapsed = 0;
        this.ejectMesh.visible = false;
        this.blankSheetMesh.visible = false;
        if (this.pendingArchivePage) {
          this.pendingArchivePage.mesh.visible = true;
          this.pendingArchivePage = null;
        }
        this.paper.setFeedLength(this.swapInitialFeed);
        this.paper.setVisible(true);
        this.paper.triggerFlutter(0.032);
      }
    }

    // 2. Reading Mode Flight / Directional Off-Screen Slide / Return (using dedicated display meshes)
    if (this.readStage !== 'idle' && this.readingPageIndex >= 0) {
      const liftedPage = this.pages[this.liftedDeskIndex];
      const activeMat = this.readActiveMesh.material as THREE.MeshStandardMaterial;
      const outMat = this.readOutgoingMesh.material as THREE.MeshStandardMaterial;

      if (!liftedPage) {
        this.readActiveMesh.visible = false;
        this.readOutgoingMesh.visible = false;
        this.readStage = 'idle';
        this.readingPageIndex = -1;
        this.liftedDeskIndex = -1;
      } else if (this.readStage === 'lifting') {
        this.readElapsed += clampedDt;
        const u = Math.min(1, this.readElapsed / 0.36);
        const ease = 1 - Math.pow(1 - u, 3);
        this.computeCameraReadingPose(camera);
        this.readActiveMesh.position.lerpVectors(this.readAnimStartPos, this.readCamTargetPos, ease);
        this.readActiveMesh.quaternion.slerpQuaternions(
          this.readAnimStartQuat,
          this.readCamTargetQuat,
          ease
        );
        this.readActiveMesh.scale.lerpVectors(this.readAnimStartScale, this.readCamTargetScale, ease);
        activeMat.emissiveIntensity = THREE.MathUtils.lerp(0.0, 0.26, ease);
        this.readActiveMesh.updateMatrix();
        this.readActiveMesh.updateMatrixWorld(true);
        if (u >= 1) {
          this.readStage = 'open';
        }
      } else if (this.readStage === 'open') {
        this.computeCameraReadingPose(camera);
        this.readActiveMesh.position.copy(this.readCamTargetPos);
        this.readActiveMesh.quaternion.copy(this.readCamTargetQuat);
        this.readActiveMesh.scale.copy(this.readCamTargetScale);
        this.readActiveMesh.updateMatrix();
        this.readActiveMesh.updateMatrixWorld(true);
      } else if (this.readStage === 'sliding') {
        this.readElapsed += clampedDt;
        const u = Math.min(1, this.readElapsed / 0.34);
        const ease = 1 - Math.pow(1 - u, 3);
        this.computeCameraReadingPose(camera);
        const targetScale = this.readCamTargetScale.x;

        if (this.readOutgoingMesh.visible) {
          this.tmpPos
            .copy(this.readCamTargetPos)
            .addScaledVector(this.tmpRight, -this.slideDir * this.readSlideOffset);
          this.readOutgoingMesh.position.lerpVectors(this.readOutStartPos, this.tmpPos, ease);
          this.tmpTiltQuat.setFromAxisAngle(this.tmpYAxis, -this.slideDir * 0.14 * ease);
          this.readOutgoingMesh.quaternion
            .copy(this.readCamTargetQuat)
            .multiply(this.tmpTiltQuat);
          this.readOutgoingMesh.scale.setScalar(
            THREE.MathUtils.lerp(this.readOutStartScale.x, targetScale * 0.88, ease)
          );
          outMat.emissiveIntensity = THREE.MathUtils.lerp(this.readOutStartEmissive, 0.10, ease);
          this.readOutgoingMesh.updateMatrix();
          this.readOutgoingMesh.updateMatrixWorld(true);
        }

        this.readActiveMesh.position
          .copy(this.readCamTargetPos)
          .addScaledVector(this.tmpRight, this.slideDir * this.readSlideOffset * (1 - ease));
        this.tmpTiltQuat.setFromAxisAngle(this.tmpYAxis, this.slideDir * 0.14 * (1 - ease));
        this.readActiveMesh.quaternion.copy(this.readCamTargetQuat).multiply(this.tmpTiltQuat);
        this.readActiveMesh.scale.setScalar(
          THREE.MathUtils.lerp(targetScale * 0.90, targetScale, ease)
        );
        activeMat.emissiveIntensity = 0.26;
        this.readActiveMesh.updateMatrix();
        this.readActiveMesh.updateMatrixWorld(true);

        if (u >= 1) {
          this.readOutgoingMesh.visible = false;
          this.readStage = 'open';
        }
      } else if (this.readStage === 'returning') {
        this.readElapsed += clampedDt;
        const u = Math.min(1, this.readElapsed / 0.34);
        const ease = 1 - Math.pow(1 - u, 3);
        this.readActiveMesh.position.lerpVectors(this.readAnimStartPos, liftedPage.restPos, ease);
        this.readActiveMesh.quaternion.slerpQuaternions(
          this.readAnimStartQuat,
          liftedPage.restQuat,
          ease
        );
        this.readActiveMesh.scale.lerpVectors(this.readAnimStartScale, this.unitScale, ease);
        activeMat.emissiveIntensity = THREE.MathUtils.lerp(0.26, 0.0, ease);
        this.readActiveMesh.updateMatrix();
        this.readActiveMesh.updateMatrixWorld(true);
        if (u >= 1) {
          const activePage = this.pages[this.readingPageIndex];
          if (activePage && activePage !== liftedPage) {
            const tmpPos = activePage.restPos.clone();
            const tmpQuat = activePage.restQuat.clone();
            activePage.restPos.copy(liftedPage.restPos);
            activePage.restQuat.copy(liftedPage.restQuat);
            liftedPage.restPos.copy(tmpPos);
            liftedPage.restQuat.copy(tmpQuat);
            this.parkPageAtRest(activePage);
            this.parkPageAtRest(liftedPage);
            activePage.mesh.visible = true;
            liftedPage.mesh.visible = true;
          } else {
            this.parkPageAtRest(liftedPage);
            liftedPage.mesh.visible = true;
          }
          this.readActiveMesh.visible = false;
          this.readOutgoingMesh.visible = false;
          this.readStage = 'idle';
          this.readingPageIndex = -1;
          this.liftedDeskIndex = -1;
          if (this.onReadingChange) this.onReadingChange(false);
        }
      }
    }

    // 3. Tactile Hover Lift on Resting Finished Papers
    for (const p of this.pages) {
      if (this.readStage !== 'idle' || !p.mesh.visible) {
        continue;
      }
      const targetHover = this.hoveredPageIndex === p.index ? 0.032 : 0;
      if (Math.abs(targetHover - p.hoverOffset) > 0.0004) {
        p.hoverOffset += (targetHover - p.hoverOffset) * (1 - Math.exp(-16 * clampedDt));
        p.mesh.position.y = p.restPos.y + p.hoverOffset;
        p.material.emissiveIntensity = (p.hoverOffset / 0.032) * 0.045;
        p.mesh.updateMatrix();
        p.mesh.updateMatrixWorld(true);
      } else if (p.hoverOffset !== 0 && targetHover === 0) {
        p.hoverOffset = 0;
        p.mesh.position.y = p.restPos.y;
        p.material.emissiveIntensity = 0.0;
        p.mesh.updateMatrix();
        p.mesh.updateMatrixWorld(true);
      }
    }

    // 4. Diegetic Hover Badges & Reading Arrows
    this.updateHoverBadges(clampedDt);
    this.updateReadingHud(clampedDt, camera);
  }
}
