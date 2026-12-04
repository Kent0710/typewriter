import * as THREE from 'three';
import type { TypewriterConstants } from './types';

export type InkColor = 'black' | 'red';

export class PaperSystem {
  private readonly cfg: TypewriterConstants;
  private readonly canvasWidth: number;
  private readonly canvasHeight: number;
  private readonly baseCanvas: HTMLCanvasElement;
  private readonly inkCanvas: HTMLCanvasElement;
  private readonly inkCtx: CanvasRenderingContext2D;
  public readonly texture: THREE.CanvasTexture;
  public bumpTexture: THREE.CanvasTexture | null;

  public parchmentRoughnessMap: THREE.Texture | null = null;
  public parchmentNormalMap: THREE.Texture | null = null;
  public parchmentNormalScale = new THREE.Vector2(0.4, 0.4);
  public parchmentColor = new THREE.Color(0xffffff);
  public parchmentRoughness = 0.90;

  // Frame-batched GPU upload flag for non-mipmapped ink canvas
  private dirtyTexture = false;

  private mesh: THREE.Mesh | null = null;
  private currentFeed: number;
  private currentFlutter = 0;
  private flutterVel = 0;
  private needsGeometryUpdate = false;

  constructor(
    cfg: TypewriterConstants,
    maxAnisotropy: number,
    options?: { canvasScale?: number; skipFallbackTexture?: boolean }
  ) {
    this.cfg = cfg;
    this.currentFeed = cfg.initialFeed;
    const scale = options?.canvasScale ?? 1;
    this.canvasWidth = Math.round(1024 * scale);
    this.canvasHeight = Math.round(1320 * scale);

    this.baseCanvas = document.createElement('canvas');
    this.baseCanvas.width = this.canvasWidth;
    this.baseCanvas.height = this.canvasHeight;
    const baseCtx = this.baseCanvas.getContext('2d')!;
    if (options?.skipFallbackTexture) {
      baseCtx.fillStyle = '#c8b082';
      baseCtx.fillRect(0, 0, this.canvasWidth, this.canvasHeight);
    } else {
      this.renderPaperBase(baseCtx);
    }

    this.inkCanvas = document.createElement('canvas');
    this.inkCanvas.width = this.canvasWidth;
    this.inkCanvas.height = this.canvasHeight;
    this.inkCtx = this.inkCanvas.getContext('2d')!;
    this.inkCtx.drawImage(this.baseCanvas, 0, 0);

    // Disable mipmaps to prevent mip-level rebuild flicker during typing
    this.texture = new THREE.CanvasTexture(this.inkCanvas);
    this.texture.flipY = false;
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.anisotropy = Math.min(8, maxAnisotropy);
    this.texture.needsUpdate = true;

    this.bumpTexture = options?.skipFallbackTexture ? null : this.createPaperBumpTexture();
  }

  public bindRenderer(renderer: THREE.WebGLRenderer): void {
    renderer.initTexture(this.texture);
  }

  private createPaperBumpTexture(): THREE.CanvasTexture {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#808080';
    ctx.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 1800; i++) {
      const x = Math.random() * 256;
      const y = Math.random() * 256;
      ctx.fillStyle = i % 2 === 0 ? 'rgba(210,210,210,0.16)' : 'rgba(60,60,60,0.16)';
      ctx.fillRect(x, y, 1 + Math.random() * 2, 1 + Math.random() * 2);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(6, 8);
    return tex;
  }

  private renderPaperBase(ctx: CanvasRenderingContext2D): void {
    const w = this.canvasWidth;
    const h = this.canvasHeight;

    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0.0, '#f5efe2');
    grad.addColorStop(0.5, '#f2ebdc');
    grad.addColorStop(1.0, '#ede4d3');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.lineWidth = 1;
    for (let i = 0; i < 2400; i++) {
      const x = Math.random() * w;
      const y = Math.random() * h;
      const len = 3 + Math.random() * 10;
      const ang = Math.random() * Math.PI * 2;
      ctx.strokeStyle = i % 2 === 0 ? 'rgba(130, 112, 86, 0.045)' : 'rgba(255, 252, 245, 0.09)';
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      ctx.stroke();
    }

    ctx.strokeStyle = 'rgba(120, 100, 74, 0.14)';
    ctx.lineWidth = 5;
    ctx.strokeRect(3, 3, w - 6, h - 6);
  }

  public bindMesh(mesh: THREE.Mesh): void {
    this.mesh = mesh;
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = false;

    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = this.texture;
    mat.color.copy(this.parchmentColor);
    mat.roughnessMap = this.parchmentRoughnessMap;
    mat.roughness = this.parchmentRoughness;
    mat.metalness = 0.0;
    if (this.parchmentNormalMap) {
      mat.normalMap = this.parchmentNormalMap;
      mat.normalScale.copy(this.parchmentNormalScale);
      mat.bumpMap = null;
    } else if (this.bumpTexture) {
      mat.bumpMap = this.bumpTexture;
      mat.bumpScale = 0.0035;
    }
    mat.fog = false;
    mat.side = THREE.DoubleSide;
    mat.needsUpdate = true;

    this.updateGeometryPositions();
  }

  public applyParchmentMaterial(srcMat: THREE.MeshStandardMaterial): void {
    this.parchmentRoughnessMap = srcMat.roughnessMap ?? null;
    this.parchmentNormalMap = srcMat.normalMap ?? null;
    this.parchmentNormalScale.copy(srcMat.normalScale ?? new THREE.Vector2(0.4, 0.4));
    this.parchmentColor.copy(srcMat.color);
    this.parchmentRoughness = srcMat.roughnessMap ? (srcMat.roughness || 1.0) : srcMat.roughness;

    if (srcMat.map && srcMat.map.image) {
      const w = this.canvasWidth;
      const h = this.canvasHeight;
      const baseCtx = this.baseCanvas.getContext('2d')!;
      baseCtx.clearRect(0, 0, w, h);
      baseCtx.drawImage(srcMat.map.image as CanvasImageSource, 0, 0, w, h);

      baseCtx.strokeStyle = 'rgba(96, 72, 44, 0.12)';
      baseCtx.lineWidth = 4;
      baseCtx.strokeRect(2, 2, w - 4, h - 4);

      this.inkCtx.drawImage(this.baseCanvas, 0, 0);
      this.texture.needsUpdate = true;
    }

    if (this.parchmentNormalMap && this.bumpTexture) {
      this.bumpTexture.dispose();
      this.bumpTexture = null;
    }

    if (this.mesh) {
      const mat = this.mesh.material as THREE.MeshStandardMaterial;
      mat.map = this.texture;
      mat.color.copy(this.parchmentColor);
      mat.roughnessMap = this.parchmentRoughnessMap;
      mat.roughness = this.parchmentRoughness;
      mat.metalness = 0.0;
      if (this.parchmentNormalMap) {
        mat.normalMap = this.parchmentNormalMap;
        mat.normalScale.copy(this.parchmentNormalScale);
        mat.bumpMap = null;
      }
      mat.fog = false;
      mat.needsUpdate = true;
    }
  }

  public setVisible(visible: boolean): void {
    if (this.mesh) {
      this.mesh.visible = visible;
    }
  }

  public getInkCanvas(): HTMLCanvasElement {
    return this.inkCanvas;
  }

  public getBaseCanvas(): HTMLCanvasElement {
    return this.baseCanvas;
  }

  public resetSheetImmediate(startFeed = 0.04): void {
    this.inkCtx.drawImage(this.baseCanvas, 0, 0);
    this.dirtyTexture = true;
    this.currentFeed = startFeed;
    this.currentFlutter = 0;
    this.flutterVel = 0;
    this.needsGeometryUpdate = true;
  }

  public clearSheet(): void {
    this.inkCtx.drawImage(this.baseCanvas, 0, 0);
    this.texture.needsUpdate = true;
    this.currentFeed = this.cfg.initialFeed;
    this.triggerFlutter(0.03);
    this.needsGeometryUpdate = true;
  }

  public stampChar(line: number, col: number, char: string, inkColor: InkColor): void {
    if (char === ' ') return;

    const xPhysical = this.cfg.marginX + col * this.cfg.charPitch;
    const yFromTopPhysical = this.cfg.topMargin + line * this.cfg.linePitch;

    const px = (xPhysical / this.cfg.paperWidth) * this.canvasWidth;
    const py = (yFromTopPhysical / this.cfg.paperLength) * this.canvasHeight;

    const jitterX = (Math.random() - 0.5) * 0.8;
    const jitterY = (Math.random() - 0.5) * 1.0;
    const microRot = (Math.random() - 0.5) * 0.012;
    const pressure = 0.90 + Math.random() * 0.08;

    const fontPx = Math.round((this.cfg.charPitch / this.cfg.paperWidth) * this.canvasWidth * 1.66);
    const ctx = this.inkCtx;

    ctx.save();
    ctx.translate(px + jitterX, py + jitterY);
    ctx.rotate(microRot);
    ctx.font = `600 ${fontPx}px "Courier Prime", "Courier New", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';

    const rgb = inkColor === 'black' ? '16, 13, 10' : '152, 24, 20';
    ctx.fillStyle = `rgba(${rgb}, ${(pressure * 0.24).toFixed(3)})`;
    ctx.fillText(char, 0.5, 0.4);
    ctx.fillText(char, -0.4, -0.4);

    ctx.fillStyle = `rgba(${rgb}, ${pressure.toFixed(3)})`;
    ctx.fillText(char, 0, 0);
    ctx.restore();

    // Mark dirty once per frame (batched non-mipmapped upload in update())
    this.dirtyTexture = true;
  }

  public setFeedLength(feedLength: number): void {
    if (Math.abs(feedLength - this.currentFeed) > 1e-5) {
      this.currentFeed = feedLength;
      this.needsGeometryUpdate = true;
    }
  }

  public triggerFlutter(impulse: number): void {
    this.flutterVel += impulse;
  }

  public update(dt: number): void {
    if (Math.abs(this.currentFlutter) > 1e-4 || Math.abs(this.flutterVel) > 1e-4) {
      const k = 95.0;
      const damp = 9.5;
      const accel = -k * this.currentFlutter - damp * this.flutterVel;
      this.flutterVel += accel * dt;
      this.currentFlutter += this.flutterVel * dt;
      this.needsGeometryUpdate = true;
    } else if (this.currentFlutter !== 0 || this.flutterVel !== 0) {
      this.currentFlutter = 0;
      this.flutterVel = 0;
      this.needsGeometryUpdate = true;
    }

    if (this.dirtyTexture) {
      this.texture.needsUpdate = true;
      this.dirtyTexture = false;
    }

    if (this.needsGeometryUpdate) {
      this.updateGeometryPositions();
      this.needsGeometryUpdate = false;
    }
  }

  private evalPaperPointThree(s: number): [number, number] {
    const { paperR, strikeTheta, leaveTheta, rearTheta } = this.cfg;
    const arcAbove = (leaveTheta - strikeTheta) * paperR;
    const arcBelow = (strikeTheta - rearTheta) * paperR;

    if (s >= 0) {
      if (s <= arcAbove) {
        const theta = strikeTheta + s / paperR;
        return [paperR * Math.sin(theta), paperR * Math.cos(theta)];
      } else {
        const d = s - arcAbove;
        const y0 = paperR * Math.sin(leaveTheta);
        const z0 = paperR * Math.cos(leaveTheta);
        const dy = Math.cos(leaveTheta) * d - 0.015 * d * d;
        const dz = -Math.sin(leaveTheta) * d - 0.032 * d * d + this.currentFlutter * d * d * 1.4;
        return [y0 + dy, z0 + dz];
      }
    } else {
      const sNeg = -s;
      if (sNeg <= arcBelow) {
        const theta = strikeTheta - sNeg / paperR;
        return [paperR * Math.sin(theta), paperR * Math.cos(theta)];
      } else {
        const d = sNeg - arcBelow;
        const y0 = paperR * Math.sin(rearTheta);
        const z0 = paperR * Math.cos(rearTheta);
        const dy = -Math.cos(rearTheta) * d;
        const dz = Math.sin(rearTheta) * d;
        return [y0 + dy, z0 + dz];
      }
    }
  }

  private updateGeometryPositions(): void {
    if (!this.mesh) return;
    const geom = this.mesh.geometry;
    const pos = geom.getAttribute('position') as THREE.BufferAttribute;
    const uv = geom.getAttribute('uv') as THREE.BufferAttribute;
    if (!pos || !uv) return;

    const { paperLength } = this.cfg;
    for (let i = 0; i < pos.count; i++) {
      const vGltf = uv.getY(i);
      const yFromTop = vGltf * paperLength;
      const s = this.currentFeed - yFromTop;
      const [py, pz] = this.evalPaperPointThree(s);
      pos.setY(i, py);
      pos.setZ(i, pz);
    }

    pos.needsUpdate = true;
    geom.computeVertexNormals();
  }
}
