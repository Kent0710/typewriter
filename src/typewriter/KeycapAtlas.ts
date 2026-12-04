import * as THREE from 'three';
import type { KeyConfig } from './types';

export function createKeycapAtlasTexture(
  keys: KeyConfig[],
  maxAnisotropy: number
): THREE.CanvasTexture {
  const size = 2048;
  const tile = size / 8; // 256px per tile
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#efe6d2';
  ctx.fillRect(0, 0, size, size);

  const fontStack = '"Courier Prime", "American Typewriter", "Courier New", Georgia, serif';

  for (const key of keys) {
    if (key.tileCol < 0 || key.tileRow < 0) continue;

    const x0 = key.tileCol * tile;
    const y0 = key.tileRow * tile;
    const cx = x0 + tile * 0.5;
    const cy = y0 + tile * 0.5;

    // Warm ivory radial gradient + subtle glass ring vignette
    const grad = ctx.createRadialGradient(cx, cy - 18, 12, cx, cy, tile * 0.48);
    grad.addColorStop(0.0, '#f8f2e2');
    grad.addColorStop(0.76, '#ebe0c6');
    grad.addColorStop(1.0, '#cfc0a0');
    ctx.fillStyle = grad;
    ctx.fillRect(x0, y0, tile, tile);

    ctx.strokeStyle = 'rgba(70, 56, 40, 0.28)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(cx, cy, tile * 0.42, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = '#1f1b17';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (!key.isPrintable) {
      // Special keys: TAB, LOCK, SHIFT, ←, ↵
      const label = key.primary;
      const fontSize = label.length > 2 ? 46 : 84;
      ctx.font = `700 ${fontSize}px ${fontStack}`;
      ctx.fillText(label, cx, cy + 2);
    } else if (/^[a-z]$/.test(key.primary)) {
      // Letter key: uppercase vintage typewriter keycap
      ctx.font = `700 116px ${fontStack}`;
      ctx.fillText(key.shifted, cx, cy + 4);
    } else {
      // Dual legend (numbers & punctuation)
      ctx.font = `700 62px ${fontStack}`;
      ctx.fillText(key.shifted, cx, cy - 42);
      ctx.font = `700 68px ${fontStack}`;
      ctx.fillText(key.primary, cx, cy + 42);
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.flipY = false;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = Math.min(8, maxAnisotropy);
  texture.needsUpdate = true;
  return texture;
}
