import * as THREE from 'three';

/**
 * Generates a custom HDR night-cottage reflection environment via PMREMGenerator
 * so chrome, brass, glass keycaps, and waxed oak reflect warm candle & cool moonlight.
 */
export function createNightCottageEnvironment(renderer: THREE.WebGLRenderer): THREE.Texture {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color('#060912');

  // Cool moonlight window panel (-Z)
  const windowPanel = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 6),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#5a82c4').multiplyScalar(1.6) })
  );
  windowPanel.position.set(0, 3.0, -7.0);
  envScene.add(windowPanel);

  // Warm main candle glow bounce panel (-X, front-left)
  const candlePanel = new THREE.Mesh(
    new THREE.PlaneGeometry(4.5, 4.0),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#ff9d42').multiplyScalar(1.9) })
  );
  candlePanel.position.set(-5.0, 2.2, 1.5);
  candlePanel.lookAt(0, 1.0, 0);
  envScene.add(candlePanel);

  // Soft warm plaster wall bounce (+X & +Z behind typist)
  const rightWallPanel = new THREE.Mesh(
    new THREE.PlaneGeometry(7, 5),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#3b2818').multiplyScalar(0.9) })
  );
  rightWallPanel.position.set(6.0, 2.5, 0.5);
  rightWallPanel.lookAt(0, 1.5, 0);
  envScene.add(rightWallPanel);

  const backBounce = new THREE.Mesh(
    new THREE.PlaneGeometry(10, 5),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#281b12').multiplyScalar(0.85) })
  );
  backBounce.position.set(0, 2.5, 6.5);
  backBounce.lookAt(0, 1.2, 0);
  envScene.add(backBounce);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(envScene, 0.06).texture;
  envScene.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const m = obj as THREE.Mesh;
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    }
  });
  pmrem.dispose();
  return envTex;
}

interface DustMote {
  x: number;
  y: number;
  z: number;
  phase: number;
  speed: number;
}

export class AtmosphericEffects {
  private readonly dustPoints: THREE.Points;
  private readonly dustPos: Float32Array;
  private readonly motes: DustMote[] = [];

  constructor(scene: THREE.Scene, count = 36) {
    // Soft candlelit & moonlit dust motes along the left/right window flanks (clear of central paper backing)
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const side = i % 2 === 0 ? -1 : 1;
      const x = side * (1.85 + Math.random() * 1.75);
      const y = 0.6 + Math.random() * 2.5;
      const z = -2.9 + Math.random() * 2.5;
      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      this.motes.push({
        x,
        y,
        z,
        phase: Math.random() * Math.PI * 2,
        speed: 0.35 + Math.random() * 0.45,
      });
    }

    const dustCanvas = document.createElement('canvas');
    dustCanvas.width = 32;
    dustCanvas.height = 32;
    const dctx = dustCanvas.getContext('2d')!;
    const dg = dctx.createRadialGradient(16, 16, 1, 16, 16, 15);
    dg.addColorStop(0.0, 'rgba(255, 240, 210, 0.9)');
    dg.addColorStop(0.5, 'rgba(220, 232, 255, 0.35)');
    dg.addColorStop(1.0, 'rgba(220, 232, 255, 0.0)');
    dctx.fillStyle = dg;
    dctx.fillRect(0, 0, 32, 32);

    const dustGeom = new THREE.BufferGeometry();
    dustGeom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.dustPos = pos;
    this.dustPoints = new THREE.Points(
      dustGeom,
      new THREE.PointsMaterial({
        map: new THREE.CanvasTexture(dustCanvas),
        size: 0.026,
        transparent: true,
        opacity: 0.30,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    scene.add(this.dustPoints);
  }

  public update(elapsed: number): void {
    for (let i = 0; i < this.motes.length; i++) {
      const m = this.motes[i];
      const t = elapsed * m.speed + m.phase;
      this.dustPos[i * 3] = m.x + Math.sin(t * 0.8) * 0.14;
      this.dustPos[i * 3 + 1] = m.y + Math.sin(t * 0.55) * 0.12;
      this.dustPos[i * 3 + 2] = m.z + Math.cos(t * 0.7) * 0.12;
    }
    (this.dustPoints.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }
}
