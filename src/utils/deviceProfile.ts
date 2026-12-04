export interface DeviceProfile {
  readonly isMobile: boolean;
  readonly maxPixelRatio: number;
  readonly usePostProcessing: boolean;
  readonly shadowMapSize: number;
  readonly shadowAutoUpdate: boolean;
  readonly maxAnisoCap: number;
  readonly dracoWorkerLimit: number;
  readonly keycapAtlasSize: number;
  readonly paperCanvasScale: number;
  readonly moonTexSize: number;
  readonly moonStipples: number;
  readonly moonCraters: number;
  readonly moonSegments: readonly [number, number];
  readonly starCount: number;
  readonly skyLowCost: boolean;
  readonly grassCount: number;
  readonly extendedHouseLimit: number;
  readonly extendedTreeScale: number;
  readonly rainCount: number;
  readonly dustCount: number;
  readonly chimneySmokePerOrigin: number;
  readonly steamCount: number;
  readonly wallInscriptionScale: number;
  readonly warmupFrames: number;
  readonly minDistance: number;
  readonly maxDistance: number;
  readonly portraitFov: number;
  readonly maxAzimuth: number;
}

const DESKTOP_PROFILE: DeviceProfile = {
  isMobile: false,
  maxPixelRatio: 2,
  usePostProcessing: true,
  shadowMapSize: 2048,
  shadowAutoUpdate: true,
  maxAnisoCap: 8,
  dracoWorkerLimit: 4,
  keycapAtlasSize: 2048,
  paperCanvasScale: 1,
  moonTexSize: 1024,
  moonStipples: 6500,
  moonCraters: 95,
  moonSegments: [48, 36],
  starCount: 1400,
  skyLowCost: false,
  grassCount: 1250,
  extendedHouseLimit: 24,
  extendedTreeScale: 1.0,
  rainCount: 260,
  dustCount: 36,
  chimneySmokePerOrigin: 4,
  steamCount: 6,
  wallInscriptionScale: 1.0,
  warmupFrames: 2,
  minDistance: 1.8,
  maxDistance: 5.2,
  portraitFov: 44,
  maxAzimuth: Math.PI * 0.36,
};

const MOBILE_PROFILE: DeviceProfile = {
  isMobile: true,
  maxPixelRatio: 1.25,
  usePostProcessing: false,
  shadowMapSize: 1024,
  shadowAutoUpdate: false,
  maxAnisoCap: 2,
  dracoWorkerLimit: 2,
  keycapAtlasSize: 1024,
  paperCanvasScale: 0.5,
  moonTexSize: 256,
  moonStipples: 700,
  moonCraters: 28,
  moonSegments: [24, 18],
  starCount: 550,
  skyLowCost: true,
  grassCount: 420,
  extendedHouseLimit: 12,
  extendedTreeScale: 0.38,
  rainCount: 110,
  dustCount: 16,
  chimneySmokePerOrigin: 2,
  steamCount: 4,
  wallInscriptionScale: 0.5,
  warmupFrames: 1,
  minDistance: 2.2,
  maxDistance: 9.2,
  portraitFov: 54,
  maxAzimuth: Math.PI * 0.28,
};

/**
 * Returns a mobile-optimized runtime profile when running on phones/tablets or `?mobile=1`,
 * while preserving the untouched desktop/laptop fidelity profile by default.
 */
export function getDeviceProfile(): DeviceProfile {
  const params = new URLSearchParams(window.location.search);
  if (params.get('mobile') === '1') return MOBILE_PROFILE;
  if (params.get('desktop') === '1') return DESKTOP_PROFILE;

  const ua = navigator.userAgent || '';
  const isMobileUA = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini|Mobi/i.test(ua);
  const isCoarsePointer = window.matchMedia?.('(pointer: coarse)').matches ?? false;
  const isSmallTouchViewport =
    isCoarsePointer && (navigator.maxTouchPoints ?? 0) > 0 && Math.min(window.innerWidth, window.innerHeight) <= 900;

  return isMobileUA || isSmallTouchViewport ? MOBILE_PROFILE : DESKTOP_PROFILE;
}
