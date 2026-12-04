const SILENT_WAV_DATA_URI =
  'data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA';

export class SoundEngine {
  private ctx: AudioContext | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private rainStarted = false;
  private audioPrimed = false;
  private rainGain: GainNode | null = null;

  public unlock(): void {
    try {
      const nav = navigator as Navigator & { audioSession?: { type: string } };
      if (nav.audioSession) {
        nav.audioSession.type = 'playback';
      }
    } catch {
      // Ignore if AudioSession is unavailable or read-only
    }

    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();
      this.noiseBuffer = this.createNoiseBuffer(this.ctx);
      this.ctx.onstatechange = () => {
        if (this.ctx?.state === 'running') {
          this.startRainAmbience();
        }
      };
    }

    if (!this.audioPrimed) {
      this.audioPrimed = true;
      try {
        const silentBuf = this.ctx.createBuffer(1, 1, this.ctx.sampleRate);
        const silentSrc = this.ctx.createBufferSource();
        silentSrc.buffer = silentBuf;
        silentSrc.connect(this.ctx.destination);
        silentSrc.start(0);
      } catch {
        // Ignore if context forbids buffer playback prior to resume
      }

      try {
        const htmlAudio = new Audio(SILENT_WAV_DATA_URI);
        htmlAudio.setAttribute('playsinline', '');
        htmlAudio.volume = 0.001;
        void htmlAudio.play().catch(() => {});
      } catch {
        // Ignore HTMLAudio fallback failure
      }
    }

    if (this.ctx.state !== 'running') {
      this.ctx
        .resume()
        .then(() => {
          if (this.ctx?.state === 'running') {
            this.startRainAmbience();
          }
        })
        .catch(() => {});
    } else {
      this.startRainAmbience();
    }
  }

  public handleVisibilityReturn(): void {
    if (this.ctx && this.ctx.state !== 'running') {
      void this.ctx.resume().catch(() => {});
    }
  }

  private runWithAudio(fn: (ctx: AudioContext) => void): void {
    this.unlock();
    const ctx = this.ctx;
    if (!ctx || !this.noiseBuffer) return;

    if (ctx.state === 'running') {
      fn(ctx);
      return;
    }

    ctx
      .resume()
      .then(() => {
        if (this.ctx?.state === 'running') {
          this.startRainAmbience();
          fn(this.ctx);
        }
      })
      .catch(() => {});
  }

  private startRainAmbience(): void {
    if (!this.ctx || this.rainStarted || this.ctx.state !== 'running') return;
    this.rainStarted = true;

    const ctx = this.ctx;
    const len = Math.floor(ctx.sampleRate * 3.0);
    const rainBuf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = rainBuf.getChannelData(0);
    let lastOut = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      lastOut = (lastOut + 0.03 * white) / 1.03;
      data[i] = lastOut * 2.4;
    }

    const src = ctx.createBufferSource();
    src.buffer = rainBuf;
    src.loop = true;

    // Warm muffled cottage-window rain patter
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(1150, ctx.currentTime);

    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.setValueAtTime(220, ctx.currentTime);

    this.rainGain = ctx.createGain();
    this.rainGain.gain.setValueAtTime(0.0001, ctx.currentTime);
    this.rainGain.gain.exponentialRampToValueAtTime(0.055, ctx.currentTime + 1.5);

    src.connect(hp).connect(lp).connect(this.rainGain).connect(ctx.destination);
    src.start(ctx.currentTime);
  }

  private createNoiseBuffer(ctx: AudioContext): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * 0.25);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }

  public playKeyStrike(pitchSeed = 0): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;
      const pitchJitter = 1 + ((pitchSeed % 9) - 4) * 0.035;

      // 1. Sharp mechanical linkage click (high-passed noise burst)
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2800 * pitchJitter, now);
      bp.Q.setValueAtTime(1.8, now);
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.32, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.028);
      noise.connect(bp).connect(ng).connect(ctx.destination);
      noise.start(now);
      noise.stop(now + 0.032);

      // 2. Platen impact thump (delayed ~36ms to match typebar impact)
      const tHit = now + 0.034;
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(165 * pitchJitter, tHit);
      osc.frequency.exponentialRampToValueAtTime(58, tHit + 0.035);
      const og = ctx.createGain();
      og.gain.setValueAtTime(0.24, tHit);
      og.gain.exponentialRampToValueAtTime(0.001, tHit + 0.042);
      osc.connect(og).connect(ctx.destination);
      osc.start(tHit);
      osc.stop(tHit + 0.045);

      // 3. Crisp metallic type-slug strike transient
      const hitNoise = ctx.createBufferSource();
      hitNoise.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'bandpass';
      hp.frequency.setValueAtTime(4200 * pitchJitter, tHit);
      hp.Q.setValueAtTime(2.6, tHit);
      const hg = ctx.createGain();
      hg.gain.setValueAtTime(0.28, tHit);
      hg.gain.exponentialRampToValueAtTime(0.001, tHit + 0.022);
      hitNoise.connect(hp).connect(hg).connect(ctx.destination);
      hitNoise.start(tHit);
      hitNoise.stop(tHit + 0.026);
    });
  }

  public playSpacebar(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(118, now);
      osc.frequency.exponentialRampToValueAtTime(46, now + 0.055);
      const og = ctx.createGain();
      og.gain.setValueAtTime(0.28, now);
      og.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.connect(og).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.065);

      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(1400, now);
      bp.Q.setValueAtTime(1.4, now);
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.20, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.035);
      n.connect(bp).connect(ng).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.04);
    });
  }

  public playBackspace(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2100, now);
      bp.Q.setValueAtTime(2.4, now);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.22, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.026);
      n.connect(bp).connect(g).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.03);
    });
  }

  public playShift(down: boolean): void {
    this.runWithAudio((ctx) => {
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(down ? 95 : 120, now);
      osc.frequency.exponentialRampToValueAtTime(48, now + 0.045);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.14, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
      osc.connect(g).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.055);
    });
  }

  private triggerLineFeed(ctx: AudioContext, startTime: number): void {
    if (!this.noiseBuffer) return;
    const n = ctx.createBufferSource();
    n.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1850, startTime);
    bp.Q.setValueAtTime(2.5, startTime);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.20, startTime);
    g.gain.exponentialRampToValueAtTime(0.001, startTime + 0.032);
    n.connect(bp).connect(g).connect(ctx.destination);
    n.start(startTime);
    n.stop(startTime + 0.036);
  }

  public playCarriageReturn(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      // Ratchet zip sweep
      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(1100, now);
      bp.frequency.exponentialRampToValueAtTime(2400, now + 0.14);
      bp.Q.setValueAtTime(3.0, now);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.22, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      n.connect(bp).connect(g).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.19);

      // Line-feed pawl snap
      this.triggerLineFeed(ctx, now + 0.03);
    });
  }

  public playLineFeed(startTime?: number): void {
    this.runWithAudio((ctx) => {
      this.triggerLineFeed(ctx, startTime ?? ctx.currentTime);
    });
  }

  public playMarginBell(): void {
    this.runWithAudio((ctx) => {
      const now = ctx.currentTime;

      const partials = [
        { freq: 2380, gain: 0.16, dur: 0.85 },
        { freq: 2380 * 2.756, gain: 0.07, dur: 0.42 },
        { freq: 2380 * 5.404, gain: 0.03, dur: 0.22 },
      ];
      for (const p of partials) {
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(p.freq, now);
        const g = ctx.createGain();
        g.gain.setValueAtTime(p.gain, now);
        g.gain.exponentialRampToValueAtTime(0.0005, now + p.dur);
        osc.connect(g).connect(ctx.destination);
        osc.start(now);
        osc.stop(now + p.dur + 0.02);
      }
    });
  }

  public playInkToggle(): void {
    this.runWithAudio((ctx) => {
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      osc.type = 'square';
      osc.frequency.setValueAtTime(920, now);
      osc.frequency.exponentialRampToValueAtTime(420, now + 0.02);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.09, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.025);
      osc.connect(g).connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.03);
    });
  }

  public playPaperEject(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      n.loop = true;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(1600, now);
      bp.frequency.exponentialRampToValueAtTime(3200, now + 0.22);
      bp.Q.setValueAtTime(1.6, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.001, now);
      g.gain.linearRampToValueAtTime(0.16, now + 0.04);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.24);

      n.connect(bp).connect(g).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.26);
    });
  }

  public playPaperLoad(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      n.loop = true;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(900, now);
      bp.frequency.exponentialRampToValueAtTime(2100, now + 0.25);
      bp.Q.setValueAtTime(1.3, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.001, now);
      g.gain.linearRampToValueAtTime(0.15, now + 0.08);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.28);

      n.connect(bp).connect(g).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.30);
    });
  }

  public playPaperFlip(): void {
    this.runWithAudio((ctx) => {
      if (!this.noiseBuffer) return;
      const now = ctx.currentTime;

      const n = ctx.createBufferSource();
      n.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2200, now);
      bp.Q.setValueAtTime(2.0, now);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.14, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.12);

      n.connect(bp).connect(g).connect(ctx.destination);
      n.start(now);
      n.stop(now + 0.13);
    });
  }
}
