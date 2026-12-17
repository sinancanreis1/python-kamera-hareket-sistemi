/**
 * Normalize [0..1] kamera koordinatları için kalibre edilmiş
 * One-Euro (1€) Adaptif Hız Tabanlı Yumuşatma Filtresi.
 *
 * - Sabit dururken ince titreşimi temizler.
 * - Hareket ederken yüksek beta katsayısıyla gecikmesiz (0 lag) takip eder.
 */

export const SMOOTHING_PRESETS = {
  smooth: {
    label: "Akıcı",
    minCutoff: 2.8,
    beta: 14.0,
    dCutoff: 1.5,
  },
  balanced: {
    label: "Dengeli (Önerilen)",
    minCutoff: 4.5,
    beta: 24.0,
    dCutoff: 1.5,
  },
  instant: {
    label: "Anlık (Gecikmesiz)",
    minCutoff: 9.0,
    beta: 45.0,
    dCutoff: 2.0,
  },
};

function alphaFromCutoff(cutoff, dt) {
  const tau = 1.0 / (2.0 * Math.PI * Math.max(0.01, cutoff));
  return 1.0 / (1.0 + tau / Math.max(0.001, dt));
}

class OneEuroScalar {
  constructor() {
    this.initialized = false;
    this.xPrev = 0;
    this.dxPrev = 0;
  }

  reset() {
    this.initialized = false;
    this.xPrev = 0;
    this.dxPrev = 0;
  }

  filter(x, dt, minCutoff, beta, dCutoff) {
    if (!this.initialized) {
      this.initialized = true;
      this.xPrev = x;
      this.dxPrev = 0;
      return x;
    }

    const dx = (x - this.xPrev) / Math.max(0.004, dt);
    const aD = alphaFromCutoff(dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = minCutoff + beta * Math.abs(dxHat);
    const a = alphaFromCutoff(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }
}

export class LandmarkSmoother {
  constructor(presetKey = "balanced") {
    this.presetKey = presetKey;
    this.filters = [];
    this.lastSec = null;
    this.latest = null;
    this.lastSeenPerf = 0;
  }

  setPreset(presetKey) {
    if (SMOOTHING_PRESETS[presetKey]) {
      this.presetKey = presetKey;
    }
  }

  reset() {
    this.filters = [];
    this.lastSec = null;
    this.latest = null;
    this.lastSeenPerf = 0;
  }

  update(landmarks, nowSec, nowPerf) {
    if (!landmarks || landmarks.length === 0) {
      return this.getPersisted(nowPerf);
    }

    const cfg = SMOOTHING_PRESETS[this.presetKey] || SMOOTHING_PRESETS.balanced;
    const dt =
      this.lastSec === null ? 1 / 30 : Math.min(0.12, Math.max(0.008, nowSec - this.lastSec));
    this.lastSec = nowSec;
    this.lastSeenPerf = nowPerf;

    if (this.filters.length !== landmarks.length) {
      this.filters = landmarks.map(() => ({
        x: new OneEuroScalar(),
        y: new OneEuroScalar(),
        z: new OneEuroScalar(),
      }));
    }

    const out = new Array(landmarks.length);
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const f = this.filters[i];
      out[i] = {
        x: f.x.filter(lm.x, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        y: f.y.filter(lm.y, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        z: f.z.filter(lm.z ?? 0, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        visibility: lm.visibility ?? 1,
      };
    }

    this.latest = out;
    return { landmarks: out, opacity: 1.0, active: true };
  }

  getPersisted(nowPerf) {
    if (!this.latest || !this.lastSeenPerf) {
      return { landmarks: null, opacity: 0, active: false };
    }
    const elapsed = nowPerf - this.lastSeenPerf;
    if (elapsed > 150) {
      this.reset();
      return { landmarks: null, opacity: 0, active: false };
    }
    return {
      landmarks: this.latest,
      opacity: Math.max(0, 1 - elapsed / 150),
      active: false,
    };
  }
}
