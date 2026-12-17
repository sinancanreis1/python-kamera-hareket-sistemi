/**
 * One-Euro (1€) Adaptif Hız Tabanlı Yumuşatma Filtresi
 *
 * Sabit dururken yüksek yumuşatma (sıfır titreşim),
 * hızlı hareket ederken düşük gecikme (anında tepki) sağlar.
 * Apple VisionOS, Meta Quest ve profesyonel hareket yakalama sistemlerindeki
 * standart yumuşatma algoritmasıdır.
 */

export const SMOOTHING_PRESETS = {
  cinematic: {
    label: "Sinematik (Ultra Akıcı)",
    minCutoff: 0.85,
    beta: 0.45,
    dCutoff: 1.0,
    renderLerp: 0.24,
  },
  balanced: {
    label: "Dengeli (Önerilen)",
    minCutoff: 1.45,
    beta: 0.85,
    dCutoff: 1.0,
    renderLerp: 0.36,
  },
  responsive: {
    label: "Hızlı Tepki (Spor)",
    minCutoff: 2.6,
    beta: 1.6,
    dCutoff: 1.0,
    renderLerp: 0.55,
  },
};

function alphaFromCutoff(cutoff, dt) {
  const tau = 1.0 / (2.0 * Math.PI * Math.max(0.001, cutoff));
  return 1.0 / (1.0 + tau / Math.max(0.0001, dt));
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

    const dx = (x - this.xPrev) / Math.max(0.001, dt);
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
    this.rendered = null;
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
    this.rendered = null;
    this.lastSeenPerf = 0;
  }

  /**
   * Yeni MediaPipe landmark dizisini 1€ filtresiyle günceller.
   */
  update(landmarks, nowSec, nowPerf) {
    if (!landmarks || landmarks.length === 0) {
      return this.getPersisted(nowPerf);
    }

    const cfg = SMOOTHING_PRESETS[this.presetKey] || SMOOTHING_PRESETS.balanced;
    const dt = this.lastSec === null ? 1 / 30 : Math.min(0.15, Math.max(0.004, nowSec - this.lastSec));
    this.lastSec = nowSec;
    this.lastSeenPerf = nowPerf;

    if (this.filters.length !== landmarks.length) {
      this.filters = landmarks.map(() => ({
        x: new OneEuroScalar(),
        y: new OneEuroScalar(),
        z: new OneEuroScalar(),
        v: new OneEuroScalar(),
      }));
    }

    const filtered = landmarks.map((lm, i) => {
      const f = this.filters[i];
      const vis = lm.visibility ?? 1;
      return {
        x: f.x.filter(lm.x, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        y: f.y.filter(lm.y, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        z: f.z.filter(lm.z ?? 0, dt, cfg.minCutoff, cfg.beta, cfg.dCutoff),
        visibility: f.v.filter(vis, dt, 3.0, 0.0, 1.0),
      };
    });

    // İkinci kademe render interpolasyonu: kareler arası mikro sıçramaları yok eder
    if (!this.rendered || this.rendered.length !== filtered.length) {
      this.rendered = filtered;
    } else {
      const k = cfg.renderLerp;
      this.rendered = filtered.map((pt, i) => {
        const prev = this.rendered[i];
        // Ani büyük sıçrama (yeni kişi/el girdiyse) hemen yakala
        const jump = Math.hypot(pt.x - prev.x, pt.y - prev.y);
        const effK = jump > 0.22 ? 0.85 : k;
        return {
          x: prev.x + (pt.x - prev.x) * effK,
          y: prev.y + (pt.y - prev.y) * effK,
          z: prev.z + (pt.z - prev.z) * effK,
          visibility: prev.visibility + (pt.visibility - prev.visibility) * 0.4,
        };
      });
    }

    return { landmarks: this.rendered, opacity: 1.0, active: true };
  }

  /**
   * Kişi/el anlık kaybolduğunda 240ms boyunca yumuşakça sönerek kaybolur (titreme önler).
   */
  getPersisted(nowPerf) {
    if (!this.rendered || !this.lastSeenPerf) {
      return { landmarks: null, opacity: 0, active: false };
    }
    const elapsed = nowPerf - this.lastSeenPerf;
    if (elapsed > 240) {
      this.reset();
      return { landmarks: null, opacity: 0, active: false };
    }
    return {
      landmarks: this.rendered,
      opacity: Math.max(0, 1 - elapsed / 240),
      active: false,
    };
  }
}
