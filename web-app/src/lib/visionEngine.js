import {
  FilesetResolver,
  PoseLandmarker,
  GestureRecognizer,
} from "@mediapipe/tasks-vision";
import { LandmarkSmoother } from "./smoothing";
import { playAlarmSound, playTone, speakTr } from "./audio";

const LOCAL_WASM = "./wasm";
const FALLBACK_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const LOCAL_POSE_MODEL = "./models/pose_landmarker_lite.task";
const LOCAL_GESTURE_MODEL = "./models/gesture_recognizer.task";
const FALLBACK_POSE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const FALLBACK_GESTURE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

export const MODE_ORDER = ["all", "pose", "hand", "motion"];
export const MODE_TITLES = {
  all: "Hepsi (Akıllı Mod)",
  pose: "Vücut Pozu",
  hand: "El Jestleri",
  motion: "Genel Hareket",
};

const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [15, 17], [15, 19], [16, 18], [16, 20],
  [27, 29], [27, 31], [28, 30], [28, 32],
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const GESTURE_LABELS_TR = {
  Thumbs_Up: "Başparmak Yukarı",
  Thumbs_Down: "Başparmak Aşağı",
  Victory: "Zafer / Barış İşareti",
  Open_Palm: "Açık El (Dur / Merhaba)",
  Closed_Fist: "Yumruk",
  Pointing_Up: "İşaret Parmağı Yukarı",
  ILoveYou: "Seni Seviyorum",
};

async function pickAvailableUrl(localUrl, fallbackUrl) {
  try {
    const res = await fetch(localUrl, { method: "HEAD" });
    if (res.ok) return localUrl;
  } catch {
    // fallback
  }
  return fallbackUrl;
}

function angleDeg(a, b, c) {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const m1 = Math.hypot(bax, bay);
  const m2 = Math.hypot(bcx, bcy);
  if (m1 < 1e-6 || m2 < 1e-6) return 180;
  const cosVal = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (m1 * m2)));
  return (Math.acos(cosVal) * 180) / Math.PI;
}

function dist2d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Yumuşak kıvılcım parçacıkları (el ve bilek hareketine zarif enerji izi katar)
 */
class SparkSystem {
  constructor() {
    this.sparks = [];
  }

  emit(x, y, color, speed) {
    if (speed < 0.012 || this.sparks.length > 70) return;
    const count = Math.min(3, Math.ceil(speed * 60));
    for (let i = 0; i < count; i++) {
      this.sparks.push({
        x: x + (Math.random() - 0.5) * 8,
        y: y + (Math.random() - 0.5) * 8,
        vx: (Math.random() - 0.5) * 1.4,
        vy: (Math.random() - 0.5) * 1.4 - 0.4,
        life: 1.0,
        size: 2.2 + Math.random() * 2.5,
        color,
      });
    }
  }

  updateAndDraw(ctx) {
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const s = this.sparks[i];
      s.x += s.vx;
      s.y += s.vy;
      s.life -= 0.045;
      if (s.life <= 0) {
        this.sparks.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = s.life * 0.85;
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.size * s.life, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  clear() {
    this.sparks.length = 0;
  }
}

export class VisionEngine {
  constructor() {
    this.poseLandmarker = null;
    this.gestureRecognizer = null;
    this.ready = false;
    this.engineInfo = "Hazır";

    // One-Euro Yumuşatıcılar (2B ve 3B ayrı!)
    this.poseSmoother = new LandmarkSmoother("balanced");
    this.poseWorldSmoother = new LandmarkSmoother("balanced");
    this.handSmoothers = {
      "Sağ El": new LandmarkSmoother("balanced"),
      "Sol El": new LandmarkSmoother("balanced"),
    };

    this.sparks = new SparkSystem();
    this.lastTimestampMs = 0;

    // Vücut & Egzersiz durumu
    this.poseState = {
      rightWristX: [],
      leftWristX: [],
      torsoHist: [],
      inSquat: false,
      squatCount: 0,
      armsUpForJack: false,
      jackCount: 0,
      sticky: new Map(),
    };

    // El durumu
    this.handState = {
      trails: { "Sağ El": [], "Sol El": [] },
      lastSwipeTs: { "Sağ El": 0, "Sol El": 0 },
      stickySwipes: new Map(),
      prevTips: { "Sağ El": null, "Sol El": null },
    };

    // Eller serbest jest tutma
    this.holdAction = {
      gesture: null,
      startedAt: 0,
      cooldownUntil: 0,
      holdDurationMs: 1300,
    };

    // Genel hareket (MOG-benzeri uyarlamalı arka plan)
    this.MOTION_W = 160;
    this.MOTION_H = 90;
    this.motionCanvas = document.createElement("canvas");
    this.motionCanvas.width = this.MOTION_W;
    this.motionCanvas.height = this.MOTION_H;
    this.motionCtx = this.motionCanvas.getContext("2d", { willReadFrequently: true });
    this.motionState = {
      bgGray: null,
      warmup: 15,
      prevCentroid: null,
      smoothedIntensity: 0,
      lastAlarmTs: 0,
    };
  }

  setSmoothingPreset(presetKey) {
    this.poseSmoother.setPreset(presetKey);
    this.poseWorldSmoother.setPreset(presetKey);
    this.handSmoothers["Sağ El"].setPreset(presetKey);
    this.handSmoothers["Sol El"].setPreset(presetKey);
  }

  resetMotionBackground() {
    this.motionState.bgGray = null;
    this.motionState.warmup = 15;
    this.motionState.prevCentroid = null;
    this.motionState.smoothedIntensity = 0;
  }

  resetCounters() {
    this.poseState.squatCount = 0;
    this.poseState.inSquat = false;
    this.poseState.jackCount = 0;
    this.poseState.armsUpForJack = false;
    this.poseState.rightWristX = [];
    this.poseState.leftWristX = [];
    this.poseState.torsoHist = [];
    this.poseState.sticky.clear();

    this.handState.trails["Sağ El"] = [];
    this.handState.trails["Sol El"] = [];
    this.handState.stickySwipes.clear();
    this.sparks.clear();
  }

  async init(onProgress) {
    if (this.ready) return this.engineInfo;

    onProgress?.("WASM & yapay zeka motoru kontrol ediliyor...");
    const [wasmCheck, poseUrl, gestureUrl] = await Promise.all([
      pickAvailableUrl(`${LOCAL_WASM}/vision_wasm_internal.js`, FALLBACK_WASM),
      pickAvailableUrl(LOCAL_POSE_MODEL, FALLBACK_POSE_MODEL),
      pickAvailableUrl(LOCAL_GESTURE_MODEL, FALLBACK_GESTURE_MODEL),
    ]);
    const wasmRoot = wasmCheck.startsWith("./") ? LOCAL_WASM : FALLBACK_WASM;
    const vision = await FilesetResolver.forVisionTasks(wasmRoot);

    const buildPair = async (delegate) => {
      onProgress?.(`Vücut ve El modelleri yükleniyor (${delegate})...`);
      const [pose, gesture] = await Promise.all([
        PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: poseUrl, delegate },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.55,
          minPosePresenceConfidence: 0.55,
          minTrackingConfidence: 0.55,
        }),
        GestureRecognizer.createFromOptions(vision, {
          baseOptions: { modelAssetPath: gestureUrl, delegate },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.55,
        }),
      ]);
      return { pose, gesture };
    };

    let delegate = "GPU";
    try {
      const pair = await buildPair("GPU");
      this.poseLandmarker = pair.pose;
      this.gestureRecognizer = pair.gesture;
    } catch {
      delegate = "CPU";
      const pair = await buildPair("CPU");
      this.poseLandmarker = pair.pose;
      this.gestureRecognizer = pair.gesture;
    }

    this.ready = true;
    const srcTag = poseUrl.startsWith("./") ? "Yerel" : "CDN";
    this.engineInfo = `${delegate} (${srcTag})`;
    return this.engineInfo;
  }

  toScreenX(normX, w, mirror, zoom) {
    const m = mirror ? 1 - normX : normX;
    return (0.5 + (m - 0.5) * zoom) * w;
  }

  toScreenY(normY, h, zoom) {
    return (0.5 + (normY - 0.5) * zoom) * h;
  }

  processFrame(videoEl, ctx, w, h, nowPerf, opts, callbacks) {
    const tsMs = Math.max(Math.round(nowPerf), this.lastTimestampMs + 1);
    this.lastTimestampMs = tsMs;
    const nowSec = tsMs / 1000;

    const { mode, mirror, zoom, brightness, showSkeleton, gestureControl, sensitivity, alarm, voice, roiRect } = opts;

    // 1) Video kare çizimi (Zoom + Parlaklık + Ayna)
    ctx.save();
    if (brightness !== 100) {
      ctx.filter = `brightness(${brightness}%)`;
    }
    const cropW = videoEl.videoWidth / zoom;
    const cropH = videoEl.videoHeight / zoom;
    const cropX = (videoEl.videoWidth - cropW) * 0.5;
    const cropY = (videoEl.videoHeight - cropH) * 0.5;

    if (mirror) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(videoEl, cropX, cropY, cropW, cropH, 0, 0, w, h);
    ctx.restore();

    const telemetry = {
      pose: null,
      poseWorld: null,
      hands: null,
      motion: null,
    };

    if (mode === "all" || mode === "pose") {
      const pOut = this._processPose(videoEl, ctx, tsMs, nowSec, nowPerf, w, h, opts, callbacks);
      telemetry.pose = pOut.hud;
      telemetry.poseWorld = pOut.world;
    }

    if (mode === "all" || mode === "hand") {
      telemetry.hands = this._processHands(videoEl, ctx, tsMs, nowSec, nowPerf, w, h, opts, callbacks);
    }

    if (mode === "all" || mode === "motion") {
      telemetry.motion = this._processMotion(
        videoEl,
        ctx,
        w,
        h,
        nowPerf,
        opts,
        mode === "motion" || roiRect !== null,
        callbacks
      );
    }

    // Parçacık izleri
    if (showSkeleton) {
      this.sparks.updateAndDraw(ctx);
    }

    // ROI güvenlik bölgesi
    if (roiRect) {
      this._drawRoiBox(ctx, roiRect, w, h);
    }

    return telemetry;
  }

  _detectWave(history, nowSec, minAmp) {
    const recent = history.filter((p) => nowSec - p.t <= 1.0).map((p) => p.x);
    if (recent.length < 8) return false;
    if (Math.max(...recent) - Math.min(...recent) < Math.max(0.045, minAmp)) return false;

    let dir = 0;
    let reversals = 0;
    for (let i = 1; i < recent.length; i++) {
      const diff = recent[i] - recent[i - 1];
      if (Math.abs(diff) < 0.008) continue;
      const cur = diff > 0 ? 1 : -1;
      if (dir !== 0 && cur !== dir) reversals++;
      dir = cur;
    }
    return reversals >= 2;
  }

  _processPose(videoEl, ctx, tsMs, nowSec, nowPerf, w, h, opts, callbacks) {
    const result = this.poseLandmarker.detectForVideo(videoEl, tsMs);
    const rawLms = result.landmarks?.[0] || null;
    const rawWorld = result.worldLandmarks?.[0] || null;

    const smoothed = this.poseSmoother.update(rawLms, nowSec, nowPerf);
    const smoothedWorld = this.poseWorldSmoother.update(rawWorld, nowSec, nowPerf);

    if (!smoothed.landmarks) {
      return {
        hud: {
          detected: false,
          actions: ["Kişi bekleniyor..."],
          squatCount: this.poseState.squatCount,
          jackCount: this.poseState.jackCount,
          tiltDeg: 0,
        },
        world: null,
      };
    }

    const lms = smoothed.landmarks;
    if (opts.showSkeleton) {
      this._drawSmoothPose(ctx, lms, smoothed.opacity, w, h, opts.mirror, opts.zoom);
    }

    if (!smoothed.active) {
      return {
        hud: {
          detected: false,
          actions: ["Kişi bekleniyor..."],
          squatCount: this.poseState.squatCount,
          jackCount: this.poseState.jackCount,
          tiltDeg: 0,
        },
        world: smoothedWorld.landmarks,
      };
    }

    const uRightSh = lms[12], uRightEl = lms[14], uRightWr = lms[16];
    const uLeftSh = lms[11], uLeftEl = lms[13], uLeftWr = lms[15];
    const nose = lms[0];

    const shoulderW = Math.max(0.05, Math.hypot(uRightSh.x - uLeftSh.x, uRightSh.y - uLeftSh.y));
    const actions = [];

    const rightVis = uRightWr.visibility > 0.45 && uRightSh.visibility > 0.45;
    const leftVis = uLeftWr.visibility > 0.45 && uLeftSh.visibility > 0.45;
    const rightUp = rightVis && uRightWr.y < uRightSh.y - 0.14 * shoulderW;
    const leftUp = leftVis && uLeftWr.y < uLeftSh.y - 0.14 * shoulderW;
    const bothDown =
      rightVis && leftVis &&
      uRightWr.y > uRightSh.y + 0.35 * shoulderW &&
      uLeftWr.y > uLeftSh.y + 0.35 * shoulderW;

    if (rightUp && leftUp) {
      this.poseState.armsUpForJack = true;
    } else if (bothDown && this.poseState.armsUpForJack) {
      this.poseState.armsUpForJack = false;
      this.poseState.jackCount += 1;
      playTone(760, 0.09, "sine", 0.12);
      speakTr(`${this.poseState.jackCount}`, opts.voice);
      callbacks.onEvent?.(`Kol Açma #${this.poseState.jackCount}`);
    }

    let isTPose = false;
    if (rightVis && leftVis) {
      const span = Math.abs(uRightWr.x - uLeftWr.x);
      const rLvl = Math.abs(uRightWr.y - uRightSh.y) < 0.45 * shoulderW;
      const lLvl = Math.abs(uLeftWr.y - uLeftSh.y) < 0.45 * shoulderW;
      const elLvl =
        Math.abs(uRightEl.y - uRightSh.y) < 0.4 * shoulderW &&
        Math.abs(uLeftEl.y - uLeftSh.y) < 0.4 * shoulderW;
      if (span > 2.35 * shoulderW && rLvl && lLvl && elLvl) isTPose = true;
    }

    if (isTPose) actions.push("T-Pozu (Kollar Açık)");
    else if (rightUp && leftUp) actions.push("İki Kol Yukarı");
    else if (rightUp) actions.push("Sağ Kol Yukarı");
    else if (leftUp) actions.push("Sol Kol Yukarı");

    if (rightVis && uRightWr.y < uRightEl.y + 0.08) {
      this.poseState.rightWristX.push({ t: nowSec, x: uRightWr.x });
      if (this.poseState.rightWristX.length > 24) this.poseState.rightWristX.shift();
      if (this._detectWave(this.poseState.rightWristX, nowSec, 0.18 * shoulderW)) {
        this.poseState.sticky.set("Sağ Elle El Sallama", nowSec + 0.9);
      }
    } else {
      this.poseState.rightWristX.length = 0;
    }

    if (leftVis && uLeftWr.y < uLeftEl.y + 0.08) {
      this.poseState.leftWristX.push({ t: nowSec, x: uLeftWr.x });
      if (this.poseState.leftWristX.length > 24) this.poseState.leftWristX.shift();
      if (this._detectWave(this.poseState.leftWristX, nowSec, 0.18 * shoulderW)) {
        this.poseState.sticky.set("Sol Elle El Sallama", nowSec + 0.9);
      }
    } else {
      this.poseState.leftWristX.length = 0;
    }

    const tiltDeg =
      (Math.atan2(uLeftSh.y - uRightSh.y, Math.max(1e-4, uLeftSh.x - uRightSh.x)) * 180) / Math.PI;
    if (tiltDeg > 16) actions.push("Sola Eğilme");
    else if (tiltDeg < -16) actions.push("Sağa Eğilme");

    const kneeAngles = [];
    for (const [hI, kI, aI] of [[23, 25, 27], [24, 26, 28]]) {
      const hip = lms[hI], knee = lms[kI], ankle = lms[aI];
      if (Math.min(hip.visibility, knee.visibility, ankle.visibility) > 0.55) {
        kneeAngles.push(angleDeg(hip, knee, ankle));
      }
    }
    if (kneeAngles.length > 0) {
      const avgKnee = kneeAngles.reduce((a, b) => a + b, 0) / kneeAngles.length;
      if (avgKnee < 118) {
        this.poseState.inSquat = true;
      } else if (avgKnee > 155 && this.poseState.inSquat) {
        this.poseState.inSquat = false;
        this.poseState.squatCount += 1;
        playTone(880, 0.1, "sine", 0.14);
        speakTr(`Squat ${this.poseState.squatCount}`, opts.voice);
        callbacks.onEvent?.(`Squat #${this.poseState.squatCount}`);
      }
      if (this.poseState.inSquat) actions.push("Çömelme / Squat");
    }

    const torsoX = 0.5 * (uLeftSh.x + uRightSh.x);
    const torsoY = 0.5 * (uLeftSh.y + uRightSh.y);
    this.poseState.torsoHist.push({ t: nowSec, x: torsoX, y: torsoY });
    if (this.poseState.torsoHist.length > 14) this.poseState.torsoHist.shift();

    if (this.poseState.torsoHist.length >= 5) {
      const ref = this.poseState.torsoHist[this.poseState.torsoHist.length - 5];
      const dt = Math.max(0.05, nowSec - ref.t);
      const vx = (torsoX - ref.x) / dt;
      const vy = (torsoY - ref.y) / dt;
      if (vy < -0.65 && nose.visibility > 0.5) {
        this.poseState.sticky.set("Zıplama / Yukarı Hareket", nowSec + 0.7);
      } else if (vx > 0.55) {
        this.poseState.sticky.set("Sola Hareket", nowSec + 0.5);
      } else if (vx < -0.55) {
        this.poseState.sticky.set("Sağa Hareket", nowSec + 0.5);
      }
    }

    for (const [ev, exp] of this.poseState.sticky.entries()) {
      if (exp < nowSec) this.poseState.sticky.delete(ev);
      else if (!actions.includes(ev)) actions.push(ev);
    }

    if (actions.length === 0) actions.push("Duruş Sabit");
    else callbacks.onEvent?.(`Vücut: ${actions[0]}`);

    return {
      hud: {
        detected: true,
        actions,
        squatCount: this.poseState.squatCount,
        jackCount: this.poseState.jackCount,
        tiltDeg: Math.round(tiltDeg),
      },
      world: smoothedWorld.landmarks,
    };
  }

  _drawSmoothPose(ctx, lms, opacity, w, h, mirror, zoom) {
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // 1) Dış parlama (soft neon bloom) katmanı
    ctx.shadowColor = "rgba(0, 224, 192, 0.75)";
    ctx.shadowBlur = 14;
    for (const [a, b] of POSE_CONNECTIONS) {
      const lmA = lms[a], lmB = lms[b];
      if (lmA.visibility < 0.42 || lmB.visibility < 0.42) continue;
      const ax = this.toScreenX(lmA.x, w, mirror, zoom);
      const ay = this.toScreenY(lmA.y, h, zoom);
      const bx = this.toScreenX(lmB.x, w, mirror, zoom);
      const by = this.toScreenY(lmB.y, h, zoom);

      const grad = ctx.createLinearGradient(ax, ay, bx, by);
      grad.addColorStop(0, "rgba(0, 232, 195, 0.92)");
      grad.addColorStop(1, "rgba(56, 189, 248, 0.92)");

      ctx.strokeStyle = grad;
      ctx.lineWidth = 3.6;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    // 2) Eklem noktaları (ışıklı halka + beyaz çekirdek)
    ctx.shadowBlur = 10;
    const keyJoints = new Set([0, 11, 12, 15, 16, 23, 24]);
    for (let i = 0; i < lms.length; i++) {
      const lm = lms[i];
      if (lm.visibility < 0.42) continue;
      if (i > 0 && i < 11) continue; // Yüzdeki gereksiz küçük noktaları sadeleştir
      const x = this.toScreenX(lm.x, w, mirror, zoom);
      const y = this.toScreenY(lm.y, h, zoom);
      const isWrist = i === 15 || i === 16;

      if (keyJoints.has(i)) {
        ctx.beginPath();
        ctx.arc(x, y, isWrist ? 9 : 7, 0, Math.PI * 2);
        ctx.strokeStyle = isWrist ? "rgba(255, 200, 65, 0.75)" : "rgba(0, 232, 195, 0.55)";
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(x, y, isWrist ? 4.8 : keyJoints.has(i) ? 4 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isWrist ? "#ffd166" : "#ffffff";
      ctx.fill();
    }

    ctx.restore();
  }

  _countFingers(lms) {
    const wrist = lms[0];
    const pinkyMcp = lms[17];
    const thumbOpen = dist2d(lms[4], pinkyMcp) > dist2d(lms[3], pinkyMcp) * 1.12;
    const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
    const others = pairs.map(([tip, pip]) => dist2d(lms[tip], wrist) > dist2d(lms[pip], wrist) * 1.12);
    const flags = [thumbOpen, ...others];
    return { count: flags.filter(Boolean).length, flags };
  }

  _detectSwipe(sideTr, trail, nowSec) {
    if (trail.length < 6 || nowSec - this.handState.lastSwipeTs[sideTr] < 0.75) return null;
    const ref = trail[trail.length - 6];
    const cur = trail[trail.length - 1];
    const dt = nowSec - ref.t;
    if (dt <= 0.04 || dt > 0.45) return null;

    const dx = cur.sx - ref.sx;
    const dy = cur.sy - ref.sy;

    if (Math.abs(dx) > 0.23 && Math.abs(dx) > Math.abs(dy) * 1.65) {
      this.handState.lastSwipeTs[sideTr] = nowSec;
      return {
        dir: dx > 0 ? "right" : "left",
        label: `${sideTr}: ${dx > 0 ? "Sağa Kaydır" : "Sola Kaydır"}`,
      };
    }
    if (Math.abs(dy) > 0.23 && Math.abs(dy) > Math.abs(dx) * 1.65) {
      this.handState.lastSwipeTs[sideTr] = nowSec;
      return {
        dir: dy > 0 ? "down" : "up",
        label: `${sideTr}: ${dy > 0 ? "Aşağı Kaydır" : "Yukarı Kaydır"}`,
      };
    }
    return null;
  }

  _handleGestureHold(ctx, command, anchorX, anchorY, nowPerf, opts, callbacks) {
    if (!opts.gestureControl || !command || nowPerf < this.holdAction.cooldownUntil) {
      if (!command) this.holdAction.gesture = null;
      return;
    }

    if (this.holdAction.gesture !== command) {
      this.holdAction.gesture = command;
      this.holdAction.startedAt = nowPerf;
      return;
    }

    const elapsed = nowPerf - this.holdAction.startedAt;
    const progress = Math.min(1, elapsed / this.holdAction.holdDurationMs);

    ctx.save();
    ctx.beginPath();
    ctx.arc(anchorX, anchorY - 48, 24, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(8, 13, 22, 0.82)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(anchorX, anchorY - 48, 21, -Math.PI / 2, -Math.PI / 2 + progress * Math.PI * 2);
    ctx.strokeStyle = command === "Victory" ? "#00ffd0" : "#ff6b6b";
    ctx.shadowColor = ctx.strokeStyle;
    ctx.shadowBlur = 12;
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 14px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(command === "Victory" ? "📷" : "⏺", anchorX, anchorY - 43);
    ctx.restore();

    if (progress >= 1) {
      this.holdAction.gesture = null;
      this.holdAction.cooldownUntil = nowPerf + 2600;
      if (command === "Victory") callbacks.onVictoryHold?.();
      else if (command === "Thumbs_Up") callbacks.onThumbsUpHold?.();
    }
  }

  _processHands(videoEl, ctx, tsMs, nowSec, nowPerf, w, h, opts, callbacks) {
    const result = this.gestureRecognizer.recognizeForVideo(videoEl, tsMs);

    for (const [ev, exp] of this.handState.stickySwipes.entries()) {
      if (exp < nowSec) this.handState.stickySwipes.delete(ev);
    }

    const seenSides = new Set();
    const handsHud = [];
    let totalFingers = 0;
    let commandCandidate = null;
    let commandAnchor = null;

    if (result.landmarks && result.landmarks.length > 0) {
      for (let i = 0; i < result.landmarks.length; i++) {
        const rawLms = result.landmarks[i];
        const rawSide = result.handednesses?.[i]?.[0]?.categoryName || "Right";
        const sideTr = rawSide === "Right" ? "Sol El" : "Sağ El";
        seenSides.add(sideTr);

        // One-Euro filtresi ile el noktalarını yumuşat
        const sm = this.handSmoothers[sideTr].update(rawLms, nowSec, nowPerf);
        const lms = sm.landmarks;

        let gestureTr = "Serbest El";
        let conf = 0;
        const topG = result.gestures?.[i]?.[0];
        if (topG && GESTURE_LABELS_TR[topG.categoryName] && topG.score >= 0.5) {
          gestureTr = GESTURE_LABELS_TR[topG.categoryName];
          conf = topG.score;

          if (
            !commandCandidate &&
            (topG.categoryName === "Victory" || topG.categoryName === "Thumbs_Up") &&
            topG.score >= 0.62
          ) {
            commandCandidate = topG.categoryName;
            commandAnchor = {
              x: this.toScreenX(lms[9].x, w, opts.mirror, opts.zoom),
              y: this.toScreenY(lms[9].y, h, opts.zoom),
            };
          }
        }

        const { count, flags } = this._countFingers(lms);
        totalFingers += count;

        const palmScale = Math.max(1e-4, dist2d(lms[0], lms[5]));
        const pinching = dist2d(lms[4], lms[8]) / palmScale < 0.34;
        const okSign = pinching && flags[2] && flags[3] && flags[4];

        if (okSign) {
          gestureTr = "Tamam (OK) İşareti";
          conf = Math.max(conf, 0.9);
        } else if (pinching && gestureTr === "Serbest El") {
          gestureTr = "Çimdik / Tutma";
          conf = Math.max(conf, 0.85);
        } else if (gestureTr === "Serbest El") {
          gestureTr = `${count} Parmak`;
        }

        const sx = opts.mirror ? 1 - lms[0].x : lms[0].x;
        const sy = lms[0].y;
        const trail = this.handState.trails[sideTr];
        trail.push({ t: nowSec, sx, sy });
        if (trail.length > 16) trail.shift();

        // Parmak ucu hızına göre yumuşak kıvılcım yayılımı
        const tipX = this.toScreenX(lms[8].x, w, opts.mirror, opts.zoom);
        const tipY = this.toScreenY(lms[8].y, h, opts.zoom);
        const prevTip = this.handState.prevTips[sideTr];
        if (prevTip && opts.showSkeleton) {
          const speed = Math.hypot((tipX - prevTip.x) / w, (tipY - prevTip.y) / h);
          this.sparks.emit(tipX, tipY, sideTr === "Sağ El" ? "#ffb703" : "#c084fc", speed);
        }
        this.handState.prevTips[sideTr] = { x: tipX, y: tipY };

        const swipe = this._detectSwipe(sideTr, trail, nowSec);
        if (swipe) {
          this.handState.stickySwipes.set(swipe.label, nowSec + 0.9);
          callbacks.onEvent?.(swipe.label);
          if (opts.gestureControl && (swipe.dir === "right" || swipe.dir === "left")) {
            callbacks.onSwipeMode?.(swipe.dir === "right" ? 1 : -1);
          }
        } else if (!gestureTr.endsWith("Parmak") && i === 0) {
          callbacks.onEvent?.(`${sideTr}: ${gestureTr}`);
        }

        if (opts.showSkeleton) {
          this._drawSmoothHand(ctx, lms, sm.opacity, sideTr, trail, pinching, w, h, opts.mirror, opts.zoom);
        }

        handsHud.push({
          side: sideTr,
          gesture: gestureTr,
          confidence: Math.round(conf * 100),
          fingers: count,
        });
      }
    }

    // Görünmeyen elleri yumuşak sönmeyle (fade-out) çiz
    for (const sideName of ["Sağ El", "Sol El"]) {
      if (!seenSides.has(sideName)) {
        const persisted = this.handSmoothers[sideName].getPersisted(nowPerf);
        if (persisted.landmarks && opts.showSkeleton) {
          this._drawSmoothHand(
            ctx,
            persisted.landmarks,
            persisted.opacity,
            sideName,
            this.handState.trails[sideName],
            false,
            w,
            h,
            opts.mirror,
            opts.zoom
          );
        } else {
          this.handState.trails[sideName].length = 0;
          this.handState.prevTips[sideName] = null;
        }
      }
    }

    if (commandCandidate && commandAnchor) {
      this._handleGestureHold(ctx, commandCandidate, commandAnchor.x, commandAnchor.y, nowPerf, opts, callbacks);
    } else {
      this.holdAction.gesture = null;
    }

    return {
      detected: handsHud.length > 0,
      hands: handsHud,
      totalFingers,
      swipes: Array.from(this.handState.stickySwipes.keys()),
    };
  }

  _drawSmoothHand(ctx, lms, opacity, sideTr, trail, pinching, w, h, mirror, zoom) {
    const primary = sideTr === "Sağ El" ? "#ffb703" : "#c084fc";
    const secondary = sideTr === "Sağ El" ? "#fb7185" : "#38bdf8";

    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Pürüzsüz eğrisel bilek izi
    if (trail.length >= 3) {
      for (let i = 1; i < trail.length - 1; i++) {
        const p0x = (0.5 + (trail[i - 1].sx - 0.5) * zoom) * w;
        const p0y = (0.5 + (trail[i - 1].sy - 0.5) * zoom) * h;
        const p1x = (0.5 + (trail[i].sx - 0.5) * zoom) * w;
        const p1y = (0.5 + (trail[i].sy - 0.5) * zoom) * h;
        const p2x = (0.5 + (trail[i + 1].sx - 0.5) * zoom) * w;
        const p2y = (0.5 + (trail[i + 1].sy - 0.5) * zoom) * h;

        ctx.beginPath();
        ctx.moveTo((p0x + p1x) * 0.5, (p0y + p1y) * 0.5);
        ctx.quadraticCurveTo(p1x, p1y, (p1x + p2x) * 0.5, (p1y + p2y) * 0.5);
        ctx.strokeStyle = primary;
        ctx.globalAlpha = opacity * (i / trail.length) * 0.7;
        ctx.lineWidth = Math.max(1.5, (5.5 * i) / trail.length);
        ctx.stroke();
      }
      ctx.globalAlpha = opacity;
    }

    // Işıltılı el iskeleti
    ctx.shadowColor = primary;
    ctx.shadowBlur = 11;
    for (const [a, b] of HAND_CONNECTIONS) {
      const ax = this.toScreenX(lms[a].x, w, mirror, zoom);
      const ay = this.toScreenY(lms[a].y, h, zoom);
      const bx = this.toScreenX(lms[b].x, w, mirror, zoom);
      const by = this.toScreenY(lms[b].y, h, zoom);

      const grad = ctx.createLinearGradient(ax, ay, bx, by);
      grad.addColorStop(0, primary);
      grad.addColorStop(1, secondary);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    const tips = new Set([4, 8, 12, 16, 20]);
    for (let i = 0; i < lms.length; i++) {
      const x = this.toScreenX(lms[i].x, w, mirror, zoom);
      const y = this.toScreenY(lms[i].y, h, zoom);
      const isTip = tips.has(i);
      if (isTip) {
        ctx.beginPath();
        ctx.arc(x, y, 7.5, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(0, 255, 195, 0.55)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, isTip ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? "#00ffd0" : "#ffffff";
      ctx.fill();
    }

    if (pinching) {
      const mx = (this.toScreenX(lms[4].x, w, mirror, zoom) + this.toScreenX(lms[8].x, w, mirror, zoom)) * 0.5;
      const my = (this.toScreenY(lms[4].y, h, zoom) + this.toScreenY(lms[8].y, h, zoom)) * 0.5;
      ctx.beginPath();
      ctx.arc(mx, my, 16, 0, Math.PI * 2);
      ctx.strokeStyle = "#00ffe0";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }

    ctx.restore();
  }

  _processMotion(videoEl, ctx, w, h, nowPerf, opts, drawBoxes, callbacks) {
    const mw = this.MOTION_W;
    const mh = this.MOTION_H;
    this.motionCtx.save();
    const cropW = videoEl.videoWidth / opts.zoom;
    const cropH = videoEl.videoHeight / opts.zoom;
    const cropX = (videoEl.videoWidth - cropW) * 0.5;
    const cropY = (videoEl.videoHeight - cropH) * 0.5;
    if (opts.mirror) {
      this.motionCtx.translate(mw, 0);
      this.motionCtx.scale(-1, 1);
    }
    this.motionCtx.drawImage(videoEl, cropX, cropY, cropW, cropH, 0, 0, mw, mh);
    this.motionCtx.restore();

    const imgData = this.motionCtx.getImageData(0, 0, mw, mh).data;
    const n = mw * mh;

    if (!this.motionState.bgGray) {
      this.motionState.bgGray = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const p = i * 4;
        this.motionState.bgGray[i] = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
      }
    }

    if (this.motionState.warmup > 0) {
      this.motionState.warmup--;
      for (let i = 0; i < n; i++) {
        const p = i * 4;
        const gray = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
        this.motionState.bgGray[i] = this.motionState.bgGray[i] * 0.8 + gray * 0.2;
      }
      return { detected: false, intensity: 0, direction: "Kalibre ediliyor..." };
    }

    const roi = opts.roiRect;
    const xStart = roi ? Math.max(0, Math.floor(roi.x * mw)) : 0;
    const yStart = roi ? Math.max(0, Math.floor(roi.y * mh)) : 0;
    const xEnd = roi ? Math.min(mw, Math.ceil((roi.x + roi.w) * mw)) : mw;
    const yEnd = roi ? Math.min(mh, Math.ceil((roi.y + roi.h) * mh)) : mh;
    const inspected = Math.max(1, (xEnd - xStart) * (yEnd - yStart));

    const diffThreshold = 46 - opts.sensitivity * 3.2;
    const minActive = Math.max(12, Math.round(inspected * (0.012 - opts.sensitivity * 0.001)));

    let activeCount = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = mw, minY = mh, maxX = 0, maxY = 0;

    for (let y = 0; y < mh; y++) {
      for (let x = 0; x < mw; x++) {
        const i = y * mw + x;
        const p = i * 4;
        const gray = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];

        if (x >= xStart && x < xEnd && y >= yStart && y < yEnd) {
          if (Math.abs(gray - this.motionState.bgGray[i]) > diffThreshold) {
            activeCount++;
            sumX += x;
            sumY += y;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
        this.motionState.bgGray[i] = this.motionState.bgGray[i] * 0.965 + gray * 0.035;
      }
    }

    const rawPct = Math.min(100, (activeCount / inspected) * 260);
    this.motionState.smoothedIntensity = this.motionState.smoothedIntensity * 0.65 + rawPct * 0.35;
    const pct = Math.round(this.motionState.smoothedIntensity);
    const detected = activeCount >= minActive;

    let direction = "Sabit";
    if (detected) {
      const cx = (sumX / activeCount) * (w / mw);
      const cy = (sumY / activeCount) * (h / mh);
      const prev = this.motionState.prevCentroid;
      if (prev) {
        const dx = cx - prev.x;
        const dy = cy - prev.y;
        if (Math.hypot(dx, dy) > Math.max(w, h) * 0.015) {
          direction =
            Math.abs(dx) > Math.abs(dy)
              ? dx > 0 ? "Sağa Hareket" : "Sola Hareket"
              : dy > 0 ? "Aşağı Hareket" : "Yukarı Hareket";
        } else {
          direction = "Yerinde Hareket";
        }
      } else {
        direction = roi ? "Bölgede Hareket!" : "Hareket Algılandı";
      }

      if (opts.alarm && nowPerf - this.motionState.lastAlarmTs > 1500) {
        this.motionState.lastAlarmTs = nowPerf;
        playAlarmSound();
      }

      if (drawBoxes) {
        const bx = minX * (w / mw);
        const by = minY * (h / mh);
        const bw = Math.max(24, (maxX - minX) * (w / mw));
        const bh = Math.max(24, (maxY - minY) * (h / mh));
        this._drawMotionOverlay(ctx, bx, by, bw, bh, cx, cy, prev);
        callbacks.onEvent?.(roi ? `Güvenlik Alanı: ${direction}` : `Hareket: ${direction}`);
      }
      this.motionState.prevCentroid = { x: cx, y: cy };
    } else {
      this.motionState.prevCentroid = null;
    }

    return { detected, intensity: pct, direction };
  }

  _drawMotionOverlay(ctx, x, y, bw, bh, cx, cy, prev) {
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, bw, bh);

    const c = Math.max(14, Math.min(28, bw / 4, bh / 4));
    ctx.strokeStyle = "#38bdf8";
    ctx.shadowColor = "#38bdf8";
    ctx.shadowBlur = 10;
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
    ctx.moveTo(x + bw - c, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + c);
    ctx.moveTo(x, y + bh - c); ctx.lineTo(x, y + bh); ctx.lineTo(x + c, y + bh);
    ctx.moveTo(x + bw - c, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - c);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fb7185";
    ctx.fill();

    if (prev) {
      const dx = cx - prev.x;
      const dy = cy - prev.y;
      if (Math.hypot(dx, dy) > 8) {
        const ex = cx + dx * 2.2;
        const ey = cy + dy * 2.2;
        const ang = Math.atan2(ey - cy, ex - cx);
        ctx.strokeStyle = "#00ffd0";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ex, ey);
        ctx.lineTo(ex - 12 * Math.cos(ang - 0.5), ey - 12 * Math.sin(ang - 0.5));
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 12 * Math.cos(ang + 0.5), ey - 12 * Math.sin(ang + 0.5));
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawRoiBox(ctx, roi, w, h) {
    const rx = roi.x * w;
    const ry = roi.y * h;
    const rw = roi.w * w;
    const rh = roi.h * h;
    ctx.save();
    ctx.setLineDash([8, 6]);
    ctx.strokeStyle = "#ffb02e";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.fillStyle = "rgba(255, 176, 46, 0.08)";
    ctx.fillRect(rx, ry, rw, rh);
    ctx.setLineDash([]);
    ctx.fillStyle = "#ffb02e";
    ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
    ctx.fillText("İZLEME ALANI (ROI)", rx + 8, Math.max(18, ry - 6));
    ctx.restore();
  }
}
