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

export const MODE_ORDER = ["all", "pose", "hand", "motion", "sport"];
export const MODE_TITLES = {
  all: "Hepsi (Akıllı Mod)",
  pose: "Vücut Pozu",
  hand: "El Jestleri",
  motion: "Genel Hareket",
  sport: "Spor & Egzersiz",
};

export const EXERCISES = {
  biceps: {
    id: "biceps",
    label: "Kol Bükme (Biceps)",
    short: "Biceps",
    kcalPerRep: 0.25,
    hint: "Dirsekleri sabit tutup kolunu omuzuna doğru bük ve aç",
  },
  press: {
    id: "press",
    label: "Omuz Presi",
    short: "Omuz Presi",
    kcalPerRep: 0.35,
    hint: "İki elini omuz hizasından başının üstüne itip indir",
  },
  jack: {
    id: "jack",
    label: "Kol Açma (Jumping Jack)",
    short: "Kol Açma",
    kcalPerRep: 0.45,
    hint: "İki kolunu baş üstüne kaldırıp yanlara indir",
  },
  squat: {
    id: "squat",
    label: "Squat (Çömelme)",
    short: "Squat",
    kcalPerRep: 0.55,
    hint: "Tam vücut görünürken dizlerini büküp çömel ve kalk",
  },
};

const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [15, 17], [15, 19], [16, 18], [16, 20],
  [27, 29], [27, 31], [28, 30], [28, 32],
  [0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6],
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

const KEY_POSE_JOINTS = new Set([0, 11, 12, 15, 16]);
const HAND_TIPS = new Set([4, 8, 12, 16, 20]);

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

export class VisionEngine {
  constructor() {
    this.poseLandmarker = null;
    this.gestureRecognizer = null;
    this.ready = false;
    this.engineInfo = "Hazır";

    this.poseSmoother = new LandmarkSmoother("balanced");
    this.poseWorldSmoother = new LandmarkSmoother("balanced");
    this.handSmoothers = {
      "Sağ El": new LandmarkSmoother("balanced"),
      "Sol El": new LandmarkSmoother("balanced"),
    };

    this.lastTimestampMs = 0;

    // Son algılama önbelleği (kare atlamadan hızlı 60 FPS çizim için)
    this.cachedPose = { hud: null, world: null, drawLms: null, opacity: 0 };
    this.cachedHands = { hud: null, drawList: [], commandCandidate: null, commandAnchor: null };
    this.cachedMotion = { hud: null, box: null };
    this.cachedSport = { hud: null, angleOverlay: null };
    this.frameCounter = 0;

    this.sportState = {
      exercise: "biceps",
      stage: "ready", // "ready" | "active"
      reps: 0,
      totalReps: 0,
      calories: 0,
      targetReps: 12,
      goalAnnounced: false,
      startedAt: null,
      feedback: "Egzersize başlamak için kameraya geçin",
      currentAngle: null,
      phasePct: 0,
    };

    this.poseState = {
      rightWristX: [],
      leftWristX: [],
      torsoHist: [],
      smoothedActivity: 0,
      sticky: new Map(),
    };

    this.handState = {
      trails: { "Sağ El": [], "Sol El": [] },
      lastSwipeTs: { "Sağ El": 0, "Sol El": 0 },
      stickySwipes: new Map(),
    };

    this.holdAction = {
      gesture: null,
      startedAt: 0,
      cooldownUntil: 0,
      holdDurationMs: 1100,
    };

    this.MOTION_W = 128;
    this.MOTION_H = 72;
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
    this.cachedMotion.box = null;
  }

  resetSport(exerciseId, targetReps) {
    if (exerciseId && EXERCISES[exerciseId]) {
      this.sportState.exercise = exerciseId;
    }
    if (targetReps) {
      this.sportState.targetReps = targetReps;
    }
    this.sportState.stage = "ready";
    this.sportState.reps = 0;
    this.sportState.goalAnnounced = false;
    this.sportState.startedAt = null;
    this.sportState.currentAngle = null;
    this.sportState.phasePct = 0;
    this.sportState.feedback = EXERCISES[this.sportState.exercise].hint;
  }

  resetAllSport() {
    this.sportState.totalReps = 0;
    this.sportState.calories = 0;
    this.resetSport(this.sportState.exercise, this.sportState.targetReps);
  }

  resetCounters() {
    this.poseState.rightWristX = [];
    this.poseState.leftWristX = [];
    this.poseState.torsoHist = [];
    this.poseState.smoothedActivity = 0;
    this.poseState.sticky.clear();

    this.handState.trails["Sağ El"] = [];
    this.handState.trails["Sol El"] = [];
    this.handState.stickySwipes.clear();
    this.resetAllSport();
  }

  async init(onProgress) {
    if (this.ready) return this.engineInfo;

    onProgress?.("Yapay zeka motoru hazırlanıyor...");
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
    this.frameCounter++;

    const { mode, mirror, zoom, brightness, showSkeleton, roiRect } = opts;

    // 1) Videoyu donanım hızlandırmalı çiz (sıfır gereksiz filtre)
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

    // 2) Seçili modları çalıştır (genel hareketi 'all' modunda 2 karede bir çalıştırıp FPS'i koruyoruz)
    if (mode === "all" || mode === "pose" || mode === "sport") {
      this._detectPose(videoEl, tsMs, nowSec, nowPerf, opts, callbacks);
    }
    if (mode === "sport") {
      this._updateSport(w, h, nowPerf, opts, callbacks);
    }
    if (mode === "all" || mode === "hand") {
      this._detectHands(videoEl, tsMs, nowSec, nowPerf, w, h, opts, callbacks);
    }
    if (mode === "motion" || (mode === "all" && this.frameCounter % 2 === 0)) {
      this._detectMotion(videoEl, w, h, nowPerf, opts, mode === "motion" || roiRect !== null, callbacks);
    }

    // 3) Hızlı toplu (batched) çizim — sıfır shadowBlur, sıfır lag!
    if ((mode === "all" || mode === "pose" || mode === "sport") && showSkeleton && this.cachedPose.drawLms) {
      this._drawPoseFast(ctx, this.cachedPose.drawLms, this.cachedPose.opacity, w, h, mirror, zoom);
    }

    if (mode === "sport" && showSkeleton && this.cachedSport.angleOverlay) {
      this._drawSportOverlay(ctx, this.cachedSport.angleOverlay);
    }

    if ((mode === "all" || mode === "hand") && showSkeleton) {
      for (const item of this.cachedHands.drawList) {
        this._drawHandFast(ctx, item.lms, item.opacity, item.side, item.trail, item.pinching, w, h, mirror, zoom);
      }
      if (this.cachedHands.commandCandidate && this.cachedHands.commandAnchor) {
        this._handleGestureHold(
          ctx,
          this.cachedHands.commandCandidate,
          this.cachedHands.commandAnchor.x,
          this.cachedHands.commandAnchor.y,
          nowPerf,
          opts,
          callbacks
        );
      } else {
        this.holdAction.gesture = null;
      }
    }

    if ((mode === "motion" || roiRect !== null) && this.cachedMotion.box) {
      const b = this.cachedMotion.box;
      this._drawMotionOverlay(ctx, b.x, b.y, b.bw, b.bh, b.cx, b.cy, b.prev);
    }

    if (roiRect) {
      this._drawRoiBox(ctx, roiRect, w, h);
    }

    return {
      pose: mode === "all" || mode === "pose" ? this.cachedPose.hud : null,
      poseWorld: mode === "all" || mode === "pose" || mode === "sport" ? this.cachedPose.world : null,
      hands: mode === "all" || mode === "hand" ? this.cachedHands.hud : null,
      motion: mode === "all" || mode === "motion" ? this.cachedMotion.hud : null,
      sport: mode === "sport" ? this.cachedSport.hud : null,
    };
  }

  _detectWave(history, nowSec, minAmp) {
    const recent = history.filter((p) => nowSec - p.t <= 1.0).map((p) => p.x);
    if (recent.length < 7) return false;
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

  _detectPose(videoEl, tsMs, nowSec, nowPerf, opts, callbacks) {
    const result = this.poseLandmarker.detectForVideo(videoEl, tsMs);
    const rawLms = result.landmarks?.[0] || null;
    const rawWorld = result.worldLandmarks?.[0] || null;

    const smoothed = this.poseSmoother.update(rawLms, nowSec, nowPerf);
    const smoothedWorld = this.poseWorldSmoother.update(rawWorld, nowSec, nowPerf);

    this.cachedPose.drawLms = smoothed.landmarks;
    this.cachedPose.opacity = smoothed.opacity;
    this.cachedPose.world = smoothedWorld.landmarks;

    if (!smoothed.landmarks || !smoothed.active) {
      this.cachedPose.hud = {
        detected: false,
        actions: ["Kişi bekleniyor..."],
        postureStatus: "Bekleniyor",
        activityPct: 0,
        tiltDeg: 0,
      };
      return;
    }

    const lms = smoothed.landmarks;
    const uRightSh = lms[12], uRightEl = lms[14], uRightWr = lms[16];
    const uLeftSh = lms[11], uLeftEl = lms[13], uLeftWr = lms[15];
    const nose = lms[0];

    const shoulderW = Math.max(0.05, Math.hypot(uRightSh.x - uLeftSh.x, uRightSh.y - uLeftSh.y));
    const actions = [];

    const rightVis = uRightWr.visibility > 0.45 && uRightSh.visibility > 0.45;
    const leftVis = uLeftWr.visibility > 0.45 && uLeftSh.visibility > 0.45;
    const rightUp = rightVis && uRightWr.y < uRightSh.y - 0.14 * shoulderW;
    const leftUp = leftVis && uLeftWr.y < uLeftSh.y - 0.14 * shoulderW;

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

    if (isTPose) actions.push("Kollar İki Yana Açık");
    else if (rightUp && leftUp) actions.push("İki Kol Yukarı");
    else if (rightUp) actions.push("Sağ Kol Yukarı");
    else if (leftUp) actions.push("Sol Kol Yukarı");

    if (rightVis && uRightWr.y < uRightEl.y + 0.08) {
      this.poseState.rightWristX.push({ t: nowSec, x: uRightWr.x });
      if (this.poseState.rightWristX.length > 20) this.poseState.rightWristX.shift();
      if (this._detectWave(this.poseState.rightWristX, nowSec, 0.18 * shoulderW)) {
        this.poseState.sticky.set("Sağ Elle El Sallama", nowSec + 0.9);
      }
    } else {
      this.poseState.rightWristX.length = 0;
    }

    if (leftVis && uLeftWr.y < uLeftEl.y + 0.08) {
      this.poseState.leftWristX.push({ t: nowSec, x: uLeftWr.x });
      if (this.poseState.leftWristX.length > 20) this.poseState.leftWristX.shift();
      if (this._detectWave(this.poseState.leftWristX, nowSec, 0.18 * shoulderW)) {
        this.poseState.sticky.set("Sol Elle El Sallama", nowSec + 0.9);
      }
    } else {
      this.poseState.leftWristX.length = 0;
    }

    const tiltDeg =
      (Math.atan2(uLeftSh.y - uRightSh.y, Math.max(1e-4, uLeftSh.x - uRightSh.x)) * 180) / Math.PI;
    if (tiltDeg > 14) actions.push("Sola Eğilme");
    else if (tiltDeg < -14) actions.push("Sağa Eğilme");

    const postureStatus = Math.abs(tiltDeg) <= 10 ? "Dik" : "Eğik";

    const torsoX = 0.5 * (uLeftSh.x + uRightSh.x);
    const torsoY = 0.5 * (uLeftSh.y + uRightSh.y);
    this.poseState.torsoHist.push({ t: nowSec, x: torsoX, y: torsoY });
    if (this.poseState.torsoHist.length > 12) this.poseState.torsoHist.shift();

    let rawActivity = 0;
    if (this.poseState.torsoHist.length >= 4) {
      const ref = this.poseState.torsoHist[this.poseState.torsoHist.length - 4];
      const dt = Math.max(0.05, nowSec - ref.t);
      const vx = (torsoX - ref.x) / dt;
      const vy = (torsoY - ref.y) / dt;
      rawActivity = Math.min(100, Math.hypot(vx, vy) * 140);

      if (vy < -0.65 && nose.visibility > 0.5) {
        this.poseState.sticky.set("Yukarı Hareket", nowSec + 0.7);
      } else if (vx > 0.55) {
        this.poseState.sticky.set("Sola Hareket", nowSec + 0.5);
      } else if (vx < -0.55) {
        this.poseState.sticky.set("Sağa Hareket", nowSec + 0.5);
      }
    }
    this.poseState.smoothedActivity = this.poseState.smoothedActivity * 0.7 + rawActivity * 0.3;

    for (const [ev, exp] of this.poseState.sticky.entries()) {
      if (exp < nowSec) this.poseState.sticky.delete(ev);
      else if (!actions.includes(ev)) actions.push(ev);
    }

    if (actions.length === 0) actions.push("Duruş Sabit");
    else callbacks.onEvent?.(`Vücut: ${actions[0]}`);

    this.cachedPose.hud = {
      detected: true,
      actions,
      postureStatus,
      activityPct: Math.round(this.poseState.smoothedActivity),
      tiltDeg: Math.round(tiltDeg),
    };
  }

  /**
   * Süper hızlı toplu (batched) iskelet çizimi:
   * Tüm çubuklar tek path'te 2 çizim çağrısıyla çizilir (net + hafif ışıklı, 0 FPS kaybı!).
   */
  _drawPoseFast(ctx, lms, opacity, w, h, mirror, zoom) {
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Tüm çubukları tek path'te topla
    ctx.beginPath();
    for (let i = 0; i < POSE_CONNECTIONS.length; i++) {
      const [a, b] = POSE_CONNECTIONS[i];
      const lmA = lms[a], lmB = lms[b];
      if (lmA.visibility < 0.45 || lmB.visibility < 0.45) continue;
      ctx.moveTo(this.toScreenX(lmA.x, w, mirror, zoom), this.toScreenY(lmA.y, h, zoom));
      ctx.lineTo(this.toScreenX(lmB.x, w, mirror, zoom), this.toScreenY(lmB.y, h, zoom));
    }

    // 1. geçiş: hafif yumuşak dış hare (shadowBlur kullanmadan 50x hızlı!)
    ctx.strokeStyle = "rgba(0, 224, 184, 0.28)";
    ctx.lineWidth = 8;
    ctx.stroke();

    // 2. geçiş: net, parlak ana çubuklar
    ctx.strokeStyle = "#00e8c2";
    ctx.lineWidth = 3;
    ctx.stroke();

    // Eklem noktaları (koyu kenarlıklı net noktalar)
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "#0b121e";
    for (let i = 0; i < lms.length; i++) {
      const lm = lms[i];
      if (lm.visibility < 0.45) continue;
      const x = this.toScreenX(lm.x, w, mirror, zoom);
      const y = this.toScreenY(lm.y, h, zoom);
      const r = KEY_POSE_JOINTS.has(i) ? 5.2 : 3.4;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = i === 15 || i === 16 ? "#ffcf40" : "#ffffff";
      ctx.fill();
      ctx.stroke();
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
    if (trail.length < 5 || nowSec - this.handState.lastSwipeTs[sideTr] < 0.75) return null;
    const ref = trail[trail.length - 5];
    const cur = trail[trail.length - 1];
    const dt = nowSec - ref.t;
    if (dt <= 0.04 || dt > 0.45) return null;

    const dx = cur.sx - ref.sx;
    const dy = cur.sy - ref.sy;

    if (Math.abs(dx) > 0.22 && Math.abs(dx) > Math.abs(dy) * 1.65) {
      this.handState.lastSwipeTs[sideTr] = nowSec;
      return {
        dir: dx > 0 ? "right" : "left",
        label: `${sideTr}: ${dx > 0 ? "Sağa Kaydır" : "Sola Kaydır"}`,
      };
    }
    if (Math.abs(dy) > 0.22 && Math.abs(dy) > Math.abs(dx) * 1.65) {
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

    const progress = Math.min(1, (nowPerf - this.holdAction.startedAt) / this.holdAction.holdDurationMs);

    ctx.save();
    ctx.beginPath();
    ctx.arc(anchorX, anchorY - 46, 23, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(8, 13, 22, 0.82)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(anchorX, anchorY - 46, 20, -Math.PI / 2, -Math.PI / 2 + progress * Math.PI * 2);
    ctx.strokeStyle = command === "photo" ? "#00ffd0" : "#ff6b6b";
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 14px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(command === "photo" ? "📷" : "⏺", anchorX, anchorY - 41);
    ctx.restore();

    if (progress >= 1) {
      this.holdAction.gesture = null;
      this.holdAction.cooldownUntil = nowPerf + 2600;
      if (command === "photo") {
        speakTr("Fotoğraf çekiliyor", opts.voice);
        callbacks.onPhotoGesture?.();
      } else if (command === "record") {
        speakTr("Video kaydı", opts.voice);
        callbacks.onRecordGesture?.();
      }
    }
  }

  _detectHands(videoEl, tsMs, nowSec, nowPerf, w, h, opts, callbacks) {
    const result = this.gestureRecognizer.recognizeForVideo(videoEl, tsMs);

    for (const [ev, exp] of this.handState.stickySwipes.entries()) {
      if (exp < nowSec) this.handState.stickySwipes.delete(ev);
    }

    const seenSides = new Set();
    const handsHud = [];
    const drawList = [];
    let totalFingers = 0;
    let commandCandidate = null;
    let commandAnchor = null;

    if (result.landmarks && result.landmarks.length > 0) {
      for (let i = 0; i < result.landmarks.length; i++) {
        const rawLms = result.landmarks[i];
        const rawSide = result.handednesses?.[i]?.[0]?.categoryName || "Right";
        const sideTr = rawSide === "Right" ? "Sağ El" : "Sol El";
        seenSides.add(sideTr);

        const sm = this.handSmoothers[sideTr].update(rawLms, nowSec, nowPerf);
        const lms = sm.landmarks;

        let gestureTr = "Serbest El";
        let conf = 0;
        const topG = result.gestures?.[i]?.[0];
        if (topG && GESTURE_LABELS_TR[topG.categoryName] && topG.score >= 0.48) {
          gestureTr = GESTURE_LABELS_TR[topG.categoryName];
          conf = topG.score;
        }

        const { count, flags } = this._countFingers(lms);
        totalFingers += count;

        const palmScale = Math.max(1e-4, dist2d(lms[0], lms[5]));
        const pinching = dist2d(lms[4], lms[8]) / palmScale < 0.42;
        const okSign = pinching && flags[2] && flags[3] && flags[4];

        if (okSign) {
          gestureTr = "Tamam (OK) İşareti";
          conf = Math.max(conf, 0.92);
        } else if (pinching && gestureTr === "Serbest El") {
          gestureTr = "Çimdik / Tutma";
          conf = Math.max(conf, 0.85);
        } else if (gestureTr === "Serbest El") {
          gestureTr = `${count} Parmak`;
        }

        // Eller serbest komut algılama:
        // 👌 Tamam (OK) İşareti -> Fotoğraf | ✋ Açık El -> Video Kaydı
        if (!commandCandidate) {
          if (okSign) {
            commandCandidate = "photo";
            commandAnchor = {
              x: this.toScreenX(lms[9].x, w, opts.mirror, opts.zoom),
              y: this.toScreenY(lms[9].y, h, opts.zoom),
            };
          } else if (topG && topG.categoryName === "Open_Palm" && topG.score >= 0.58) {
            commandCandidate = "record";
            commandAnchor = {
              x: this.toScreenX(lms[9].x, w, opts.mirror, opts.zoom),
              y: this.toScreenY(lms[9].y, h, opts.zoom),
            };
          }
        }

        const sx = opts.mirror ? 1 - lms[0].x : lms[0].x;
        const sy = lms[0].y;
        const trail = this.handState.trails[sideTr];
        trail.push({ t: nowSec, sx, sy });
        if (trail.length > 14) trail.shift();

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

        drawList.push({
          lms,
          opacity: sm.opacity,
          side: sideTr,
          trail: [...trail],
          pinching,
        });

        handsHud.push({
          side: sideTr,
          gesture: gestureTr,
          confidence: Math.round(conf * 100),
          fingers: count,
        });
      }
    }

    for (const sideName of ["Sağ El", "Sol El"]) {
      if (!seenSides.has(sideName)) {
        const persisted = this.handSmoothers[sideName].getPersisted(nowPerf);
        if (persisted.landmarks) {
          drawList.push({
            lms: persisted.landmarks,
            opacity: persisted.opacity,
            side: sideName,
            trail: [...this.handState.trails[sideName]],
            pinching: false,
          });
        } else {
          this.handState.trails[sideName].length = 0;
        }
      }
    }

    this.cachedHands = {
      hud: {
        detected: handsHud.length > 0,
        hands: handsHud,
        totalFingers,
        swipes: Array.from(this.handState.stickySwipes.keys()),
      },
      drawList,
      commandCandidate,
      commandAnchor,
    };
  }

  _drawHandFast(ctx, lms, opacity, sideTr, trail, pinching, w, h, mirror, zoom) {
    const color = sideTr === "Sağ El" ? "#ffb02e" : "#c87dff";
    const glow = sideTr === "Sağ El" ? "rgba(255, 176, 46, 0.28)" : "rgba(200, 125, 255, 0.28)";

    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Yumuşak bilek izi
    if (trail.length >= 2) {
      ctx.beginPath();
      for (let i = 0; i < trail.length; i++) {
        const tx = (0.5 + (trail[i].sx - 0.5) * zoom) * w;
        const ty = (0.5 + (trail[i].sy - 0.5) * zoom) * h;
        if (i === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      }
      ctx.strokeStyle = glow;
      ctx.lineWidth = 4;
      ctx.stroke();
    }

    // Tüm el çubukları tek path'te
    ctx.beginPath();
    for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
      const [a, b] = HAND_CONNECTIONS[i];
      ctx.moveTo(this.toScreenX(lms[a].x, w, mirror, zoom), this.toScreenY(lms[a].y, h, zoom));
      ctx.lineTo(this.toScreenX(lms[b].x, w, mirror, zoom), this.toScreenY(lms[b].y, h, zoom));
    }
    ctx.strokeStyle = glow;
    ctx.lineWidth = 7;
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.6;
    ctx.stroke();

    // Eklem noktaları
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#0b121e";
    for (let i = 0; i < lms.length; i++) {
      const x = this.toScreenX(lms[i].x, w, mirror, zoom);
      const y = this.toScreenY(lms[i].y, h, zoom);
      const isTip = HAND_TIPS.has(i);
      ctx.beginPath();
      ctx.arc(x, y, isTip ? 4.8 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? "#00ffb8" : "#ffffff";
      ctx.fill();
      ctx.stroke();
    }

    if (pinching) {
      const mx = (this.toScreenX(lms[4].x, w, mirror, zoom) + this.toScreenX(lms[8].x, w, mirror, zoom)) * 0.5;
      const my = (this.toScreenY(lms[4].y, h, zoom) + this.toScreenY(lms[8].y, h, zoom)) * 0.5;
      ctx.beginPath();
      ctx.arc(mx, my, 15, 0, Math.PI * 2);
      ctx.strokeStyle = "#00ffe0";
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }

    ctx.restore();
  }

  _detectMotion(videoEl, w, h, nowPerf, opts, shouldDrawBox, callbacks) {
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
      this.cachedMotion = {
        hud: { detected: false, intensity: 0, direction: "Kalibre ediliyor..." },
        box: null,
      };
      return;
    }

    const roi = opts.roiRect;
    const xStart = roi ? Math.max(0, Math.floor(roi.x * mw)) : 0;
    const yStart = roi ? Math.max(0, Math.floor(roi.y * mh)) : 0;
    const xEnd = roi ? Math.min(mw, Math.ceil((roi.x + roi.w) * mw)) : mw;
    const yEnd = roi ? Math.min(mh, Math.ceil((roi.y + roi.h) * mh)) : mh;
    const inspected = Math.max(1, (xEnd - xStart) * (yEnd - yStart));

    const diffThreshold = 46 - opts.sensitivity * 3.2;
    const minActive = Math.max(10, Math.round(inspected * (0.012 - opts.sensitivity * 0.001)));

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
    let box = null;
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

      if (shouldDrawBox) {
        box = {
          x: minX * (w / mw),
          y: minY * (h / mh),
          bw: Math.max(24, (maxX - minX) * (w / mw)),
          bh: Math.max(24, (maxY - minY) * (h / mh)),
          cx,
          cy,
          prev,
        };
        callbacks.onEvent?.(roi ? `Güvenlik Alanı: ${direction}` : `Hareket: ${direction}`);
      }
      this.motionState.prevCentroid = { x: cx, y: cy };
    } else {
      this.motionState.prevCentroid = null;
    }

    this.cachedMotion = {
      hud: { detected, intensity: pct, direction },
      box,
    };
  }

  _drawMotionOverlay(ctx, x, y, bw, bh, cx, cy, prev) {
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, bw, bh);

    const c = Math.max(14, Math.min(28, bw / 4, bh / 4));
    ctx.strokeStyle = "#38bdf8";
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

  _updateSport(w, h, nowPerf, opts, callbacks) {
    const s = this.sportState;
    const ex = EXERCISES[opts.sportExercise] || EXERCISES[s.exercise] || EXERCISES.biceps;
    if (s.exercise !== ex.id) {
      this.resetSport(ex.id, opts.sportTarget || s.targetReps);
    }
    if (opts.sportTarget && opts.sportTarget !== s.targetReps) {
      s.targetReps = opts.sportTarget;
      if (s.reps < s.targetReps) s.goalAnnounced = false;
    }

    const lms = this.cachedPose.drawLms;
    const activePose = this.cachedPose.hud?.detected && lms;

    if (!activePose) {
      this.cachedSport = {
        hud: {
          exercise: ex.id,
          label: ex.label,
          reps: s.reps,
          totalReps: s.totalReps,
          targetReps: s.targetReps,
          calories: Number(s.calories.toFixed(1)),
          elapsedSec: s.startedAt ? Math.floor((nowPerf - s.startedAt) / 1000) : 0,
          stage: "Bekleniyor",
          feedback: "Egzersiz takibi için kameranın karşısına geçin",
          angle: null,
          phasePct: 0,
        },
        angleOverlay: null,
      };
      return;
    }

    if (!s.startedAt) s.startedAt = nowPerf;

    let stageLabel = s.stage === "active" ? "Aktif Faz" : "Hazır";
    let feedback = ex.hint;
    let angleVal = null;
    let phasePct = 0;
    let overlay = null;
    let repCompleted = false;

    if (ex.id === "biceps") {
      // Görünür olan kol(lar)ın dirsek açısını ölç (masa başında bile anında çalışır)
      const arms = [];
      for (const [shI, elI, wrI] of [[12, 14, 16], [11, 13, 15]]) {
        const sh = lms[shI], el = lms[elI], wr = lms[wrI];
        if (Math.min(sh.visibility, el.visibility, wr.visibility) > 0.45) {
          arms.push({ angle: angleDeg(sh, el, wr), joint: el });
        }
      }
      if (arms.length > 0) {
        // En çok bükülen kolu takip et
        arms.sort((a, b) => a.angle - b.angle);
        const best = arms[0];
        angleVal = Math.round(best.angle);
        phasePct = Math.round(Math.max(0, Math.min(100, ((155 - best.angle) / 95) * 100)));
        overlay = {
          x: this.toScreenX(best.joint.x, w, opts.mirror, opts.zoom),
          y: this.toScreenY(best.joint.y, h, opts.zoom),
          text: `${angleVal}°`,
          good: best.angle < 70,
        };

        if (best.angle < 68) {
          s.stage = "active";
          stageLabel = "Yukarı (Bükülü)";
          feedback = "Harika! Şimdi kolunu yavaşça indir";
        } else if (best.angle > 138 && s.stage === "active") {
          s.stage = "ready";
          repCompleted = true;
          stageLabel = "Tamamlandı!";
          feedback = "Süper tekrar! Devam et";
        } else {
          stageLabel = s.stage === "active" ? "Aşağı İndir" : "Yukarı Bük";
          feedback = s.stage === "active" ? "Kolunu tam aç" : "Kolunu omzuna doğru bük";
        }
      } else {
        feedback = "Omuz, dirsek ve bileğin kamerada görünmeli";
      }
    } else if (ex.id === "press") {
      const rOk = Math.min(lms[12].visibility, lms[14].visibility, lms[16].visibility) > 0.45;
      const lOk = Math.min(lms[11].visibility, lms[13].visibility, lms[15].visibility) > 0.45;
      if (rOk && lOk) {
        const rAng = angleDeg(lms[12], lms[14], lms[16]);
        const lAng = angleDeg(lms[11], lms[13], lms[15]);
        const avgAng = (rAng + lAng) * 0.5;
        const wristsAbove = lms[16].y < lms[12].y - 0.08 && lms[15].y < lms[11].y - 0.08;
        angleVal = Math.round(avgAng);
        phasePct = Math.round(Math.max(0, Math.min(100, ((avgAng - 75) / 85) * 100)));
        overlay = {
          x: this.toScreenX((lms[14].x + lms[13].x) * 0.5, w, opts.mirror, opts.zoom),
          y: this.toScreenY(Math.min(lms[14].y, lms[13].y) - 0.05, h, opts.zoom),
          text: `${angleVal}°`,
          good: wristsAbove && avgAng > 145,
        };

        if (wristsAbove && avgAng > 145) {
          s.stage = "active";
          stageLabel = "Tepe Noktası";
          feedback = "Harika itiş! Omuz hizasına indir";
        } else if (avgAng < 105 && s.stage === "active") {
          s.stage = "ready";
          repCompleted = true;
          stageLabel = "Tamamlandı!";
          feedback = "Çok iyi! Tekrar yukarı it";
        } else {
          stageLabel = s.stage === "active" ? "Aşağı İndir" : "Yukarı İt";
          feedback = s.stage === "active" ? "Dirsekleri omuz hizasına indir" : "İki kolunu baş üstüne it";
        }
      } else {
        feedback = "İki kolun da omuz hizasında görünmeli";
      }
    } else if (ex.id === "jack") {
      const rOk = lms[16].visibility > 0.45 && lms[12].visibility > 0.45;
      const lOk = lms[15].visibility > 0.45 && lms[11].visibility > 0.45;
      if (rOk && lOk) {
        const shW = Math.max(0.05, Math.hypot(lms[12].x - lms[11].x, lms[12].y - lms[11].y));
        const shY = (lms[12].y + lms[11].y) * 0.5;
        const wrY = (lms[16].y + lms[15].y) * 0.5;
        const normHeight = Math.max(0, Math.min(1, (shY + 0.35 * shW - wrY) / (0.65 * shW)));
        phasePct = Math.round(normHeight * 100);
        const bothUp = lms[16].y < lms[12].y - 0.14 * shW && lms[15].y < lms[11].y - 0.14 * shW;
        const bothDown = lms[16].y > lms[12].y + 0.32 * shW && lms[15].y > lms[11].y + 0.32 * shW;

        if (bothUp) {
          s.stage = "active";
          stageLabel = "Kollar Yukarıda";
          feedback = "Güzel! Kolları yanlara indir";
        } else if (bothDown && s.stage === "active") {
          s.stage = "ready";
          repCompleted = true;
          stageLabel = "Tamamlandı!";
          feedback = "Harika tempo! Devam et";
        } else {
          stageLabel = s.stage === "active" ? "Kolları İndir" : "Kolları Kaldır";
          feedback = s.stage === "active" ? "Kolları aşağı indir" : "İki kolunu yukarı kaldır";
        }
      } else {
        feedback = "İki kolun da kadrajda görünmeli";
      }
    } else if (ex.id === "squat") {
      const knees = [];
      for (const [hI, kI, aI] of [[23, 25, 27], [24, 26, 28]]) {
        const hip = lms[hI], knee = lms[kI], ankle = lms[aI];
        if (Math.min(hip.visibility, knee.visibility, ankle.visibility) > 0.5) {
          knees.push({ angle: angleDeg(hip, knee, ankle), joint: knee });
        }
      }
      if (knees.length > 0) {
        const avgAng = knees.reduce((acc, k) => acc + k.angle, 0) / knees.length;
        angleVal = Math.round(avgAng);
        phasePct = Math.round(Math.max(0, Math.min(100, ((165 - avgAng) / 65) * 100)));
        overlay = {
          x: this.toScreenX(knees[0].joint.x, w, opts.mirror, opts.zoom),
          y: this.toScreenY(knees[0].joint.y, h, opts.zoom),
          text: `${angleVal}°`,
          good: avgAng < 118,
        };

        if (avgAng < 118) {
          s.stage = "active";
          stageLabel = "Çömelme";
          feedback = "Derinlik çok iyi! Şimdi dik kalk";
        } else if (avgAng > 155 && s.stage === "active") {
          s.stage = "ready";
          repCompleted = true;
          stageLabel = "Tamamlandı!";
          feedback = "Mükemmel squat! Devam et";
        } else {
          stageLabel = s.stage === "active" ? "Kalk" : "Çömel";
          feedback = s.stage === "active" ? "Tam dik pozisyona kalk" : "Dizlerini büküp çömel";
        }
      } else {
        feedback = "Squat için kalça, diz ve ayak bilekleri görünmeli";
      }
    }

    if (repCompleted) {
      s.reps += 1;
      s.totalReps += 1;
      s.calories += ex.kcalPerRep;
      playTone(860, 0.1, "sine", 0.14);
      callbacks.onEvent?.(`${ex.short} #${s.reps}`);

      if (s.reps >= s.targetReps && !s.goalAnnounced) {
        s.goalAnnounced = true;
        feedback = "Hedef tamamlandı! Harika iş 🎉";
        playTone(1046, 0.16, "triangle", 0.16);
        speakTr("Hedef tamamlandı, tebrikler!", opts.voice);
        callbacks.onSportGoal?.(ex.label, s.reps);
      } else {
        speakTr(`${s.reps}`, opts.voice);
      }
    }

    s.currentAngle = angleVal;
    s.phasePct = phasePct;
    s.feedback = feedback;

    this.cachedSport = {
      hud: {
        exercise: ex.id,
        label: ex.label,
        reps: s.reps,
        totalReps: s.totalReps,
        targetReps: s.targetReps,
        calories: Number(s.calories.toFixed(1)),
        elapsedSec: s.startedAt ? Math.floor((nowPerf - s.startedAt) / 1000) : 0,
        stage: stageLabel,
        feedback,
        angle: angleVal,
        phasePct,
      },
      angleOverlay: overlay,
    };
  }

  _drawSportOverlay(ctx, ov) {
    ctx.save();
    const color = ov.good ? "#00ffb8" : "#ffb02e";
    ctx.beginPath();
    ctx.arc(ov.x, ov.y, 16, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    const bx = ov.x + 20;
    const by = ov.y - 12;
    ctx.fillStyle = "rgba(8, 14, 24, 0.85)";
    ctx.fillRect(bx, by, 52, 24);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, 52, 24);

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(ov.text, bx + 26, by + 16);
    ctx.restore();
  }
}
