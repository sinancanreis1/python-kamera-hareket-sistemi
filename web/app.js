import {
  FilesetResolver,
  PoseLandmarker,
  GestureRecognizer,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const GESTURE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";

// BlazePose iskelet bağlantıları
const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [15, 17], [15, 19], [16, 18], [16, 20],
  [27, 29], [27, 31], [28, 30], [28, 32],
  [0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6],
];

// 21 noktalı el iskeleti bağlantıları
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

const MODE_ORDER = ["all", "pose", "hand", "motion"];
const MODE_TITLES = {
  all: "Hepsi (Akıllı Mod)",
  pose: "Vücut Pozu",
  hand: "El Jestleri",
  motion: "Genel Hareket",
};

// DOM Elemanları
const videoEl = document.getElementById("webcam");
const canvasEl = document.getElementById("overlay");
const ctx = canvasEl.getContext("2d");

const statusDot = document.getElementById("statusDot");
const fpsPill = document.getElementById("fpsPill");
const delegatePill = document.getElementById("delegatePill");
const httpsWarning = document.getElementById("httpsWarning");

const placeholder = document.getElementById("placeholder");
const placeholderTitle = document.getElementById("placeholderTitle");
const placeholderText = document.getElementById("placeholderText");
const startBtn = document.getElementById("startBtn");
const loader = document.getElementById("loader");
const loaderText = document.getElementById("loaderText");
const toastEl = document.getElementById("toast");

const toggleCamBtn = document.getElementById("toggleCamBtn");
const flipCamBtn = document.getElementById("flipCamBtn");
const mirrorBtn = document.getElementById("mirrorBtn");
const snapshotBtn = document.getElementById("snapshotBtn");
const resetBtn = document.getElementById("resetBtn");
const calibrateBtn = document.getElementById("calibrateBtn");
const fullscreenBtn = document.getElementById("fullscreenBtn");
const stageCard = document.getElementById("stageCard");

const poseCard = document.getElementById("poseCard");
const handCard = document.getElementById("handCard");
const motionCard = document.getElementById("motionCard");

const poseStatusBadge = document.getElementById("poseStatusBadge");
const poseActionText = document.getElementById("poseActionText");
const squatCountEl = document.getElementById("squatCount");
const tiltAngleEl = document.getElementById("tiltAngle");

const fingerBadge = document.getElementById("fingerBadge");
const handsListEl = document.getElementById("handsList");
const swipePillEl = document.getElementById("swipePill");

const motionPctBadge = document.getElementById("motionPctBadge");
const motionDirectionText = document.getElementById("motionDirectionText");
const motionBar = document.getElementById("motionBar");
const sensitivityRange = document.getElementById("sensitivityRange");
const sensitivityVal = document.getElementById("sensitivityVal");

const eventLogEl = document.getElementById("eventLog");
const clearLogBtn = document.getElementById("clearLogBtn");
const tabButtons = Array.from(document.querySelectorAll(".tab"));

// Uygulama Durumu
let mode = "all";
let mirror = true;
let facingMode = "user";
let running = false;
let stream = null;
let rafId = null;

let poseLandmarker = null;
let gestureRecognizer = null;
let modelsReady = false;
let activeDelegate = "GPU";

let lastVideoTime = -1;
let lastTimestampMs = 0;
let prevFramePerf = performance.now();
let fpsSmooth = 0;
let toastTimer = null;

// Vücut hareket geçmişi
const poseState = {
  rightWristX: [],
  leftWristX: [],
  torsoHist: [],
  inSquat: false,
  squatCount: 0,
  sticky: new Map(),
};

// El hareket izi ve kaydırma geçmişi
const handState = {
  trails: { "Sağ El": [], "Sol El": [] },
  lastSwipeTs: { "Sağ El": 0, "Sol El": 0 },
  stickySwipes: new Map(),
};

// Genel hareket algılama (küçültülmüş arka plan farkı)
const MOTION_W = 160;
const MOTION_H = 90;
const motionCanvas = document.createElement("canvas");
motionCanvas.width = MOTION_W;
motionCanvas.height = MOTION_H;
const motionCtx = motionCanvas.getContext("2d", { willReadFrequently: true });

const motionState = {
  sensitivity: 5,
  bgGray: null,
  warmup: 15,
  prevCentroid: null,
  smoothedIntensity: 0,
};

// Olay günlüğü
const eventLog = [];
let lastLoggedEvent = "";

// HTTP (SSL yok) kontrolü
function checkSecureContext() {
  const isLocal =
    location.hostname === "localhost" ||
    location.hostname === "127.0.0.1" ||
    location.hostname === "::1";
  if (!window.isSecureContext && !isLocal) {
    httpsWarning.classList.remove("hidden");
  }
}

function showToast(msg, durationMs = 2000) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), durationMs);
}

function pushEvent(label) {
  if (!label || label === "Duruş Sabit" || label === "Sabit" || label === "Kalibre ediliyor...") {
    return;
  }
  if (label === lastLoggedEvent) return;
  lastLoggedEvent = label;

  const now = new Date();
  const timeStr = now.toTimeString().slice(0, 8);
  eventLog.unshift({ time: timeStr, label });
  if (eventLog.length > 8) eventLog.pop();
  renderEventLog();
}

function renderEventLog() {
  if (eventLog.length === 0) {
    eventLogEl.innerHTML = `<li class="muted">Henüz hareket kaydedilmedi</li>`;
    return;
  }
  eventLogEl.innerHTML = eventLog
    .map(
      (item) =>
        `<li><span class="time">${item.time}</span><span>${escapeHtml(item.label)}</span></li>`
    )
    .join("");
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[ch]);
}

function setMode(nextMode) {
  if (!MODE_ORDER.includes(nextMode)) return;
  mode = nextMode;
  tabButtons.forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  poseCard.classList.toggle("dimmed", mode !== "all" && mode !== "pose");
  handCard.classList.toggle("dimmed", mode !== "all" && mode !== "hand");
  motionCard.classList.toggle("dimmed", mode !== "all" && mode !== "motion");

  if (running) showToast(`Mod: ${MODE_TITLES[mode]}`);
}

function resetMotionBackground() {
  motionState.bgGray = null;
  motionState.warmup = 15;
  motionState.prevCentroid = null;
  motionState.smoothedIntensity = 0;
}

function resetAllCounters() {
  poseState.squatCount = 0;
  poseState.inSquat = false;
  poseState.rightWristX = [];
  poseState.leftWristX = [];
  poseState.torsoHist = [];
  poseState.sticky.clear();

  handState.trails["Sağ El"] = [];
  handState.trails["Sol El"] = [];
  handState.stickySwipes.clear();

  eventLog.length = 0;
  lastLoggedEvent = "";
  squatCountEl.textContent = "0";
  renderEventLog();
  showToast("Sayaçlar ve geçmiş sıfırlandı");
}

// MediaPipe modellerini yükle (GPU -> CPU otomatik yedekli)
async function loadModels() {
  if (modelsReady) return;
  loader.classList.remove("hidden");
  startBtn.disabled = true;
  loaderText.textContent = "MediaPipe WASM motoru yükleniyor...";

  const vision = await FilesetResolver.forVisionTasks(WASM_URL);

  const createPair = async (delegate) => {
    loaderText.textContent = `Vücut ve El modelleri yükleniyor (${delegate})...`;
    const [pose, gesture] = await Promise.all([
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.55,
        minPosePresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      }),
      GestureRecognizer.createFromOptions(vision, {
        baseOptions: { modelAssetPath: GESTURE_MODEL_URL, delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      }),
    ]);
    return { pose, gesture };
  };

  try {
    const pair = await createPair("GPU");
    poseLandmarker = pair.pose;
    gestureRecognizer = pair.gesture;
    activeDelegate = "GPU";
  } catch (gpuErr) {
    console.warn("GPU delegate başlatılamadı, CPU moduna geçiliyor:", gpuErr);
    const pair = await createPair("CPU");
    poseLandmarker = pair.pose;
    gestureRecognizer = pair.gesture;
    activeDelegate = "CPU";
  }

  modelsReady = true;
  delegatePill.textContent = `Motor: ${activeDelegate}`;
  loader.classList.add("hidden");
  startBtn.disabled = false;
}

async function startCamera() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        "Tarayıcınız kamera erişimini desteklemiyor veya sayfa HTTPS üzerinden açılmamış."
      );
    }

    await loadModels();

    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode,
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    videoEl.srcObject = stream;
    await videoEl.play();

    canvasEl.width = videoEl.videoWidth || 1280;
    canvasEl.height = videoEl.videoHeight || 720;

    running = true;
    lastVideoTime = -1;
    resetMotionBackground();

    placeholder.classList.add("hidden");
    statusDot.classList.add("live");
    toggleCamBtn.textContent = "Durdur";
    toggleCamBtn.classList.remove("btn-primary");
    toggleCamBtn.classList.add("btn-danger");

    prevFramePerf = performance.now();
    loop();
  } catch (err) {
    console.error(err);
    loader.classList.add("hidden");
    startBtn.disabled = false;
    placeholderTitle.textContent = "Kamera Başlatılamadı";
    placeholderText.textContent =
      err.name === "NotAllowedError"
        ? "Kamera izni reddedildi. Tarayıcı adres çubuğundan kamera izni verip tekrar deneyin."
        : err.message || "Kameraya erişilemedi.";
  }
}

function stopCamera() {
  running = false;
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  videoEl.srcObject = null;
  statusDot.classList.remove("live");
  fpsPill.textContent = "FPS: --";
  placeholderTitle.textContent = "Kamera Durduruldu";
  placeholderText.textContent = "Devam etmek için Kamerayı Başlat butonuna tıklayın.";
  placeholder.classList.remove("hidden");
  toggleCamBtn.textContent = "Başlat";
  toggleCamBtn.classList.add("btn-primary");
  toggleCamBtn.classList.remove("btn-danger");
}

function loop() {
  if (!running) return;

  const nowPerf = performance.now();
  if (videoEl.readyState >= 2 && videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;

    if (canvasEl.width !== videoEl.videoWidth || canvasEl.height !== videoEl.videoHeight) {
      canvasEl.width = videoEl.videoWidth;
      canvasEl.height = videoEl.videoHeight;
    }

    const dt = Math.max(1, nowPerf - prevFramePerf);
    prevFramePerf = nowPerf;
    const instFps = 1000 / dt;
    fpsSmooth = fpsSmooth === 0 ? instFps : fpsSmooth * 0.85 + instFps * 0.15;
    fpsPill.textContent = `FPS: ${fpsSmooth.toFixed(1)}`;

    const tsMs = Math.max(Math.round(nowPerf), lastTimestampMs + 1);
    lastTimestampMs = tsMs;
    const nowSec = tsMs / 1000;

    // 1) Videoyu canvas'a çiz (ayna moduna göre)
    const w = canvasEl.width;
    const h = canvasEl.height;
    ctx.save();
    if (mirror) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(videoEl, 0, 0, w, h);
    ctx.restore();

    // 2) Seçili modlara göre algılama ve çizim
    if (mode === "all" || mode === "pose") {
      processPose(tsMs, nowSec, w, h);
    }

    if (mode === "all" || mode === "hand") {
      processHands(tsMs, nowSec, w, h);
    }

    if (mode === "all" || mode === "motion") {
      processMotion(w, h, mode === "motion");
    }
  }

  rafId = requestAnimationFrame(loop);
}

// ---------- 1. VÜCUT POZU ----------
function angleDeg(a, b, c) {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const mag1 = Math.hypot(bax, bay);
  const mag2 = Math.hypot(bcx, bcy);
  if (mag1 < 1e-6 || mag2 < 1e-6) return 180;
  const cosVal = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (mag1 * mag2)));
  return (Math.acos(cosVal) * 180) / Math.PI;
}

function detectWave(history, nowSec, minAmp) {
  const recent = history.filter((p) => nowSec - p.t <= 1.0).map((p) => p.x);
  if (recent.length < 8) return false;
  const span = Math.max(...recent) - Math.min(...recent);
  if (span < Math.max(0.045, minAmp)) return false;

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

function processPose(tsMs, nowSec, w, h) {
  const result = poseLandmarker.detectForVideo(videoEl, tsMs);
  if (!result.landmarks || result.landmarks.length === 0) {
    poseStatusBadge.textContent = "Bekleniyor";
    poseStatusBadge.classList.remove("active");
    poseActionText.textContent = "Kişi bekleniyor...";
    return;
  }

  // Video mirror'sız girdiğinden, ekrana çizerken x'i mirror'a göre dönüştürürüz
  const lms = result.landmarks[0];
  drawPoseSkeleton(lms, w, h);

  // BlazePose anatomik tarafı: video ham (aynasız) olduğu için:
  // 12/14/16 kullanıcının gerçek SAĞ koludur, 11/13/15 gerçek SOL koludur.
  const uRightSh = lms[12], uRightEl = lms[14], uRightWr = lms[16];
  const uLeftSh = lms[11], uLeftEl = lms[13], uLeftWr = lms[15];
  const nose = lms[0];

  const shoulderW = Math.max(0.05, Math.hypot(uRightSh.x - uLeftSh.x, uRightSh.y - uLeftSh.y));
  const actions = [];

  const rightVis = (uRightWr.visibility ?? 1) > 0.45 && (uRightSh.visibility ?? 1) > 0.45;
  const leftVis = (uLeftWr.visibility ?? 1) > 0.45 && (uLeftSh.visibility ?? 1) > 0.45;

  const rightUp = rightVis && uRightWr.y < uRightSh.y - 0.12 * shoulderW;
  const leftUp = leftVis && uLeftWr.y < uLeftSh.y - 0.12 * shoulderW;

  let isTPose = false;
  if (rightVis && leftVis) {
    const wristsSpan = Math.abs(uRightWr.x - uLeftWr.x);
    const rLvl = Math.abs(uRightWr.y - uRightSh.y) < 0.45 * shoulderW;
    const lLvl = Math.abs(uLeftWr.y - uLeftSh.y) < 0.45 * shoulderW;
    const elLvl =
      Math.abs(uRightEl.y - uRightSh.y) < 0.4 * shoulderW &&
      Math.abs(uLeftEl.y - uLeftSh.y) < 0.4 * shoulderW;
    if (wristsSpan > 2.35 * shoulderW && rLvl && lLvl && elLvl) {
      isTPose = true;
    }
  }

  if (isTPose) actions.push("T-Pozu (Kollar Açık)");
  else if (rightUp && leftUp) actions.push("İki Kol Yukarı");
  else if (rightUp) actions.push("Sağ Kol Yukarı");
  else if (leftUp) actions.push("Sol Kol Yukarı");

  // El sallama
  if (rightVis && uRightWr.y < uRightEl.y + 0.08) {
    poseState.rightWristX.push({ t: nowSec, x: uRightWr.x });
    if (poseState.rightWristX.length > 24) poseState.rightWristX.shift();
    if (detectWave(poseState.rightWristX, nowSec, 0.18 * shoulderW)) {
      poseState.sticky.set("Sağ Elle El Sallama", nowSec + 0.9);
    }
  } else {
    poseState.rightWristX.length = 0;
  }

  if (leftVis && uLeftWr.y < uLeftEl.y + 0.08) {
    poseState.leftWristX.push({ t: nowSec, x: uLeftWr.x });
    if (poseState.leftWristX.length > 24) poseState.leftWristX.shift();
    if (detectWave(poseState.leftWristX, nowSec, 0.18 * shoulderW)) {
      poseState.sticky.set("Sol Elle El Sallama", nowSec + 0.9);
    }
  } else {
    poseState.leftWristX.length = 0;
  }

  // Omuz eğimi (ham videoda sağ omuz solda, sol omuz sağdadır)
  const tiltDeg =
    (Math.atan2(uLeftSh.y - uRightSh.y, Math.max(1e-4, uLeftSh.x - uRightSh.x)) * 180) / Math.PI;
  if (tiltDeg > 16) actions.push("Sola Eğilme");
  else if (tiltDeg < -16) actions.push("Sağa Eğilme");

  // Squat sayacı
  const kneeAngles = [];
  for (const [hI, kI, aI] of [[23, 25, 27], [24, 26, 28]]) {
    const hip = lms[hI], knee = lms[kI], ankle = lms[aI];
    if (Math.min(hip.visibility ?? 0, knee.visibility ?? 0, ankle.visibility ?? 0) > 0.55) {
      kneeAngles.push(angleDeg(hip, knee, ankle));
    }
  }
  if (kneeAngles.length > 0) {
    const avgKnee = kneeAngles.reduce((a, b) => a + b, 0) / kneeAngles.length;
    if (avgKnee < 118) {
      poseState.inSquat = true;
    } else if (avgKnee > 155 && poseState.inSquat) {
      poseState.inSquat = false;
      poseState.squatCount += 1;
    }
    if (poseState.inSquat) actions.push("Çömelme / Squat");
  }

  // Gövde hızı (zıplama / yanal hareket)
  const torsoX = 0.5 * (uLeftSh.x + uRightSh.x);
  const torsoY = 0.5 * (uLeftSh.y + uRightSh.y);
  poseState.torsoHist.push({ t: nowSec, x: torsoX, y: torsoY });
  if (poseState.torsoHist.length > 14) poseState.torsoHist.shift();

  if (poseState.torsoHist.length >= 5) {
    const ref = poseState.torsoHist[poseState.torsoHist.length - 5];
    const dt = Math.max(0.05, nowSec - ref.t);
    const vx = (torsoX - ref.x) / dt;
    const vy = (torsoY - ref.y) / dt;
    if (vy < -0.65 && (nose.visibility ?? 1) > 0.5) {
      poseState.sticky.set("Zıplama / Yukarı Hareket", nowSec + 0.7);
    } else if (vx > 0.55) {
      poseState.sticky.set("Sola Hareket", nowSec + 0.5);
    } else if (vx < -0.55) {
      poseState.sticky.set("Sağa Hareket", nowSec + 0.5);
    }
  }

  for (const [ev, exp] of poseState.sticky.entries()) {
    if (exp < nowSec) poseState.sticky.delete(ev);
    else if (!actions.includes(ev)) actions.push(ev);
  }

  if (actions.length === 0) actions.push("Duruş Sabit");

  poseStatusBadge.textContent = "Aktif";
  poseStatusBadge.classList.add("active");
  poseActionText.textContent = actions.slice(0, 3).join(" • ");
  squatCountEl.textContent = String(poseState.squatCount);
  tiltAngleEl.textContent = `${tiltDeg >= 0 ? "+" : ""}${Math.round(tiltDeg)}°`;

  if (actions[0] !== "Duruş Sabit") {
    pushEvent(`Vücut: ${actions[0]}`);
  }
}

function toScreenX(normX, w) {
  return (mirror ? 1 - normX : normX) * w;
}

function drawPoseSkeleton(lms, w, h) {
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#00e0b8";
  for (const [a, b] of POSE_CONNECTIONS) {
    const lmA = lms[a];
    const lmB = lms[b];
    if ((lmA.visibility ?? 1) < 0.45 || (lmB.visibility ?? 1) < 0.45) continue;
    ctx.beginPath();
    ctx.moveTo(toScreenX(lmA.x, w), lmA.y * h);
    ctx.lineTo(toScreenX(lmB.x, w), lmB.y * h);
    ctx.stroke();
  }

  const keyJoints = new Set([0, 11, 12, 15, 16]);
  for (let i = 0; i < lms.length; i++) {
    const lm = lms[i];
    if ((lm.visibility ?? 1) < 0.45) continue;
    const x = toScreenX(lm.x, w);
    const y = lm.y * h;
    const r = keyJoints.has(i) ? 5.5 : 3.5;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = i === 15 || i === 16 ? "#ffcf40" : "#ffffff";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#101824";
    ctx.stroke();
  }
}

// ---------- 2. EL & PARMAK JESTLERİ ----------
function dist2d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function countFingers(lms) {
  const wrist = lms[0];
  const pinkyMcp = lms[17];
  const thumbOpen = dist2d(lms[4], pinkyMcp) > dist2d(lms[3], pinkyMcp) * 1.12;
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  const others = pairs.map(([tip, pip]) => dist2d(lms[tip], wrist) > dist2d(lms[pip], wrist) * 1.12);
  const flags = [thumbOpen, ...others];
  return { count: flags.filter(Boolean).length, flags };
}

function detectSwipe(sideTr, trail, nowSec) {
  if (trail.length < 6 || nowSec - handState.lastSwipeTs[sideTr] < 0.65) return null;
  const ref = trail[trail.length - 6];
  const cur = trail[trail.length - 1];
  const dt = nowSec - ref.t;
  if (dt <= 0.04 || dt > 0.45) return null;

  const dx = cur.sx - ref.sx; // Ekran koordinatında (0..1)
  const dy = cur.sy - ref.sy;

  if (Math.abs(dx) > 0.22 && Math.abs(dx) > Math.abs(dy) * 1.6) {
    handState.lastSwipeTs[sideTr] = nowSec;
    return `${sideTr}: ${dx > 0 ? "Sağa Kaydır" : "Sola Kaydır"}`;
  }
  if (Math.abs(dy) > 0.22 && Math.abs(dy) > Math.abs(dx) * 1.6) {
    handState.lastSwipeTs[sideTr] = nowSec;
    return `${sideTr}: ${dy > 0 ? "Aşağı Kaydır" : "Yukarı Kaydır"}`;
  }
  return null;
}

function processHands(tsMs, nowSec, w, h) {
  const result = gestureRecognizer.recognizeForVideo(videoEl, tsMs);

  for (const [ev, exp] of handState.stickySwipes.entries()) {
    if (exp < nowSec) handState.stickySwipes.delete(ev);
  }

  if (!result.landmarks || result.landmarks.length === 0) {
    fingerBadge.textContent = "0 Parmak";
    fingerBadge.classList.remove("active");
    handsListEl.innerHTML = `<div class="muted">El görünmüyor</div>`;
    updateSwipePill();
    return;
  }

  let totalFingers = 0;
  const seenSides = new Set();
  const rows = [];

  for (let i = 0; i < result.landmarks.length; i++) {
    const lms = result.landmarks[i];
    const rawSide = result.handednesses?.[i]?.[0]?.categoryName || "Right";
    // Ham (aynasız) video verildiğinde MediaPipe selfie varsayar, bu yüzden "Right" gerçek Sol El'dir.
    const sideTr = rawSide === "Right" ? "Sol El" : "Sağ El";
    seenSides.add(sideTr);

    let gestureTr = "Serbest El";
    let conf = 0;
    const topG = result.gestures?.[i]?.[0];
    if (topG && GESTURE_LABELS_TR[topG.categoryName] && topG.score >= 0.45) {
      gestureTr = GESTURE_LABELS_TR[topG.categoryName];
      conf = topG.score;
    }

    const { count, flags } = countFingers(lms);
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

    // Bilek izi (ekran norm koordinatlarında)
    const sx = mirror ? 1 - lms[0].x : lms[0].x;
    const sy = lms[0].y;
    const trail = handState.trails[sideTr];
    trail.push({ t: nowSec, sx, sy });
    if (trail.length > 15) trail.shift();

    const swipe = detectSwipe(sideTr, trail, nowSec);
    if (swipe) {
      handState.stickySwipes.set(swipe, nowSec + 0.9);
      pushEvent(swipe);
    } else if (!gestureTr.endsWith("Parmak") && i === 0) {
      pushEvent(`${sideTr}: ${gestureTr}`);
    }

    drawHandSkeleton(lms, sideTr, trail, pinching, w, h);

    const confText = conf > 0 ? ` (${Math.round(conf * 100)}%)` : "";
    rows.push(
      `<div class="hand-row ${sideTr === "Sol El" ? "left" : ""}">
        <strong>${sideTr}</strong>
        <span>${escapeHtml(gestureTr)}${confText}</span>
      </div>`
    );
  }

  for (const s of Object.keys(handState.trails)) {
    if (!seenSides.has(s)) handState.trails[s].length = 0;
  }

  fingerBadge.textContent = `${totalFingers} Parmak`;
  fingerBadge.classList.add("active");
  handsListEl.innerHTML = rows.join("");
  updateSwipePill();
}

function updateSwipePill() {
  const swipes = Array.from(handState.stickySwipes.keys());
  if (swipes.length > 0) {
    swipePillEl.textContent = `Kaydırma: ${swipes.join(" • ")}`;
    swipePillEl.classList.remove("hidden");
  } else {
    swipePillEl.classList.add("hidden");
  }
}

function drawHandSkeleton(lms, sideTr, trail, pinching, w, h) {
  const color = sideTr === "Sağ El" ? "#ffb02e" : "#d07cff";

  // Bilek izi
  if (trail.length >= 2) {
    for (let i = 1; i < trail.length; i++) {
      ctx.beginPath();
      ctx.moveTo(trail[i - 1].sx * w, trail[i - 1].sy * h);
      ctx.lineTo(trail[i].sx * w, trail[i].sy * h);
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, (4.5 * i) / trail.length);
      ctx.stroke();
    }
  }

  // Bağlantılar
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(toScreenX(lms[a].x, w), lms[a].y * h);
    ctx.lineTo(toScreenX(lms[b].x, w), lms[b].y * h);
    ctx.stroke();
  }

  // Eklemler
  const tips = new Set([4, 8, 12, 16, 20]);
  for (let i = 0; i < lms.length; i++) {
    const x = toScreenX(lms[i].x, w);
    const y = lms[i].y * h;
    ctx.beginPath();
    ctx.arc(x, y, tips.has(i) ? 5 : 3, 0, Math.PI * 2);
    ctx.fillStyle = tips.has(i) ? "#00ffb0" : "#f5f8ff";
    ctx.fill();
  }

  // Çimdik halkası
  if (pinching) {
    const mx = ((toScreenX(lms[4].x, w) + toScreenX(lms[8].x, w)) * 0.5);
    const my = ((lms[4].y + lms[8].y) * 0.5) * h;
    ctx.beginPath();
    ctx.arc(mx, my, 15, 0, Math.PI * 2);
    ctx.strokeStyle = "#00ffe0";
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }
}

// ---------- 3. GENEL HAREKET (ARkA PLAN FARKI) ----------
function processMotion(w, h, drawBoxes) {
  motionCtx.save();
  if (mirror) {
    motionCtx.translate(MOTION_W, 0);
    motionCtx.scale(-1, 1);
  }
  motionCtx.drawImage(videoEl, 0, 0, MOTION_W, MOTION_H);
  motionCtx.restore();

  const imgData = motionCtx.getImageData(0, 0, MOTION_W, MOTION_H).data;
  const n = MOTION_W * MOTION_H;

  if (!motionState.bgGray) {
    motionState.bgGray = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      motionState.bgGray[i] = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
    }
  }

  if (motionState.warmup > 0) {
    motionState.warmup--;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const gray = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
      motionState.bgGray[i] = motionState.bgGray[i] * 0.8 + gray * 0.2;
    }
    motionDirectionText.textContent = "Kalibre ediliyor...";
    motionPctBadge.textContent = "%0";
    motionBar.style.width = "0%";
    return;
  }

  const diffThreshold = 46 - motionState.sensitivity * 3.2; // 1 -> ~43, 10 -> ~14
  const minActivePixels = Math.max(18, Math.round(n * (0.012 - motionState.sensitivity * 0.001)));

  let activeCount = 0;
  let sumX = 0;
  let sumY = 0;
  let minX = MOTION_W, minY = MOTION_H, maxX = 0, maxY = 0;

  for (let y = 0; y < MOTION_H; y++) {
    for (let x = 0; x < MOTION_W; x++) {
      const i = y * MOTION_W + x;
      const p = i * 4;
      const gray = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
      const diff = Math.abs(gray - motionState.bgGray[i]);

      if (diff > diffThreshold) {
        activeCount++;
        sumX += x;
        sumY += y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }

      // Yavaş arka plan uyumu (ışık değişimlerine dayanıklı)
      motionState.bgGray[i] = motionState.bgGray[i] * 0.965 + gray * 0.035;
    }
  }

  const rawPct = Math.min(100, (activeCount / n) * 260);
  motionState.smoothedIntensity = motionState.smoothedIntensity * 0.65 + rawPct * 0.35;
  const pct = Math.round(motionState.smoothedIntensity);
  const detected = activeCount >= minActivePixels;

  let direction = "Sabit";
  if (detected) {
    const cx = (sumX / activeCount) * (w / MOTION_W);
    const cy = (sumY / activeCount) * (h / MOTION_H);

    if (motionState.prevCentroid) {
      const dx = cx - motionState.prevCentroid.x;
      const dy = cy - motionState.prevCentroid.y;
      if (Math.hypot(dx, dy) > Math.max(w, h) * 0.015) {
        if (Math.abs(dx) > Math.abs(dy)) {
          direction = dx > 0 ? "Sağa Hareket" : "Sola Hareket";
        } else {
          direction = dy > 0 ? "Aşağı Hareket" : "Yukarı Hareket";
        }
      } else {
        direction = "Yerinde Hareket";
      }
    } else {
      direction = "Hareket Algılandı";
    }

    if (drawBoxes) {
      const bx = minX * (w / MOTION_W);
      const by = minY * (h / MOTION_H);
      const bw = Math.max(24, (maxX - minX) * (w / MOTION_W));
      const bh = Math.max(24, (maxY - minY) * (h / MOTION_H));
      drawMotionOverlay(bx, by, bw, bh, cx, cy, motionState.prevCentroid);
      pushEvent(`Hareket: ${direction}`);
    }
    motionState.prevCentroid = { x: cx, y: cy };
  } else {
    motionState.prevCentroid = null;
  }

  motionPctBadge.textContent = `%${pct}`;
  motionPctBadge.classList.toggle("active", detected);
  motionDirectionText.textContent = direction;
  motionBar.style.width = `${pct}%`;
  motionBar.style.backgroundColor =
    pct >= 70 ? "#ff5d5d" : pct >= 35 ? "#ffb02e" : "#00d2b4";
}

function drawMotionOverlay(x, y, bw, bh, cx, cy, prev) {
  ctx.strokeStyle = "rgba(0, 210, 255, 0.45)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x, y, bw, bh);

  // Köşe çizgileri
  const c = Math.max(14, Math.min(28, bw / 4, bh / 4));
  ctx.strokeStyle = "#00e1ff";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
  ctx.moveTo(x + bw - c, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + c);
  ctx.moveTo(x, y + bh - c); ctx.lineTo(x, y + bh); ctx.lineTo(x + c, y + bh);
  ctx.moveTo(x + bw - c, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - c);
  ctx.stroke();

  // Ağırlık merkezi
  ctx.beginPath();
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.fillStyle = "#ff5d5d";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy, 13, 0, Math.PI * 2);
  ctx.strokeStyle = "#00e1ff";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Yön oku
  if (prev) {
    const dx = cx - prev.x;
    const dy = cy - prev.y;
    if (Math.hypot(dx, dy) > 8) {
      const ex = cx + dx * 2.2;
      const ey = cy + dy * 2.2;
      const ang = Math.atan2(ey - cy, ex - cx);
      ctx.strokeStyle = "#00ffb4";
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.lineTo(ex - 12 * Math.cos(ang - 0.5), ey - 12 * Math.sin(ang - 0.5));
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 12 * Math.cos(ang + 0.5), ey - 12 * Math.sin(ang + 0.5));
      ctx.stroke();
    }
  }
}

function downloadSnapshot() {
  if (!running) {
    showToast("Önce kamerayı başlatın");
    return;
  }
  const link = document.createElement("a");
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  link.download = `hareket-${stamp}.png`;
  link.href = canvasEl.toDataURL("image/png");
  link.click();
  showToast("Ekran görüntüsü indirildi");
}

// ---------- OLAY DİNLEYİCİLERİ ----------
startBtn.addEventListener("click", startCamera);
toggleCamBtn.addEventListener("click", () => (running ? stopCamera() : startCamera()));

flipCamBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  mirror = facingMode === "user";
  mirrorBtn.textContent = `Ayna: ${mirror ? "Açık" : "Kapalı"}`;
  mirrorBtn.classList.toggle("active-toggle", mirror);
  if (running) {
    await startCamera();
    showToast(facingMode === "user" ? "Ön kamera aktif" : "Arka kamera aktif");
  }
});

mirrorBtn.addEventListener("click", () => {
  mirror = !mirror;
  mirrorBtn.textContent = `Ayna: ${mirror ? "Açık" : "Kapalı"}`;
  mirrorBtn.classList.toggle("active-toggle", mirror);
  resetMotionBackground();
  showToast(`Ayna modu: ${mirror ? "Açık" : "Kapalı"}`);
});

snapshotBtn.addEventListener("click", downloadSnapshot);
resetBtn.addEventListener("click", resetAllCounters);
clearLogBtn.addEventListener("click", () => {
  eventLog.length = 0;
  lastLoggedEvent = "";
  renderEventLog();
});

calibrateBtn.addEventListener("click", () => {
  resetMotionBackground();
  showToast("Arka plan yeniden kalibre ediliyor...");
});

fullscreenBtn.addEventListener("click", () => {
  if (!document.fullscreenElement) {
    stageCard.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
});

sensitivityRange.addEventListener("input", () => {
  motionState.sensitivity = Number(sensitivityRange.value);
  sensitivityVal.textContent = String(motionState.sensitivity);
});

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "1") setMode("all");
  else if (e.key === "2") setMode("pose");
  else if (e.key === "3") setMode("hand");
  else if (e.key === "4") setMode("motion");
  else if (e.key === "Tab") {
    e.preventDefault();
    setMode(MODE_ORDER[(MODE_ORDER.indexOf(mode) + 1) % MODE_ORDER.length]);
  } else if (e.key === "m" || e.key === "M") mirrorBtn.click();
  else if (e.key === "s" || e.key === "S") downloadSnapshot();
  else if (e.key === "c" || e.key === "C") resetAllCounters();
  else if (e.key === "r" || e.key === "R") calibrateBtn.click();
});

checkSecureContext();
setMode("all");
