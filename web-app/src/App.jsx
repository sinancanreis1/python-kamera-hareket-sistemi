import React, { useCallback, useEffect, useRef, useState } from "react";
import Lenis from "lenis";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  Bell,
  BellOff,
  Camera,
  Crosshair,
  Dumbbell,
  Eye,
  EyeOff,
  Flame,
  FlipHorizontal2,
  Hand,
  Maximize2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Square,
  Sun,
  Timer,
  Trash2,
  Video,
  Volume2,
  VolumeX,
  ZoomIn,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { ThreeBackdrop } from "@/components/ThreeBackdrop";
import { ThreeSkeletonAvatar } from "@/components/ThreeSkeletonAvatar";
import { EXERCISES, MODE_ORDER, MODE_TITLES, VisionEngine } from "@/lib/visionEngine";
import { SMOOTHING_PRESETS } from "@/lib/smoothing";
import { ensureAudioCtx, playShutterSound, playTone, speakTr } from "@/lib/audio";
import { cn } from "@/lib/utils";

const TAB_META = [
  { id: "all", label: "1: Hepsi" },
  { id: "pose", label: "2: Vücut" },
  { id: "hand", label: "3: El Jestleri" },
  { id: "motion", label: "4: Genel Hareket" },
  { id: "sport", label: "5: Spor" },
];

function formatDuration(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

export default function App() {
  // Lenis 1.3.27 akıcı sayfa kaydırma
  useEffect(() => {
    const lenis = new Lenis({
      duration: 1.15,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });
    let rafId = 0;
    const raf = (time) => {
      lenis.raf(time);
      rafId = requestAnimationFrame(raf);
    };
    rafId = requestAnimationFrame(raf);
    return () => {
      cancelAnimationFrame(rafId);
      lenis.destroy();
    };
  }, []);

  // Refs
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const stageCardRef = useRef(null);
  const engineRef = useRef(null);
  const streamRef = useRef(null);
  const rafRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);
  const recIntervalRef = useRef(null);

  // 3B bileşenler için yüksek frekanslı referanslar (React re-render maliyeti sıfır)
  const poseWorldRef = useRef(null);
  const motionIntensityRef = useRef(0);
  const mirrorRef = useRef(true);
  const runningRef = useRef(false);
  const optsRef = useRef({});
  const roiDragStartRef = useRef(null);

  // Uygulama Ayarları State
  const [mode, setMode] = useState("all");
  const [smoothing, setSmoothing] = useState("balanced");
  const [mirror, setMirror] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [gestureControl, setGestureControl] = useState(true);
  const [alarm, setAlarm] = useState(false);
  const [voice, setVoice] = useState(false);
  const [sensitivity, setSensitivity] = useState(5);
  const [zoom, setZoom] = useState(1.0);
  const [brightness, setBrightness] = useState(100);
  const [resolution, setResolution] = useState("1280x720");
  const [cameras, setCameras] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState("");
  const [facingMode, setFacingMode] = useState("user");

  // Çalışma Durumu State
  const [running, setRunning] = useState(false);
  const [loadingText, setLoadingText] = useState("");
  const [errorMsg, setErrorMsg] = useState("");
  const [engineInfo, setEngineInfo] = useState("Hazır");
  const [fps, setFps] = useState("--");
  const [toast, setToast] = useState(null);
  const [flashActive, setFlashActive] = useState(false);
  const [countdown, setCountdown] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recDuration, setRecDuration] = useState("00:00");

  // Spor Modu State
  const [sportExercise, setSportExercise] = useState("biceps");
  const [sportTarget, setSportTarget] = useState(12);
  const [sportHud, setSportHud] = useState({
    exercise: "biceps",
    label: EXERCISES.biceps.label,
    reps: 0,
    totalReps: 0,
    targetReps: 12,
    calories: 0,
    elapsedSec: 0,
    stage: "Bekleniyor",
    feedback: EXERCISES.biceps.hint,
    angle: null,
    phasePct: 0,
  });

  // ROI Güvenlik Alanı
  const [roiDrawingMode, setRoiDrawingMode] = useState(false);
  const [roiRect, setRoiRect] = useState(null);

  // Canlı Telemetri HUD State (60ms aralıklı güncellenir)
  const [poseHud, setPoseHud] = useState({
    detected: false,
    actions: ["Kişi bekleniyor..."],
    postureStatus: "Bekleniyor",
    activityPct: 0,
    tiltDeg: 0,
  });
  const [handsHud, setHandsHud] = useState({
    detected: false,
    hands: [],
    totalFingers: 0,
    swipes: [],
  });
  const [motionHud, setMotionHud] = useState({
    detected: false,
    intensity: 0,
    direction: "Sabit",
  });
  const [eventLog, setEventLog] = useState([]);

  const lastLoggedRef = useRef("");
  const toastTimerRef = useRef(null);
  const countdownBusyRef = useRef(false);

  // HTTPS kontrolü
  const isInsecureHttp =
    typeof window !== "undefined" &&
    !window.isSecureContext &&
    !["localhost", "127.0.0.1", "::1"].includes(window.location.hostname);

  // Her render'da optsRef güncelle (60fps döngü her zaman güncel ayarları görsün)
  mirrorRef.current = mirror;
  runningRef.current = running;
  optsRef.current = {
    mode,
    mirror,
    zoom,
    brightness,
    showSkeleton,
    gestureControl,
    sensitivity,
    alarm,
    voice,
    roiRect,
    sportExercise,
    sportTarget,
  };

  const showToast = useCallback((msg) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 2300);
  }, []);

  const pushEvent = useCallback((label) => {
    if (!label || label === "Duruş Sabit" || label === "Sabit" || label === "Kalibre ediliyor...") {
      return;
    }
    if (label === lastLoggedRef.current) return;
    lastLoggedRef.current = label;
    const time = new Date().toTimeString().slice(0, 8);
    setEventLog((prev) => [{ id: `${Date.now()}-${Math.random()}`, time, label }, ...prev].slice(0, 10));
  }, []);

  const ensureEngine = useCallback(() => {
    if (!engineRef.current) {
      engineRef.current = new VisionEngine();
    }
    return engineRef.current;
  }, []);

  // Yumuşatma ayarı değişince filtreyi güncelle
  useEffect(() => {
    engineRef.current?.setSmoothingPreset(smoothing);
  }, [smoothing]);

  const refreshCameraList = useCallback(async (activeId) => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const list = devices.filter((d) => d.kind === "videoinput");
    setCameras(list);
    if (activeId) setSelectedDeviceId(activeId);
    else if (list[0] && !selectedDeviceId) setSelectedDeviceId(list[0].deviceId);
  }, [selectedDeviceId]);

  // Fotoğraf & Geri Sayım (runningRef kullanarak stale-closure hatasını önler)
  const downloadSnapshot = useCallback(() => {
    if (!canvasRef.current || !runningRef.current) {
      showToast("Önce kamerayı başlatın");
      return;
    }
    setFlashActive(true);
    setTimeout(() => setFlashActive(false), 260);
    playShutterSound();
    const link = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    link.download = `hareket-${stamp}.png`;
    link.href = canvasRef.current.toDataURL("image/png");
    link.click();
    showToast("Fotoğraf indirildi");
    pushEvent("Fotoğraf Çekildi");
  }, [showToast, pushEvent]);

  const startTimedSnapshot = useCallback(
    (seconds = 3) => {
      if (!runningRef.current) {
        showToast("Önce kamerayı başlatın");
        return;
      }
      if (countdownBusyRef.current) return;
      countdownBusyRef.current = true;
      let rem = seconds;
      setCountdown(rem);
      playTone(540, 0.08, "sine", 0.12);

      const iv = setInterval(() => {
        rem -= 1;
        if (rem > 0) {
          setCountdown(rem);
          playTone(540, 0.08, "sine", 0.12);
        } else {
          clearInterval(iv);
          setCountdown(null);
          countdownBusyRef.current = false;
          downloadSnapshot();
        }
      }, 1000);
    },
    [showToast, downloadSnapshot]
  );

  // Video Kayıt
  const stopRecording = useCallback(() => {
    if (recIntervalRef.current) {
      clearInterval(recIntervalRef.current);
      recIntervalRef.current = null;
    }
    recordingStateRef.current = false;
    setIsRecording(false);
    setRecDuration("00:00");
    playTone(460, 0.12, "sine", 0.12);
    pushEvent("Video Kaydedildi");
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }, [pushEvent]);

  const startRecording = useCallback(() => {
    if (!runningRef.current || !canvasRef.current) {
      showToast("Önce kamerayı başlatın");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      showToast("Bu tarayıcı video kaydını desteklemiyor");
      return;
    }

    const canvasStream = canvasRef.current.captureStream(30);
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4",
    ];
    const mime = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";

    recordedChunksRef.current = [];
    const mr = mime
      ? new MediaRecorder(canvasStream, { mimeType: mime, videoBitsPerSecond: 3_500_000 })
      : new MediaRecorder(canvasStream);

    mr.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunksRef.current.push(e.data);
    };
    mr.onstop = () => {
      const ext = mime.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(recordedChunksRef.current, { type: mime || "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      a.href = url;
      a.download = `hareket-kayit-${stamp}.${ext}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      showToast("Video kaydı indirildi");
    };

    mediaRecorderRef.current = mr;
    mr.start(250);
    recordingStateRef.current = true;
    setIsRecording(true);
    const startTs = Date.now();
    playTone(720, 0.1, "sine", 0.12);
    pushEvent("Video Kaydı Başladı");

    recIntervalRef.current = setInterval(() => {
      const s = Math.floor((Date.now() - startTs) / 1000);
      setRecDuration(
        `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`
      );
    }, 500);
  }, [showToast, pushEvent]);

  const recordingStateRef = useRef(false);
  recordingStateRef.current = isRecording;

  const stopCamera = useCallback(() => {
    if (recordingStateRef.current) stopRecording();
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    poseWorldRef.current = null;
    motionIntensityRef.current = 0;
    runningRef.current = false;
    setRunning(false);
    setFps("--");
  }, [stopRecording]);

  const startCamera = useCallback(
    async (overrideDeviceId, overrideFacing, overrideRes) => {
      try {
        setErrorMsg("");
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            "Kamera erişimi desteklenmiyor veya sayfa HTTPS (SSL) üzerinden açılmamış."
          );
        }

        const engine = ensureEngine();
        if (!engine.ready) {
          setLoadingText("Yapay zeka modelleri yükleniyor...");
          const info = await engine.init((txt) => setLoadingText(txt));
          setEngineInfo(info);
          engine.setSmoothingPreset(smoothing);
          setLoadingText("");
        }

        if (rafRef.current) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((t) => t.stop());
        }

        const resStr = overrideRes ?? resolution;
        const [reqW, reqH] = resStr.split("x").map(Number);
        const devId = overrideDeviceId !== undefined ? overrideDeviceId : selectedDeviceId;
        const fMode = overrideFacing ?? facingMode;

        const constraints = {
          width: { ideal: reqW },
          height: { ideal: reqH },
        };
        if (devId) constraints.deviceId = { exact: devId };
        else constraints.facingMode = fMode;

        const stream = await navigator.mediaDevices.getUserMedia({
          video: constraints,
          audio: false,
        });
        streamRef.current = stream;

        const videoEl = videoRef.current;
        videoEl.srcObject = stream;
        await videoEl.play();

        const trackId = stream.getVideoTracks()[0]?.getSettings?.()?.deviceId;
        await refreshCameraList(trackId);

        const canvasEl = canvasRef.current;
        canvasEl.width = videoEl.videoWidth || reqW;
        canvasEl.height = videoEl.videoHeight || reqH;

        engine.resetMotionBackground();
        runningRef.current = true;
        setRunning(true);

        const ctx = canvasEl.getContext("2d");
        let lastVideoTime = -1;
        let prevPerf = performance.now();
        let fpsSmooth = 0;
        let lastUiSync = 0;

        const callbacks = {
          onEvent: (lbl) => pushEvent(lbl),
          onPhotoGesture: () => {
            showToast("OK jesti: 3 sn geri sayımlı fotoğraf!");
            startTimedSnapshot(3);
          },
          onRecordGesture: () => {
            if (recordingStateRef.current) {
              stopRecording();
            } else {
              startRecording();
              showToast("Açık el jesti: Video kaydı başladı!");
            }
          },
          onSportGoal: (exLabel, reps) => {
            showToast(`🎉 ${exLabel}: ${reps} tekrar hedefi tamamlandı!`);
          },
          onSwipeMode: (delta) => {
            setMode((prev) => {
              const next = MODE_ORDER[(MODE_ORDER.indexOf(prev) + delta + MODE_ORDER.length) % MODE_ORDER.length];
              showToast(`Mod: ${MODE_TITLES[next]}`);
              playTone(620, 0.06, "sine", 0.1);
              return next;
            });
          },
        };

        const renderLoop = () => {
          rafRef.current = requestAnimationFrame(renderLoop);
          const nowPerf = performance.now();
          if (videoEl.readyState < 2 || videoEl.currentTime === lastVideoTime) return;
          lastVideoTime = videoEl.currentTime;

          if (canvasEl.width !== videoEl.videoWidth || canvasEl.height !== videoEl.videoHeight) {
            canvasEl.width = videoEl.videoWidth;
            canvasEl.height = videoEl.videoHeight;
          }

          const dt = Math.max(1, nowPerf - prevPerf);
          prevPerf = nowPerf;
          const instFps = 1000 / dt;
          fpsSmooth = fpsSmooth === 0 ? instFps : fpsSmooth * 0.85 + instFps * 0.15;

          const telemetry = engine.processFrame(
            videoEl,
            ctx,
            canvasEl.width,
            canvasEl.height,
            nowPerf,
            optsRef.current,
            callbacks
          );

          poseWorldRef.current = telemetry.poseWorld;
          if (telemetry.motion) {
            motionIntensityRef.current = telemetry.motion.intensity;
          }

          // HUD React state'ini ~16Hz güncelle (akıcı UI + 60fps canvas)
          if (nowPerf - lastUiSync > 60) {
            lastUiSync = nowPerf;
            setFps(fpsSmooth.toFixed(1));
            if (telemetry.pose) setPoseHud(telemetry.pose);
            if (telemetry.hands) setHandsHud(telemetry.hands);
            if (telemetry.motion) setMotionHud(telemetry.motion);
            if (telemetry.sport) setSportHud(telemetry.sport);
          }
        };

        rafRef.current = requestAnimationFrame(renderLoop);
      } catch (err) {
        console.error(err);
        setLoadingText("");
        setErrorMsg(
          err.name === "NotAllowedError"
            ? "Kamera izni reddedildi. Tarayıcı adres çubuğundan izin verip tekrar deneyin."
            : err.message || "Kamera başlatılamadı."
        );
      }
    },
    [
      ensureEngine,
      smoothing,
      resolution,
      selectedDeviceId,
      facingMode,
      refreshCameraList,
      pushEvent,
      showToast,
      startTimedSnapshot,
      startRecording,
      stopRecording,
    ]
  );

  // Temizlik
  useEffect(() => () => stopCamera(), [stopCamera]);

  // Klavye kısayolları
  useEffect(() => {
    const onKey = (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "1") setMode("all");
      else if (e.key === "2") setMode("pose");
      else if (e.key === "3") setMode("hand");
      else if (e.key === "4") setMode("motion");
      else if (e.key === "5") setMode("sport");
      else if (e.key === "Tab") {
        e.preventDefault();
        setMode((prev) => MODE_ORDER[(MODE_ORDER.indexOf(prev) + 1) % MODE_ORDER.length]);
      } else if (e.key === "v" || e.key === "V") {
        if (recordingStateRef.current) stopRecording();
        else startRecording();
      } else if (e.key === "s" || e.key === "S") downloadSnapshot();
      else if (e.key === "t" || e.key === "T") startTimedSnapshot(3);
      else if (e.key === "m" || e.key === "M") {
        setMirror((v) => !v);
        engineRef.current?.resetMotionBackground();
      } else if (e.key === "c" || e.key === "C") {
        engineRef.current?.resetCounters();
        setEventLog([]);
        lastLoggedRef.current = "";
        showToast("Sayaçlar ve geçmiş sıfırlandı");
      } else if (e.key === "r" || e.key === "R") {
        engineRef.current?.resetMotionBackground();
        showToast("Arka plan kalibre ediliyor...");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [downloadSnapshot, startTimedSnapshot, startRecording, stopRecording, showToast]);

  // ROI çizim olayları
  const getNormPointer = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const onStagePointerDown = (e) => {
    if (!roiDrawingMode || !running) return;
    const pt = getNormPointer(e);
    roiDragStartRef.current = pt;
    setRoiRect({ x: pt.x, y: pt.y, w: 0.02, h: 0.02 });
  };

  const onStagePointerMove = (e) => {
    if (!roiDrawingMode || !roiDragStartRef.current) return;
    const cur = getNormPointer(e);
    const start = roiDragStartRef.current;
    setRoiRect({
      x: Math.min(start.x, cur.x),
      y: Math.min(start.y, cur.y),
      w: Math.max(0.05, Math.abs(cur.x - start.x)),
      h: Math.max(0.05, Math.abs(cur.y - start.y)),
    });
  };

  const onStagePointerUp = () => {
    if (!roiDrawingMode || !roiDragStartRef.current) return;
    roiDragStartRef.current = null;
    setRoiDrawingMode(false);
    engineRef.current?.resetMotionBackground();
    showToast("Güvenlik izleme alanı ayarlandı");
  };

  return (
    <div className="relative min-h-screen flex flex-col">
      {/* 3B Etkileşimli Arka Plan */}
      <ThreeBackdrop motionIntensityRef={motionIntensityRef} pausedRef={runningRef} />

      <div className="w-full max-w-[1540px] mx-auto px-3 sm:px-5 py-4 flex flex-col gap-4 flex-1">
        {/* Üst Navigasyon Çubuğu */}
        <motion.header
          initial={{ opacity: 0, y: -14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: "easeOut" }}
          className="glass-panel rounded-2xl border border-white/[0.09] px-4 py-3 flex flex-wrap items-center justify-between gap-3"
        >
          <div className="flex items-center gap-3">
            <div className="relative flex h-3.5 w-3.5 items-center justify-center">
              {running && (
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-teal-400 opacity-75" />
              )}
              <span
                className={cn(
                  "relative inline-flex h-2.5 w-2.5 rounded-full transition-colors",
                  running ? "bg-teal-400 shadow-[0_0_12px_#2dd4bf]" : "bg-slate-500"
                )}
              />
            </div>
            <div>
              <h1 className="text-[15px] font-bold tracking-tight flex items-center gap-2 text-white">
                Hareket &amp; Jest Algılama
                {running && (
                  <Badge variant="active" className="text-[10px] py-0">
                    CANLI
                  </Badge>
                )}
              </h1>
              <p className="text-[11px] text-muted-foreground">
                Gerçek Zamanlı Vücut, El ve Hareket Takibi
              </p>
            </div>
          </div>

          {/* Framer Motion layoutId Animasyonlu Mod Sekmeleri */}
          <nav className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-white/[0.04] border border-white/[0.08]">
            {TAB_META.map((tab) => {
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => {
                    setMode(tab.id);
                    if (running) showToast(`Mod: ${MODE_TITLES[tab.id]}`);
                  }}
                  className={cn(
                    "relative px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors",
                    active ? "text-slate-950" : "text-slate-300 hover:text-white"
                  )}
                >
                  {active && (
                    <motion.span
                      layoutId="activeModePill"
                      transition={{ type: "spring", stiffness: 420, damping: 32 }}
                      className="absolute inset-0 rounded-lg bg-gradient-to-r from-teal-400 to-cyan-300 shadow-[0_0_20px_-4px_rgba(45,212,191,0.75)]"
                    />
                  )}
                  <span className="relative z-10">{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* FPS & Motor Rozetleri */}
          <div className="flex items-center gap-2">
            <Badge variant={running ? "active" : "default"}>FPS: {fps}</Badge>
            <Badge variant="default">{engineInfo}</Badge>
          </div>
        </motion.header>

        {/* HTTPS Uyarısı */}
        {isInsecureHttp && (
          <div className="rounded-xl border border-red-500/45 bg-red-500/15 px-4 py-3 text-sm text-red-100">
            <strong>SSL (HTTPS) Gerekli:</strong> Tarayıcılar kamera erişimi için güvenli bağlantı
            (<code>https://</code>) ister. Lütfen cPanel'den AutoSSL'i aktif edip siteyi HTTPS ile açın.
          </div>
        )}

        {/* Ana Çalışma Alanı */}
        <main className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_370px] gap-4 items-start flex-1">
          {/* Sol: Kamera Sahnesi ve Kontroller */}
          <motion.section
            ref={stageCardRef}
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, delay: 0.05 }}
            className="glass-panel rounded-2xl border border-white/[0.09] overflow-hidden flex flex-col shadow-[0_20px_60px_-20px_rgba(0,0,0,0.8)]"
          >
            {/* Video + Canvas Alanı */}
            <div
              onPointerDown={onStagePointerDown}
              onPointerMove={onStagePointerMove}
              onPointerUp={onStagePointerUp}
              className={cn(
                "relative w-full aspect-video bg-slate-950 overflow-hidden select-none touch-none",
                roiDrawingMode && "cursor-crosshair"
              )}
            >
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="absolute inset-0 w-full h-full object-cover opacity-0 pointer-events-none"
              />
              <canvas
                ref={canvasRef}
                className="absolute inset-0 w-full h-full object-contain block"
              />

              {/* REC Kayıt Göstergesi */}
              <AnimatePresence>
                {isRecording && (
                  <motion.div
                    initial={{ opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.9 }}
                    className="absolute top-3.5 left-3.5 z-20 flex items-center gap-2 rounded-full bg-slate-950/85 border border-red-500/60 px-3 py-1 text-xs font-bold text-red-200 tabular-nums"
                  >
                    <span className="h-2.5 w-2.5 rounded-full bg-red-500 animate-pulse" />
                    REC {recDuration}
                  </motion.div>
                )}
              </AnimatePresence>

              {/* ROI Çizim Uyarısı */}
              <AnimatePresence>
                {roiDrawingMode && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: 10 }}
                    className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 rounded-full bg-amber-400 text-slate-950 px-4 py-1.5 text-xs font-bold shadow-lg"
                  >
                    Güvenlik izleme bölgesi çizmek için ekran üzerinde sürükleyin
                  </motion.div>
                )}
              </AnimatePresence>

              {/* 3-2-1 Animasyonlu Geri Sayım */}
              <AnimatePresence mode="wait">
                {countdown !== null && (
                  <motion.div
                    key={countdown}
                    initial={{ opacity: 0, scale: 1.7 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.6 }}
                    transition={{ duration: 0.35 }}
                    className="absolute inset-0 z-30 flex items-center justify-center bg-black/25 pointer-events-none"
                  >
                    <span className="text-8xl font-black text-white drop-shadow-[0_10px_30px_rgba(0,0,0,0.85)]">
                      {countdown}
                    </span>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Flaş Efekti */}
              <div
                className={cn(
                  "pointer-events-none absolute inset-0 z-30 bg-white transition-opacity duration-300",
                  flashActive ? "opacity-85 duration-0" : "opacity-0"
                )}
              />

              {/* Toast Bildirimi */}
              <AnimatePresence>
                {toast && (
                  <motion.div
                    initial={{ opacity: 0, y: -12, scale: 0.95 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    exit={{ opacity: 0, y: -10, scale: 0.95 }}
                    className="absolute top-3.5 left-1/2 -translate-x-1/2 z-30 rounded-full bg-teal-500/95 text-slate-950 px-4 py-1.5 text-xs font-bold shadow-xl whitespace-nowrap"
                  >
                    {toast}
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Başlangıç / Yükleme Ekranı */}
              <AnimatePresence>
                {!running && (
                  <motion.div
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="absolute inset-0 z-10 flex items-center justify-center bg-slate-950/85 backdrop-blur-md p-6 text-center"
                  >
                    <div className="max-w-md flex flex-col items-center gap-4">
                      <div className="h-14 w-14 rounded-2xl bg-gradient-to-br from-teal-400/20 to-cyan-400/20 border border-teal-400/35 flex items-center justify-center text-teal-300 shadow-[0_0_30px_-6px_rgba(45,212,191,0.5)]">
                        <Camera className="w-7 h-7" />
                      </div>
                      <div className="space-y-1.5">
                        <h2 className="text-xl font-bold tracking-tight">
                          {errorMsg ? "Kamera Başlatılamadı" : "Akıllı Bilgisayarlı Görü Stüdyosu"}
                        </h2>
                        <p className="text-sm text-muted-foreground leading-relaxed">
                          {errorMsg ||
                            "Canlı vücut iskeleti, 3B hologram, el jestleriyle fotoğraf/video kontrolü ve güvenlik bölgesi takibi — tamamen kendi cihazınızda, yüksek hızda çalışır."}
                        </p>
                      </div>

                      {loadingText ? (
                        <div className="flex items-center gap-2.5 text-sm text-teal-300 font-medium">
                          <span className="h-4 w-4 rounded-full border-2 border-teal-400/30 border-t-teal-400 animate-spin" />
                          {loadingText}
                        </div>
                      ) : (
                        <Button
                          variant="default"
                          size="lg"
                          onClick={() => startCamera()}
                          className="mt-1"
                        >
                          <Play className="w-4 h-4 fill-current" />
                          Kamerayı Başlat
                        </Button>
                      )}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {/* Kontrol Şeridi 1: Ana Eylemler */}
            <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 border-t border-white/[0.08] bg-slate-950/60">
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant={running ? "destructive" : "default"}
                  onClick={() => (running ? stopCamera() : startCamera())}
                >
                  {running ? <Square className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                  {running ? "Durdur" : "Başlat"}
                </Button>

                <Button
                  variant={isRecording ? "destructive" : "secondary"}
                  onClick={() => (isRecording ? stopRecording() : startRecording())}
                  title="Video Kaydı (V)"
                >
                  <Video className="w-3.5 h-3.5" />
                  {isRecording ? "Kaydı Durdur" : "Video Kaydet"}
                </Button>

                <Button variant="secondary" onClick={downloadSnapshot} title="Anlık Fotoğraf (S)">
                  <Camera className="w-3.5 h-3.5" />
                  Fotoğraf
                </Button>

                <Button variant="secondary" onClick={() => startTimedSnapshot(3)} title="3sn Geri Sayımlı Çek (T)">
                  <Timer className="w-3.5 h-3.5" />
                  3sn Çek
                </Button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  variant="secondary"
                  onClick={async () => {
                    const nextFacing = facingMode === "user" ? "environment" : "user";
                    setFacingMode(nextFacing);
                    setSelectedDeviceId("");
                    setMirror(nextFacing === "user");
                    if (running) await startCamera("", nextFacing);
                  }}
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Çevir
                </Button>

                <Button
                  variant={mirror ? "active" : "secondary"}
                  onClick={() => {
                    setMirror((v) => !v);
                    engineRef.current?.resetMotionBackground();
                  }}
                >
                  <FlipHorizontal2 className="w-3.5 h-3.5" />
                  Ayna
                </Button>

                <Button
                  variant={showSkeleton ? "active" : "secondary"}
                  onClick={() => setShowSkeleton((v) => !v)}
                >
                  {showSkeleton ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  İskelet
                </Button>

                <Button
                  variant="secondary"
                  size="icon"
                  title="Tam Ekran"
                  onClick={() => {
                    if (!document.fullscreenElement) stageCardRef.current?.requestFullscreen?.().catch(() => {});
                    else document.exitFullscreen?.().catch(() => {});
                  }}
                >
                  <Maximize2 className="w-3.5 h-3.5" />
                </Button>
              </div>
            </div>

            {/* Kontrol Şeridi 2: Akıllı Özellikler & Cihaz Seçimi */}
            <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 border-t border-white/[0.06] bg-slate-950/80">
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="Kamera Seçimi"
                  value={selectedDeviceId}
                  onChange={async (e) => {
                    const id = e.target.value;
                    setSelectedDeviceId(id);
                    if (running) await startCamera(id);
                  }}
                  className="h-8 rounded-xl bg-secondary border border-white/10 px-2.5 text-xs font-medium text-foreground max-w-[175px] focus:outline-none focus:ring-2 focus:ring-primary"
                >
                  {cameras.length === 0 ? (
                    <option value="">Varsayılan Kamera</option>
                  ) : (
                    cameras.map((c, idx) => (
                      <option key={c.deviceId} value={c.deviceId}>
                        {c.label || `Kamera ${idx + 1}`}
                      </option>
                    ))
                  )}
                </select>

                <select
                  aria-label="Çözünürlük"
                  value={resolution}
                  onChange={async (e) => {
                    const val = e.target.value;
                    setResolution(val);
                    if (running) await startCamera(undefined, undefined, val);
                  }}
                  className="h-8 rounded-xl bg-secondary border border-white/10 px-2.5 text-xs font-medium text-foreground focus:outline-none focus:ring-2 focus:ring-primary"
                >
                  <option value="640x480">480p SD</option>
                  <option value="1280x720">720p HD</option>
                  <option value="1920x1080">1080p Full HD</option>
                </select>

                <select
                  aria-label="Nokta Yumuşatma Profili"
                  value={smoothing}
                  onChange={(e) => {
                    setSmoothing(e.target.value);
                    showToast(`Akıcılık: ${SMOOTHING_PRESETS[e.target.value].label}`);
                  }}
                  className="h-8 rounded-xl bg-secondary border border-teal-400/30 px-2.5 text-xs font-semibold text-teal-200 focus:outline-none focus:ring-2 focus:ring-primary"
                >
                  {Object.entries(SMOOTHING_PRESETS).map(([k, v]) => (
                    <option key={k} value={k}>
                      Akıcılık: {v.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant={roiDrawingMode ? "warning" : roiRect ? "active" : "secondary"}
                  onClick={() => {
                    if (!running) return showToast("Önce kamerayı başlatın");
                    setRoiDrawingMode((v) => !v);
                  }}
                >
                  <Crosshair className="w-3.5 h-3.5" />
                  {roiRect ? "Bölge Aktif" : "Bölge Çiz"}
                </Button>

                {roiRect && (
                  <Button
                    size="sm"
                    variant="destructive"
                    onClick={() => {
                      setRoiRect(null);
                      engineRef.current?.resetMotionBackground();
                      showToast("İzleme alanı temizlendi");
                    }}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </Button>
                )}

                <Button
                  size="sm"
                  variant={alarm ? "active" : "secondary"}
                  onClick={() => {
                    ensureAudioCtx();
                    setAlarm((v) => !v);
                  }}
                >
                  {alarm ? <Bell className="w-3.5 h-3.5" /> : <BellOff className="w-3.5 h-3.5" />}
                  Alarm
                </Button>

                <Button
                  size="sm"
                  variant={voice ? "active" : "secondary"}
                  onClick={() => {
                    const next = !voice;
                    setVoice(next);
                    if (next) speakTr("Sesli bildirim aktif", true);
                  }}
                >
                  {voice ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
                  Sesli
                </Button>

                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    engineRef.current?.resetCounters();
                    setEventLog([]);
                    lastLoggedRef.current = "";
                    showToast("Sayaçlar sıfırlandı");
                  }}
                  title="Sayaçları Sıfırla (C)"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </Button>
              </div>
            </div>

            {/* Görüntü İnce Ayar & Jest Kılavuzu Şeridi */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-center px-4 py-3 border-t border-white/[0.06] bg-slate-950/90 text-xs">
              <div className="flex items-center gap-2.5">
                <ZoomIn className="w-4 h-4 text-teal-400 shrink-0" />
                <span className="text-muted-foreground whitespace-nowrap">
                  Zoom <strong className="text-foreground tabular-nums">{zoom.toFixed(1)}x</strong>
                </span>
                <Slider
                  min={1}
                  max={2.5}
                  step={0.1}
                  value={zoom}
                  onChange={(v) => {
                    setZoom(v);
                    engineRef.current?.resetMotionBackground();
                  }}
                />
              </div>

              <div className="flex items-center gap-2.5">
                <Sun className="w-4 h-4 text-amber-400 shrink-0" />
                <span className="text-muted-foreground whitespace-nowrap">
                  Işık <strong className="text-foreground tabular-nums">%{brightness}</strong>
                </span>
                <Slider min={80} max={180} step={5} value={brightness} onChange={setBrightness} />
              </div>

              <div className="flex items-center justify-between md:justify-end gap-3">
                <span className="text-muted-foreground flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-teal-400" />
                  Jestle Kontrol (👌 Foto • ✋ Video • ⇄ Mod)
                </span>
                <Switch
                  checked={gestureControl}
                  onCheckedChange={(v) => {
                    setGestureControl(v);
                    showToast(v ? "Eller serbest jest kontrolü açık" : "Jest kontrolü kapalı");
                  }}
                />
              </div>
            </div>
          </motion.section>

          {/* Sağ: Canlı HUD & 3B Three.js Hologram Paneli */}
          <aside className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-1 gap-3.5">
            {/* 1. Canlı Three.js 3B Hologram İskelet */}
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.4, delay: 0.08 }}
            >
              <Card>
                <CardHeader>
                  <CardTitle>
                    <Sparkles className="w-3.5 h-3.5" />
                    3B Hologram İskelet
                  </CardTitle>
                  <Badge variant={poseHud.detected ? "active" : "default"}>
                    {poseHud.detected ? "Canlı 3B" : "Bekleme"}
                  </Badge>
                </CardHeader>
                <CardContent>
                  <ThreeSkeletonAvatar poseWorldRef={poseWorldRef} mirrorRef={mirrorRef} />
                </CardContent>
              </Card>
            </motion.div>

            {/* 2. SPOR MODU ÖZEL PANELİ (Sadece 5: Spor seçiliyken görünür) */}
            {mode === "sport" ? (
              <motion.div
                key="sport-panel"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3 }}
                className="flex flex-col gap-3.5"
              >
                <Card className="border-teal-400/25">
                  <CardHeader>
                    <CardTitle>
                      <Dumbbell className="w-3.5 h-3.5" />
                      Spor &amp; Egzersiz Koçu
                    </CardTitle>
                    <Badge variant={sportHud.reps >= sportTarget ? "active" : "warn"}>
                      {sportHud.stage}
                    </Badge>
                  </CardHeader>
                  <CardContent className="space-y-3.5">
                    {/* Egzersiz Seçimi */}
                    <div className="grid grid-cols-2 gap-1.5">
                      {Object.values(EXERCISES).map((ex) => {
                        const active = sportExercise === ex.id;
                        return (
                          <button
                            key={ex.id}
                            onClick={() => {
                              setSportExercise(ex.id);
                              engineRef.current?.resetSport(ex.id, sportTarget);
                              setSportHud((prev) => ({
                                ...prev,
                                exercise: ex.id,
                                label: ex.label,
                                reps: 0,
                                feedback: ex.hint,
                                stage: "Hazır",
                                angle: null,
                                phasePct: 0,
                              }));
                              showToast(`Egzersiz: ${ex.label}`);
                            }}
                            className={cn(
                              "rounded-xl px-2.5 py-2 text-left text-xs font-semibold border transition-all",
                              active
                                ? "bg-teal-400/18 border-teal-400/60 text-teal-200 shadow-[0_0_16px_-6px_rgba(45,212,191,0.7)]"
                                : "bg-white/[0.03] border-white/10 text-slate-300 hover:border-white/25"
                            )}
                          >
                            {ex.short}
                          </button>
                        );
                      })}
                    </div>

                    {/* Büyük Tekrar Sayacı + Hedef İlerleme */}
                    <div className="rounded-2xl bg-gradient-to-br from-teal-500/15 via-slate-900/60 to-cyan-500/10 border border-teal-400/25 p-3.5">
                      <div className="flex items-end justify-between">
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-teal-300/80 font-semibold">
                            {EXERCISES[sportExercise].label}
                          </div>
                          <div className="flex items-baseline gap-1.5 mt-0.5">
                            <motion.span
                              key={sportHud.reps}
                              initial={{ scale: 1.35, color: "#2dd4bf" }}
                              animate={{ scale: 1, color: "#ffffff" }}
                              className="text-4xl font-black tabular-nums leading-none"
                            >
                              {sportHud.reps}
                            </motion.span>
                            <span className="text-sm font-semibold text-muted-foreground">
                              / {sportTarget} tekrar
                            </span>
                          </div>
                        </div>

                        <div className="text-right">
                          <div className="text-[10px] text-muted-foreground uppercase">Eklem Açısı</div>
                          <div className="text-lg font-extrabold text-amber-300 tabular-nums">
                            {sportHud.angle !== null ? `${sportHud.angle}°` : "--"}
                          </div>
                        </div>
                      </div>

                      {/* Hedef İlerleme Barı */}
                      <div className="mt-3 space-y-1">
                        <div className="w-full h-2 rounded-full bg-white/10 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-teal-400 to-cyan-400 transition-[width] duration-200"
                            style={{
                              width: `${Math.min(100, Math.round((sportHud.reps / Math.max(1, sportTarget)) * 100))}%`,
                            }}
                          />
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                          <span>Hareket Derinliği: %{sportHud.phasePct}</span>
                          <span>
                            Hedef:{" "}
                            {[10, 12, 15, 20].map((tVal) => (
                              <button
                                key={tVal}
                                onClick={() => {
                                  setSportTarget(tVal);
                                  engineRef.current?.resetSport(sportExercise, tVal);
                                }}
                                className={cn(
                                  "ml-1 px-1.5 py-0.5 rounded text-[10px] font-bold transition-colors",
                                  sportTarget === tVal
                                    ? "bg-teal-400 text-slate-950"
                                    : "bg-white/[0.06] text-slate-300 hover:bg-white/15"
                                )}
                              >
                                {tVal}
                              </button>
                            ))}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Canlı Form Yönlendirmesi */}
                    <div className="rounded-xl bg-white/[0.04] border border-white/[0.08] px-3 py-2 text-xs text-teal-100 font-medium">
                      💡 {sportHud.feedback}
                    </div>

                    {/* Antrenman İstatistikleri */}
                    <div className="grid grid-cols-3 gap-2">
                      <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                        <div className="text-[10px] text-muted-foreground uppercase">Süre</div>
                        <div className="text-sm font-extrabold text-slate-100 tabular-nums mt-0.5">
                          {formatDuration(sportHud.elapsedSec)}
                        </div>
                      </div>
                      <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                        <div className="text-[10px] text-muted-foreground uppercase">Toplam</div>
                        <div className="text-sm font-extrabold text-teal-300 tabular-nums mt-0.5">
                          {sportHud.totalReps}
                        </div>
                      </div>
                      <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                        <div className="text-[10px] text-muted-foreground uppercase flex items-center gap-1">
                          <Flame className="w-3 h-3 text-amber-400" />
                          Kalori
                        </div>
                        <div className="text-sm font-extrabold text-amber-300 tabular-nums mt-0.5">
                          {sportHud.calories} kcal
                        </div>
                      </div>
                    </div>

                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        variant="secondary"
                        className="flex-1"
                        onClick={() => {
                          engineRef.current?.resetSport(sportExercise, sportTarget);
                          setSportHud((prev) => ({ ...prev, reps: 0, phasePct: 0, stage: "Hazır" }));
                          showToast("Set sıfırlandı");
                        }}
                      >
                        Seti Sıfırla
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        className="flex-1"
                        onClick={() => {
                          engineRef.current?.resetAllSport();
                          setSportHud((prev) => ({
                            ...prev,
                            reps: 0,
                            totalReps: 0,
                            calories: 0,
                            elapsedSec: 0,
                            phasePct: 0,
                            stage: "Hazır",
                          }));
                          showToast("Tüm antrenman sıfırlandı");
                        }}
                      >
                        Antrenmanı Sıfırla
                      </Button>
                    </div>
                  </CardContent>
                </Card>
              </motion.div>
            ) : (
              <>
            {/* 2. Vücut & Duruş Analizi Kartı */}
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.4, delay: 0.14 }}
            >
              <Card className={cn(mode !== "all" && mode !== "pose" && "opacity-40")}>
                <CardHeader>
                  <CardTitle>
                    <Activity className="w-3.5 h-3.5" />
                    Vücut &amp; Duruş
                  </CardTitle>
                  <Badge variant={poseHud.detected ? "active" : "default"}>
                    {poseHud.detected ? "Aktif" : "Bekleniyor"}
                  </Badge>
                </CardHeader>
                <CardContent className="space-y-3">
                  <div className="text-sm font-bold text-white min-h-[22px]">
                    {poseHud.actions.slice(0, 3).join(" • ")}
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                      <div className="text-[10px] text-muted-foreground uppercase">Duruş</div>
                      <div
                        className={cn(
                          "text-sm font-extrabold mt-0.5",
                          poseHud.postureStatus === "Dik"
                            ? "text-teal-300"
                            : poseHud.postureStatus === "Eğik"
                            ? "text-amber-300"
                            : "text-slate-400"
                        )}
                      >
                        {poseHud.postureStatus}
                      </div>
                    </div>
                    <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                      <div className="text-[10px] text-muted-foreground uppercase">Omuz Eğimi</div>
                      <div className="text-base font-extrabold text-slate-200 tabular-nums">
                        {poseHud.tiltDeg >= 0 ? "+" : ""}
                        {poseHud.tiltDeg}°
                      </div>
                    </div>
                    <div className="rounded-xl bg-white/[0.04] border border-white/[0.07] p-2.5">
                      <div className="text-[10px] text-muted-foreground uppercase">Aktivite</div>
                      <div className="text-base font-extrabold text-cyan-300 tabular-nums">
                        %{poseHud.activityPct}
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </motion.div>

            {/* 3. El & Parmak Jestleri Kartı */}
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.4, delay: 0.2 }}
            >
              <Card className={cn(mode !== "all" && mode !== "hand" && "opacity-40")}>
                <CardHeader>
                  <CardTitle>
                    <Hand className="w-3.5 h-3.5" />
                    El &amp; Parmak Jestleri
                  </CardTitle>
                  <Badge variant={handsHud.detected ? "active" : "default"}>
                    {handsHud.totalFingers} Parmak
                  </Badge>
                </CardHeader>
                <CardContent className="space-y-2">
                  {handsHud.hands.length === 0 ? (
                    <p className="text-xs text-muted-foreground">El görünmüyor</p>
                  ) : (
                    handsHud.hands.map((h) => (
                      <div
                        key={h.side}
                        className={cn(
                          "flex items-center justify-between rounded-xl bg-white/[0.04] px-3 py-2 text-xs border-l-2",
                          h.side === "Sağ El" ? "border-amber-400" : "border-purple-400"
                        )}
                      >
                        <strong className="text-slate-200">{h.side}</strong>
                        <span className="text-teal-200 font-semibold">
                          {h.gesture}
                          {h.confidence > 0 ? ` (${h.confidence}%)` : ""}
                        </span>
                      </div>
                    ))
                  )}
                  {handsHud.swipes.length > 0 && (
                    <div className="rounded-lg border border-cyan-400/40 bg-cyan-400/15 px-2.5 py-1.5 text-xs font-semibold text-cyan-200">
                      Kaydırma: {handsHud.swipes.join(" • ")}
                    </div>
                  )}
                </CardContent>
              </Card>
            </motion.div>

            {/* 4. Genel Hareket & Hassasiyet */}
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.4, delay: 0.25 }}
            >
              <Card className={cn(mode !== "all" && mode !== "motion" && "opacity-40")}>
                <CardHeader>
                  <CardTitle>Genel Hareket</CardTitle>
                  <Badge
                    variant={
                      motionHud.intensity >= 70
                        ? "danger"
                        : motionHud.detected
                        ? "active"
                        : "default"
                    }
                  >
                    %{motionHud.intensity}
                  </Badge>
                </CardHeader>
                <CardContent className="space-y-2.5">
                  <div className="text-xs font-bold text-slate-100">{motionHud.direction}</div>
                  <div className="w-full h-2 rounded-full bg-white/10 overflow-hidden">
                    <div
                      className={cn(
                        "h-full rounded-full transition-[width] duration-100",
                        motionHud.intensity >= 70
                          ? "bg-red-500"
                          : motionHud.intensity >= 35
                          ? "bg-amber-400"
                          : "bg-gradient-to-r from-teal-400 to-cyan-400"
                      )}
                      style={{ width: `${motionHud.intensity}%` }}
                    />
                  </div>
                  <div className="flex items-center gap-3 pt-1">
                    <span className="text-[11px] text-muted-foreground whitespace-nowrap">
                      Hassasiyet: <strong className="text-foreground">{sensitivity}/10</strong>
                    </span>
                    <Slider min={1} max={10} step={1} value={sensitivity} onChange={setSensitivity} />
                  </div>
                </CardContent>
              </Card>
            </motion.div>
              </>
            )}

            {/* 5. Son Hareketler Günlüğü */}
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.4, delay: 0.3 }}
            >
              <Card>
                <CardHeader>
                  <CardTitle>Son Hareketler</CardTitle>
                  <button
                    onClick={() => {
                      setEventLog([]);
                      lastLoggedRef.current = "";
                    }}
                    className="text-[11px] text-muted-foreground hover:text-foreground transition-colors"
                  >
                    Temizle
                  </button>
                </CardHeader>
                <CardContent>
                  <ul className="space-y-1.5 max-h-[145px] overflow-y-auto pr-1">
                    {eventLog.length === 0 ? (
                      <li className="text-xs text-muted-foreground">Henüz hareket kaydedilmedi</li>
                    ) : (
                      <AnimatePresence initial={false}>
                        {eventLog.map((item) => (
                          <motion.li
                            key={item.id}
                            initial={{ opacity: 0, y: -6 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0 }}
                            className="flex items-center gap-2 rounded-lg bg-white/[0.04] px-2.5 py-1.5 text-xs"
                          >
                            <span className="text-teal-400 font-mono text-[11px] shrink-0">
                              {item.time}
                            </span>
                            <span className="text-slate-200 truncate">{item.label}</span>
                          </motion.li>
                        ))}
                      </AnimatePresence>
                    )}
                  </ul>
                </CardContent>
              </Card>
            </motion.div>
          </aside>
        </main>

        {/* Alt Güvenlik ve Kısayol Çubuğu */}
        <footer className="flex flex-wrap items-center justify-between gap-2 px-2 pt-1 text-[11px] text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-teal-400" />
            Güvenlik: Sıkı CSP + Sıfır Sunucu Görüntü Gönderimi • Tüm AI işlemleri cihazınızda yapılır.
          </span>
          <span className="hidden md:inline">
            Kısayollar: [1-5 / Tab] Mod • [V] Kayıt • [S] Fotoğraf • [T] 3sn Çek • [M] Ayna • [C] Sıfırla • [R] Kalibre
          </span>
        </footer>
      </div>
    </div>
  );
}
