let audioCtx = null;

export function ensureAudioCtx() {
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) audioCtx = new AudioCtx();
  }
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

export function playTone(freq, duration = 0.11, type = "sine", volume = 0.13) {
  const ctx = ensureAudioCtx();
  if (!ctx) return;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(volume, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + duration);
}

export function playShutterSound() {
  playTone(920, 0.05, "triangle", 0.18);
  setTimeout(() => playTone(600, 0.07, "sine", 0.12), 55);
}

export function playAlarmSound() {
  playTone(880, 0.11, "square", 0.11);
  setTimeout(() => playTone(660, 0.13, "square", 0.11), 135);
}

export function speakTr(text, enabled) {
  if (!enabled || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "tr-TR";
    utter.rate = 1.08;
    window.speechSynthesis.speak(utter);
  } catch {
    // Sessiz geç
  }
}
