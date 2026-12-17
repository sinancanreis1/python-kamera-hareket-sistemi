import React, { useEffect, useRef } from "react";
import * as THREE from "three";

const BONES_3D = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [0, 11], [0, 12],
];

const VISIBLE_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

/**
 * MediaPipe'tan gelen gerçek 3B (worldLandmarks) verisiyle çalışan
 * sürüklenebilir canlı Three.js 3B Hologram İskelet sahnesi.
 */
export function ThreeSkeletonAvatar({ poseWorldRef, mirrorRef }) {
  const mountRef = useRef(null);
  const orbitRef = useRef({ yaw: 0.25, dragging: false, lastX: 0 });

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    } catch {
      return;
    }

    const width = container.clientWidth || 320;
    const height = container.clientHeight || 205;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 30);
    camera.position.set(0, 0.25, 2.45);

    renderer.setPixelRatio(1);
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    // Hologram zemin halkası & ızgara
    const grid = new THREE.GridHelper(2.2, 12, 0x00e0c0, 0x163046);
    grid.position.y = -0.95;
    grid.material.transparent = true;
    grid.material.opacity = 0.45;
    scene.add(grid);

    const ringGeo = new THREE.RingGeometry(0.62, 0.66, 48);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x00e0c0,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
    });
    const baseRing = new THREE.Mesh(ringGeo, ringMat);
    baseRing.rotation.x = -Math.PI / 2;
    baseRing.position.y = -0.94;
    scene.add(baseRing);

    // İskelet grubu
    const avatarGroup = new THREE.Group();
    scene.add(avatarGroup);

    // Kemik çizgileri
    const linePositions = new Float32Array(BONES_3D.length * 2 * 3);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x22f3d2,
      transparent: true,
      opacity: 0.92,
    });
    const boneLines = new THREE.LineSegments(lineGeo, lineMat);
    avatarGroup.add(boneLines);

    // Eklem küreleri
    const jointGeo = new THREE.SphereGeometry(0.042, 14, 14);
    const jointMeshes = new Map();
    for (const j of VISIBLE_JOINTS) {
      const isHighlight = j === 0 || j === 15 || j === 16;
      const mat = new THREE.MeshBasicMaterial({
        color: j === 15 || j === 16 ? 0xffc845 : j === 0 ? 0x7dd3fc : 0xffffff,
        transparent: true,
        opacity: 0.95,
      });
      const mesh = new THREE.Mesh(jointGeo, mat);
      if (isHighlight) mesh.scale.setScalar(j === 0 ? 1.45 : 1.15);
      avatarGroup.add(mesh);
      jointMeshes.set(j, mesh);
    }

    // Varsayılan (bekleme) duruş pozisyonları
    const idlePose = {
      0: [0, 0.65, 0],
      11: [0.22, 0.42, 0],
      12: [-0.22, 0.42, 0],
      13: [0.34, 0.14, 0.04],
      14: [-0.34, 0.14, 0.04],
      15: [0.38, -0.14, 0.12],
      16: [-0.38, -0.14, 0.12],
      23: [0.14, -0.05, 0],
      24: [-0.14, -0.05, 0],
      25: [0.16, -0.48, 0.04],
      26: [-0.16, -0.48, 0.04],
      27: [0.16, -0.9, 0],
      28: [-0.16, -0.9, 0],
    };

    const currentCoords = {};
    for (const j of VISIBLE_JOINTS) {
      currentCoords[j] = new THREE.Vector3(...idlePose[j]);
    }

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 320;
      const h = container.clientHeight || 205;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const resizeObs = new ResizeObserver(onResize);
    resizeObs.observe(container);

    let rafId = 0;
    let lastDraw = 0;
    const clock = new THREE.Clock();

    const animate = (now) => {
      rafId = requestAnimationFrame(animate);
      // 30 FPS sınırı: pürüzsüz 3B iskelet + ana kameraya tam GPU önceliği
      if (now - lastDraw < 33) return;
      lastDraw = now;
      const t = clock.getElapsedTime();
      const worldLms = poseWorldRef?.current;
      const isMirror = mirrorRef?.current ?? true;

      if (worldLms && worldLms.length >= 29) {
        const flipX = isMirror ? -1 : 1;
        for (const j of VISIBLE_JOINTS) {
          const lm = worldLms[j];
          const targetX = lm.x * flipX * 1.15;
          const targetY = -lm.y * 1.15 - 0.05;
          const targetZ = -lm.z * 1.15;
          currentCoords[j].lerp(new THREE.Vector3(targetX, targetY, targetZ), 0.3);
        }
      } else {
        // Kişi yokken sakin nefes alan hologram animasyonu
        for (const j of VISIBLE_JOINTS) {
          const [ix, iy, iz] = idlePose[j];
          const breathe = j <= 16 ? Math.sin(t * 2.1) * 0.025 : 0;
          const sway = j === 15 || j === 16 ? Math.sin(t * 1.6) * 0.04 : 0;
          currentCoords[j].lerp(new THREE.Vector3(ix + sway, iy + breathe, iz), 0.12);
        }
      }

      // Küreleri güncelle
      for (const j of VISIBLE_JOINTS) {
        jointMeshes.get(j).position.copy(currentCoords[j]);
      }

      // Kemik segmentlerini güncelle
      const arr = lineGeo.attributes.position.array;
      for (let i = 0; i < BONES_3D.length; i++) {
        const [a, b] = BONES_3D[i];
        const va = currentCoords[a];
        const vb = currentCoords[b];
        arr[i * 6] = va.x;
        arr[i * 6 + 1] = va.y;
        arr[i * 6 + 2] = va.z;
        arr[i * 6 + 3] = vb.x;
        arr[i * 6 + 4] = vb.y;
        arr[i * 6 + 5] = vb.z;
      }
      lineGeo.attributes.position.needsUpdate = true;

      if (!orbitRef.current.dragging) {
        orbitRef.current.yaw += worldLms ? 0.0025 : 0.007;
      }
      avatarGroup.rotation.y = Math.sin(orbitRef.current.yaw) * 0.55;
      baseRing.rotation.z = t * 0.4;

      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObs.disconnect();
      jointGeo.dispose();
      lineGeo.dispose();
      lineMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      for (const m of jointMeshes.values()) m.material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [poseWorldRef, mirrorRef]);

  return (
    <div
      ref={mountRef}
      onPointerDown={(e) => {
        orbitRef.current.dragging = true;
        orbitRef.current.lastX = e.clientX;
      }}
      onPointerMove={(e) => {
        if (!orbitRef.current.dragging) return;
        const dx = e.clientX - orbitRef.current.lastX;
        orbitRef.current.lastX = e.clientX;
        orbitRef.current.yaw += dx * 0.015;
      }}
      onPointerUp={() => {
        orbitRef.current.dragging = false;
      }}
      onPointerLeave={() => {
        orbitRef.current.dragging = false;
      }}
      title="3B Hologramı döndürmek için sürükleyin"
      className="relative w-full h-[200px] rounded-xl overflow-hidden bg-gradient-to-b from-slate-950/90 via-slate-900/60 to-teal-950/30 border border-white/[0.07] cursor-grab active:cursor-grabbing"
    >
      <span className="pointer-events-none absolute top-2 left-2.5 text-[10px] font-semibold uppercase tracking-wider text-teal-300/80">
        3B Canlı İskelet
      </span>
      <span className="pointer-events-none absolute bottom-1.5 right-2.5 text-[10px] text-slate-400/75">
        Sürükle &amp; Döndür
      </span>
    </div>
  );
}
