import React, { useEffect, useRef } from "react";
import * as THREE from "three";

/**
 * Arka planda sakin ve pürüzsüz akan hafif 3B parçacık dalga alanı.
 * Sabit faz birikimi (phase += dt * speed) kullandığı için asla ani zıplama yapmaz.
 */
export function ThreeBackdrop({ pausedRef }) {
  const mountRef = useRef(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: false,
        powerPreference: "low-power",
      });
    } catch {
      return;
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      55,
      window.innerWidth / window.innerHeight,
      0.1,
      100
    );
    camera.position.set(0, 2.2, 7.5);

    renderer.setPixelRatio(1);
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);

    const cols = 26;
    const rows = 16;
    const count = cols * rows;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const baseCoords = new Float32Array(count * 2);

    const colA = new THREE.Color("#00d2b4");
    const colB = new THREE.Color("#38bdf8");

    let idx = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = (c - cols / 2) * 0.62;
        const z = (r - rows / 2) * 0.62 - 1.5;
        positions[idx * 3] = x;
        positions[idx * 3 + 1] = -1.7;
        positions[idx * 3 + 2] = z;

        baseCoords[idx * 2] = x;
        baseCoords[idx * 2 + 1] = z;

        const mix = colA.clone().lerp(colB, c / cols);
        colors[idx * 3] = mix.r;
        colors[idx * 3 + 1] = mix.g;
        colors[idx * 3 + 2] = mix.b;
        idx++;
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const material = new THREE.PointsMaterial({
      size: 0.045,
      vertexColors: true,
      transparent: true,
      opacity: 0.35,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const points = new THREE.Points(geometry, material);
    scene.add(points);

    const onResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let lastPerf = performance.now();
    let phase = 0;

    const animate = (now) => {
      rafId = requestAnimationFrame(animate);
      const dtMs = now - lastPerf;
      if (dtMs < 33) return; // Sakin 30 FPS
      lastPerf = now;

      // Kamera açıkken çok hafif, kapalıyken sakin akış (asla zıplama yok)
      const dtSec = Math.min(0.08, dtMs / 1000);
      phase += dtSec * (pausedRef?.current ? 0.25 : 0.45);

      const posAttr = geometry.attributes.position;
      for (let i = 0; i < count; i++) {
        const bx = baseCoords[i * 2];
        const bz = baseCoords[i * 2 + 1];
        posAttr.array[i * 3 + 1] =
          -1.7 + Math.sin(bx * 0.45 + phase) * 0.18 + Math.cos(bz * 0.45 + phase * 0.7) * 0.14;
      }
      posAttr.needsUpdate = true;

      camera.lookAt(0, -0.7, -1.5);
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [pausedRef]);

  return (
    <div
      ref={mountRef}
      aria-hidden="true"
      className="fixed inset-0 -z-10 pointer-events-none opacity-75"
    />
  );
}
