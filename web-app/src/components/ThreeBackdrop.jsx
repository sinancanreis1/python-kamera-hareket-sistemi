import React, { useEffect, useRef } from "react";
import * as THREE from "three";

/**
 * Arka planda canlı hareket enerjisine ve fare hareketine tepki veren
 * hafif Three.js 3B nöral parçacık dalga alanı.
 */
export function ThreeBackdrop({ motionIntensityRef, pausedRef }) {
  const mountRef = useRef(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: false, powerPreference: "low-power" });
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

    // Hafif 3B dalgalanan parçacık ızgarası
    const cols = 26;
    const rows = 16;
    const count = cols * rows;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const baseCoords = new Float32Array(count * 2);

    const colA = new THREE.Color("#00e0c0");
    const colB = new THREE.Color("#38bdf8");

    let idx = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = (c - cols / 2) * 0.45;
        const z = (r - rows / 2) * 0.45 - 1.5;
        positions[idx * 3] = x;
        positions[idx * 3 + 1] = -1.6;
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
      size: 0.048,
      vertexColors: true,
      transparent: true,
      opacity: 0.48,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const points = new THREE.Points(geometry, material);
    scene.add(points);

    const mouse = { x: 0, y: 0 };
    const onPointerMove = (e) => {
      mouse.x = (e.clientX / window.innerWidth - 0.5) * 2;
      mouse.y = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const onResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let lastDraw = 0;
    const clock = new THREE.Clock();

    const animate = (now) => {
      rafId = requestAnimationFrame(animate);
      // Kamera çalışırken GPU önceliğini kameraya bırak (düşük FPS tazeleme)
      const interval = pausedRef?.current ? 120 : 40;
      if (now - lastDraw < interval) return;
      lastDraw = now;

      const t = clock.getElapsedTime();
      const energy = Math.min(1, (motionIntensityRef?.current || 0) / 100);
      const amp = 0.24 + energy * 0.52;
      const speed = 1.0 + energy * 1.4;

      const posAttr = geometry.attributes.position;
      for (let i = 0; i < count; i++) {
        const bx = baseCoords[i * 2];
        const bz = baseCoords[i * 2 + 1];
        const wave =
          Math.sin(bx * 0.55 + t * speed) * amp +
          Math.cos(bz * 0.6 + t * speed * 0.8) * amp * 0.7;
        posAttr.array[i * 3 + 1] = -1.6 + wave;
      }
      posAttr.needsUpdate = true;

      camera.position.x += (mouse.x * 0.75 - camera.position.x) * 0.03;
      camera.position.y += (2.2 - mouse.y * 0.35 - camera.position.y) * 0.03;
      camera.lookAt(0, -0.6, -1.5);

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", onResize);
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [motionIntensityRef]);

  return (
    <div
      ref={mountRef}
      aria-hidden="true"
      className="fixed inset-0 -z-10 pointer-events-none opacity-85"
    />
  );
}
