import React from "react";
import { cn } from "@/lib/utils";

export function Slider({ className, value, min = 0, max = 100, step = 1, onChange, ...props }) {
  const pct = ((Number(value) - Number(min)) / Math.max(1e-6, Number(max) - Number(min))) * 100;
  return (
    <div className={cn("relative flex items-center w-full h-5", className)}>
      <div className="w-full h-1.5 rounded-full bg-white/10 overflow-hidden pointer-events-none">
        <div
          className="h-full rounded-full bg-gradient-to-r from-teal-400 to-cyan-400 transition-[width] duration-75"
          style={{ width: `${Math.max(0, Math.min(100, pct))}%` }}
        />
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange?.(Number(e.target.value))}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        {...props}
      />
      <div
        className="pointer-events-none absolute w-3.5 h-3.5 rounded-full bg-white border-2 border-teal-400 shadow-md -translate-x-1/2 transition-[left] duration-75"
        style={{ left: `${Math.max(0, Math.min(100, pct))}%` }}
      />
    </div>
  );
}
