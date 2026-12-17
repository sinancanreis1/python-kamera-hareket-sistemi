import React from "react";
import { cva } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold transition-colors tabular-nums",
  {
    variants: {
      variant: {
        default: "border-white/10 bg-white/[0.05] text-slate-300",
        active: "border-primary/50 bg-primary/15 text-teal-200",
        warn: "border-amber-400/50 bg-amber-400/15 text-amber-200",
        danger: "border-red-500/60 bg-red-500/20 text-red-200",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export function Badge({ className, variant, ...props }) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
