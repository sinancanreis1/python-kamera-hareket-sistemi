import React from "react";
import { cva } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl text-xs font-semibold transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 active:scale-[0.97]",
  {
    variants: {
      variant: {
        default:
          "bg-primary text-primary-foreground shadow-[0_0_24px_-4px_rgba(20,210,180,0.55)] hover:bg-primary/90",
        secondary:
          "bg-secondary/90 text-secondary-foreground border border-white/10 hover:border-primary/50 hover:bg-secondary",
        outline:
          "border border-white/15 bg-white/[0.03] text-foreground hover:border-primary/50 hover:bg-white/[0.07]",
        active:
          "border border-primary/60 bg-primary/15 text-teal-200 shadow-[0_0_18px_-6px_rgba(20,210,180,0.6)] hover:bg-primary/20",
        destructive:
          "border border-red-500/50 bg-red-500/20 text-red-200 hover:bg-red-500/30",
        warning:
          "border border-amber-400/60 bg-amber-400/20 text-amber-200 hover:bg-amber-400/30",
        ghost: "text-muted-foreground hover:text-foreground hover:bg-white/[0.06]",
      },
      size: {
        default: "h-9 px-3.5",
        sm: "h-8 px-2.5 text-[11px]",
        lg: "h-11 px-6 text-sm rounded-2xl",
        icon: "h-9 w-9",
      },
    },
    defaultVariants: {
      variant: "secondary",
      size: "default",
    },
  }
);

export const Button = React.forwardRef(
  ({ className, variant, size, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  )
);
Button.displayName = "Button";
