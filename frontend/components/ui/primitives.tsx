"use client";

import React from "react";
import { AlertCircle, CheckCircle2, Info } from "lucide-react";
import { cn } from "@/lib/utils";

export function Card({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-lg border border-slate-200/90 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.03)]",
        className
      )}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  description,
  action,
  className,
}: {
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col gap-1.5 border-b border-slate-100 px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between",
        className
      )}
    >
      <div className="min-w-0">
        <h2 className="text-sm font-semibold tracking-tight text-slate-900">
          {title}
        </h2>
        {description && (
          <p className="mt-0.5 text-xs text-slate-500">{description}</p>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function CardContent({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return <div className={cn("p-5", className)}>{children}</div>;
}

export function Badge({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium tracking-tight",
        className
      )}
    >
      {children}
    </span>
  );
}

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "outline" | "ghost";
  size?: "sm" | "md" | "lg";
}

export function Button({
  variant = "primary",
  size = "md",
  className,
  children,
  ...props
}: ButtonProps) {
  const variants = {
    primary:
      "bg-blue-700 text-white hover:bg-blue-800 disabled:bg-blue-300 shadow-[0_1px_2px_rgba(15,23,42,0.06)]",
    secondary:
      "bg-slate-900 text-white hover:bg-slate-800 disabled:bg-slate-400",
    outline:
      "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 hover:border-slate-300 disabled:opacity-50",
    ghost: "text-slate-600 hover:bg-slate-100 hover:text-slate-900",
  };
  const sizes = {
    sm: "h-8 px-3 text-xs",
    md: "h-9 px-3.5 text-sm",
    lg: "h-10 px-5 text-sm",
  };

  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 disabled:cursor-not-allowed",
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={cn("animate-pulse rounded-md bg-slate-200/70", className)}
      aria-hidden="true"
    />
  );
}

export function AlertBanner({
  tone = "info",
  title,
  message,
  className,
}: {
  tone?: "info" | "warning" | "error" | "success";
  title?: string;
  message: string;
  className?: string;
}) {
  const styles = {
    info: "border-slate-200 bg-slate-50 text-slate-700",
    warning: "border-amber-200/90 bg-amber-50/70 text-amber-900",
    error: "border-rose-200/90 bg-rose-50/70 text-rose-900",
    success: "border-emerald-200/90 bg-emerald-50/70 text-emerald-900",
  };
  const iconColors = {
    info: "text-blue-700",
    warning: "text-amber-700",
    error: "text-rose-700",
    success: "text-emerald-700",
  };
  const Icon =
    tone === "error" || tone === "warning"
      ? AlertCircle
      : tone === "success"
      ? CheckCircle2
      : Info;

  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={cn(
        "flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs",
        styles[tone],
        className
      )}
    >
      <Icon className={cn("mt-0.5 h-4 w-4 shrink-0", iconColors[tone])} />
      <div className="space-y-0.5">
        {title && <p className="font-semibold text-slate-900">{title}</p>}
        <p className="leading-relaxed">{message}</p>
      </div>
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/40 px-6 py-10 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-500">
        <Icon className="h-4 w-4" />
      </div>
      <h3 className="mt-3 text-sm font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function InfoTooltip({ text }: { text: string }) {
  return (
    <span
      title={text}
      aria-label={text}
      className="inline-flex cursor-help items-center text-slate-400 hover:text-slate-600"
    >
      <Info className="h-3.5 w-3.5" />
    </span>
  );
}
