import React from "react";

export function ConfusionMatrixCard({
  title,
  matrix,
}: {
  title: string;
  matrix: { tn: number; fp: number; fn: number; tp: number };
}) {
  const total = matrix.tn + matrix.fp + matrix.fn + matrix.tp;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <span className="text-xs text-slate-500">N = {total}</span>
      </div>
      <div className="grid grid-cols-3 gap-2 text-center text-xs">
        <div />
        <div className="font-semibold text-slate-600">Pred: Legit (0)</div>
        <div className="font-semibold text-slate-600">Pred: Phish (1)</div>

        <div className="flex items-center justify-end pr-2 font-semibold text-slate-600">
          True: Legit (0)
        </div>
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
          <div className="text-lg font-bold text-emerald-900">{matrix.tn}</div>
          <div className="text-[11px] text-emerald-700">True Neg (TN)</div>
        </div>
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3">
          <div className="text-lg font-bold text-amber-900">{matrix.fp}</div>
          <div className="text-[11px] text-amber-700">False Pos (FP)</div>
        </div>

        <div className="flex items-center justify-end pr-2 font-semibold text-slate-600">
          True: Phish (1)
        </div>
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-3">
          <div className="text-lg font-bold text-rose-900">{matrix.fn}</div>
          <div className="text-[11px] text-rose-700">False Neg (FN)</div>
        </div>
        <div className="rounded-lg border border-blue-200 bg-blue-50 p-3">
          <div className="text-lg font-bold text-blue-900">{matrix.tp}</div>
          <div className="text-[11px] text-blue-700">True Pos (TP)</div>
        </div>
      </div>
    </div>
  );
}
