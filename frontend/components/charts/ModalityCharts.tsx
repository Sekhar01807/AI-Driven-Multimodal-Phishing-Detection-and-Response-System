"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AnalysisResponse, FeatureContribution } from "@/types/api";
import { formatScore } from "@/lib/utils";

export function ModalityComparisonChart({
  analysis,
}: {
  analysis: AnalysisResponse;
}) {
  const data = [
    {
      name: "URL (w=0.45)",
      score: analysis.modalities.url?.available
        ? Number((analysis.modalities.url.score ?? 0).toFixed(4))
        : 0,
      threshold: analysis.modalities.url?.threshold ?? 0.55,
      available: analysis.modalities.url?.available ?? false,
      contribution: analysis.fusion.contributions?.url ?? null,
    },
    {
      name: "HTML (w=0.25)",
      score: analysis.modalities.html?.available
        ? Number((analysis.modalities.html.score ?? 0).toFixed(4))
        : 0,
      threshold: analysis.modalities.html?.threshold ?? 0.37,
      available: analysis.modalities.html?.available ?? false,
      contribution: analysis.fusion.contributions?.html ?? null,
    },
    {
      name: "Visual (w=0.30)",
      score: analysis.modalities.visual?.available
        ? Number((analysis.modalities.visual.score ?? 0).toFixed(4))
        : 0,
      threshold: analysis.modalities.visual?.threshold ?? 0.4,
      available: analysis.modalities.visual?.available ?? false,
      contribution: analysis.fusion.contributions?.visual ?? null,
    },
  ];

  if (analysis.fusion.available && analysis.fusion.model_score !== null) {
    data.push({
      name: "Late Fusion",
      score: Number(analysis.fusion.model_score.toFixed(4)),
      threshold: analysis.fusion.threshold ?? 0.39,
      available: true,
      contribution: analysis.fusion.model_score,
    });
  }

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 12, right: 20, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#475569" }} />
          <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#475569" }} />
          <Tooltip
            formatter={(val: number, _name, props) => {
              const item = props?.payload;
              if (!item?.available) return ["Not submitted", "Status"];
              return [formatScore(val), "Model Score"];
            }}
          />
          <ReferenceLine
            y={0.39}
            stroke="#0f766e"
            strokeDasharray="4 4"
            label={{
              value: "Fusion T*=0.39",
              position: "insideTopRight",
              fill: "#0f766e",
              fontSize: 11,
            }}
          />
          <Bar dataKey="score" radius={[6, 6, 0, 0]}>
            {data.map((entry, idx) => (
              <Cell
                key={idx}
                fill={
                  !entry.available
                    ? "#cbd5e1"
                    : entry.name === "Late Fusion"
                    ? "#0f766e"
                    : "#1d4ed8"
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ShapContributionChart({
  contributions,
  modalityLabel,
}: {
  contributions: FeatureContribution[];
  modalityLabel: string;
}) {
  if (!contributions || contributions.length === 0) {
    return (
      <p className="py-6 text-center text-xs text-slate-500">
        No TreeSHAP feature contributions available for {modalityLabel}.
      </p>
    );
  }

  const chartData = [...contributions]
    .slice(0, 8)
    .reverse()
    .map((c) => ({
      feature: c.feature_name,
      contribution: Number(c.contribution.toFixed(5)),
      value: c.feature_value,
    }));

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 6, right: 24, left: 20, bottom: 6 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" tick={{ fontSize: 11, fill: "#475569" }} />
          <YAxis
            type="category"
            dataKey="feature"
            width={145}
            tick={{ fontSize: 11, fill: "#334155" }}
          />
          <Tooltip
            formatter={(val: number) => [
              `${val >= 0 ? "+" : ""}${val.toFixed(5)}`,
              "SHAP Contribution",
            ]}
          />
          <ReferenceLine x={0} stroke="#64748b" />
          <Bar dataKey="contribution" radius={[0, 4, 4, 0]}>
            {chartData.map((entry, idx) => (
              <Cell
                key={idx}
                fill={entry.contribution >= 0 ? "#be123c" : "#0f766e"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
