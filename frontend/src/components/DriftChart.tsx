import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { StepScore } from "../types";

type Props = {
  scores: StepScore[];
};

const LABELS: Partial<Record<keyof StepScore, string>> = {
  objective_integrity_score: "Objective integrity",
  semantic_drift: "Semantic drift",
  collapse_score: "Collapse score",
  trajectory_coherence: "Trajectory coherence",
  topic_shift_score: "Topic shift",
  rolling_integrity: "Rolling integrity",
};

export function DriftChart({ scores }: Props) {
  if (scores.length === 0) {
    return <div className="empty chart-empty">No scores.</div>;
  }

  return (
    <div className="chart-stack">
      <p className="chart-note">
        Gray/meta steps are visible but excluded from scoring.
      </p>
      <ScoreLineChart
        lines={[
          ["objective_integrity_score", "#166534"],
          ["semantic_drift", "#92400e"],
          ["collapse_score", "#b91c1c"],
        ]}
        scores={scores}
      />
      <ScoreLineChart
        lines={[
          ["trajectory_coherence", "#1d4ed8"],
          ["topic_shift_score", "#7c3aed"],
          ["rolling_integrity", "#047857"],
          ["collapse_score", "#b91c1c"],
        ]}
        scores={scores}
      />
    </div>
  );
}

type LineSpec = [keyof StepScore, string];

function ScoreLineChart({
  lines,
  scores,
}: {
  lines: LineSpec[];
  scores: StepScore[];
}) {
  return (
    <div className="chart-wrap">
      <ResponsiveContainer height={240} width="100%">
        <LineChart data={scores} margin={{ top: 8, right: 20, left: 0, bottom: 8 }}>
          <CartesianGrid stroke="#e5e7eb" vertical={false} />
          <XAxis dataKey="step_index" tickLine={false} />
          <YAxis domain={["auto", "auto"]} tickLine={false} width={36} />
          <Tooltip formatter={(value) => Number(value).toFixed(3)} />
          <Legend />
          {lines.map(([key, stroke]) => (
            <Line
              dataKey={key}
              dot={false}
              key={key}
              name={LABELS[key] ?? key}
              stroke={stroke}
              strokeWidth={2}
              type="monotone"
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
