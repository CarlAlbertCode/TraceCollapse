import type { RunSummary } from "../types";

type Props = {
  runs: RunSummary[];
  selectedRunId: string | null;
  onSelect: (runId: string) => void;
};

export function RunList({ runs, selectedRunId, onSelect }: Props) {
  if (runs.length === 0) {
    return <div className="empty">No runs imported.</div>;
  }

  return (
    <div className="run-list">
      {runs.map((run) => (
        <button
          className={run.id === selectedRunId ? "run-row active" : "run-row"}
          key={run.id}
          onClick={() => onSelect(run.id)}
          type="button"
        >
          <span className="run-title">{run.title}</span>
          <span className="run-meta">
            {run.step_count} steps
            {run.source ? ` / ${run.source}` : ""}
          </span>
        </button>
      ))}
    </div>
  );
}
