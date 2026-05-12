import type { StepScore, TraceStep } from "../types";

type Props = {
  step: TraceStep | null;
  score: StepScore | null;
};

const METRIC_DESCRIPTIONS: Record<string, string> = {
  "objective integrity": "Similarity to original task.",
  "collapse score": "Drift plus retry pressure.",
  "trajectory coherence": "Similarity to previous step.",
  "progress stall": "Locally coherent but globally off-task.",
};

export function StepInspector({ step, score }: Props) {
  if (!step) {
    return <div className="empty">Select a step.</div>;
  }

  return (
    <div className="inspector">
      <div className="inspector-header">
        <h2>Step {step.step_index}</h2>
        <span>{step.kind}</span>
      </div>
      {step.score_excluded ? (
        <div className="not-scored">
          <strong>Not scored</strong>
          <p>
            {step.score_exclusion_reason ??
              "This step is visible in replay but excluded from scoring."}
          </p>
        </div>
      ) : (
        <dl className="metrics">
          <Metric
            label="objective integrity"
            value={score?.objective_integrity_score}
          />
          <Metric label="semantic drift" value={score?.semantic_drift} />
          <Metric
            label="trajectory coherence"
            value={score?.trajectory_coherence}
          />
          <Metric label="topic shift" value={score?.topic_shift_score} />
          <Metric label="rolling integrity" value={score?.rolling_integrity} />
          <Metric
            label="degradation velocity"
            value={score?.degradation_velocity}
          />
          <Metric
            label="cumulative drift area"
            value={score?.cumulative_drift_area}
          />
          <Metric label="retry pressure" value={score?.retry_loop_score} />
          <Metric label="progress stall" value={score?.progress_stall_score} />
          <Metric label="collapse score" value={score?.collapse_score} />
        </dl>
      )}
      <div className="field-grid">
        <TextField label="Exclusion reason" value={step.score_exclusion_reason} />
        <TextField label="Decision action" value={step.decision_action} />
        <JsonField label="Decision arguments" value={step.decision_arguments} />
        <TextField label="Decision rationale" value={step.decision_rationale} />
        <TextField label="Role" value={step.role} />
        <TextField label="Content" value={step.content} />
        <TextField label="Tool" value={step.tool_name} />
        <JsonField label="Tool input" value={step.tool_input} />
        <TextField label="Tool output" value={step.tool_output} />
        <TextField label="Observation" value={step.observation} />
        <TextField label="Summary" value={step.summary} />
        <TextField label="Final output" value={step.final_output} />
      </div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: number | undefined }) {
  const description = METRIC_DESCRIPTIONS[label];

  return (
    <div>
      <dt>{label}</dt>
      <dd>{value === undefined ? "-" : value.toFixed(3)}</dd>
      {description ? <p>{description}</p> : null}
    </div>
  );
}

function TextField({ label, value }: { label: string; value: string | null }) {
  if (!value) {
    return null;
  }
  return (
    <section>
      <h3>{label}</h3>
      <p>{value}</p>
    </section>
  );
}

function JsonField({ label, value }: { label: string; value: unknown | null }) {
  if (value === null || value === undefined) {
    return null;
  }
  return (
    <section>
      <h3>{label}</h3>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </section>
  );
}
