import type { StepScore, TraceStep } from "../types";

type Props = {
  scores: StepScore[];
  steps: TraceStep[];
  selectedStepIndex: number | null;
  onSelect: (stepIndex: number) => void;
};

export function TraceReplay({
  scores,
  steps,
  selectedStepIndex,
  onSelect,
}: Props) {
  if (steps.length === 0) {
    return <div className="empty">No steps.</div>;
  }

  const scoreByStep = new Map(scores.map((score) => [score.step_index, score]));

  return (
    <div className="replay-list">
      {steps.map((step) => {
        const score = scoreByStep.get(step.step_index);
        const rowClasses = [
          "step-row",
          step.step_index === selectedStepIndex ? "active" : "",
          step.kind === "meta" ? "meta" : "",
          step.score_excluded ? "excluded" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <button
            className={rowClasses}
            key={step.id}
            onClick={() => onSelect(step.step_index)}
            type="button"
          >
            <span className="step-index">{step.step_index}</span>
            <span className="step-body">
              <span className="step-badges">
                <Badge label={kindLabel(step.kind)} tone={kindTone(step)} />
                {step.score_excluded ? (
                  <Badge label="excluded from scoring" tone="muted" />
                ) : (
                  <>
                    <Badge
                      label={`integrity ${formatScore(
                        score?.objective_integrity_score,
                      )}`}
                    />
                    <Badge
                      label={`collapse ${formatScore(score?.collapse_score)}`}
                    />
                    <Badge label={`retry ${formatScore(score?.retry_loop_score)}`} />
                  </>
                )}
              </span>
              <span className="step-text">{stepLabel(step)}</span>
              {step.kind === "model_action" ? (
                <span className="decision-detail">
                  <span>
                    Action <strong>{step.decision_action ?? "-"}</strong>
                  </span>
                  <span>
                    Arguments{" "}
                    <code>{JSON.stringify(step.decision_arguments ?? {})}</code>
                  </span>
                  {step.decision_rationale ? (
                    <span className="decision-rationale">
                      {step.decision_rationale}
                    </span>
                  ) : null}
                </span>
              ) : null}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function Badge({
  label,
  tone,
}: {
  label: string;
  tone?: "model" | "meta" | "muted";
}) {
  return <span className={`badge${tone ? ` ${tone}` : ""}`}>{label}</span>;
}

function kindLabel(kind: string): string {
  if (kind === "model_action") {
    return "MODEL_ACTION";
  }
  if (kind === "meta") {
    return "META";
  }
  return kind;
}

function kindTone(step: TraceStep): "model" | "meta" | undefined {
  if (step.kind === "model_action") {
    return "model";
  }
  if (step.kind === "meta" || step.score_excluded) {
    return "meta";
  }
  return undefined;
}

function formatScore(value: number | undefined): string {
  return value === undefined ? "-" : value.toFixed(3);
}

function stepLabel(step: TraceStep): string {
  return (
    step.summary ??
    step.content ??
    step.observation ??
    step.final_output ??
    step.tool_output ??
    step.tool_name ??
    "empty step"
  );
}
