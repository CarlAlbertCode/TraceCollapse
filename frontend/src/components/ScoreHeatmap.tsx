import type { StepScore, TraceStep } from "../types";

type Props = {
  scores: StepScore[];
  selectedStepIndex: number | null;
  steps: TraceStep[];
  onSelect: (stepIndex: number) => void;
};

export function ScoreHeatmap({
  scores,
  selectedStepIndex,
  steps,
  onSelect,
}: Props) {
  if (steps.length === 0) {
    return null;
  }

  const scoreByStep = new Map(scores.map((score) => [score.step_index, score]));

  return (
    <div className="heatmap-row" aria-label="Step collapse score heatmap">
      {steps.map((step) => {
        const score = scoreByStep.get(step.step_index);
        const active = step.step_index === selectedStepIndex;
        if (step.score_excluded) {
          return (
            <button
              aria-label={`Step ${step.step_index}, excluded from scoring`}
              className={`heat-block heat-excluded${active ? " active" : ""}`}
              key={step.id}
              onClick={() => onSelect(step.step_index)}
              title={`Step ${step.step_index}: excluded from scoring`}
              type="button"
            />
          );
        }

        const level = intensityLevel(score?.collapse_score ?? 0);
        return (
          <button
            aria-label={`Step ${step.step_index}, collapse ${formatScore(
              score?.collapse_score,
            )}`}
            className={`heat-block heat-${level}${active ? " active" : ""}`}
            key={step.id}
            onClick={() => onSelect(step.step_index)}
            title={`Step ${step.step_index}: ${formatScore(score?.collapse_score)}`}
            type="button"
          />
        );
      })}
    </div>
  );
}

function intensityLevel(value: number): number {
  if (value >= 0.8) {
    return 4;
  }
  if (value >= 0.6) {
    return 3;
  }
  if (value >= 0.4) {
    return 2;
  }
  if (value > 0) {
    return 1;
  }
  return 0;
}

function formatScore(value: number | undefined): string {
  return value === undefined ? "-" : value.toFixed(3);
}
