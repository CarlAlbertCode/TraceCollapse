export type TraceStep = {
  id: number;
  run_id: string;
  step_index: number;
  kind: string;
  role: string | null;
  content: string | null;
  tool_name: string | null;
  tool_input: unknown | null;
  tool_output: string | null;
  observation: string | null;
  summary: string | null;
  retry_of: number | null;
  final_output: string | null;
  timestamp: string | null;
  score_excluded: boolean;
  score_exclusion_reason: string | null;
  decision_action: string | null;
  decision_arguments: Record<string, unknown> | null;
  decision_rationale: string | null;
};

export type RunSummary = {
  id: string;
  schema_version: string;
  title: string;
  objective: string;
  source: string | null;
  imported_at: string;
  step_count: number;
};

export type RunDetail = RunSummary & {
  steps: TraceStep[];
};

export type StepScore = {
  step_index: number;
  objective_integrity_score: number;
  semantic_drift: number;
  local_delta: number;
  trajectory_coherence?: number;
  topic_shift_score?: number;
  rolling_integrity?: number;
  degradation_velocity?: number;
  cumulative_drift_area?: number;
  retry_loop_score: number;
  progress_stall_score?: number;
  collapse_score: number;
};

export type CollapseEvent = {
  id: number;
  run_id: string;
  start_index: number;
  end_index: number;
  max_score: number;
  reason: string;
  primary_reason?: string;
  contributing_signals?: string[];
};

export type AppConfig = {
  tracecollapse_version: string;
  schema_version: string;
  scoring_config: {
    embedding_model: string;
    collapse_threshold: number;
    min_collapse_steps: number;
    score_excluded_steps: boolean;
    collapse_score_weights: Record<string, number>;
  };
};
