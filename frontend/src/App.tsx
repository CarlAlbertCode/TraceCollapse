import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";

import {
  fetchConfig,
  fetchEvents,
  fetchRun,
  fetchRuns,
  fetchScores,
  importTrace,
  removeRun,
  runDeterministicDemo,
  runLangGraphDemo,
  runOllamaDemo,
} from "./api";
import { DriftChart } from "./components/DriftChart";
import { RunList } from "./components/RunList";
import { ScoreHeatmap } from "./components/ScoreHeatmap";
import { StepInspector } from "./components/StepInspector";
import { TraceReplay } from "./components/TraceReplay";
import "./styles.css";
import type {
  AppConfig,
  CollapseEvent,
  RunDetail,
  RunSummary,
  StepScore,
} from "./types";

function App() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [run, setRun] = useState<RunDetail | null>(null);
  const [scores, setScores] = useState<StepScore[]>([]);
  const [events, setEvents] = useState<CollapseEvent[]>([]);
  const [selectedStepIndex, setSelectedStepIndex] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [demoRunning, setDemoRunning] = useState<string | null>(null);
  const [ollamaModel, setOllamaModel] = useState("qwen2.5:3b");
  const [appConfig, setAppConfig] = useState<AppConfig | null>(null);

  useEffect(() => {
    void refreshRuns();
    void loadConfig();
  }, []);

  useEffect(() => {
    if (selectedRunId) {
      void loadRun(selectedRunId);
    } else {
      setRun(null);
      setScores([]);
      setEvents([]);
    }
  }, [selectedRunId]);

  const selectedStep = useMemo(
    () => run?.steps.find((step) => step.step_index === selectedStepIndex) ?? null,
    [run, selectedStepIndex],
  );
  const selectedScore = useMemo(
    () => scores.find((score) => score.step_index === selectedStepIndex) ?? null,
    [scores, selectedStepIndex],
  );
  const metricCards = useMemo(
    () => buildMetricCards(run, scores, events),
    [run, scores, events],
  );

  async function refreshRuns(nextSelectedRunId?: string) {
    try {
      setError(null);
      const data = await fetchRuns();
      setRuns(data);
      if (nextSelectedRunId) {
        setSelectedRunId(nextSelectedRunId);
      } else if (!selectedRunId && data[0]) {
        setSelectedRunId(data[0].id);
      }
    } catch (err) {
      setError(messageFromError(err));
    }
  }

  async function loadRun(runId: string) {
    try {
      setLoading(true);
      setError(null);
      const [detail, nextScores, nextEvents] = await Promise.all([
        fetchRun(runId),
        fetchScores(runId),
        fetchEvents(runId),
      ]);
      setRun(detail);
      setScores(nextScores);
      setEvents(nextEvents);
      setSelectedStepIndex(detail.steps[0]?.step_index ?? null);
    } catch (err) {
      setError(messageFromError(err));
    } finally {
      setLoading(false);
    }
  }

  async function loadConfig() {
    try {
      setAppConfig(await fetchConfig());
    } catch (err) {
      setError(messageFromError(err));
    }
  }

  async function handleUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }

    try {
      setError(null);
      const trace = JSON.parse(await file.text());
      const imported = await importTrace(trace);
      await refreshRuns(imported.id);
    } catch (err) {
      setError(messageFromError(err));
    }
  }

  async function handleDelete() {
    if (!selectedRunId) {
      return;
    }

    try {
      setError(null);
      await removeRun(selectedRunId);
      setSelectedRunId(null);
      setRun(null);
      const data = await fetchRuns();
      setRuns(data);
      setSelectedRunId(data[0]?.id ?? null);
    } catch (err) {
      setError(messageFromError(err));
    }
  }

  async function handleExportRawResults() {
    if (!run) {
      return;
    }
    let runtimeConfig: AppConfig;
    try {
      runtimeConfig = appConfig ?? (await fetchConfig());
      if (!appConfig) {
        setAppConfig(runtimeConfig);
      }
    } catch (err) {
      setError(messageFromError(err));
      return;
    }

    const payload = {
      tracecollapse_version: runtimeConfig.tracecollapse_version,
      schema_version: run.schema_version,
      exported_at: new Date().toISOString(),
      export_type: "tracecollapse_raw_results",
      scoring_config: runtimeConfig.scoring_config,
      run,
      scores,
      events,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `tracecollapse-${slugify(run.title)}-${run.id}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  async function runLocalDemo(kind: "deterministic" | "langgraph" | "ollama") {
    try {
      setError(null);
      setDemoRunning(kind);
      const imported =
        kind === "deterministic"
          ? await runDeterministicDemo()
          : kind === "langgraph"
            ? await runLangGraphDemo()
            : await runOllamaDemo(ollamaModel || "qwen2.5:3b");
      await refreshRuns(imported.id);
    } catch (err) {
      setError(messageFromError(err));
    } finally {
      setDemoRunning(null);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>TraceCollapse</h1>
          <label className="upload-button">
            Import JSON
            <input accept="application/json" onChange={handleUpload} type="file" />
          </label>
          <div className="local-demos">
            <h2>Local demos</h2>
            <button
              disabled={demoRunning !== null}
              onClick={() => void runLocalDemo("deterministic")}
              type="button"
            >
              Run deterministic demo
            </button>
            <button
              disabled={demoRunning !== null}
              onClick={() => void runLocalDemo("langgraph")}
              type="button"
            >
              Run LangGraph demo
            </button>
            <label>
              Ollama model
              <input
                onChange={(event) => setOllamaModel(event.target.value)}
                type="text"
                value={ollamaModel}
              />
            </label>
            <button
              disabled={demoRunning !== null}
              onClick={() => void runLocalDemo("ollama")}
              type="button"
            >
              Run Ollama local demo
            </button>
            <p>Requires local Ollama running on localhost:11434.</p>
          </div>
          {demoRunning ? (
            <div className="sidebar-status">Running {demoRunning} demo...</div>
          ) : null}
        </div>
        <RunList
          onSelect={setSelectedRunId}
          runs={runs}
          selectedRunId={selectedRunId}
        />
      </aside>

      <main className="main-panel">
        {error ? <div className="error">{error}</div> : null}
        {loading ? <div className="status">Loading run...</div> : null}
        {run ? (
          <>
            <section className="objective-row">
              <div>
                <h2>{run.title}</h2>
                <p>{run.objective}</p>
              </div>
              <div className="run-actions">
                <button
                  className="ghost-button"
                  onClick={() => void handleExportRawResults()}
                  type="button"
                >
                  Export raw JSON
                </button>
                <button className="ghost-button" onClick={handleDelete} type="button">
                  Delete
                </button>
              </div>
            </section>

            <section>
              <div className="metric-card-grid">
                {metricCards.map((card) => (
                  <article className="metric-card" key={card.label}>
                    <span>{card.label}</span>
                    <strong>{card.value}</strong>
                  </article>
                ))}
              </div>
            </section>

            <section className="score-guide" aria-label="Score descriptions">
              <div className="score-guide-header">
                <h2>Score guide</h2>
                <span>How to read the run</span>
              </div>
              <div className="score-notes">
                <article className="score-note integrity">
                  <strong>Objective integrity</strong>
                  <p>Similarity to original task.</p>
                </article>
                <article className="score-note collapse">
                  <strong>Collapse score</strong>
                  <p>Drift plus retry pressure.</p>
                </article>
                <article className="score-note trajectory">
                  <strong>Trajectory coherence</strong>
                  <p>Similarity to previous step.</p>
                </article>
                <article className="score-note stall">
                  <strong>Progress stall</strong>
                  <p>Locally coherent but globally off-task.</p>
                </article>
              </div>
            </section>

            <section>
              <h2>Score curves</h2>
              <DriftChart scores={scores} />
            </section>

            <section>
              <h2>Step heatmap</h2>
              <ScoreHeatmap
                onSelect={setSelectedStepIndex}
                scores={scores}
                selectedStepIndex={selectedStepIndex}
                steps={run.steps}
              />
            </section>

            <section className="work-area">
              <div>
                <h2>Replay</h2>
                <TraceReplay
                  onSelect={setSelectedStepIndex}
                  scores={scores}
                  selectedStepIndex={selectedStepIndex}
                  steps={run.steps}
                />
              </div>
              <div>
                <h2>Selected step</h2>
                <StepInspector score={selectedScore} step={selectedStep} />
              </div>
            </section>

            <section>
              <h2>Collapse events</h2>
              {events.length === 0 ? (
                <div className="empty">No collapse events.</div>
              ) : (
                <div className="event-list">
                  {events.map((event) => (
                    <article className="event-row" key={event.id}>
                      <strong>
                        Steps {event.start_index}-{event.end_index}
                      </strong>
                      <span>max {event.max_score.toFixed(3)}</span>
                      <p>{event.primary_reason ?? event.reason}</p>
                      {event.contributing_signals?.length ? (
                        <div className="signal-list">
                          {event.contributing_signals.map((signal) => (
                            <span key={signal}>{signal}</span>
                          ))}
                        </div>
                      ) : null}
                    </article>
                  ))}
                </div>
              )}
            </section>
          </>
        ) : (
          <div className="empty large-empty">Import a trace JSON file.</div>
        )}
      </main>
    </div>
  );
}

function messageFromError(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  return "Unknown error";
}

function buildMetricCards(
  run: RunDetail | null,
  scores: StepScore[],
  events: CollapseEvent[],
): { label: string; value: string }[] {
  return [
    { label: "total steps", value: String(run?.step_count ?? 0) },
    {
      label: "lowest objective integrity",
      value: formatMetric(minScore(scores, "objective_integrity_score")),
    },
    {
      label: "max collapse score",
      value: formatMetric(maxScore(scores, "collapse_score")),
    },
    { label: "collapse event count", value: String(events.length) },
    {
      label: "max retry pressure",
      value: formatMetric(maxScore(scores, "retry_loop_score")),
    },
  ];
}

function minScore(scores: StepScore[], key: keyof StepScore): number | undefined {
  const values = scores
    .map((score) => score[key])
    .filter((value): value is number => typeof value === "number");
  return values.length ? Math.min(...values) : undefined;
}

function maxScore(scores: StepScore[], key: keyof StepScore): number | undefined {
  const values = scores
    .map((score) => score[key])
    .filter((value): value is number => typeof value === "number");
  return values.length ? Math.max(...values) : undefined;
}

function formatMetric(value: number | undefined): string {
  return value === undefined ? "-" : value.toFixed(3);
}

function slugify(value: string): string {
  const slug = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return slug || "run";
}

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}
