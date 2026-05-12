import type {
  AppConfig,
  CollapseEvent,
  RunDetail,
  RunSummary,
  StepScore,
} from "./types";

const API_BASE = import.meta.env.VITE_API_URL ?? "/api";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...options?.headers,
      },
      ...options,
    });
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error(
        `Failed to reach backend at ${API_BASE}. Check that FastAPI is running on port 8000 and that the browser can access that address.`,
      );
    }
    throw error;
  }

  if (!response.ok) {
    throw new Error(
      (await responseMessage(response)) || `Request failed: ${response.status}`,
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json() as Promise<T>;
}

export function fetchRuns(): Promise<RunSummary[]> {
  return request<RunSummary[]>("/runs");
}

export function fetchRun(runId: string): Promise<RunDetail> {
  return request<RunDetail>(`/runs/${runId}`);
}

export function fetchScores(runId: string): Promise<StepScore[]> {
  return request<StepScore[]>(`/runs/${runId}/scores`);
}

export function fetchEvents(runId: string): Promise<CollapseEvent[]> {
  return request<CollapseEvent[]>(`/runs/${runId}/events`);
}

export function fetchConfig(): Promise<AppConfig> {
  return request<AppConfig>("/config");
}

export function importTrace(trace: unknown): Promise<RunDetail> {
  return request<RunDetail>("/runs/import", {
    method: "POST",
    body: JSON.stringify(trace),
  });
}

export function runDeterministicDemo(): Promise<RunDetail> {
  return request<RunDetail>("/runs/demo/deterministic", { method: "POST" });
}

export function runLangGraphDemo(): Promise<RunDetail> {
  return request<RunDetail>("/runs/demo/langgraph", { method: "POST" });
}

export function runOllamaDemo(model: string): Promise<RunDetail> {
  return request<RunDetail>("/runs/demo/ollama", {
    method: "POST",
    body: JSON.stringify({ model }),
  });
}

export function removeRun(runId: string): Promise<void> {
  return request<void>(`/runs/${runId}`, { method: "DELETE" });
}

async function responseMessage(response: Response): Promise<string> {
  const text = await response.text();
  if (!text) {
    return "";
  }
  try {
    const payload = JSON.parse(text) as { detail?: unknown };
    if (typeof payload.detail === "string") {
      return payload.detail;
    }
  } catch {
    return text;
  }
  return text;
}
