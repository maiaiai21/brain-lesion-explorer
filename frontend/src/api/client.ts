import type {
  SampleItem,
  SimulateRequest,
  SimulateResponse,
  SweepRequest,
  SweepResponse,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: {
      "Content-Type": "application/json",
    },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export async function fetchSamples(limit = 12): Promise<SampleItem[]> {
  const data = await requestJson<{ samples: SampleItem[] }>(
    `/api/samples?limit=${limit}`
  );
  return data.samples;
}

export async function simulateLesion(
  payload: SimulateRequest
): Promise<SimulateResponse> {
  return requestJson<SimulateResponse>("/api/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function runSweep(payload: SweepRequest): Promise<SweepResponse> {
  return requestJson<SweepResponse>("/api/sweep", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

