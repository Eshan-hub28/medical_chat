import type {
  CalculatorInfo,
  CalculatorOutput,
  CitationMetadata,
  ClinicalSpecialty,
  HonestyFlag,
  OrchestratorResponse,
  PatientContext,
  RedFlagAlert,
  ReviewerDoctorProfile,
} from "@/lib/clinical-types";

export interface StreamCallbacks {
  onRedFlag?: (alert: RedFlagAlert) => void;
  onToken?: (text: string) => void;
  onCitations?: (citations: CitationMetadata[]) => void;
  onHonestyFlags?: (flags: HonestyFlag[]) => void;
  onDone?: (meta: {
    index_version: string;
    fallback_used: boolean;
    latency_ms: number;
  }) => void;
}

/**
 * Formats non-identifying clinical patient context for the LLM prompt ONLY
 * (never written to non-PHI audit logs).
 */
export function formatPatientContextPrefix(ctx: PatientContext): string {
  const parts: string[] = [];
  if (ctx.age.trim()) parts.push(`Age ${ctx.age.trim()}y`);
  if (ctx.sex) parts.push(`Sex ${ctx.sex}`);
  if (ctx.weight_kg.trim()) parts.push(`Weight ${ctx.weight_kg.trim()} kg`);
  if (ctx.pregnancy) parts.push("Pregnant");
  if (ctx.egfr.trim()) parts.push(`eGFR ${ctx.egfr.trim()} mL/min/1.73m2`);
  if (ctx.allergies.trim()) parts.push(`Allergies: ${ctx.allergies.trim()}`);
  if (ctx.current_meds.trim()) parts.push(`Current meds: ${ctx.current_meds.trim()}`);
  if (parts.length === 0) {
    return "";
  }
  return `[Patient context: ${parts.join("; ")}] `;
}

function authHeaders(idToken: string): Record<string, string> {
  return {
    Authorization: `Bearer ${idToken}`,
    "Content-Type": "application/json",
  };
}

export async function fetchCalculators(
  apiUrl: string,
  idToken: string
): Promise<CalculatorInfo[]> {
  const res = await fetch(`${apiUrl}/clinical/calculators`, {
    headers: { Authorization: `Bearer ${idToken}` },
  });
  if (!res.ok) {
    throw new Error(`Failed to load calculators (${res.status})`);
  }
  return (await res.json()) as CalculatorInfo[];
}

export async function executeCalculator(
  apiUrl: string,
  idToken: string,
  calculatorId: string,
  payload: Record<string, unknown>
): Promise<CalculatorOutput> {
  const res = await fetch(`${apiUrl}/clinical/calculators/${calculatorId}`, {
    method: "POST",
    headers: authHeaders(idToken),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => null);
    const detail =
      errBody && typeof errBody.detail === "string"
        ? errBody.detail
        : `Calculation failed (${res.status})`;
    throw new Error(detail);
  }
  return (await res.json()) as CalculatorOutput;
}

export async function fetchDoctorQueue(
  apiUrl: string,
  idToken: string,
  statusFilter?: "PENDING" | "VERIFIED" | "REJECTED" | "UNVERIFIED"
): Promise<ReviewerDoctorProfile[]> {
  const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  const res = await fetch(`${apiUrl}/admin/doctors${qs}`, {
    headers: { Authorization: `Bearer ${idToken}` },
  });
  if (!res.ok) {
    throw new Error(`Failed to load doctor queue (${res.status})`);
  }
  return (await res.json()) as ReviewerDoctorProfile[];
}

export async function submitDoctorDecision(
  apiUrl: string,
  idToken: string,
  targetSub: string,
  decision: "VERIFIED" | "REJECTED",
  reason?: string
): Promise<ReviewerDoctorProfile> {
  const res = await fetch(
    `${apiUrl}/admin/doctors/${encodeURIComponent(targetSub)}/decision`,
    {
      method: "POST",
      headers: authHeaders(idToken),
      body: JSON.stringify({
        decision,
        reason: reason?.trim() || undefined,
      }),
    }
  );
  if (!res.ok) {
    const errBody = await res.json().catch(() => null);
    throw new Error(
      (errBody && typeof errBody.detail === "string" && errBody.detail) ||
        `Failed to submit decision (${res.status})`
    );
  }
  return (await res.json()) as ReviewerDoctorProfile;
}

function dispatchSseBlock(block: string, cb: StreamCallbacks): void {
  let eventName = "";
  const dataLines: string[] = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (!eventName || dataLines.length === 0) {
    return;
  }
  const data = JSON.parse(dataLines.join("\n"));
  switch (eventName) {
    case "red_flag":
      cb.onRedFlag?.(data as RedFlagAlert);
      break;
    case "token":
      if (typeof data?.text === "string") {
        cb.onToken?.(data.text);
      }
      break;
    case "citations":
      cb.onCitations?.(Array.isArray(data) ? (data as CitationMetadata[]) : []);
      break;
    case "honesty_flags":
      cb.onHonestyFlags?.(Array.isArray(data) ? (data as HonestyFlag[]) : []);
      break;
    case "done":
      cb.onDone?.({
        index_version: String(data?.index_version ?? "pgvector-v1"),
        fallback_used: Boolean(data?.fallback_used),
        latency_ms: Number(data?.latency_ms ?? 0),
      });
      break;
  }
}

function applyJsonResponse(res: OrchestratorResponse, cb: StreamCallbacks): void {
  if (res.red_flag?.detected) {
    cb.onRedFlag?.(res.red_flag);
  }
  if (res.answer) {
    cb.onToken?.(res.answer);
  }
  cb.onCitations?.(res.citations ?? []);
  cb.onHonestyFlags?.(res.honesty_flags ?? []);
  cb.onDone?.({
    index_version: res.index_version ?? "pgvector-v1",
    fallback_used: Boolean(res.fallback_used),
    latency_ms: Number(res.latency_ms ?? 0),
  });
}

export async function streamClinicalChat(params: {
  apiUrl: string;
  idToken: string;
  query: string;
  specialty: ClinicalSpecialty;
  sessionHistory: Array<{ role: "user" | "assistant"; content: string }>;
  patientContext: PatientContext;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const contextualQuery = `${formatPatientContextPrefix(params.patientContext)}${params.query}`;
  const requestBody = (stream: boolean) =>
    JSON.stringify({
      query: contextualQuery,
      specialty: params.specialty,
      session_history: params.sessionHistory.slice(-10),
      stream,
    });

  const runJsonFallback = async () => {
    const fallbackRes = await fetch(`${params.apiUrl}/clinical/chat`, {
      method: "POST",
      headers: authHeaders(params.idToken),
      body: requestBody(false),
    });
    if (!fallbackRes.ok) {
      throw new Error(`Clinical chat request failed (${fallbackRes.status})`);
    }
    const payload = (await fallbackRes.json()) as OrchestratorResponse;
    applyJsonResponse(payload, params.callbacks);
  };

  let res: Response;
  try {
    res = await fetch(`${params.apiUrl}/clinical/chat`, {
      method: "POST",
      headers: authHeaders(params.idToken),
      body: requestBody(true),
    });
  } catch {
    await runJsonFallback();
    return;
  }

  if (!res.ok) {
    const errBody = await res.json().catch(() => null);
    const detail =
      errBody && typeof errBody.detail === "string"
        ? errBody.detail
        : `Clinical chat failed (${res.status})`;
    throw new Error(detail);
  }

  const contentType = res.headers.get("content-type") ?? "";
  if (!contentType.includes("text/event-stream")) {
    const jsonPayload = (await res.json()) as OrchestratorResponse;
    applyJsonResponse(jsonPayload, params.callbacks);
    return;
  }

  if (!res.body || typeof res.body.getReader !== "function") {
    const rawText = await res.text();
    for (const block of rawText.split(/\r?\n\r?\n/)) {
      if (block.trim()) {
        dispatchSseBlock(block, params.callbacks);
      }
    }
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        if (block.trim()) {
          dispatchSseBlock(block, params.callbacks);
        }
      }
    }
    if (buffer.trim()) {
      dispatchSseBlock(buffer, params.callbacks);
    }
  } catch {
    await runJsonFallback();
  }
}
