import {
  authorizedFetch,
  type AuthorizedFetchOptions,
  type CognitoSessionContext,
} from "@/lib/cognito-auth";
import { isLocalhostOrigin } from "@/lib/runtime-config";
import type {
  CalculatorInfo,
  CalculatorOutput,
  CitationMetadata,
  ClinicalSpecialty,
  HistoryConversationDetailResponse,
  HistoryDeleteResponse,
  HistoryListResponse,
  HonestyFlag,
  OrchestratorResponse,
  PatientContext,
  RedFlagAlert,
  ReviewerDoctorProfile,
} from "@/lib/clinical-types";

export interface StreamCallbacks {
  onWaking?: (status: { state: string; elapsed_s: number }) => void;
  onRedFlag?: (alert: RedFlagAlert) => void;
  onToken?: (text: string) => void;
  onReplaceText?: (text: string) => void;
  onCitations?: (citations: CitationMetadata[]) => void;
  onHonestyFlags?: (flags: HonestyFlag[]) => void;
  onDone?: (meta: {
    index_version: string;
    fallback_used: boolean;
    latency_ms: number;
    truncated?: boolean;
    conv_id?: string | null;
    history_saved?: boolean;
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

export type ApiAuth = string | CognitoSessionContext;

function jsonContentHeaders(): Record<string, string> {
  return { "Content-Type": "application/json" };
}

async function formatHttpError(res: Response, fallbackPrefix: string): Promise<string> {
  const errBody = await res.json().catch(() => null);
  if (res.status === 403 && errBody?.error === "group_missing") {
    return "Your approval is recorded. Please sign out and sign in again.";
  }
  if (res.status === 403 && errBody?.error === "not_verified") {
    const st = typeof errBody.status === "string" ? errBody.status : "UNVERIFIED";
    return `Clinical tools require VERIFIED status (current: ${st}).`;
  }
  if (errBody && typeof errBody.detail === "string") {
    return errBody.detail;
  }
  if (errBody && Array.isArray(errBody.detail)) {
    return errBody.detail
      .map((item: { msg?: string; loc?: unknown[] }) =>
        `${Array.isArray(item.loc) ? item.loc.join(".") : "field"}: ${item.msg ?? "invalid"}`
      )
      .join("; ");
  }
  return `${fallbackPrefix} (${res.status})`;
}

export async function fetchCalculators(
  apiUrl: string,
  auth: ApiAuth
): Promise<CalculatorInfo[]> {
  const res = await authorizedFetch(`${apiUrl}/clinical/calculators`, {}, auth);
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Failed to load calculators"));
  }
  return (await res.json()) as CalculatorInfo[];
}

export async function executeCalculator(
  apiUrl: string,
  auth: ApiAuth,
  calculatorId: string,
  payload: Record<string, unknown>
): Promise<CalculatorOutput> {
  const res = await authorizedFetch(
    `${apiUrl}/clinical/calculators/${calculatorId}`,
    {
      method: "POST",
      headers: jsonContentHeaders(),
      body: JSON.stringify(payload),
    },
    auth
  );
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Calculation failed"));
  }
  return (await res.json()) as CalculatorOutput;
}

export async function fetchDoctorQueue(
  apiUrl: string,
  auth: ApiAuth,
  statusFilter?: "PENDING" | "VERIFIED" | "REJECTED" | "UNVERIFIED"
): Promise<ReviewerDoctorProfile[]> {
  const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
  const res = await authorizedFetch(`${apiUrl}/admin/doctors${qs}`, {}, auth);
  if (!res.ok) {
    throw new Error(`Failed to load doctor queue (${res.status})`);
  }
  return (await res.json()) as ReviewerDoctorProfile[];
}

export async function submitDoctorDecision(
  apiUrl: string,
  auth: ApiAuth,
  targetSub: string,
  decision: "VERIFIED" | "REJECTED",
  reason?: string
): Promise<ReviewerDoctorProfile> {
  const res = await authorizedFetch(
    `${apiUrl}/admin/doctors/${encodeURIComponent(targetSub)}/decision`,
    {
      method: "POST",
      headers: jsonContentHeaders(),
      body: JSON.stringify({
        decision,
        reason: reason?.trim() || undefined,
      }),
    },
    auth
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

class StreamTerminalError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StreamTerminalError";
  }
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
    case "status":
      if (data?.state === "waking") {
        cb.onWaking?.({
          state: "waking",
          elapsed_s: Number(data?.elapsed_s ?? 0),
        });
      }
      break;
    case "error":
      throw new StreamTerminalError(
        data?.error === "knowledge_base_waking"
          ? "Knowledge base is still waking up. Please retry in a few seconds."
          : String(data?.error ?? "Clinical stream failed")
      );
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
        truncated: Boolean(data?.truncated),
        conv_id: typeof data?.conv_id === "string" ? data.conv_id : undefined,
        history_saved:
          typeof data?.history_saved === "boolean" ? data.history_saved : undefined,
      });
      break;
  }
}

function applyJsonResponse(
  res: OrchestratorResponse,
  cb: StreamCallbacks,
  replaceExisting = false
): void {
  if (res.red_flag?.detected) {
    cb.onRedFlag?.(res.red_flag);
  }
  if (res.answer) {
    if (replaceExisting && cb.onReplaceText) {
      cb.onReplaceText(res.answer);
    } else {
      cb.onToken?.(res.answer);
    }
  }
  cb.onCitations?.(res.citations ?? []);
  cb.onHonestyFlags?.(res.honesty_flags ?? []);
  cb.onDone?.({
    index_version: res.index_version ?? "pgvector-v1",
    fallback_used: Boolean(res.fallback_used),
    latency_ms: Number(res.latency_ms ?? 0),
    truncated: false,
    conv_id: res.conv_id,
    history_saved: res.history_saved,
  });
}

export function sanitizeSessionHistory(
  history: Array<{ role: "user" | "assistant"; content: string }>,
  maxTurns = 10,
  maxCharsPerTurn = 3900
): Array<{ role: "user" | "assistant"; content: string }> {
  return history
    .map((turn) => ({
      role: turn.role,
      content: turn.content.trim().slice(0, maxCharsPerTurn),
    }))
    .filter((turn) => turn.content.length > 0)
    .slice(-maxTurns);
}

export async function streamClinicalChat(params: {
  apiUrl: string;
  auth: ApiAuth;
  query: string;
  specialty: ClinicalSpecialty;
  convId?: string;
  sessionHistory: Array<{ role: "user" | "assistant"; content: string }>;
  patientContext: PatientContext;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const contextualQuery = `${formatPatientContextPrefix(params.patientContext)}${params.query.trim()}`
    .trim()
    .slice(0, 4000);
  const sanitizedHistory = sanitizeSessionHistory(params.sessionHistory);
  const requestBody = (stream: boolean) =>
    JSON.stringify({
      query: contextualQuery,
      specialty: params.specialty,
      ...(params.convId ? { conv_id: params.convId } : {}),
      session_history: sanitizedHistory,
      stream,
    });

  const runJsonFallback = async () => {
    const fallbackRes = await authorizedFetch(
      `${params.apiUrl}/clinical/chat`,
      {
        method: "POST",
        headers: jsonContentHeaders(),
        body: requestBody(false),
      },
      params.auth
    );
    if (!fallbackRes.ok) {
      throw new Error(await formatHttpError(fallbackRes, "Clinical chat request failed"));
    }
    const payload = (await fallbackRes.json()) as OrchestratorResponse;
    applyJsonResponse(payload, params.callbacks, true);
  };

  const useCloudStream = !isLocalhostOrigin();
  const streamUrl = useCloudStream
    ? "/api/chat/stream"
    : `${params.apiUrl}/clinical/chat`;
  const streamHeaders: Record<string, string> = useCloudStream
    ? { "Content-Type": "application/json", Accept: "text/event-stream" }
    : jsonContentHeaders();
  const streamAuthOptions: AuthorizedFetchOptions | undefined = useCloudStream
    ? { tokenHeader: "X-DocPedia-Id-Token", includeContentSha256: true }
    : undefined;

  let res: Response;
  try {
    res = await authorizedFetch(
      streamUrl,
      {
        method: "POST",
        headers: streamHeaders,
        body: requestBody(true),
      },
      params.auth,
      streamAuthOptions
    );
  } catch {
    await runJsonFallback();
    return;
  }

  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Clinical chat failed"));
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
  } catch (err) {
    if (err instanceof StreamTerminalError) {
      throw err;
    }
    await runJsonFallback();
  }
}

export async function listChatHistory(
  apiUrl: string,
  auth: ApiAuth,
  limit = 50,
  nextToken?: string
): Promise<HistoryListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (nextToken) {
    params.set("next_token", nextToken);
  }
  const res = await authorizedFetch(`${apiUrl}/history?${params.toString()}`, {}, auth);
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Failed to load chat history"));
  }
  return (await res.json()) as HistoryListResponse;
}

export async function getChatHistoryDetail(
  apiUrl: string,
  auth: ApiAuth,
  convId: string
): Promise<HistoryConversationDetailResponse> {
  const res = await authorizedFetch(
    `${apiUrl}/history/${encodeURIComponent(convId)}`,
    {},
    auth
  );
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Failed to load conversation"));
  }
  return (await res.json()) as HistoryConversationDetailResponse;
}

export async function deleteChatHistoryConversation(
  apiUrl: string,
  auth: ApiAuth,
  convId: string
): Promise<HistoryDeleteResponse> {
  const res = await authorizedFetch(
    `${apiUrl}/history/${encodeURIComponent(convId)}`,
    { method: "DELETE" },
    auth
  );
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Failed to delete conversation"));
  }
  return (await res.json()) as HistoryDeleteResponse;
}

export async function deleteAllChatHistory(
  apiUrl: string,
  auth: ApiAuth
): Promise<HistoryDeleteResponse> {
  const res = await authorizedFetch(
    `${apiUrl}/history`,
    { method: "DELETE" },
    auth
  );
  if (!res.ok) {
    throw new Error(await formatHttpError(res, "Failed to delete chat history"));
  }
  return (await res.json()) as HistoryDeleteResponse;
}
