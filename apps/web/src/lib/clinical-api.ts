import {
  AuthRefreshUnavailableError,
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
  StructuredPatientContextPayload,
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
    cited_chunk_ids?: string[];
    conv_id?: string | null;
    history_saved?: boolean;
  }) => void;
}

function splitBoundedContextList(
  raw: string,
  maxItems: number,
  maxItemChars: number
): string[] {
  return raw
    .split(/[,;\r\n]+/)
    .map((item) => item.trim().slice(0, maxItemChars).trim())
    .filter((item) => item.length > 0)
    .slice(0, maxItems);
}

/**
 * Builds structured non-identifying clinical patient context ONLY when runtime
 * `patientContextEnabled` is true (D-041). Never prepended onto `query`.
 */
export function buildPatientContextPayload(
  ctx: PatientContext
): StructuredPatientContextPayload | undefined {
  const payload: StructuredPatientContextPayload = {};

  const ageTrim = ctx.age.trim();
  if (ageTrim) {
    const parsedAge = Number(ageTrim);
    if (Number.isFinite(parsedAge)) {
      payload.age_years = Math.min(120, Math.max(0, Math.round(parsedAge)));
    }
  }

  if (ctx.sex === "female" || ctx.sex === "male" || ctx.sex === "other") {
    payload.sex = ctx.sex;
  }

  const weightTrim = ctx.weight_kg.trim();
  if (weightTrim) {
    const parsedWeight = Number(weightTrim);
    if (Number.isFinite(parsedWeight)) {
      payload.weight_kg = Math.min(400, Math.max(0.5, parsedWeight));
    }
  }

  if (
    ctx.pregnancy === "not_pregnant" ||
    ctx.pregnancy === "pregnant" ||
    ctx.pregnancy === "breastfeeding"
  ) {
    payload.pregnancy = ctx.pregnancy;
  }

  const allergies = splitBoundedContextList(ctx.allergies, 20, 60);
  if (allergies.length > 0) {
    payload.allergies = allergies;
  }

  const egfrTrim = ctx.egfr.trim();
  if (egfrTrim) {
    const parsedEgfr = Number(egfrTrim);
    if (Number.isFinite(parsedEgfr)) {
      payload.egfr = Math.min(200, Math.max(0, parsedEgfr));
    }
  }

  const medications = splitBoundedContextList(ctx.current_meds, 30, 80);
  if (medications.length > 0) {
    payload.medications = medications;
  }

  return Object.keys(payload).length > 0 ? payload : undefined;
}

export type ApiAuth = string | CognitoSessionContext;

function jsonContentHeaders(): Record<string, string> {
  return { "Content-Type": "application/json" };
}

export class ClinicalApiError extends Error {
  errorCode: string | null;
  status?: number;
  retryable: boolean;

  constructor(
    message: string,
    options?: {
      errorCode?: string | null;
      status?: number;
      retryable?: boolean;
    }
  ) {
    super(message);
    this.name = "ClinicalApiError";
    this.errorCode = options?.errorCode ?? null;
    this.status = options?.status;
    this.retryable = Boolean(options?.retryable);
  }
}

export function mapClinicalError(
  errorCode: string | null,
  statusCode?: number
): { message: string; retryable: boolean } {
  if (
    statusCode === 503 ||
    errorCode === "db_waking" ||
    errorCode === "knowledge_base_waking"
  ) {
    return {
      message: "DocPedia is starting up. Please try again in about 20 seconds.",
      retryable: true,
    };
  }
  if (
    errorCode === "patient_context_in_query" ||
    errorCode === "patient_context_disabled"
  ) {
    return {
      message:
        "Patient details can't be sent to DocPedia yet. Remove the patient-context text and ask again.",
      retryable: false,
    };
  }
  if (errorCode === "invalid_history") {
    return {
      message:
        "Something was wrong with this conversation. Start a new chat and ask again.",
      retryable: false,
    };
  }
  if (errorCode === "group_missing") {
    return {
      message:
        "Your verification was updated. Please sign out and sign in again. If this keeps happening, contact the DocPedia admin.",
      retryable: false,
    };
  }
  if (errorCode === "not_verified") {
    return {
      message:
        "Your doctor verification is not active. Please contact the DocPedia admin.",
      retryable: false,
    };
  }
  return {
    message: "Something went wrong. Please try again.",
    retryable: errorCode === "network_error",
  };
}

async function buildClinicalHttpError(
  res: Response,
  auth?: ApiAuth
): Promise<ClinicalApiError> {
  const errBody = (await res.json().catch(() => null)) as { error?: unknown } | null;
  const code = typeof errBody?.error === "string" ? errBody.error : null;

  if (
    res.status === 403 &&
    (code === "not_verified" || code === "group_missing") &&
    typeof auth === "object" &&
    auth !== null
  ) {
    void auth.onVerificationInactive?.();
  }

  const mapped = mapClinicalError(code, res.status);
  return new ClinicalApiError(mapped.message, {
    errorCode: code,
    status: res.status,
    retryable: mapped.retryable,
  });
}

function mapAuthorizedFetchError(err: unknown): ClinicalApiError {
  if (err instanceof AuthRefreshUnavailableError) {
    return new ClinicalApiError(mapClinicalError("network_error").message, {
      errorCode: "network_error",
      retryable: true,
    });
  }
  if (err instanceof Error && err.name === "NotAuthorizedException") {
    return new ClinicalApiError(mapClinicalError(null).message, {
      errorCode: "unauthorized",
      status: 401,
      retryable: false,
    });
  }
  return new ClinicalApiError(mapClinicalError("network_error").message, {
    errorCode: "network_error",
    retryable: true,
  });
}

export async function fetchCalculators(
  apiUrl: string,
  auth: ApiAuth
): Promise<CalculatorInfo[]> {
  let res: Response;
  try {
    res = await authorizedFetch(`${apiUrl}/clinical/calculators`, {}, auth);
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
  }
  return (await res.json()) as CalculatorInfo[];
}

export async function executeCalculator(
  apiUrl: string,
  auth: ApiAuth,
  calculatorId: string,
  payload: Record<string, unknown>
): Promise<CalculatorOutput> {
  let res: Response;
  try {
    res = await authorizedFetch(
      `${apiUrl}/clinical/calculators/${calculatorId}`,
      {
        method: "POST",
        headers: jsonContentHeaders(),
        body: JSON.stringify(payload),
      },
      auth
    );
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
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
    throw new ClinicalApiError("Could not load the request.", {
      status: res.status,
    });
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
    throw new ClinicalApiError("Could not update the request.", {
      status: res.status,
    });
  }
  return (await res.json()) as ReviewerDoctorProfile;
}

class StreamTerminalError extends ClinicalApiError {
  constructor(
    message: string,
    options?: {
      errorCode?: string | null;
      status?: number;
      retryable?: boolean;
    }
  ) {
    super(message, options);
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
    case "error": {
      const code = typeof data?.error === "string" ? data.error : null;
      const mapped = mapClinicalError(
        code,
        code === "knowledge_base_waking" ? 503 : undefined
      );
      throw new StreamTerminalError(mapped.message, {
        errorCode: code,
        status: code === "knowledge_base_waking" ? 503 : undefined,
        retryable: mapped.retryable,
      });
    }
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
        cited_chunk_ids: Array.isArray(data?.cited_chunk_ids)
          ? data.cited_chunk_ids.map((x: unknown) => String(x))
          : undefined,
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
    cited_chunk_ids: Array.isArray(res.cited_chunk_ids)
      ? res.cited_chunk_ids.map((x) => String(x))
      : undefined,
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
  patientContextEnabled?: boolean;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const cleanQuery = params.query.trim().slice(0, 4000);
  const sanitizedHistory = sanitizeSessionHistory(params.sessionHistory);
  const structuredPatientContext =
    params.patientContextEnabled === true
      ? buildPatientContextPayload(params.patientContext)
      : undefined;
  const requestBody = (stream: boolean) =>
    JSON.stringify({
      query: cleanQuery,
      specialty: params.specialty,
      ...(params.convId ? { conv_id: params.convId } : {}),
      session_history: sanitizedHistory,
      ...(structuredPatientContext ? { patient_context: structuredPatientContext } : {}),
      stream,
    });

  const runJsonFallback = async () => {
    let fallbackRes: Response;
    try {
      fallbackRes = await authorizedFetch(
        `${params.apiUrl}/clinical/chat`,
        {
          method: "POST",
          headers: jsonContentHeaders(),
          body: requestBody(false),
        },
        params.auth
      );
    } catch (err) {
      throw mapAuthorizedFetchError(err);
    }
    if (!fallbackRes.ok) {
      throw await buildClinicalHttpError(fallbackRes, params.auth);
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
  } catch (err) {
    if (
      err instanceof AuthRefreshUnavailableError ||
      (err instanceof Error && err.name === "NotAuthorizedException")
    ) {
      throw mapAuthorizedFetchError(err);
    }
    await runJsonFallback();
    return;
  }

  if (!res.ok) {
    throw await buildClinicalHttpError(res, params.auth);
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
  let res: Response;
  try {
    res = await authorizedFetch(`${apiUrl}/history?${params.toString()}`, {}, auth);
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
  }
  return (await res.json()) as HistoryListResponse;
}

export async function getChatHistoryDetail(
  apiUrl: string,
  auth: ApiAuth,
  convId: string
): Promise<HistoryConversationDetailResponse> {
  let res: Response;
  try {
    res = await authorizedFetch(
      `${apiUrl}/history/${encodeURIComponent(convId)}`,
      {},
      auth
    );
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
  }
  return (await res.json()) as HistoryConversationDetailResponse;
}

export async function deleteChatHistoryConversation(
  apiUrl: string,
  auth: ApiAuth,
  convId: string
): Promise<HistoryDeleteResponse> {
  let res: Response;
  try {
    res = await authorizedFetch(
      `${apiUrl}/history/${encodeURIComponent(convId)}`,
      { method: "DELETE" },
      auth
    );
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
  }
  return (await res.json()) as HistoryDeleteResponse;
}

export async function deleteAllChatHistory(
  apiUrl: string,
  auth: ApiAuth
): Promise<HistoryDeleteResponse> {
  let res: Response;
  try {
    res = await authorizedFetch(
      `${apiUrl}/history`,
      { method: "DELETE" },
      auth
    );
  } catch (err) {
    throw mapAuthorizedFetchError(err);
  }
  if (!res.ok) {
    throw await buildClinicalHttpError(res, auth);
  }
  return (await res.json()) as HistoryDeleteResponse;
}
