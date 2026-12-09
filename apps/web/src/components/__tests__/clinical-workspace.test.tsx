import { CognitoIdentityProviderClient } from "@aws-sdk/client-cognito-identity-provider";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AuthWorkspace } from "@/components/auth-workspace";
import { streamClinicalChat } from "@/lib/clinical-api";
import * as cognitoAuth from "@/lib/cognito-auth";
import { useClinicalStore } from "@/lib/clinical-store";

const TEST_SESSION: cognitoAuth.AuthTokens = {
  idToken: "mock-id-token",
  accessToken: "mock-access-token",
  expiresAtMs: Date.now() + 900_000,
};

function makeSseStream(events: Array<{ event: string; data: unknown }>) {
  const encoder = new TextEncoder();
  const payload = events
    .map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`)
    .join("");
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(payload));
      controller.close();
    },
  });
}

describe("Phase 1 Task 1D: 3-Pane Clinical Workspace, Evidence Drawer, Calculators & Reviewer Queue", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
    useClinicalStore.getState().resetWorkspace();
  });

  afterEach(() => {
    cleanup();
    window.sessionStorage.clear();
    window.localStorage.clear();
    useClinicalStore.getState().resetWorkspace();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("renders PlatformAdmin queue and approves a pending doctor registration", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let decisionPayload: Record<string, unknown> | null = null;
    let pendingList = [
      {
        sub: "doc-pending-99",
        email: "dr.meera@hospital.in",
        full_name: "Dr. Meera Iyer",
        nmc_registration_no: "TMC/2019/7712",
        state_medical_council: "Tamil Nadu Medical Council",
        specialty: "Pediatrics",
        verification_status: "PENDING",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "rev-001",
              email: "reviewer@docpedia.in",
              groups: ["PlatformAdmin"],
              profile: {
                sub: "rev-001",
                email: "reviewer@docpedia.in",
                full_name: "Dr. Lead Reviewer",
                nmc_registration_no: "KMC/2015/0001",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.includes("/admin/doctors?status=PENDING")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => pendingList,
          });
        }
        if (
          url.endsWith("/admin/doctors/doc-pending-99/decision") &&
          init?.method === "POST"
        ) {
          decisionPayload = JSON.parse(String(init.body)) as Record<string, unknown>;
          pendingList = [];
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-pending-99",
              email: "dr.meera@hospital.in",
              full_name: "Dr. Meera Iyer",
              nmc_registration_no: "TMC/2019/7712",
              state_medical_council: "Tamil Nadu Medical Council",
              specialty: "Pediatrics",
              verification_status: "VERIFIED",
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /reviewer queue/i })
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /reviewer queue/i }));

    await waitFor(() => {
      expect(screen.getByText("Dr. Meera Iyer")).toBeInTheDocument();
    });
    expect(screen.getByText("TMC/2019/7712")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /approve \(verify\)/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/dr\. meera iyer marked as verified/i)
      ).toBeInTheDocument();
    });
    expect(decisionPayload).toEqual({
      decision: "VERIFIED",
      reason: "Verified against NMC/SMC register",
    });
  });

  it("streams SSE chat with red-flag banner, honesty flags, patient context, answer actions, and highlights clicked citation in Evidence Drawer", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const capturedChatBodies: Array<Record<string, unknown>> = [];

    const citations = [
      {
        chunk_id: "c_icmr_1",
        source_org: "ICMR",
        title: "ICMR Acute Coronary Syndrome Guidelines",
        parent_section: "Emergency Antiplatelet Protocol",
        year: 2018,
        evidence_tier: 1,
        license: "CC BY 4.0",
        needs_freshness_review: true,
        source_url: "https://icmr.gov.in/acs-2018",
        text: "Administer chewable aspirin 300 mg immediately unless contraindicated.",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-verified-1",
              email: "dr.arjun@hospital.in",
              groups: [],
              profile: {
                sub: "doc-verified-1",
                email: "dr.arjun@hospital.in",
                full_name: "Dr. Arjun Nair",
                nmc_registration_no: "KMC/2020/12345",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          capturedChatBodies.push(
            JSON.parse(String(init.body)) as Record<string, unknown>
          );
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "content-type": "text/event-stream" }),
            body: makeSseStream([
              {
                event: "red_flag",
                data: {
                  detected: true,
                  category: "acute_coronary_syndrome",
                  banner: "URGENT RED-FLAG ALERT: Obtain immediate 12-lead ECG.",
                  matched_terms: ["chest pain", "diaphoresis"],
                },
              },
              {
                event: "token",
                data: {
                  text: "Bottom line: Administer aspirin 300 mg immediately [c_icmr_1]. Also verify troponin.",
                },
              },
              { event: "citations", data: citations },
              {
                event: "honesty_flags",
                data: [
                  {
                    flag_type: "unsupported_claim",
                    sentence_index: 1,
                    sentence: "Also verify troponin.",
                    reason: "Sentence lacks a direct [chunk_id] citation.",
                    cited_chunk_ids: [],
                    conflicting_regions: [],
                    conflicting_sources: [],
                  },
                ],
              },
              {
                event: "done",
                data: {
                  index_version: "pgvector-2026-12",
                  cited_chunk_ids: ["c_icmr_1"],
                  honesty_flags: [],
                  latency_ms: 140,
                  fallback_used: false,
                },
              },
            ]),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    // Configure Patient Context Chip in Top Bar
    fireEvent.click(screen.getByRole("button", { name: /patient context/i }));
    fireEvent.change(screen.getByLabelText(/age \(years\)/i), {
      target: { value: "62" },
    });
    fireEvent.change(screen.getByLabelText(/egfr/i), {
      target: { value: "42" },
    });
    fireEvent.click(screen.getByLabelText(/pregnant/i));
    fireEvent.click(screen.getByRole("button", { name: /^done$/i }));

    expect(screen.getByText(/patient context: 62y/i)).toBeInTheDocument();

    // Ask clinical question
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Chest pain with diaphoresis initial aspirin dose" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(screen.getByText(/urgent red-flag alert \(sr-5\)/i)).toBeInTheDocument();
    });

    expect(
      screen.getByText(/obtain immediate 12-lead ecg/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/^Unsupported Claim Flag$/)).toBeInTheDocument();
    expect(screen.getByText(/advisory only \(sr-6\)/i)).toBeInTheDocument();
    expect(String(capturedChatBodies[0]?.query)).toContain(
      "[Patient context: Age 62y; Pregnant; eGFR 42 mL/min/1.73m2]"
    );

    // Click citation pill to highlight passage in Right Panel Evidence Drawer
    const citeButton = screen.getByRole("button", {
      name: /inspect citation c_icmr_1/i,
    });
    fireEvent.click(citeButton);

    const drawerCard = screen.getByTestId("evidence-card-c_icmr_1");
    expect(drawerCard).toHaveAttribute("aria-current", "true");
    expect(screen.getByText("Tier 1")).toBeInTheDocument();
    expect(screen.getByText("ICMR")).toBeInTheDocument();
    expect(screen.getByText(/freshness review needed \(2018\)/i)).toBeInTheDocument();
    expect(screen.getByText("CC BY 4.0")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /source url/i })).toHaveAttribute(
      "href",
      "https://icmr.gov.in/acs-2018"
    );

    // Verify Thumbs Down with reason ("unsafe")
    fireEvent.click(screen.getByRole("button", { name: /thumbs down/i }));
    fireEvent.click(screen.getByRole("button", { name: /^unsafe$/i }));
    expect(screen.getByText(/reported \(unsafe\)/i)).toBeInTheDocument();
  });

  it("executes deterministic FR-36 calculator form and shows Pending Clinician Sign-off", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let calcPayload: Record<string, unknown> | null = null;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-verified-2",
              email: "dr.calc@hospital.in",
              groups: [],
              profile: {
                sub: "doc-verified-2",
                email: "dr.calc@hospital.in",
                full_name: "Dr. Siddharth Rao",
                nmc_registration_no: "KMC/2021/8888",
                state_medical_council: "Karnataka Medical Council",
                specialty: "Diabetology / Cardiology",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.endsWith("/clinical/calculators") && (!init?.method || init.method === "GET")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => [
              {
                calculator_id: "bmi",
                name: "Body Mass Index (BMI)",
                category: "Anthropometry",
                description: "Calculates BMI with WHO & Asian-Indian cutoffs.",
                required_fields: ["weight_kg", "height_cm"],
                input_schema: {
                  properties: {
                    weight_kg: { type: "number", description: "Body weight in kilograms" },
                    height_cm: { type: "number", description: "Height in centimetres" },
                  },
                  required: ["weight_kg", "height_cm"],
                },
                published_reference: "WHO 2004; Misra et al. JAPI 2009",
                clinical_signoff_status: "pending_clinician_signoff",
              },
            ],
          });
        }
        if (url.endsWith("/clinical/calculators/bmi") && init?.method === "POST") {
          calcPayload = JSON.parse(String(init.body)) as Record<string, unknown>;
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              calculator_id: "bmi",
              result_value: 22.86,
              unit: "kg/m^2",
              interpretation: "WHO category: Normal weight (18.5-24.9).",
              formula_working: "BMI = 70 / (1.7500)^2 = 22.86",
              published_reference: "WHO 2004; Misra et al. JAPI 2009",
              clinical_signoff_status: "pending_clinician_signoff",
              disclaimer: "Advisory clinical calculation only.",
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /calculators/i })
      ).toBeEnabled();
    });

    fireEvent.click(screen.getByRole("button", { name: /calculators/i }));

    await waitFor(() => {
      expect(screen.getByLabelText(/body weight in kilograms/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/body weight in kilograms/i), {
      target: { value: "70" },
    });
    fireEvent.change(screen.getByLabelText(/height in centimetres/i), {
      target: { value: "175" },
    });
    fireEvent.click(screen.getByRole("button", { name: /calculate bmi/i }));

    await waitFor(() => {
      expect(screen.getByText(/result: 22\.86 kg\/m\^2/i)).toBeInTheDocument();
    });
    expect(calcPayload).toEqual({ weight_kg: 70, height_cm: 175 });
    expect(screen.getByText(/bmi = 70 \/ \(1\.7500\)\^2 = 22\.86/i)).toBeInTheDocument();
    expect(screen.getByText(/pending clinician sign-off/i)).toBeInTheDocument();
  });

  it("groups repeated honesty flags cleanly, handles real chunk_id pills, and retries 401 via silent Cognito refresh", async () => {
    const expiredSession: cognitoAuth.AuthTokens = {
      idToken: "expired-id-token",
      accessToken: "expired-access-token",
      refreshToken: "valid-refresh-token",
      expiresAtMs: Date.now() + 900_000,
    };
    cognitoAuth.saveStoredSession(expiredSession);

    const sendSpy = vi
      .spyOn(CognitoIdentityProviderClient.prototype, "send")
      .mockImplementation(async (command: unknown) => {
        const cmd = command as { input?: { AuthFlow?: string; AuthParameters?: { REFRESH_TOKEN?: string } } };
        expect(cmd.input?.AuthFlow).toBe("REFRESH_TOKEN_AUTH");
        expect(cmd.input?.AuthParameters?.REFRESH_TOKEN).toBe("valid-refresh-token");
        return {
          AuthenticationResult: {
            IdToken: "refreshed-id-token",
            AccessToken: "refreshed-access-token",
            ExpiresIn: 900,
          },
        };
      });

    let chatAttempt = 0;
    const realId = "openfda-metformin--c0006-414a1f15";
    const citations = [
      {
        chunk_id: realId,
        source_org: "openFDA",
        title: "Metformin Hydrochloride Label",
        parent_section: "Contraindications",
        year: 2025,
        evidence_tier: 1,
        license: "Public Domain",
        needs_freshness_review: false,
        source_url: "https://api.fda.gov/metformin",
        text: "Metformin is contraindicated in patients with eGFR below 30 mL/min/1.73 m2.",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        const authHeader = new Headers(init?.headers).get("Authorization");
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-refresh-1",
              email: "dr.refresh@hospital.in",
              groups: [],
              profile: {
                sub: "doc-refresh-1",
                email: "dr.refresh@hospital.in",
                full_name: "Dr. Refresh Test",
                nmc_registration_no: "KMC/2020/7777",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.endsWith("/clinical/chat")) {
          chatAttempt += 1;
          if (chatAttempt === 1 && authHeader === "Bearer expired-id-token") {
            return Promise.resolve({ ok: false, status: 401, json: async () => ({ detail: "Expired" }) });
          }
          expect(authHeader).toBe("Bearer refreshed-id-token");
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "content-type": "application/json" }),
            json: async () => ({
              answer: `Metformin is contraindicated below eGFR 30 [${realId}]. Check baseline B12. Monitor renal panel.`,
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations,
              honesty_flags: [
                {
                  flag_type: "unsupported_claim",
                  sentence_index: 1,
                  sentence: "Check baseline B12.",
                  reason: "Missing citation.",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
                {
                  flag_type: "unsupported_claim",
                  sentence_index: 2,
                  sentence: "Monitor renal panel.",
                  reason: "Missing citation.",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
              ],
              index_version: "pgvector-v1",
              latency_ms: 85,
              fallback_used: false,
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Metformin eGFR contraindications" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: `Inspect citation ${realId}` })
      ).toBeInTheDocument();
    });

    expect(sendSpy).toHaveBeenCalledTimes(1);
    expect(chatAttempt).toBe(2);
    // Grouped into one summary badge with count (2) and collapsible details
    expect(screen.getByText("Unsupported Claim Flag (2)")).toBeInTheDocument();
    expect(screen.getByText(/review flagged statements \(2\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: `Inspect citation ${realId}` }));
    expect(screen.getByTestId(`evidence-card-${realId}`)).toHaveAttribute(
      "aria-current",
      "true"
    );
  });

  it("serializes valid Content-Type, PatientContext prefix, and sanitized non-empty bounded session_history through authorizedFetch", async () => {
    let capturedHeaders: Headers | null = null;
    let capturedBody: Record<string, unknown> | null = null;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
        capturedHeaders = new Headers(init?.headers);
        capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return Promise.resolve({
          ok: true,
          status: 200,
          headers: new Headers({ "content-type": "application/json" }),
          json: async () => ({
            answer: "Metformin review complete.",
            red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
            citations: [],
            honesty_flags: [],
            index_version: "pgvector-v1",
            latency_ms: 42,
            fallback_used: false,
          }),
        });
      })
    );

    await streamClinicalChat({
      apiUrl: "http://127.0.0.1:8000",
      auth: {
        cognitoConfig: { region: "ap-south-1", clientId: "client-123" },
        tokens: TEST_SESSION,
      },
      query: "Follow-up dosing question",
      specialty: "Diabetology & Cardiology",
      sessionHistory: [
        { role: "user", content: "First question" },
        { role: "assistant", content: "" },
        { role: "assistant", content: "   " },
        { role: "assistant", content: "B".repeat(5200) },
      ],
      patientContext: {
        age: "58",
        sex: "female",
        weight_kg: "64",
        pregnancy: true,
        allergies: "Penicillin",
        egfr: "38",
        current_meds: "Metformin 500mg",
      },
      callbacks: {},
    });

    expect(capturedHeaders).not.toBeNull();
    expect((capturedHeaders as unknown as Headers).get("Content-Type")).toBe(
      "application/json"
    );
    expect((capturedHeaders as unknown as Headers).get("Authorization")).toBe(
      `Bearer ${TEST_SESSION.idToken}`
    );

    const parsed = capturedBody as unknown as {
      query: string;
      specialty: string;
      session_history: Array<{ role: string; content: string }>;
      stream: boolean;
    };
    expect(parsed.query).toBe(
      "[Patient context: Age 58y; Sex female; Weight 64 kg; Pregnant; eGFR 38 mL/min/1.73m2; Allergies: Penicillin; Current meds: Metformin 500mg] Follow-up dosing question"
    );
    expect(parsed.specialty).toBe("Diabetology & Cardiology");
    expect(parsed.stream).toBe(true);
    expect(parsed.session_history).toHaveLength(2);
    expect(parsed.session_history[0]).toEqual({
      role: "user",
      content: "First question",
    });
    expect(parsed.session_history[1].role).toBe("assistant");
    expect(parsed.session_history[1].content.length).toBe(3900);
  });

  it("hides admin queue from ClinicalReviewer-only users", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "rev-only",
              email: "clinical.reviewer@docpedia.in",
              groups: ["ClinicalReviewer"],
              profile: {
                sub: "rev-only",
                email: "clinical.reviewer@docpedia.in",
                verification_status: "UNVERIFIED",
              },
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(
        screen.getByText("clinical.reviewer@docpedia.in")
      ).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: /reviewer queue/i })
    ).not.toBeInTheDocument();
  });

  it("refreshes Cognito session once on 403 group_missing and shows sign-out guidance if still 403", async () => {
    const refreshSpy = vi
      .spyOn(CognitoIdentityProviderClient.prototype, "send")
      .mockResolvedValue({
        AuthenticationResult: {
          IdToken: "refreshed-id-token",
          AccessToken: "refreshed-access-token",
          ExpiresIn: 900,
        },
      } as never);

    const onTokensRefreshed = vi.fn();
    let callCount = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(() => {
        callCount += 1;
        return Promise.resolve(
          new Response(JSON.stringify({ error: "group_missing" }), {
            status: 403,
            headers: { "Content-Type": "application/json" },
          })
        );
      })
    );

    await expect(
      streamClinicalChat({
        apiUrl: "https://api-dev.docpedia.example",
        auth: {
          cognitoConfig: { region: "ap-south-1", clientId: "client-123" },
          tokens: {
            ...TEST_SESSION,
            refreshToken: "refresh-token-1",
          },
          onTokensRefreshed,
        },
        query: "Metformin dose in mild CKD",
        specialty: "General / Internal Medicine",
        sessionHistory: [],
        patientContext: {
          age: "",
          sex: "",
          weight_kg: "",
          pregnancy: false,
          allergies: "",
          egfr: "",
          current_meds: "",
        },
        callbacks: {},
      })
    ).rejects.toThrow("Your approval is recorded. Please sign out and sign in again.");

    expect(refreshSpy).toHaveBeenCalledTimes(1);
    expect(onTokensRefreshed).toHaveBeenCalledTimes(1);
    expect(callCount).toBe(2);
  });

  it("uses same-origin /api/chat/stream with X-DocPedia-Id-Token, x-amz-content-sha256, and waking indicator on non-localhost", async () => {
    const originalLocation = window.location;
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...originalLocation, hostname: "d123456.cloudfront.net" },
    });

    cognitoAuth.saveStoredSession(TEST_SESSION);
    let capturedUrl = "";
    let capturedHeaders: Headers | null = null;
    let capturedBodyBytes: Uint8Array | null = null;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "https://api-dev.docpedia.example",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "chat-dev",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-cloud-1",
              email: "dr.cloud@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-cloud-1",
                email: "dr.cloud@hospital.in",
                full_name: "Dr. Cloud User",
                nmc_registration_no: "KMC/2021/1111",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url === "/api/chat/stream") {
          capturedUrl = url;
          capturedHeaders = new Headers(init?.headers);
          capturedBodyBytes = init?.body as Uint8Array;
          const encoder = new TextEncoder();
          const sse = [
            `event: status\ndata: ${JSON.stringify({ state: "waking", elapsed_s: 5 })}\n\n`,
            `event: token\ndata: ${JSON.stringify({ text: "Metformin 500 mg daily [c1]." })}\n\n`,
            `event: citations\ndata: ${JSON.stringify([])}\n\n`,
            `event: honesty_flags\ndata: ${JSON.stringify([])}\n\n`,
            `event: done\ndata: ${JSON.stringify({ index_version: "pgvector-v1", latency_ms: 5100, fallback_used: false })}\n\n`,
          ];
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(encoder.encode(sse[0]));
              setTimeout(() => {
                for (const part of sse.slice(1)) {
                  controller.enqueue(encoder.encode(part));
                }
                controller.close();
              }, 30);
            },
          });
          return Promise.resolve(
            new Response(stream, {
              status: 200,
              headers: { "Content-Type": "text/event-stream" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    try {
      render(<AuthWorkspace />);
      await waitFor(() => {
        expect(screen.getByPlaceholderText(/ask a clinical question/i)).toBeInTheDocument();
      });

      fireEvent.change(screen.getByPlaceholderText(/ask a clinical question/i), {
        target: { value: "Metformin dosing" },
      });
      fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

      await waitFor(() => {
        expect(
          screen.getByText(/knowledge base is waking up\.\.\./i)
        ).toBeInTheDocument();
      });

      await waitFor(() => {
        expect(
          screen.getByText(/metformin 500 mg daily/i)
        ).toBeInTheDocument();
      });

      expect(capturedUrl).toBe("/api/chat/stream");
      expect(capturedHeaders?.get("Authorization")).toBeNull();
      expect(capturedHeaders?.get("X-DocPedia-Id-Token")).toBe(TEST_SESSION.idToken);
      expect(capturedHeaders?.get("Accept")).toBe("text/event-stream");
      expect(capturedHeaders?.get("Content-Type")).toBe("application/json");
      const shaHeader = capturedHeaders?.get("x-amz-content-sha256");
      expect(shaHeader).toMatch(/^[0-9a-f]{64}$/);

      expect(ArrayBuffer.isView(capturedBodyBytes)).toBe(true);
      const view = capturedBodyBytes!;
      const copy = new Uint8Array(view.byteLength);
      copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
      const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
      const expectedHex = Array.from(new Uint8Array(digest), (b) =>
        b.toString(16).padStart(2, "0")
      ).join("");
      expect(shaHeader).toBe(expectedHex);
    } finally {
      Object.defineProperty(window, "location", {
        configurable: true,
        value: originalLocation,
      });
    }
  });

  it("falls back to HTTP API /clinical/chat stream:false on network failure but not 403", async () => {
    const originalLocation = window.location;
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...originalLocation, hostname: "d123456.cloudfront.net" },
    });

    try {
      const fetchCalls: string[] = [];
      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string, init?: RequestInit) => {
          fetchCalls.push(`${url}::${new Headers(init?.headers).get("Authorization") ?? "none"}`);
          if (url === "/api/chat/stream") {
            return Promise.reject(new TypeError("Failed to fetch"));
          }
          if (url === "https://api-dev.docpedia.example/clinical/chat") {
            const parsed = JSON.parse(String(init?.body)) as { stream: boolean };
            expect(parsed.stream).toBe(false);
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({
                answer: "Fallback answer [c1].",
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [],
                honesty_flags: [],
                index_version: "pgvector-v1",
                latency_ms: 100,
                fallback_used: false,
              }),
            });
          }
          return Promise.resolve({ ok: false, status: 404 });
        })
      );

      let tokensReceived = "";
      await streamClinicalChat({
        apiUrl: "https://api-dev.docpedia.example",
        auth: TEST_SESSION.idToken,
        query: "Metformin dosing",
        specialty: "General / Internal Medicine",
        sessionHistory: [],
        patientContext: {
          age: "",
          sex: "",
          weight_kg: "",
          pregnancy: false,
          allergies: "",
          egfr: "",
          current_meds: "",
        },
        callbacks: {
          onToken: (t) => {
            tokensReceived += t;
          },
        },
      });
      expect(tokensReceived).toBe("Fallback answer [c1].");
      expect(fetchCalls).toEqual([
        "/api/chat/stream::none",
        `https://api-dev.docpedia.example/clinical/chat::Bearer ${TEST_SESSION.idToken}`,
      ]);

      // Must NOT fall back on 403 from /api/chat/stream
      fetchCalls.length = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string) => {
          fetchCalls.push(url);
          return Promise.resolve(
            new Response(JSON.stringify({ error: "not_verified", status: "PENDING" }), {
              status: 403,
              headers: { "Content-Type": "application/json" },
            })
          );
        })
      );
      await expect(
        streamClinicalChat({
          apiUrl: "https://api-dev.docpedia.example",
          auth: TEST_SESSION.idToken,
          query: "Metformin dosing",
          specialty: "General / Internal Medicine",
          sessionHistory: [],
          patientContext: {
            age: "",
            sex: "",
            weight_kg: "",
            pregnancy: false,
            allergies: "",
            egfr: "",
            current_meds: "",
          },
          callbacks: {},
        })
      ).rejects.toThrow("Clinical tools require VERIFIED status (current: PENDING).");
      expect(fetchCalls).toEqual(["/api/chat/stream"]);
    } finally {
      Object.defineProperty(window, "location", {
        configurable: true,
        value: originalLocation,
      });
    }
  });

  it("replaces partial streamed text on mid-stream JSON fallback and shows Answer interrupted when truncated", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const encoder = new TextEncoder();
    const originalLocation = window.location;
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...originalLocation, hostname: "d123456.cloudfront.net" },
    });

    try {
      // 1. Unit-level: mid-stream crash replaces partial streamed tokens via onReplaceText
      let readStep = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string) => {
          if (url === "/api/chat/stream") {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "text/event-stream" }),
              body: {
                getReader: () => ({
                  read: async () => {
                    readStep += 1;
                    if (readStep === 1) {
                      return {
                        done: false,
                        value: encoder.encode(
                          'event: token\ndata: {"text":"Partial streamed "}\n\n'
                        ),
                      };
                    }
                    throw new TypeError("Stream aborted mid-body");
                  },
                }),
              },
            });
          }
          if (url === "https://api-dev.docpedia.example/clinical/chat") {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({
                answer: "Clean JSON fallback [c1].",
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [],
                honesty_flags: [],
                index_version: "pgvector-v1",
                latency_ms: 85,
                fallback_used: false,
              }),
            });
          }
          return Promise.resolve({ ok: false, status: 404 });
        })
      );

      let contentBuffer = "";
      let wasTruncated = false;
      await streamClinicalChat({
        apiUrl: "https://api-dev.docpedia.example",
        auth: TEST_SESSION.idToken,
        query: "Metformin dosing",
        specialty: "General / Internal Medicine",
        sessionHistory: [],
        patientContext: {
          age: "",
          sex: "",
          weight_kg: "",
          pregnancy: false,
          allergies: "",
          egfr: "",
          current_meds: "",
        },
        callbacks: {
          onToken: (t) => {
            contentBuffer += t;
          },
          onReplaceText: (text) => {
            contentBuffer = text;
          },
          onDone: (meta) => {
            wasTruncated = Boolean(meta.truncated);
          },
        },
      });
      expect(contentBuffer).toBe("Clean JSON fallback [c1].");
      expect(wasTruncated).toBe(false);

      // 2. UI-level: truncated SSE done renders "Answer interrupted"
      const ssePayload = [
        'event: token\ndata: {"text":"Metformin 500 mg [c1]."}\n\n',
        'event: citations\ndata: []\n\n',
        'event: honesty_flags\ndata: []\n\n',
        'event: done\ndata: {"index_version":"pgvector-v1","fallback_used":false,"latency_ms":90,"truncated":true}\n\n',
      ].join("");

      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string) => {
          if (url === "/config.json") {
            return Promise.resolve({
              ok: true,
              json: async () => ({
                apiUrl: "https://api-dev.docpedia.example",
                cognitoUserPoolId: "ap-south-1_test",
                cognitoClientId: "client-123",
                awsRegion: "ap-south-1",
                environment: "chat-dev",
              }),
            });
          }
          if (url.endsWith("/me")) {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({
                sub: "doc-trunc-1",
                email: "dr.trunc@hospital.in",
                groups: ["VerifiedDoctor"],
                profile: {
                  sub: "doc-trunc-1",
                  email: "dr.trunc@hospital.in",
                  full_name: "Dr. Trunc Test",
                  nmc_registration_no: "KMC/2020/8888",
                  state_medical_council: "Karnataka Medical Council",
                  specialty: "General / Internal Medicine",
                  verification_status: "VERIFIED",
                },
              }),
            });
          }
          if (url === "/api/chat/stream") {
            return Promise.resolve(
              new Response(ssePayload, {
                status: 200,
                headers: { "Content-Type": "text/event-stream" },
              })
            );
          }
          return Promise.resolve({ ok: false, status: 404 });
        })
      );

      render(<AuthWorkspace />);
      const input = await screen.findByPlaceholderText(
        /ask a clinical question/i
      );
      fireEvent.change(input, { target: { value: "Metformin renal dose" } });
      fireEvent.submit(input.closest("form")!);

      await waitFor(() => {
        expect(screen.getByText(/answer interrupted/i)).toBeInTheDocument();
      });
      expect(screen.getByText(/metformin 500 mg/i)).toBeInTheDocument();
    } finally {
      Object.defineProperty(window, "location", {
        configurable: true,
        value: originalLocation,
      });
    }
  });
});
