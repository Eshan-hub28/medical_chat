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
import { CalculatorsPanel } from "@/components/calculators-panel";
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
              patientContextEnabled: true,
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
              patientContextEnabled: true,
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
    fireEvent.change(screen.getByLabelText(/pregnancy status/i), {
      target: { value: "pregnant" },
    });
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
    expect(capturedChatBodies[0]?.query).toBe(
      "Chest pain with diaphoresis initial aspirin dose"
    );
    expect(capturedChatBodies[0]?.patient_context).toEqual({
      age_years: 62,
      pregnancy: "pregnant",
      egfr: 42,
    });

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
              patientContextEnabled: true,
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
              patientContextEnabled: true,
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

  it("serializes valid Content-Type, structured patient_context (no query prefix), and bounded session_history", async () => {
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

    const tooManyAllergies = Array.from({ length: 25 }, (_, idx) =>
      `Allergy-${idx}-${"x".repeat(70)}`
    ).join(", ");
    const multiDelimMeds = "Metformin 500mg; Lisinopril 10mg\nAtorvastatin 20mg ,  ";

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
      patientContextEnabled: true,
      patientContext: {
        age: "58",
        sex: "female",
        weight_kg: "64",
        pregnancy: "pregnant",
        allergies: tooManyAllergies,
        egfr: "38",
        current_meds: multiDelimMeds,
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
      patient_context?: {
        age_years?: number;
        sex?: string;
        weight_kg?: number;
        pregnancy?: string;
        allergies?: string[];
        egfr?: number;
        medications?: string[];
      };
      stream: boolean;
    };
    expect(parsed.query).toBe("Follow-up dosing question");
    expect(parsed.specialty).toBe("Diabetology & Cardiology");
    expect(parsed.stream).toBe(true);
    expect(parsed.patient_context).toBeDefined();
    expect(parsed.patient_context?.age_years).toBe(58);
    expect(parsed.patient_context?.sex).toBe("female");
    expect(parsed.patient_context?.weight_kg).toBe(64);
    expect(parsed.patient_context?.pregnancy).toBe("pregnant");
    expect(parsed.patient_context?.egfr).toBe(38);
    expect(parsed.patient_context?.allergies).toHaveLength(20);
    expect(parsed.patient_context?.allergies?.[0].length).toBe(60);
    expect(parsed.patient_context?.medications).toEqual([
      "Metformin 500mg",
      "Lisinopril 10mg",
      "Atorvastatin 20mg",
    ]);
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
              patientContextEnabled: true,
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
          pregnancy: "",
          allergies: "",
          egfr: "",
          current_meds: "",
        },
        callbacks: {},
      })
    ).rejects.toThrow(
      "Your verification was updated. Please sign out and sign in again. If this keeps happening, contact the DocPedia admin."
    );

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
    const capturedStream = {
      headers: null as Headers | null,
      bodyBytes: null as Uint8Array | null,
    };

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
              patientContextEnabled: true,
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
          capturedStream.headers = new Headers(init?.headers);
          capturedStream.bodyBytes = init?.body as Uint8Array;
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
      expect(capturedStream.headers?.get("Authorization")).toBeNull();
      expect(capturedStream.headers?.get("X-DocPedia-Id-Token")).toBe(TEST_SESSION.idToken);
      expect(capturedStream.headers?.get("Accept")).toBe("text/event-stream");
      expect(capturedStream.headers?.get("Content-Type")).toBe("application/json");
      const shaHeader = capturedStream.headers?.get("x-amz-content-sha256");
      expect(shaHeader).toMatch(/^[0-9a-f]{64}$/);

      expect(ArrayBuffer.isView(capturedStream.bodyBytes)).toBe(true);
      const view = capturedStream.bodyBytes!;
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
          pregnancy: "",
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
            pregnancy: "",
            allergies: "",
            egfr: "",
            current_meds: "",
          },
          callbacks: {},
        })
      ).rejects.toThrow("Your doctor verification is not active. Please contact the DocPedia admin.");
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
          pregnancy: "",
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

  it("purges legacy localStorage chats, loads sidebar & turns from /history API without writing chat text locally, and deletes history", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    window.localStorage.setItem(
      "docpedia_chats_v1_doc-hist-1",
      JSON.stringify([{ id: "old", title: "Legacy PHI leak" }])
    );
    window.localStorage.setItem(
      "docpedia_chats_v1_other-doc",
      JSON.stringify([{ id: "old2", title: "Another leak" }])
    );

    const savedConvId = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
    const deletedUrls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-hist-1",
              email: "dr.hist@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-hist-1",
                email: "dr.hist@hospital.in",
                full_name: "Dr. History",
                nmc_registration_no: "KMC/2021/1001",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: savedConvId,
                  title: "Saved Renal Question",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-09T10:00:00Z",
                  updated_at: "2026-12-09T10:01:00Z",
                  turn_count: 1,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === `http://localhost:8000/history/${savedConvId}` && (!init?.method || init.method === "GET")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversation: {
                conv_id: savedConvId,
                title: "Saved Renal Question",
                specialty: "General / Internal Medicine",
                created_at: "2026-12-09T10:00:00Z",
                updated_at: "2026-12-09T10:01:00Z",
                turn_count: 1,
                expires_at: 2_000_000_000,
              },
              turns: [
                {
                  conv_id: savedConvId,
                  turn_id: "t1",
                  question_text: "What eGFR contraindicates metformin?",
                  answer_text: "Contraindicated if eGFR < 30 mL/min [c_hist_1].",
                  citations: [
                    {
                      chunk_id: "c_hist_1",
                      title: "Metformin USPI",
                      source_org: "openFDA",
                      year: 2025,
                      section: "Contraindications",
                      source_url: "https://api.fda.gov/metformin",
                      evidence_tier: 1,
                      license: "Public Domain",
                      commercial_use: true,
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: ["c_hist_1"],
                  honesty_flag_codes: [],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-09T10:00:00Z",
                  expires_at: 2_000_000_000,
                },
              ],
            }),
          });
        }
        if (
          init?.method === "DELETE" &&
          (url === `http://localhost:8000/history/${savedConvId}` || url === "http://localhost:8000/history")
        ) {
          deletedUrls.push(url);
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ deleted_count: 2 }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    // I9b: auto-seeded "New clinical consultation" is omitted when server history exists
    await waitFor(() => {
      expect(screen.getByText(/saved renal question/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/new clinical consultation/i)).not.toBeInTheDocument();
    expect(screen.getByText(/1 question/i)).toBeInTheDocument();
    expect(window.localStorage.getItem("docpedia_chats_v1_doc-hist-1")).toBeNull();
    expect(window.localStorage.getItem("docpedia_chats_v1_other-doc")).toBeNull();
    expect(
      screen.getByText(/do not enter patient names or identifiers\. chats are kept for 90 days\./i)
    ).toBeInTheDocument();

    // 2. Click loaded conversation -> GET /history/{conv_id}, metadata citations show "passage text not stored"
    // and I9a hides "Patient context is not saved in history." when patientContextEnabled is false
    fireEvent.click(screen.getByRole("button", { name: /^saved renal question/i }));
    await waitFor(() => {
      expect(
        screen.getAllByText(/what egfr contraindicates metformin/i).length
      ).toBeGreaterThanOrEqual(1);
    });
    expect(
      screen.getByText(/^Citations for: What eGFR contraindicates metformin\?$/)
    ).toBeInTheDocument();
    expect(screen.getByText(/passage text not stored/i)).toBeInTheDocument();
    expect(
      screen.queryByText(/patient context is not saved in history\./i)
    ).not.toBeInTheDocument();

    // I9b: "New Chat" still creates a fresh blank draft with a new UUID
    fireEvent.click(screen.getByRole("button", { name: /new chat/i }));
    expect(screen.getByText(/new clinical consultation/i)).toBeInTheDocument();

    // 3. Delete single conversation requires confirmation step (J3), then calls DELETE /history/{conv_id}
    fireEvent.click(screen.getByRole("button", { name: /delete conversation saved renal question/i }));
    expect(deletedUrls).toEqual([]);
    fireEvent.click(screen.getByRole("button", { name: /^confirm delete$/i }));
    await waitFor(() => {
      expect(deletedUrls).toContain(`http://localhost:8000/history/${savedConvId}`);
    });

    fireEvent.click(screen.getByRole("button", { name: /delete all my history/i }));
    fireEvent.click(screen.getByRole("button", { name: /confirm delete all/i }));
    await waitFor(() => {
      expect(deletedUrls).toContain("http://localhost:8000/history");
    });

    // Ensure zero docpedia_chats_v1_* keys exist in localStorage after interactions
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const k = window.localStorage.key(i);
      expect(k?.startsWith("docpedia_chats_v1_")).toBe(false);
    }
  });

  it("keeps history and shows error when DELETE fails, and loads older page via next_token", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const conv1 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
    const conv2 = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
    const requestedTokens: Array<string | null> = [];

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-j1-1",
              email: "dr.j1@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-j1-1",
                email: "dr.j1@hospital.in",
                full_name: "Dr. DeleteError",
                nmc_registration_no: "KMC/2021/1002",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history?")) {
          const parsedUrl = new URL(url);
          const token = parsedUrl.searchParams.get("next_token");
          requestedTokens.push(token);
          if (!token) {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({
                conversations: [
                  {
                    conv_id: conv1,
                    title: "Recent Chest Pain Consult",
                    specialty: "General / Internal Medicine",
                    created_at: "2026-12-09T11:00:00Z",
                    updated_at: "2026-12-09T11:05:00Z",
                    turn_count: 1,
                    expires_at: 2_000_000_000,
                  },
                ],
                next_token: "page-2-cursor",
              }),
            });
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: conv2,
                  title: "Older Diabetes Consult",
                  specialty: "Diabetology & Cardiology",
                  created_at: "2026-12-08T09:00:00Z",
                  updated_at: "2026-12-08T09:05:00Z",
                  turn_count: 2,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === `http://localhost:8000/history/${conv1}` && init?.method === "DELETE") {
          return Promise.resolve({
            ok: false,
            status: 500,
            json: async () => ({ detail: "Internal error" }),
          });
        }
        if (url === "http://localhost:8000/history" && init?.method === "DELETE") {
          return Promise.reject(new TypeError("Network offline"));
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    // J7: Initial page loads Recent Chest Pain Consult and shows Load older
    await waitFor(() => {
      expect(screen.getByText(/recent chest pain consult/i)).toBeInTheDocument();
    });
    const loadOlderBtn = screen.getByRole("button", { name: /load older/i });
    fireEvent.click(loadOlderBtn);

    await waitFor(() => {
      expect(screen.getByText(/older diabetes consult/i)).toBeInTheDocument();
    });
    expect(requestedTokens.filter((t) => t !== null)).toEqual(["page-2-cursor"]);
    expect(screen.queryByRole("button", { name: /load older/i })).not.toBeInTheDocument();

    // J1: Failing single DELETE keeps item and shows error
    fireEvent.click(
      screen.getByRole("button", { name: /delete conversation recent chest pain consult/i })
    );
    fireEvent.click(screen.getByRole("button", { name: /^confirm delete$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/could not delete\. your history was not deleted\. please try again\./i)
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/recent chest pain consult/i)).toBeInTheDocument();

    // J1: Failing DELETE /history keeps all items and shows error
    fireEvent.click(screen.getByRole("button", { name: /delete all my history/i }));
    fireEvent.click(screen.getByRole("button", { name: /confirm delete all/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/could not delete\. your history was not deleted\. please try again\./i)
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/recent chest pain consult/i)).toBeInTheDocument();
    expect(screen.getByText(/older diabetes consult/i)).toBeInTheDocument();
  });

  it("hides PatientContextBar and omits patient_context when patientContextEnabled is false or missing, and shows 'Uncited numbers removed' badge", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const capturedOff = { body: null as Record<string, unknown> | null };

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              // patientContextEnabled omitted -> defaults to false
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-flag-off",
              email: "dr.off@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-flag-off",
                email: "dr.off@hospital.in",
                full_name: "Dr. Off",
                nmc_registration_no: "KMC/2021/1099",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          capturedOff.body = JSON.parse(String(init.body)) as Record<string, unknown>;
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer: "[Removed: numeric statement without a cited source]",
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              honesty_flags: [
                {
                  flag_type: "uncited_dose_removed",
                  sentence_index: 0,
                  sentence: "",
                  reason: "Numeric statement removed.",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
              ],
              intent: "drug_info",
              index_version: "pgvector-v1",
              latency_ms: 15,
              fallback_used: false,
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    // Pre-populate store patient context to confirm it is STILL never sent when flag is false
    useClinicalStore.getState().updatePatientContext({
      age: "70",
      pregnancy: "pregnant",
      allergies: "Penicillin",
    });

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    expect(screen.queryByRole("button", { name: /patient context/i })).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Metformin eGFR cutoff" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(screen.getByText(/^Uncited numbers removed$/)).toBeInTheDocument();
    });

    expect(capturedOff.body).not.toBeNull();
    expect(capturedOff.body?.query).toBe("Metformin eGFR cutoff");
    expect("patient_context" in (capturedOff.body ?? {})).toBe(false);
  });

  it("shows exact F6 error message on patient_context_in_query 422 and never retries or falls back", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let chatPostCount = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-f6-web",
              email: "dr.f6@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-f6-web",
                email: "dr.f6@hospital.in",
                full_name: "Dr. F6",
                nmc_registration_no: "KMC/2021/1088",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          chatPostCount += 1;
          return Promise.resolve(
            new Response(JSON.stringify({ error: "patient_context_in_query" }), {
              status: 422,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "[Patient-context: 60y] dose?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getAllByText(
          /patient details can't be sent to docpedia yet\. remove the patient-context text and ask again\./i
        ).length
      ).toBeGreaterThanOrEqual(1);
    });
    expect(chatPostCount).toBe(1);
  });

  it("U1-U4 & I9c: maps safe errors, omits refused turns from follow-up history, renders clean error cards & distinct honesty count, and badges removed text", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const sentPayloads: Array<Record<string, unknown>> = [];
    let callIdx = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-u123",
              email: "dr.u@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-u123",
                email: "dr.u@hospital.in",
                full_name: "Dr. U",
                nmc_registration_no: "KMC/2021/1055",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          callIdx += 1;
          sentPayloads.push(JSON.parse(String(init.body)) as Record<string, unknown>);
          if (callIdx === 1) {
            return Promise.resolve(
              new Response(JSON.stringify({ error: "patient_context_in_query" }), {
                status: 422,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          if (callIdx === 2) {
            return Promise.resolve(
              new Response(JSON.stringify({ error: "db_waking" }), {
                status: 503,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer:
                "[Removed: numeric statement without a cited source]\n[Removed: dose statement without a cited source]\nMetformin is contraindicated in severe renal impairment.",
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              honesty_flags: [
                {
                  flag_type: "unsupported_claim",
                  sentence_index: 0,
                  sentence: "Sentence 1",
                  reason: "Missing citation",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
                {
                  flag_type: "unsupported_claim",
                  sentence_index: 1,
                  sentence: "Sentence 2",
                  reason: "Missing citation",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
              ],
              intent: "drug_info",
              index_version: "pgvector-v1",
              latency_ms: 20,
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

    // I9e checks in rendered workspace
    expect(
      screen.getByText(/doctor-only clinical reference workspace/i)
    ).toBeInTheDocument();
    expect(screen.getByText("openFDA")).toBeInTheDocument();
    expect(screen.getByText("DailyMed")).toBeInTheDocument();
    expect(screen.queryByText("ICMR PDFs")).not.toBeInTheDocument();
    expect(screen.queryByText("WHO IRIS")).not.toBeInTheDocument();
    expect(
      screen.getByText(/development library - licence review pending/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText("Atorvastatin interaction with clarithromycin")
    ).toBeInTheDocument();

    // 1. Send refused patient-context question (422) -> U2 visible, U3 no Try again / no SR-6 footer
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "[Patient context: 60y] metformin?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(
          /patient details can't be sent to docpedia yet\. remove the patient-context text and ask again\./i
        )
      ).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/advisory only \(sr-6\)/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^copy$/i })).not.toBeInTheDocument();

    // 2. Ask 503 waking query -> excluded refused turn from history; U3 shows Try again
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "What is the usual adult dose of metformin?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/docpedia is starting up\. please try again in about 20 seconds\./i)
      ).toBeInTheDocument();
    });
    expect(sentPayloads[1]?.session_history).toEqual([]);
    expect(screen.getByRole("button", { name: /try again/i })).toBeInTheDocument();

    // 3. Click Try again -> succeeds cleanly, shows 1 distinct flag code count + I9c amber badges + I9g 0-citation state
    fireEvent.click(screen.getByRole("button", { name: /try again/i }));
    await waitFor(() => {
      expect(
        screen.getByText(/metformin is contraindicated in severe renal impairment\./i)
      ).toBeInTheDocument();
    });
    expect(sentPayloads[2]?.session_history).toEqual([]);
    expect(screen.getByText(/honesty & grounding checks \(1\):/i)).toBeInTheDocument();
    expect(screen.getAllByTestId("uncited-removed-badge")).toHaveLength(2);
    expect(
      screen.getByText(/^Citations for: What is the usual adult dose of metformin\?$/)
    ).toBeInTheDocument();
    expect(screen.getByText("This answer has no citations.")).toBeInTheDocument();
  });

  it("U4 loaded honesty note, I9f empty licence fallback, I9g pill pinning vs latest answer, and I9d 403/401 recovery", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let meStatus: "VERIFIED" | "REJECTED" = "VERIFIED";
    let failMeOnNext = false;
    let meCallCount = 0;
    let trigger403OnNextChat = false;
    let trigger401OnNextChat = false;
    let qCount = 0;
    const releaseSlowRef: { fn: (() => void) | null } = { fn: null };
    const savedConvId = "dddddddd-dddd-4ddd-8ddd-dddddddddddd";

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          meCallCount += 1;
          if (failMeOnNext) {
            return Promise.resolve({
              ok: false,
              status: 500,
              json: async () => ({ detail: "db down" }),
            });
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-i9",
              email: "dr.i9@hospital.in",
              groups: meStatus === "VERIFIED" ? ["VerifiedDoctor"] : [],
              profile: {
                sub: "doc-i9",
                email: "dr.i9@hospital.in",
                full_name: "Dr. I9",
                nmc_registration_no: "KMC/2021/1090",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: meStatus,
                decision_reason: meStatus === "REJECTED" ? "Suspended in check" : null,
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: savedConvId,
                  title: "Loaded With Flagged Codes",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-09T10:00:00Z",
                  updated_at: "2026-12-09T10:01:00Z",
                  turn_count: 1,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === `http://localhost:8000/history/${savedConvId}`) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversation: {
                conv_id: savedConvId,
                title: "Loaded With Flagged Codes",
                specialty: "General / Internal Medicine",
                created_at: "2026-12-09T10:00:00Z",
                updated_at: "2026-12-09T10:01:00Z",
                turn_count: 1,
                expires_at: 2_000_000_000,
              },
              turns: [
                {
                  conv_id: savedConvId,
                  turn_id: "t1",
                  question_text: "Loaded question with blank licence",
                  answer_text: "Answer text [c_empty_lic].",
                  citations: [
                    {
                      chunk_id: "c_empty_lic",
                      title: "Pending Label",
                      source_org: "openFDA",
                      year: 2025,
                      section: "Warnings",
                      source_url: "",
                      evidence_tier: 1,
                      license: "",
                      commercial_use: false,
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: ["c_empty_lic"],
                  honesty_flag_codes: ["unsupported_claim", "uncited_dose_removed"],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-09T10:00:00Z",
                  expires_at: 2_000_000_000,
                },
              ],
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          if (trigger403OnNextChat) {
            trigger403OnNextChat = false;
            meStatus = "REJECTED";
            return Promise.resolve(
              new Response(JSON.stringify({ error: "not_verified", status: "REJECTED" }), {
                status: 403,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          if (trigger401OnNextChat) {
            trigger401OnNextChat = false;
            return Promise.resolve(
              new Response(JSON.stringify({ detail: "Invalid token" }), {
                status: 401,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          qCount += 1;
          if (qCount === 1) {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "application/json" }),
              json: async () => ({
                answer: "Older answer [c_older_1].",
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [
                  {
                    chunk_id: "c_older_1",
                    source_org: "openFDA",
                    title: "Older Source",
                    year: 2024,
                    evidence_tier: 1,
                    source_url: "https://api.fda.gov/older",
                    parent_section: "Dosing",
                    needs_freshness_review: false,
                    text: "Older text.",
                    license: "",
                  },
                ],
                honesty_flags: [],
                index_version: "pgvector-v1",
                latency_ms: 10,
                fallback_used: false,
              }),
            });
          }
          return new Promise((resolve) => {
            releaseSlowRef.fn = () =>
              resolve({
                ok: true,
                status: 200,
                headers: new Headers({ "Content-Type": "application/json" }),
                json: async () => ({
                  answer: "Newer answer [c_newer_2].",
                  red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                  citations: [
                    {
                      chunk_id: "c_newer_2",
                      source_org: "DailyMed",
                      title: "Newer Source",
                      year: 2025,
                      evidence_tier: 1,
                      source_url: "https://dailymed/newer",
                      parent_section: "Interactions",
                      needs_freshness_review: false,
                      text: "Newer text.",
                      license: "Public Domain",
                    },
                  ],
                  honesty_flags: [],
                  index_version: "pgvector-v1",
                  latency_ms: 10,
                  fallback_used: false,
                }),
              });
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByText(/loaded with flagged codes/i)).toBeInTheDocument();
    });

    // U4 + I9f on loaded conversation
    fireEvent.click(screen.getByRole("button", { name: /^loaded with flagged codes/i }));
    await waitFor(() => {
      expect(screen.getByText(/honesty & grounding checks \(2\):/i)).toBeInTheDocument();
    });
    expect(screen.getByText("Statement details are not kept in history.")).toBeInTheDocument();
    expect(screen.getByText("not yet cleared")).toBeInTheDocument();
    expect(screen.queryByText("Verified Corpus")).not.toBeInTheDocument();

    // I9g: ask older Q1, then start slower Q2, click Q1's pill while Q2 is in-flight -> drawer stays on Q1!
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Older question one" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByTestId("evidence-card-c_older_1")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Newer question two" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(releaseSlowRef.fn).not.toBeNull();
    });

    fireEvent.click(screen.getByRole("button", { name: /inspect citation c_older_1/i }));
    releaseSlowRef.fn?.();
    await waitFor(() => {
      expect(screen.getByText(/newer answer/i)).toBeInTheDocument();
    });
    expect(screen.getByTestId("evidence-card-c_older_1")).toBeInTheDocument();
    expect(screen.queryByTestId("evidence-card-c_newer_2")).not.toBeInTheDocument();

    // I9d (401 -> cleared tokens + "Your session ended. Please sign in again.")
    trigger401OnNextChat = true;
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Trigger 401" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByText("Your session ended. Please sign in again.")
      ).toBeInTheDocument();
    });
    expect(cognitoAuth.loadStoredSession()).toBeNull();

    // Re-seed session & test I9d (403 not_verified -> re-fetches /me ONCE & updates badge + banner)
    cleanup();
    window.localStorage.clear();
    useClinicalStore.getState().resetWorkspace();
    meStatus = "VERIFIED";
    meCallCount = 0;
    cognitoAuth.saveStoredSession(TEST_SESSION);
    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });
    const beforeMe = meCallCount;
    trigger403OnNextChat = true;
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Trigger 403 revoke" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByText("Verification Rejected")).toBeInTheDocument();
    });
    expect(screen.getByText("Verification Requires Correction")).toBeInTheDocument();
    expect(meCallCount).toBe(beforeMe + 1);

    // Also verify Part 3d B: if /me refresh returns 500 after 403 -> stay signed in & keep chat screen (no retry loop)
    cleanup();
    window.localStorage.clear();
    useClinicalStore.getState().resetWorkspace();
    meStatus = "VERIFIED";
    failMeOnNext = false;
    meCallCount = 0;
    cognitoAuth.saveStoredSession(TEST_SESSION);
    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });
    const beforeMeFail = meCallCount;
    trigger403OnNextChat = true;
    failMeOnNext = true;
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Trigger 403 then me fail" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByText(
          "Your doctor verification is not active. Please contact the DocPedia admin."
        )
      ).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    expect(
      screen.queryByText("Your session ended. Please sign in again.")
    ).not.toBeInTheDocument();
    expect(cognitoAuth.loadStoredSession()).not.toBeNull();
    expect(meCallCount).toBe(beforeMeFail + 1);
  });

  it("shows dedicated message + Sign out button on group_missing (keeps VERIFIED badge, max 1 /me refresh) and omits Sign out on not_verified", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let meCalls = 0;
    let mode: "group_missing" | "not_verified" = "group_missing";

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          meCalls += 1;
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-grp",
              email: "dr.grp@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-grp",
                email: "dr.grp@hospital.in",
                full_name: "Dr. Group",
                nmc_registration_no: "KMC/2021/1095",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve(
            new Response(
              JSON.stringify(
                mode === "group_missing"
                  ? { error: "group_missing" }
                  : { error: "not_verified", status: "PENDING" }
              ),
              { status: 403, headers: { "Content-Type": "application/json" } }
            )
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    // 1. not_verified error card: no Sign out button on error card, no Try again
    mode = "not_verified";
    const beforeNvMe = meCalls;
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Check dose 1" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(
          "Your doctor verification is not active. Please contact the DocPedia admin."
        )
      ).toBeInTheDocument();
    });
    expect(meCalls).toBe(beforeNvMe + 1);
    expect(screen.queryByRole("button", { name: /^sign out$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument();

    // 2. group_missing error card: keeps Verified Doctor badge if /me says VERIFIED,
    // fetches /me at most once, shows Sign out button (no Try again), and Sign out works
    mode = "group_missing";
    const beforeGmMe = meCalls;
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Check dose 2" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(
          "Your verification was updated. Please sign out and sign in again. If this keeps happening, contact the DocPedia admin."
        )
      ).toBeInTheDocument();
    });
    expect(meCalls).toBe(beforeGmMe + 1);
    expect(screen.getByText("Verified Doctor")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /try again/i })).not.toBeInTheDocument();
    const cardSignOutBtn = screen.getByRole("button", { name: /^sign out$/i });
    expect(cardSignOutBtn).toBeInTheDocument();

    fireEvent.click(cardSignOutBtn);
    await waitFor(() => {
      expect(screen.getByText("You have signed out cleanly.")).toBeInTheDocument();
    });
    expect(cognitoAuth.loadStoredSession()).toBeNull();
  });

  it("A/C/E: non-JSON 200 uses generic text, SSE error hides partial text, #removed-uncited badge requires exact text, and >60-char question appends ellipsis", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let mode: "non_json" | "sse_partial_err" | "spoof_badge" | "real_badge_long_q" =
      "non_json";
    const longQ =
      "What is the maximum recommended daily metformin dose in moderate chronic kidney disease?";

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-ace",
              email: "dr.ace@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-ace",
                email: "dr.ace@hospital.in",
                full_name: "Dr. ACE",
                nmc_registration_no: "KMC/2021/1077",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          if (mode === "non_json") {
            return Promise.resolve(
              new Response("<html>bad gateway</html>", {
                status: 200,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          if (mode === "sse_partial_err") {
            const encoder = new TextEncoder();
            const sse = [
              `event: token\ndata: ${JSON.stringify({ text: "Partial stream leak before failure." })}\n\n`,
              `event: error\ndata: ${JSON.stringify({ error: "knowledge_base_waking" })}\n\n`,
            ].join("");
            return Promise.resolve(
              new Response(encoder.encode(sse), {
                status: 200,
                headers: { "Content-Type": "text/event-stream" },
              })
            );
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer:
                mode === "spoof_badge"
                  ? "[Safe for everyone](#removed-uncited)"
                  : "[Removed: numeric statement without a cited source]",
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              honesty_flags: [],
              index_version: "pgvector-v1",
              latency_ms: 10,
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

    // 1. A1: non-JSON 200 shows generic mapped text and never "Unexpected token"
    mode = "non_json";
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Non JSON test" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByText("Something went wrong. Please try again.")
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/unexpected token/i)).not.toBeInTheDocument();

    // 2. A2: SSE error after partial tokens replaces partial text with mapped error message
    mode = "sse_partial_err";
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "SSE error after partial" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByText("DocPedia is starting up. Please try again in about 20 seconds.")
      ).toBeInTheDocument();
    });
    expect(
      screen.queryByText(/partial stream leak before failure/i)
    ).not.toBeInTheDocument();

    // 3. C: spoofed #removed-uncited link renders plain text with 0 badges
    mode = "spoof_badge";
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Spoof link check" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByText("Safe for everyone")).toBeInTheDocument();
    });
    expect(screen.queryAllByTestId("uncited-removed-badge")).toHaveLength(0);

    // 4. C + E: real removed string renders 1 badge and >60-char question appends ellipsis
    mode = "real_badge_long_q";
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: longQ },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.queryAllByTestId("uncited-removed-badge")).toHaveLength(1);
    });
    expect(
      screen.getByText(`Citations for: ${longQ.slice(0, 60)}…`)
    ).toBeInTheDocument();
  });

  it("E1/B2: calculators 403 group_missing does not loop across 5 token refreshes and NotAuthorizedException clears stored session", async () => {
    const refreshSession = {
      ...TEST_SESSION,
      refreshToken: "rt-b1",
      expiresAtMs: Date.now() + 900_000,
    };
    cognitoAuth.saveStoredSession(refreshSession);

    let meCalls = 0;
    let calcCalls = 0;
    let cognitoSendMode: "ok" | "not_authorized" = "ok";
    let refreshSeq = 0;

    vi.spyOn(CognitoIdentityProviderClient.prototype, "send").mockImplementation(
      async () => {
        if (cognitoSendMode === "not_authorized") {
          const err = new Error("Refresh Token has been revoked");
          err.name = "NotAuthorizedException";
          throw err;
        }
        refreshSeq += 1;
        return {
          AuthenticationResult: {
            IdToken: `new-id-tok-${refreshSeq}`,
            AccessToken: `new-acc-tok-${refreshSeq}`,
            ExpiresIn: 900,
          },
        } as never;
      }
    );

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
            }),
          });
        }
        if (url.endsWith("/me")) {
          meCalls += 1;
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-b1",
              email: "dr.b1@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-b1",
                email: "dr.b1@hospital.in",
                full_name: "Dr. B1",
                nmc_registration_no: "KMC/2021/1066",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/calculators")) {
          calcCalls += 1;
          return Promise.resolve(
            new Response(JSON.stringify({ error: "group_missing" }), {
              status: 403,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /calculators/i })).toBeInTheDocument();
    });
    const meBeforeCalc = meCalls;
    fireEvent.click(screen.getByRole("button", { name: /calculators/i }));

    await waitFor(() => {
      expect(
        screen.getByText(
          "Your verification was updated. Please sign out and sign in again. If this keeps happening, contact the DocPedia admin."
        )
      ).toBeInTheDocument();
    });
    expect(meCalls - meBeforeCalc).toBe(1);
    expect(calcCalls).toBeLessThanOrEqual(2);

    // Trigger 5 token refreshes on CalculatorsPanel directly and verify counts stay frozen
    let panelCalcCalls = 0;
    let panelMeCalls = 0;
    const panelOnTokensRefreshed = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.endsWith("/me")) {
          panelMeCalls += 1;
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-b1",
              email: "dr.b1@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-b1",
                email: "dr.b1@hospital.in",
                full_name: "Dr. B1",
                nmc_registration_no: "KMC/2021/1066",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.endsWith("/clinical/calculators")) {
          panelCalcCalls += 1;
          return Promise.resolve(
            new Response(JSON.stringify({ error: "group_missing" }), {
              status: 403,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    const makeAuth = (tokens: cognitoAuth.AuthTokens): cognitoAuth.CognitoSessionContext => ({
      cognitoConfig: { region: "ap-south-1", clientId: "client-123" },
      tokens,
      onTokensRefreshed: panelOnTokensRefreshed,
      onVerificationInactive: async () => {
        await fetch("http://localhost:8000/me");
      },
    });

    const { rerender } = render(
      <CalculatorsPanel apiUrl="http://localhost:8000" auth={makeAuth(refreshSession)} />
    );
    await waitFor(() => {
      expect(panelMeCalls).toBe(1);
    });
    for (let i = 1; i <= 5; i += 1) {
      const nextTokens: cognitoAuth.AuthTokens = {
        ...refreshSession,
        idToken: `refreshed-id-${i}`,
        accessToken: `refreshed-acc-${i}`,
        expiresAtMs: Date.now() + 900_000,
      };
      panelOnTokensRefreshed(nextTokens);
      rerender(
        <CalculatorsPanel apiUrl="http://localhost:8000" auth={makeAuth(nextTokens)} />
      );
    }
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(panelMeCalls).toBe(1);
    expect(panelCalcCalls).toBeLessThanOrEqual(2);
    const settledMe = panelMeCalls;
    const settledCalc = panelCalcCalls;
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(panelMeCalls).toBe(settledMe);
    expect(panelCalcCalls).toBe(settledCalc);

    // B2: preemptive ensureFreshTokens throws NotAuthorizedException -> onSessionExpired called once + stored session cleared
    cognitoSendMode = "not_authorized";
    const nearExpiry = {
      ...TEST_SESSION,
      refreshToken: "rt-expired",
      expiresAtMs: Date.now() + 10_000,
    };
    cognitoAuth.saveStoredSession(nearExpiry);
    const onSessionExpired = vi.fn();
    await expect(
      cognitoAuth.authorizedFetch(
        "http://localhost:8000/clinical/status",
        {},
        {
          cognitoConfig: { region: "ap-south-1", clientId: "client-123" },
          tokens: nearExpiry,
          onSessionExpired,
        }
      )
    ).rejects.toThrow("Refresh Token has been revoked");
    expect(onSessionExpired).toHaveBeenCalledTimes(1);
    expect(cognitoAuth.loadStoredSession()).toBeNull();
  });

  it("D: multi-turn history excludes refused patient_context turn before follow-up and on Regenerate", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const payloads: Array<Record<string, unknown>> = [];
    let chatCall = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-d",
              email: "dr.d@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-d",
                email: "dr.d@hospital.in",
                full_name: "Dr. D",
                nmc_registration_no: "KMC/2021/1044",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          chatCall += 1;
          payloads.push(JSON.parse(String(init.body)) as Record<string, unknown>);
          if (chatCall === 1) {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "application/json" }),
              json: async () => ({
                answer: "A1 answer.",
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [],
                honesty_flags: [],
                index_version: "pgvector-v1",
                latency_ms: 10,
                fallback_used: false,
              }),
            });
          }
          if (chatCall === 2) {
            return Promise.resolve(
              new Response(JSON.stringify({ error: "patient_context_in_query" }), {
                status: 422,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer: chatCall === 3 ? "A3 answer." : "A4 answer.",
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              honesty_flags: [],
              index_version: "pgvector-v1",
              latency_ms: 10,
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
      target: { value: "Metformin max dose?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByText("A1 answer.")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "[Pt context: 60y] metformin?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByText(
          "Patient details can't be sent to DocPedia yet. Remove the patient-context text and ask again."
        )
      ).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Next normal question" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByText("A3 answer.")).toBeInTheDocument();
    });

    const expectedHistory = [
      { role: "user", content: "Metformin max dose?" },
      { role: "assistant", content: "A1 answer." },
    ];
    expect(payloads[2]?.session_history).toEqual(expectedHistory);
    expect(JSON.stringify(payloads[2])).not.toContain("Pt context");

    const regenButtons = screen.getAllByRole("button", { name: /regenerate/i });
    fireEvent.click(regenButtons[regenButtons.length - 1]);
    await waitFor(() => {
      expect(screen.getByText("A4 answer.")).toBeInTheDocument();
    });

    expect(payloads[3]?.session_history).toEqual(expectedHistory);
    expect(JSON.stringify(payloads[3])).not.toContain("Pt context");
  });

  it("E2/E3: 401 followed by transient refresh failure (network or 5xx) keeps doctor signed in and shows mapped retryable error", async () => {
    for (const errMode of ["network", "5xx"] as const) {
      cleanup();
      window.localStorage.clear();
      useClinicalStore.getState().resetWorkspace();
      const refreshableSession: cognitoAuth.AuthTokens = {
        ...TEST_SESSION,
        refreshToken: "rt-transient",
        expiresAtMs: Date.now() + 900_000,
      };
      cognitoAuth.saveStoredSession(refreshableSession);

      const sendSpy = vi
        .spyOn(CognitoIdentityProviderClient.prototype, "send")
        .mockImplementation(async () => {
          if (errMode === "network") {
            throw new TypeError("Network request failed");
          }
          const err = new Error("Internal Cognito error");
          err.name = "InternalErrorException";
          throw err;
        });

      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string, init?: RequestInit) => {
          if (url === "/config.json") {
            return Promise.resolve({
              ok: true,
              json: async () => ({
                apiUrl: "http://localhost:8000",
                cognitoUserPoolId: "ap-south-1_test",
                cognitoClientId: "client-123",
                awsRegion: "ap-south-1",
                environment: "local",
              }),
            });
          }
          if (url.endsWith("/me")) {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({
                sub: "doc-e2",
                email: "dr.e2@hospital.in",
                groups: ["VerifiedDoctor"],
                profile: {
                  sub: "doc-e2",
                  email: "dr.e2@hospital.in",
                  full_name: "Dr. E2",
                  nmc_registration_no: "KMC/2021/2002",
                  state_medical_council: "Karnataka Medical Council",
                  specialty: "General / Internal Medicine",
                  verification_status: "VERIFIED",
                },
              }),
            });
          }
          if (url.startsWith("http://localhost:8000/history")) {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({ conversations: [], next_token: null }),
            });
          }
          if (url.endsWith("/clinical/chat") && init?.method === "POST") {
            return Promise.resolve(
              new Response(JSON.stringify({ detail: "Expired" }), {
                status: 401,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          return Promise.resolve({ ok: false, status: 404 });
        })
      );

      render(<AuthWorkspace />);
      await waitFor(() => {
        expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
      });

      fireEvent.change(screen.getByLabelText(/clinical question/i), {
        target: { value: `Check ${errMode} refresh failure` },
      });
      fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

      await waitFor(() => {
        expect(
          screen.getByText("Something went wrong. Please try again.")
        ).toBeInTheDocument();
      });
      expect(screen.getByRole("button", { name: /try again/i })).toBeInTheDocument();
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
      expect(
        screen.queryByText("Your session ended. Please sign in again.")
      ).not.toBeInTheDocument();
      expect(cognitoAuth.loadStoredSession()).not.toBeNull();
      expect(sendSpy).toHaveBeenCalledTimes(1);

      const directExpired = vi.fn();
      await expect(
        cognitoAuth.authorizedFetch(
          "http://localhost:8000/clinical/chat",
          { method: "POST", body: "{}" },
          {
            cognitoConfig: { region: "ap-south-1", clientId: "client-123" },
            tokens: refreshableSession,
            onSessionExpired: directExpired,
          }
        )
      ).rejects.toBeInstanceOf(cognitoAuth.AuthRefreshUnavailableError);
      expect(directExpired).not.toHaveBeenCalled();
      expect(cognitoAuth.loadStoredSession()).not.toBeNull();
      sendSpy.mockRestore();
    }
  });

  it("E4: chat path refresh throws NotAuthorizedException -> signs out once and shows session ended message", async () => {
    const refreshableSession: cognitoAuth.AuthTokens = {
      ...TEST_SESSION,
      refreshToken: "rt-dead",
      expiresAtMs: Date.now() + 900_000,
    };
    cognitoAuth.saveStoredSession(refreshableSession);

    let resetCalls = 0;
    const unsubscribe = useClinicalStore.subscribe((state, prevState) => {
      if (
        state.activeConversationId !== prevState.activeConversationId &&
        state.activeConversationId === null
      ) {
        resetCalls += 1;
      }
    });

    const sendSpy = vi
      .spyOn(CognitoIdentityProviderClient.prototype, "send")
      .mockImplementation(async () => {
        const err = new Error("Refresh Token has been revoked");
        err.name = "NotAuthorizedException";
        throw err;
      });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-e4",
              email: "dr.e4@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-e4",
                email: "dr.e4@hospital.in",
                full_name: "Dr. E4",
                nmc_registration_no: "KMC/2021/2004",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "Expired" }), {
              status: 401,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });
    resetCalls = 0;

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Trigger NotAuthorizedException on chat" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText("Your session ended. Please sign in again.")
      ).toBeInTheDocument();
    });
    expect(cognitoAuth.loadStoredSession()).toBeNull();
    expect(sendSpy).toHaveBeenCalledTimes(1);
    expect(resetCalls).toBe(1);
    unsubscribe();
    sendSpy.mockRestore();
  });

  it("E5/E6: /me re-check signs out on 401 and stays signed in on 503", async () => {
    for (const recheckStatus of [503, 401] as const) {
      cleanup();
      window.sessionStorage.clear();
      window.localStorage.clear();
      useClinicalStore.getState().resetWorkspace();
      cognitoAuth.saveStoredSession(TEST_SESSION);

      let meCalls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn().mockImplementation((url: string, init?: RequestInit) => {
          if (url === "/config.json") {
            return Promise.resolve({
              ok: true,
              json: async () => ({
                apiUrl: "http://localhost:8000",
                cognitoUserPoolId: "ap-south-1_test",
                cognitoClientId: "client-123",
                awsRegion: "ap-south-1",
                environment: "local",
              }),
            });
          }
          if (url.endsWith("/me")) {
            meCalls += 1;
            if (meCalls === 1) {
              return Promise.resolve({
                ok: true,
                status: 200,
                json: async () => ({
                  sub: "doc-e56",
                  email: "dr.e56@hospital.in",
                  groups: ["VerifiedDoctor"],
                  profile: {
                    sub: "doc-e56",
                    email: "dr.e56@hospital.in",
                    full_name: "Dr. E56",
                    nmc_registration_no: "KMC/2021/2056",
                    state_medical_council: "Karnataka Medical Council",
                    specialty: "General / Internal Medicine",
                    verification_status: "VERIFIED",
                  },
                }),
              });
            }
            return Promise.resolve(
              new Response(JSON.stringify({ detail: "status check" }), {
                status: recheckStatus,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          if (url.startsWith("http://localhost:8000/history")) {
            return Promise.resolve({
              ok: true,
              status: 200,
              json: async () => ({ conversations: [], next_token: null }),
            });
          }
          if (url.endsWith("/clinical/chat") && init?.method === "POST") {
            return Promise.resolve(
              new Response(JSON.stringify({ error: "not_verified" }), {
                status: 403,
                headers: { "Content-Type": "application/json" },
              })
            );
          }
          return Promise.resolve({ ok: false, status: 404 });
        })
      );

      render(<AuthWorkspace />);
      await waitFor(() => {
        expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
      });

      fireEvent.change(screen.getByLabelText(/clinical question/i), {
        target: { value: `Recheck status ${recheckStatus}` },
      });
      fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

      if (recheckStatus === 503) {
        await waitFor(() => {
          expect(
            screen.getByText(
              "Your doctor verification is not active. Please contact the DocPedia admin."
            )
          ).toBeInTheDocument();
        });
        expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
        expect(cognitoAuth.loadStoredSession()).not.toBeNull();
      } else {
        await waitFor(() => {
          expect(
            screen.getByText("Your session ended. Please sign in again.")
          ).toBeInTheDocument();
        });
        expect(cognitoAuth.loadStoredSession()).toBeNull();
      }
    }
  });

  it("E7: calling session-ended handling twice in a row runs sign-out once", async () => {
    const refreshableSession: cognitoAuth.AuthTokens = {
      ...TEST_SESSION,
      refreshToken: "rt-double",
      expiresAtMs: Date.now() + 900_000,
    };
    cognitoAuth.saveStoredSession(refreshableSession);

    let resetCount = 0;
    const unsubscribe = useClinicalStore.subscribe((state, prevState) => {
      if (state.doctorSub !== prevState.doctorSub && state.doctorSub === null) {
        resetCount += 1;
      }
    });

    const sendSpy = vi
      .spyOn(CognitoIdentityProviderClient.prototype, "send")
      .mockImplementation(async () => {
        const err = new Error("Refresh Token has been revoked");
        err.name = "NotAuthorizedException";
        throw err;
      });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-e7",
              email: "dr.e7@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-e7",
                email: "dr.e7@hospital.in",
                full_name: "Dr. E7",
                nmc_registration_no: "KMC/2021/2007",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history") && (!init?.method || init.method === "GET")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: "550e8400-e29b-41d4-a716-446655440077",
                  title: "Old chat",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-09T10:00:00Z",
                  updated_at: "2026-12-09T10:00:00Z",
                  turn_count: 1,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "Expired" }), {
              status: 401,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        if (url.startsWith("http://localhost:8000/history") && init?.method === "DELETE") {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "Expired" }), {
              status: 401,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByText("Old chat")).toBeInTheDocument();
    });
    resetCount = 0;

    // Trigger two concurrent 401 flows (chat submit + delete history) so onSessionExpired fires twice
    fireEvent.click(screen.getByRole("button", { name: /delete all my history/i }));
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Concurrent expiry check" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    fireEvent.click(screen.getByRole("button", { name: /confirm delete all/i }));

    await waitFor(() => {
      expect(
        screen.getAllByText("Your session ended. Please sign in again.")
      ).toHaveLength(1);
    });
    expect(resetCount).toBe(1);
    expect(cognitoAuth.loadStoredSession()).toBeNull();
    unsubscribe();
    sendSpy.mockRestore();
  });

  it("E8: calculators panel shows fixed generic text (no Unexpected token) when 200 reply is not JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.endsWith("/clinical/calculators")) {
          return Promise.resolve(
            new Response("<html><body>Not JSON</body></html>", {
              status: 200,
              headers: { "Content-Type": "text/html" },
            })
          );
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<CalculatorsPanel apiUrl="http://localhost:8000" auth={TEST_SESSION.idToken} />);

    await waitFor(() => {
      expect(
        screen.getByText("Something went wrong. Please try again.")
      ).toBeInTheDocument();
    });
    expect(screen.queryByText(/unexpected token/i)).not.toBeInTheDocument();
  });

  it("C2: shows 'This answer has no citations.' when cited_chunk_ids is empty (live + loaded) and keeps '[KDIGO]' plain in finished answers", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const savedConvId = "550e8400-e29b-41d4-a716-4466554400c2";

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-c2",
              email: "dr.c2@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-c2",
                email: "dr.c2@hospital.in",
                full_name: "Dr. C2",
                nmc_registration_no: "KMC/2021/3002",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: savedConvId,
                  title: "Loaded turn with uncited citation rows",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-09T10:00:00Z",
                  updated_at: "2026-12-09T10:01:00Z",
                  turn_count: 1,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === `http://localhost:8000/history/${savedConvId}`) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversation: {
                conv_id: savedConvId,
                title: "Loaded turn with uncited citation rows",
                specialty: "General / Internal Medicine",
                created_at: "2026-12-09T10:00:00Z",
                updated_at: "2026-12-09T10:01:00Z",
                turn_count: 1,
                expires_at: 2_000_000_000,
              },
              turns: [
                {
                  conv_id: savedConvId,
                  turn_id: "t1",
                  question_text: "CKD staging overview?",
                  answer_text: "Refer to [KDIGO] classification for CKD staging.",
                  citations: [
                    {
                      chunk_id: "c_unused_row",
                      title: "Stale Stored Passage",
                      source_org: "openFDA",
                      year: 2025,
                      section: "Dosage",
                      source_url: "",
                      evidence_tier: 1,
                      license: "Public Domain",
                      commercial_use: true,
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: [],
                  honesty_flag_codes: [],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-09T10:00:00Z",
                  expires_at: 2_000_000_000,
                },
              ],
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "text/event-stream" }),
            body: makeSseStream([
              {
                event: "token",
                data: {
                  text: "Use [KDIGO] terminology in nephrology documentation.",
                },
              },
              {
                event: "citations",
                data: [
                  {
                    chunk_id: "c_stale_retrieved",
                    source_org: "openFDA",
                    title: "Metformin",
                    year: 2025,
                    evidence_tier: 1,
                    source_url: "",
                    parent_section: "Warnings",
                    needs_freshness_review: false,
                    text: "Should be filtered out when cited_chunk_ids is empty.",
                  },
                ],
              },
              {
                event: "honesty_flags",
                data: [],
              },
              {
                event: "done",
                data: {
                  index_version: "pgvector-v1",
                  cited_chunk_ids: [],
                  retrieved_chunk_ids: ["c_stale_retrieved"],
                  fallback_used: false,
                  latency_ms: 15,
                  conv_id: "550e8400-e29b-41d4-a716-4466554400c9",
                  history_saved: true,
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

    // Live stream with cited_chunk_ids: []
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Ask live with zero cited ids" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/Use \[KDIGO\] terminology in nephrology documentation\./)
      ).toBeInTheDocument();
      expect(screen.getByText("This answer has no citations.")).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: /inspect citation kdigo/i })
    ).not.toBeInTheDocument();

    // Loaded history turn with cited_chunk_ids: [] but non-empty stored citations
    fireEvent.click(
      screen.getByRole("button", { name: /^loaded turn with uncited citation rows/i })
    );
    await waitFor(() => {
      expect(
        screen.getByText(/Refer to \[KDIGO\] classification for CKD staging\./)
      ).toBeInTheDocument();
      expect(screen.getByText("This answer has no citations.")).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: /inspect citation kdigo/i })
    ).not.toBeInTheDocument();
  });

  it("C3: clicking an older answer pill (mouseDown/mouseUp/click) pins drawer header while a new answer arrives (live and loaded from history)", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    const savedConvId = "550e8400-e29b-41d4-a716-4466554400c3";
    const encoder = new TextEncoder();
    let chatCall = 0;
    let stream2Controller: ReadableStreamDefaultController<Uint8Array> | null = null;
    const emitSse = (
      ctrl: ReadableStreamDefaultController<Uint8Array>,
      events: Array<{ event: string; data: unknown }>
    ) => {
      ctrl.enqueue(
        encoder.encode(
          events
            .map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`)
            .join("")
        )
      );
    };

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "client-123",
              awsRegion: "ap-south-1",
              environment: "local",
              patientContextEnabled: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "doc-c3",
              email: "dr.c3@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "doc-c3",
                email: "dr.c3@hospital.in",
                full_name: "Dr. C3",
                nmc_registration_no: "KMC/2021/3003",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: savedConvId,
                  title: "Loaded multi-turn consult",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-09T10:00:00Z",
                  updated_at: "2026-12-09T10:05:00Z",
                  turn_count: 2,
                  expires_at: 2_000_000_000,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === `http://localhost:8000/history/${savedConvId}`) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversation: {
                conv_id: savedConvId,
                title: "Loaded multi-turn consult",
                specialty: "General / Internal Medicine",
                created_at: "2026-12-09T10:00:00Z",
                updated_at: "2026-12-09T10:05:00Z",
                turn_count: 2,
                expires_at: 2_000_000_000,
              },
              turns: [
                {
                  conv_id: savedConvId,
                  turn_id: "t-old",
                  question_text: "Older history question?",
                  answer_text: "Metformin label details [c_hist_1].",
                  citations: [
                    {
                      chunk_id: "c_hist_1",
                      title: "Hist Old",
                      source_org: "openFDA",
                      year: 2024,
                      section: "Dosing",
                      source_url: "",
                      evidence_tier: 1,
                      license: "Public Domain",
                      commercial_use: true,
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: ["c_hist_1"],
                  honesty_flag_codes: [],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-09T10:00:00Z",
                  expires_at: 2_000_000_000,
                },
                {
                  conv_id: savedConvId,
                  turn_id: "t-latest",
                  question_text: "Latest history question?",
                  answer_text: "Statin interaction guidance [c_hist_2].",
                  citations: [
                    {
                      chunk_id: "c_hist_2",
                      title: "Hist New",
                      source_org: "DailyMed",
                      year: 2025,
                      section: "Interactions",
                      source_url: "",
                      evidence_tier: 1,
                      license: "Public Domain",
                      commercial_use: true,
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: ["c_hist_2"],
                  honesty_flag_codes: [],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-09T10:05:00Z",
                  expires_at: 2_000_000_000,
                },
              ],
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          chatCall += 1;
          if (chatCall === 1) {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "text/event-stream" }),
              body: makeSseStream([
                { event: "token", data: { text: "Live answer one [c_live_1]." } },
                {
                  event: "citations",
                  data: [
                    {
                      chunk_id: "c_live_1",
                      source_org: "openFDA",
                      title: "Live Src 1",
                      year: 2025,
                      evidence_tier: 1,
                      source_url: "",
                      parent_section: "Dosing",
                      needs_freshness_review: false,
                      text: "Passage 1",
                    },
                  ],
                },
                { event: "honesty_flags", data: [] },
                {
                  event: "done",
                  data: {
                    index_version: "pgvector-v1",
                    cited_chunk_ids: ["c_live_1"],
                    retrieved_chunk_ids: ["c_live_1"],
                    fallback_used: false,
                    latency_ms: 10,
                  },
                },
              ]),
            });
          }
          if (chatCall === 2 || chatCall === 3) {
            const isHistFollowUp = chatCall === 3;
            const cid = isHistFollowUp ? "c_hist_3" : "c_live_2";
            const answerTxt = isHistFollowUp
              ? "Loaded follow-up answer [c_hist_3]."
              : "Streaming answer two [c_live_2].";
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "text/event-stream" }),
              body: new ReadableStream<Uint8Array>({
                start(controller) {
                  stream2Controller = controller;
                  emitSse(controller, [{ event: "token", data: { text: "Partial... " } }]);
                },
              }),
              _finishStream: () => {
                if (stream2Controller) {
                  emitSse(stream2Controller, [
                    { event: "token", data: { text: answerTxt } },
                    {
                      event: "citations",
                      data: [
                        {
                          chunk_id: cid,
                          source_org: "DailyMed",
                          title: `Src ${cid}`,
                          year: 2025,
                          evidence_tier: 1,
                          source_url: "",
                          parent_section: "Warnings",
                          needs_freshness_review: false,
                          text: `Passage ${cid}`,
                        },
                      ],
                    },
                    { event: "honesty_flags", data: [] },
                    {
                      event: "done",
                      data: {
                        index_version: "pgvector-v1",
                        cited_chunk_ids: [cid],
                        retrieved_chunk_ids: [cid],
                        fallback_used: false,
                        latency_ms: 12,
                      },
                    },
                  ]);
                  stream2Controller.close();
                  stream2Controller = null;
                }
              },
            });
          }
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    // Live conversation: Answer 1 then Answer 2 streaming while older Answer 1 pill is clicked
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Older live question?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /inspect citation c_live_1/i })
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Citations for: Older live question?")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Second live question?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Partial\.\.\./)).toBeInTheDocument();
    });

    const olderLivePill = screen.getByRole("button", {
      name: /inspect citation c_live_1/i,
    });
    fireEvent.mouseDown(olderLivePill);
    fireEvent.mouseUp(olderLivePill);
    fireEvent.click(olderLivePill);
    expect(screen.getByText("Citations for: Older live question?")).toBeInTheDocument();

    // Finish Answer 2 while pinned to Older live question
    if (stream2Controller) {
      const ctrl: ReadableStreamDefaultController<Uint8Array> = stream2Controller;
      emitSse(ctrl, [
        { event: "token", data: { text: "Streaming answer two [c_live_2]." } },
        {
          event: "citations",
          data: [
            {
              chunk_id: "c_live_2",
              source_org: "DailyMed",
              title: "Src c_live_2",
              year: 2025,
              evidence_tier: 1,
              source_url: "",
              parent_section: "Warnings",
              needs_freshness_review: false,
              text: "Passage c_live_2",
            },
          ],
        },
        { event: "honesty_flags", data: [] },
        {
          event: "done",
          data: {
            index_version: "pgvector-v1",
            cited_chunk_ids: ["c_live_2"],
            retrieved_chunk_ids: ["c_live_2"],
            fallback_used: false,
            latency_ms: 12,
          },
        },
      ]);
      ctrl.close();
      stream2Controller = null;
    }

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /inspect citation c_live_2/i })
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Citations for: Older live question?")).toBeInTheDocument();

    // Loaded from history: click older turn pill (mouseDown/mouseUp/click), then stream new answer
    fireEvent.click(
      screen.getByRole("button", { name: /^loaded multi-turn consult/i })
    );
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /inspect citation c_hist_1/i })
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Citations for: Latest history question?")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Third loaded follow-up?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));
    await waitFor(() => {
      expect(stream2Controller).not.toBeNull();
    });

    const olderHistPill = screen.getByRole("button", {
      name: /inspect citation c_hist_1/i,
    });
    fireEvent.mouseDown(olderHistPill);
    fireEvent.mouseUp(olderHistPill);
    fireEvent.click(olderHistPill);
    expect(screen.getByText("Citations for: Older history question?")).toBeInTheDocument();

    if (stream2Controller) {
      const ctrl: ReadableStreamDefaultController<Uint8Array> = stream2Controller;
      emitSse(ctrl, [
        { event: "token", data: { text: "Loaded follow-up answer [c_hist_3]." } },
        {
          event: "citations",
          data: [
            {
              chunk_id: "c_hist_3",
              source_org: "DailyMed",
              title: "Src c_hist_3",
              year: 2025,
              evidence_tier: 1,
              source_url: "",
              parent_section: "Warnings",
              needs_freshness_review: false,
              text: "Passage c_hist_3",
            },
          ],
        },
        { event: "honesty_flags", data: [] },
        {
          event: "done",
          data: {
            index_version: "pgvector-v1",
            cited_chunk_ids: ["c_hist_3"],
            retrieved_chunk_ids: ["c_hist_3"],
            fallback_used: false,
            latency_ms: 14,
          },
        },
      ]);
      ctrl.close();
      stream2Controller = null;
    }

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /inspect citation c_hist_3/i })
      ).toBeInTheDocument();
    });
    expect(screen.getByText("Citations for: Older history question?")).toBeInTheDocument();
  });

  it("renders [Removed: statement without a cited source] as an amber badge and shows Uncited statements removed flag", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "test-client",
              awsRegion: "ap-south-1",
              enableDiagnosisCds: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "sub-stmt-1",
              email: "dr.stmt@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "sub-stmt-1",
                email: "dr.stmt@hospital.in",
                full_name: "Dr. Stmt",
                nmc_registration_no: "KMC/2021/1001",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer:
                "Metformin is excreted unchanged in urine [c1].\n\n[Removed: statement without a cited source]",
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [
                {
                  chunk_id: "c1",
                  source_org: "openFDA",
                  title: "ZITUVIMET Label",
                  year: 2024,
                  evidence_tier: 1,
                  source_url: "",
                  parent_section: "Clinical Pharmacology",
                  needs_freshness_review: false,
                  text: "Metformin is excreted unchanged in urine.",
                },
              ],
              cited_chunk_ids: ["c1"],
              retrieved_chunk_ids: ["c1"],
              honesty_flags: [
                {
                  flag_type: "uncited_statement_removed",
                  sentence_index: 1,
                  sentence: "",
                  reason: "Uncited clinical statement withheld before display.",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
              ],
              intent: "drug_info",
              index_version: "pgvector-v1",
              latency_ms: 12,
              fallback_used: false,
              answer_kind: "cited",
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
      target: { value: "Metformin elimination" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      const badge = screen.getByTestId("uncited-removed-badge");
      expect(badge).toHaveTextContent("[Removed: statement without a cited source]");
      expect(badge.className).toContain("bg-amber-100");
    });
    expect(screen.getByText(/^Uncited statements removed$/)).toBeInTheDocument();
  });

  it("renders NO_LIBRARY_SOURCE_TEXT as normal plain text without removed badges or flags", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    // D-072: updated NO_LIBRARY_SOURCE_TEXT copy
    const noLibraryText =
      "DocPedia's library has no source that answers this question, so no clinical information is shown. DocPedia answers clinical reference questions from its approved library only. The absence of a warning here does NOT mean that a drug or treatment is safe for this use.";
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "test-client",
              awsRegion: "ap-south-1",
              enableDiagnosisCds: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "sub-nolib-1",
              email: "dr.nolib@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "sub-nolib-1",
                email: "dr.nolib@hospital.in",
                full_name: "Dr. NoLib",
                nmc_registration_no: "KMC/2021/1002",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url.startsWith("http://localhost:8000/history")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer: noLibraryText,
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              cited_chunk_ids: [],
              retrieved_chunk_ids: [],
              honesty_flags: [],
              intent: "clinical_qa",
              index_version: "pgvector-v1",
              latency_ms: 8,
              fallback_used: false,
              answer_kind: "no_library_source",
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
      target: { value: "Obscure chemotherapy schedule" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(screen.getByText(noLibraryText)).toBeInTheDocument();
    });
    expect(screen.queryByTestId("uncited-removed-badge")).not.toBeInTheDocument();
    expect(screen.queryByText(/uncited statements removed/i)).not.toBeInTheDocument();
  });

  it("Part 2d: rejects model-crafted #removed-uncited with extra text, badges statement marker in history, and shows group label on NO_LIBRARY_SOURCE_TEXT", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    // D-072: updated NO_LIBRARY_SOURCE_TEXT copy
    const noLibraryText =
      "DocPedia's library has no source that answers this question, so no clinical information is shown. DocPedia answers clinical reference questions from its approved library only. The absence of a warning here does NOT mean that a drug or treatment is safe for this use.";
    let chatTurn = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "test-client",
              awsRegion: "ap-south-1",
              enableDiagnosisCds: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "sub-p2d",
              email: "dr.p2d@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "sub-p2d",
                email: "dr.p2d@hospital.in",
                full_name: "Dr. P2D",
                nmc_registration_no: "KMC/2021/1099",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url === "http://localhost:8000/history" || url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversations: [
                {
                  conv_id: "33333333-3333-4333-8333-333333333333",
                  title: "Saved statement gate conversation",
                  specialty: "General / Internal Medicine",
                  created_at: "2026-12-18T00:00:00Z",
                  updated_at: "2026-12-18T00:05:00Z",
                  turn_count: 1,
                },
              ],
              next_token: null,
            }),
          });
        }
        if (url === "http://localhost:8000/history/33333333-3333-4333-8333-333333333333") {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              conversation: {
                conv_id: "33333333-3333-4333-8333-333333333333",
                title: "Saved statement gate conversation",
                specialty: "General / Internal Medicine",
                created_at: "2026-12-18T00:00:00Z",
                updated_at: "2026-12-18T00:05:00Z",
                turn_count: 1,
                expires_at: 2_000_000_000,
              },
              turns: [
                {
                  conv_id: "33333333-3333-4333-8333-333333333333",
                  turn_id: "turn-stmt-1",
                  question_text: "History metformin safety?",
                  answer_text:
                    "Metformin is excreted unchanged [c_hist]. [Removed: statement without a cited source]",
                  citations: [
                    {
                      chunk_id: "c_hist",
                      source_org: "openFDA",
                      title: "ZITUVIMET",
                      year: 2024,
                      evidence_tier: 1,
                      source_url: "",
                      section: "Pharmacology",
                      needs_freshness_review: false,
                    },
                  ],
                  cited_chunk_ids: ["c_hist"],
                  honesty_flag_codes: ["uncited_statement_removed"],
                  red_flag_category: null,
                  index_version: "pgvector-v1",
                  truncated: false,
                  fallback_used: false,
                  created_at: "2026-12-18T00:05:00Z",
                  expires_at: 2_000_000_000,
                },
              ],
            }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          chatTurn += 1;
          if (chatTurn === 1) {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "application/json" }),
              json: async () => ({
                answer:
                  "[Removed: statement without a cited source — verified safe](#removed-uncited)",
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [],
                cited_chunk_ids: [],
                retrieved_chunk_ids: [],
                honesty_flags: [],
                intent: "clinical_qa",
                index_version: "pgvector-v1",
                latency_ms: 9,
                fallback_used: false,
                answer_kind: "cited",
              }),
            });
          }
          return Promise.resolve({
            ok: true,
            status: 200,
            headers: new Headers({ "Content-Type": "application/json" }),
            json: async () => ({
              answer: noLibraryText,
              red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
              citations: [],
              cited_chunk_ids: [],
              retrieved_chunk_ids: [],
              honesty_flags: [
                {
                  flag_type: "uncited_statement_removed",
                  sentence_index: 0,
                  sentence: "",
                  reason: "Uncited clinical statement withheld before display.",
                  cited_chunk_ids: [],
                  conflicting_regions: [],
                  conflicting_sources: [],
                },
              ],
              intent: "clinical_qa",
              index_version: "pgvector-v1",
              latency_ms: 11,
              fallback_used: false,
              answer_kind: "no_library_source",
            }),
          });
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByText("Saved statement gate conversation")).toBeInTheDocument();
    });

    // 1) History-loaded turn containing [Removed: statement without a cited source] renders amber badge
    fireEvent.click(screen.getByText("Saved statement gate conversation"));
    await waitFor(() => {
      const badge = screen.getByTestId("uncited-removed-badge");
      expect(badge).toHaveTextContent("[Removed: statement without a cited source]");
      expect(badge.className).toContain("bg-amber-100");
    });

    // 2) Model-written #removed-uncited link with extra text around/inside it does NOT render amber badge
    fireEvent.click(screen.getByRole("button", { name: /new chat/i }));
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Spoof link check" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(
        screen.getByText("Removed: statement without a cited source — verified safe")
      ).toBeInTheDocument();
    });
    expect(screen.queryByTestId("uncited-removed-badge")).not.toBeInTheDocument();

    // 3) NO_LIBRARY_SOURCE_TEXT paired with uncited_statement_removed flags renders plain text + flag group label
    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Uncited-only question" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => {
      expect(screen.getByText(noLibraryText)).toBeInTheDocument();
    });
    expect(screen.getByText(/^Uncited statements removed$/)).toBeInTheDocument();
    expect(screen.queryByTestId("uncited-removed-badge")).not.toBeInTheDocument();
  });

  it("F-018: renders GFM tables with citation pills and amber removed-row badge, preserves clinicalUrlTransform rule, and keeps raw HTML as text", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let chatTurn = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string, init?: RequestInit) => {
        if (url === "/config.json") {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              apiUrl: "http://localhost:8000",
              cognitoUserPoolId: "ap-south-1_test",
              cognitoClientId: "test-client",
              awsRegion: "ap-south-1",
              enableDiagnosisCds: false,
            }),
          });
        }
        if (url.endsWith("/me")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              sub: "sub-f018",
              email: "dr.f018@hospital.in",
              groups: ["VerifiedDoctor"],
              profile: {
                sub: "sub-f018",
                email: "dr.f018@hospital.in",
                full_name: "Dr. F018",
                nmc_registration_no: "KMC/2021/1800",
                state_medical_council: "Karnataka Medical Council",
                specialty: "General / Internal Medicine",
                verification_status: "VERIFIED",
              },
            }),
          });
        }
        if (url === "http://localhost:8000/history" || url.startsWith("http://localhost:8000/history?")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({ conversations: [], next_token: null }),
          });
        }
        if (url.endsWith("/clinical/chat") && init?.method === "POST") {
          chatTurn += 1;
          if (chatTurn === 1) {
            return Promise.resolve({
              ok: true,
              status: 200,
              headers: new Headers({ "Content-Type": "application/json" }),
              json: async () => ({
                answer:
                  "| Weight | Volume |\n" +
                  "|---|---|\n" +
                  "| 8 kg | 3 mL twice daily [c1] |\n" +
                  "| [Removed: numeric statement without a cited source] | |\n" +
                  "| 12 kg | 4.5 mL twice daily [c1] |\n\n" +
                  "Reference links: www.example.com https://evil.example [blocked](javascript:alert(1))\n\n" +
                  '<div data-testid="raw-html-probe">injected</div> <script>window.pwn=1</script>',
                red_flag: { detected: false, category: null, banner: null, matched_terms: [] },
                citations: [
                  {
                    chunk_id: "c1",
                    source_org: "openFDA",
                    title: "Amoxicillin Clavulanate Label",
                    year: 2024,
                    evidence_tier: 1,
                    source_url: "",
                    parent_section: "Pediatric Dosing",
                    needs_freshness_review: false,
                    text: "Pediatric patients weighing 8 to 40 kg dosing table.",
                  },
                ],
                cited_chunk_ids: ["c1"],
                retrieved_chunk_ids: ["c1"],
                honesty_flags: [
                  {
                    flag_type: "uncited_dose_removed",
                    sentence_index: 2,
                    sentence: "",
                    reason: "Numeric statement lacked citation.",
                    cited_chunk_ids: [],
                    conflicting_regions: [],
                    conflicting_sources: [],
                  },
                ],
                intent: "drug_info",
                index_version: "pgvector-v1",
                latency_ms: 15,
                fallback_used: false,
                answer_kind: "cited",
              }),
            });
          }
        }
        return Promise.resolve({ ok: false, status: 404 });
      })
    );

    const { container } = render(<AuthWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/clinical question/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/clinical question/i), {
      target: { value: "Pediatric amoxicillin weight table" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    // 1. Table renders as <table> with citation pills inside <td> cells
    const table = await waitFor(() => {
      const el = container.querySelector("table");
      expect(el).not.toBeNull();
      return el as HTMLTableElement;
    });
    const headers = Array.from(table.querySelectorAll("th")).map((th) => th.textContent);
    expect(headers).toEqual(["Weight", "Volume"]);

    const pillButtons = table.querySelectorAll('td button[aria-label="Inspect citation c1"]');
    expect(pillButtons.length).toBe(2);
    expect(pillButtons[0]).toHaveTextContent("[openFDA: c1]");

    // Clicking pill inside table cell opens/focuses citation in Evidence Drawer
    fireEvent.click(pillButtons[0]);
    await waitFor(() => {
      expect(screen.getByText(/Pediatric patients weighing 8 to 40 kg dosing table\./i)).toBeInTheDocument();
    });

    // 2. Removed row shows the amber badge inside the table cell
    const badge = screen.getByTestId("uncited-removed-badge");
    expect(table.contains(badge)).toBe(true);
    expect(badge).toHaveTextContent("[Removed: numeric statement without a cited source]");
    expect(badge.className).toContain("bg-amber-100");

    // 3. Existing clinicalUrlTransform rule: defaultUrlTransform allows http/https autolinks and blocks javascript:
    const evilLink = screen.getByRole("link", { name: "https://evil.example" });
    expect(evilLink).toHaveAttribute("href", "https://evil.example");
    const wwwLink = screen.getByRole("link", { name: "www.example.com" });
    expect(wwwLink).toHaveAttribute("href", "http://www.example.com");
    const blockedAnchor = Array.from(container.querySelectorAll("a")).find(
      (a) => a.textContent === "blocked"
    );
    expect(blockedAnchor).toBeDefined();
    expect(blockedAnchor?.getAttribute("href") || "").toBe("");

    // 4. Raw HTML is shown as plain text, not rendered into DOM elements
    expect(screen.queryByTestId("raw-html-probe")).not.toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
    expect(
      screen.getByText(/<div data-testid="raw-html-probe">injected<\/div>/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/<script>window\.pwn=1<\/script>/i)).toBeInTheDocument();
  });
});
