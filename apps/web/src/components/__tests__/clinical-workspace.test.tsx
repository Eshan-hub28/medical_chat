import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AuthWorkspace } from "@/components/auth-workspace";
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

  it("renders ClinicalReviewer queue and approves a pending doctor registration", async () => {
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
              groups: ["ClinicalReviewer"],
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
    expect(screen.getByText(/unsupported claim flag/i)).toBeInTheDocument();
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
});
