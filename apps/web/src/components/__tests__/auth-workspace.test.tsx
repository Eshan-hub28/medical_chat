import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AuthWorkspace } from "@/components/auth-workspace";
import * as cognitoAuth from "@/lib/cognito-auth";

const TEST_SESSION: cognitoAuth.AuthTokens = {
  idToken: "mock-id-token",
  accessToken: "mock-access-token",
  expiresAtMs: Date.now() + 900_000,
};

function mockFetchForProfile(
  initialStatus: "UNVERIFIED" | "PENDING" | "VERIFIED" | "REJECTED",
  options?: { onVerifyPost?: (body: Record<string, unknown>) => void }
) {
  let currentProfile = {
    sub: "doc-sub-1",
    email: "dr.ananya@hospital.in",
    full_name: initialStatus === "UNVERIFIED" ? "" : "Dr. Ananya Rao",
    nmc_registration_no:
      initialStatus === "UNVERIFIED" ? null : "KMC/2021/54321",
    state_medical_council:
      initialStatus === "UNVERIFIED" ? null : "Karnataka Medical Council",
    specialty:
      initialStatus === "UNVERIFIED" ? null : "General / Internal Medicine",
    verification_status: initialStatus,
    verified_at:
      initialStatus === "VERIFIED" ? "2026-12-05T03:00:00+00:00" : null,
    annual_reverify_due:
      initialStatus === "VERIFIED" ? "2027-12-05T03:00:00+00:00" : null,
  };

  return vi.fn().mockImplementation((url: string, init?: RequestInit) => {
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

    if (url.endsWith("/me") && (!init?.method || init.method === "GET")) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({
          sub: "doc-sub-1",
          email: "dr.ananya@hospital.in",
          groups: [],
          profile: currentProfile,
        }),
      });
    }

    if (url.endsWith("/me/verification") && init?.method === "POST") {
      const parsed = JSON.parse(String(init.body)) as Record<string, unknown>;
      options?.onVerifyPost?.(parsed);
      currentProfile = {
        ...currentProfile,
        full_name: String(parsed.full_name),
        nmc_registration_no: String(parsed.nmc_registration_no).toUpperCase(),
        state_medical_council: String(parsed.state_medical_council),
        specialty: String(parsed.specialty),
        verification_status: "PENDING",
      };
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => currentProfile,
      });
    }

    if (url.endsWith("/health")) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({
          status: "ok",
          service: "docpedia-api",
          version: "0.1.0",
          environment: "chat-dev",
          aws_region: "ap-south-1",
          models: {
            fast_model: "in.anthropic.claude-haiku-4-5-20251001-v1:0",
            answer_model: "in.anthropic.claude-haiku-4-5-20251001-v1:0",
            embedding_model: "amazon.titan-embed-text-v2:0",
          },
          advisory_only: true,
          disclaimer: "Advisory only (SR-6).",
        }),
      });
    }

    return Promise.resolve({ ok: false, status: 404 });
  });
}

describe("AuthWorkspace & SR-11 Credential Gate", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
  });

  afterEach(() => {
    cleanup();
    window.sessionStorage.clear();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("shows SR-11 credential lock screen and locks clinical modules for unverified doctors", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    vi.stubGlobal("fetch", mockFetchForProfile("UNVERIFIED"));

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(
        screen.getByText(/doctor credential verification gate \(sr-11\)/i)
      ).toBeInTheDocument();
    });

    expect(screen.getByText(/dr\.ananya@hospital\.in/i)).toBeInTheDocument();
    expect(screen.getByText(/unverified account/i)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /clinical q&a/i })
    ).toBeDisabled();
    expect(
      screen.getByRole("button", { name: /drug safety/i })
    ).toBeDisabled();
    expect(
      screen.getByRole("button", { name: /calculators/i })
    ).toBeDisabled();
  });

  it("validates NMC registration number and submits credentials to PENDING", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    let postedBody: Record<string, unknown> | null = null;
    vi.stubGlobal(
      "fetch",
      mockFetchForProfile("UNVERIFIED", {
        onVerifyPost: (body) => {
          postedBody = body;
        },
      })
    );

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(
        screen.getByLabelText(/doctor full name \(as registered\)/i)
      ).toBeInTheDocument();
    });

    fireEvent.change(
      screen.getByLabelText(/doctor full name \(as registered\)/i),
      { target: { value: "Dr. Ananya Rao" } }
    );
    fireEvent.change(
      screen.getByLabelText(
        /nmc \/ state medical council registration number/i
      ),
      { target: { value: "ABC" } }
    );
    fireEvent.click(
      screen.getByRole("button", { name: /submit nmc \/ smc credentials/i })
    );

    await waitFor(() => {
      expect(screen.getByText(/validation error/i)).toBeInTheDocument();
    });
    expect(postedBody).toBeNull();

    // Fix registration number and submit cleanly
    fireEvent.change(
      screen.getByLabelText(
        /nmc \/ state medical council registration number/i
      ),
      { target: { value: "KMC/2021/54321" } }
    );
    fireEvent.change(screen.getByLabelText(/^state medical council$/i), {
      target: { value: "Karnataka Medical Council" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /submit nmc \/ smc credentials/i })
    );

    await waitFor(() => {
      expect(
        screen.getByText(/verification under clinical review/i)
      ).toBeInTheDocument();
    });
    expect(postedBody).toEqual({
      full_name: "Dr. Ananya Rao",
      nmc_registration_no: "KMC/2021/54321",
      state_medical_council: "Karnataka Medical Council",
      specialty: "General / Internal Medicine",
    });
    expect(screen.getByText(/verification pending/i)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /clinical q&a/i })
    ).toBeDisabled();
  });

  it("displays verified badge in top bar and unlocks clinical modules when VERIFIED", async () => {
    cognitoAuth.saveStoredSession(TEST_SESSION);
    vi.stubGlobal("fetch", mockFetchForProfile("VERIFIED"));

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(
        screen.getByText(/verified medical professional access active/i)
      ).toBeInTheDocument();
    });

    expect(screen.getByText("Verified Doctor")).toBeInTheDocument();
    expect(screen.getByText("dr.ananya@hospital.in")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /sign out of docpedia/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /clinical q&a/i })
    ).toBeEnabled();
    expect(
      screen.getByRole("button", { name: /drug safety/i })
    ).toBeEnabled();
    expect(
      screen.getByRole("button", { name: /calculators/i })
    ).toBeEnabled();
  });

  it("guides doctor through mandatory TOTP MFA setup with QR code and secret", async () => {
    vi.stubGlobal("fetch", mockFetchForProfile("VERIFIED"));
    vi.spyOn(cognitoAuth, "signInDoctor").mockResolvedValue({
      kind: "MFA_SETUP",
      session: "mfa-setup-session",
      secretCode: "JBSWY3DPEHPK3PXP",
      otpauthUri:
        "otpauth://totp/DocPedia:dr.ananya%40hospital.in?secret=JBSWY3DPEHPK3PXP&issuer=DocPedia",
      email: "dr.ananya@hospital.in",
    });

    render(<AuthWorkspace />);

    await waitFor(() => {
      expect(screen.getByLabelText(/work \/ medical email/i)).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/work \/ medical email/i), {
      target: { value: "dr.ananya@hospital.in" },
    });
    fireEvent.change(screen.getByLabelText(/^password$/i), {
      target: { value: "StrongMedicalPass#2026" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /sign in to docpedia/i })
    );

    await waitFor(() => {
      expect(
        screen.getByText(/mandatory totp mfa setup/i)
      ).toBeInTheDocument();
    });

    expect(
      screen.getByAltText(/totp authenticator qr code/i)
    ).toBeInTheDocument();
    expect(
      screen.getByDisplayValue("JBSWY3DPEHPK3PXP")
    ).toBeInTheDocument();
  });

  it("displays idle timeout warning before 15-minute session expiration", async () => {
    vi.useFakeTimers();
    cognitoAuth.saveStoredSession({
      ...TEST_SESSION,
      expiresAtMs: Date.now() + 900_000,
    });
    vi.stubGlobal("fetch", mockFetchForProfile("VERIFIED"));

    render(<AuthWorkspace idleWarningMs={5_000} idleTimeoutMs={65_000} />);

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    await act(async () => {
      vi.advanceTimersByTime(6_500);
    });

    expect(
      screen.getByText(/session timeout warning \(15-minute idle policy\)/i)
    ).toBeInTheDocument();
  });
});
