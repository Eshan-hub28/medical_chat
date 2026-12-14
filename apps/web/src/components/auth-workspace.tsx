"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import QRCode from "qrcode";
import {
  CheckCircle2,
  Copy,
  KeyRound,
  Lock,
  ShieldCheck,
  UserPlus,
} from "lucide-react";

import { CalculatorsPanel } from "@/components/calculators-panel";
import { ClinicalChat } from "@/components/clinical-chat";
import { ClinicalStatus } from "@/components/clinical-status";
import { ReviewerQueue } from "@/components/reviewer-queue";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  type VerificationStatus,
  WorkspaceShell,
} from "@/components/workspace-shell";
import {
  type AuthTokens,
  type CognitoAuthConfig,
  type CognitoSessionContext,
  IDLE_TIMEOUT_MS,
  IDLE_WARNING_MS,
  authorizedFetch,
  completeNewPasswordChallenge,
  completeTotpMfaChallenge,
  completeTotpMfaSetup,
  confirmDoctorSignUp,
  loadStoredSession,
  resendDoctorConfirmationCode,
  saveStoredSession,
  signInDoctor,
  signOutDoctor,
  signUpDoctor,
} from "@/lib/cognito-auth";
import {
  ClinicalApiError,
  deleteAllChatHistory,
  deleteChatHistoryConversation,
  getChatHistoryDetail,
  listChatHistory,
} from "@/lib/clinical-api";
import {
  purgeLegacyChatLocalStorage,
  useClinicalStore,
} from "@/lib/clinical-store";
import type { ClinicalModule } from "@/lib/clinical-types";
import {
  type DocPediaRuntimeConfig,
  loadRuntimeConfig,
} from "@/lib/runtime-config";

export interface DoctorProfile {
  sub: string;
  email: string;
  full_name: string;
  nmc_registration_no?: string | null;
  state_medical_council?: string | null;
  specialty?: string | null;
  verification_status: VerificationStatus;
  verified_at?: string | null;
  annual_reverify_due?: string | null;
  decision_reason?: string | null;
}

export interface MePayload {
  sub: string;
  email: string;
  groups: string[];
  profile: DoctorProfile;
}

type AuthScreenMode =
  | "SIGN_IN"
  | "SIGN_UP"
  | "CONFIRM_EMAIL"
  | "MFA_SETUP"
  | "MFA_CHALLENGE"
  | "NEW_PASSWORD";

const STATE_MEDICAL_COUNCILS = [
  "National Medical Commission (NMC)",
  "Delhi Medical Council",
  "Maharashtra Medical Council",
  "Karnataka Medical Council",
  "Tamil Nadu Medical Council",
  "Travancore-Cochin Medical Council",
  "Gujarat Medical Council",
  "West Bengal Medical Council",
  "Uttar Pradesh Medical Council",
];

const MEDICAL_SPECIALTIES = [
  "General / Internal Medicine",
  "Pediatrics",
  "Diabetology / Cardiology",
  "Obstetrics & Gynecology",
  "Emergency Medicine",
  "Other",
];

const NMC_REG_REGEX = /^[A-Za-z0-9][A-Za-z0-9/\-\s]{2,30}[A-Za-z0-9]$/;

export function validatePasswordStrength(password: string): string | null {
  if (password.length < 12) {
    return "Password must be at least 12 characters long.";
  }
  if (!/[a-z]/.test(password)) {
    return "Password must include at least one lowercase letter.";
  }
  if (!/[A-Z]/.test(password)) {
    return "Password must include at least one uppercase letter.";
  }
  if (!/[0-9]/.test(password)) {
    return "Password must include at least one number.";
  }
  if (!/[^A-Za-z0-9]/.test(password)) {
    return "Password must include at least one special symbol.";
  }
  return null;
}

export function validateNmcRegistrationNo(raw: string): string | null {
  const trimmed = raw.trim();
  if (!NMC_REG_REGEX.test(trimmed)) {
    return "Enter 4–32 characters using letters, numbers, '/', or '-' (e.g. KMC/2020/12345).";
  }
  const alnumCount = (trimmed.match(/[A-Za-z0-9]/g) ?? []).length;
  if (alnumCount < 4 || !/[0-9]/.test(trimmed)) {
    return "Registration number must include at least 4 alphanumeric characters and a digit.";
  }
  return null;
}

interface AuthWorkspaceProps {
  idleWarningMs?: number;
  idleTimeoutMs?: number;
}

export function AuthWorkspace({
  idleWarningMs = IDLE_WARNING_MS,
  idleTimeoutMs = IDLE_TIMEOUT_MS,
}: AuthWorkspaceProps) {
  const [runtimeConfig, setRuntimeConfig] =
    useState<DocPediaRuntimeConfig | null>(null);
  const [tokens, setTokens] = useState<AuthTokens | null>(null);
  const [me, setMe] = useState<MePayload | null>(null);
  const [profileLoading, setProfileLoading] = useState<boolean>(false);

  // Auth form states
  const [mode, setMode] = useState<AuthScreenMode>("SIGN_IN");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [confirmCode, setConfirmCode] = useState("");
  const [totpCode, setTotpCode] = useState("");
  const [newPassword, setNewPassword] = useState("");

  // Challenge context
  const [challengeSession, setChallengeSession] = useState("");
  const [mfaSecret, setMfaSecret] = useState("");
  const [mfaQrDataUrl, setMfaQrDataUrl] = useState("");
  const [copiedSecret, setCopiedSecret] = useState(false);

  // Verification submission form states
  const [regFullName, setRegFullName] = useState("");
  const [nmcRegNo, setNmcRegNo] = useState("");
  const [stateCouncil, setStateCouncil] = useState(STATE_MEDICAL_COUNCILS[0]);
  const [specialty, setSpecialty] = useState(MEDICAL_SPECIALTIES[0]);

  // Workspace module routing
  const activeModule = useClinicalStore((s) => s.activeModule);
  const setActiveModule = useClinicalStore((s) => s.setActiveModule);
  const initForDoctor = useClinicalStore((s) => s.initForDoctor);
  const setConversationsFromHistory = useClinicalStore(
    (s) => s.setConversationsFromHistory
  );
  const setConversationDetail = useClinicalStore((s) => s.setConversationDetail);
  const selectConversation = useClinicalStore((s) => s.selectConversation);
  const removeConversation = useClinicalStore((s) => s.removeConversation);
  const clearAllConversations = useClinicalStore((s) => s.clearAllConversations);
  const resetWorkspace = useClinicalStore((s) => s.resetWorkspace);
  const historyNextToken = useClinicalStore((s) => s.historyNextToken);
  const [drugSafetyMode, setDrugSafetyMode] = useState(false);

  // Feedback & idle state
  const [authBusy, setAuthBusy] = useState(false);
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);
  const [verifyNotice, setVerifyNotice] = useState<string | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [historyLoadingMore, setHistoryLoadingMore] = useState(false);

  const lastActivityMsRef = useRef<number>(Date.now());
  const idleWarningShownRef = useRef<boolean>(false);
  const [idleWarningSecondsLeft, setIdleWarningSecondsLeft] = useState<
    number | null
  >(null);
  idleWarningShownRef.current = idleWarningSecondsLeft !== null;

  const cognitoConfig: CognitoAuthConfig | null = useMemo(
    () =>
      runtimeConfig?.cognitoClientId
        ? {
            region: runtimeConfig.awsRegion,
            clientId: runtimeConfig.cognitoClientId,
          }
        : null,
    [runtimeConfig?.awsRegion, runtimeConfig?.cognitoClientId]
  );

  const handleTokensRefreshed = useCallback((nextTokens: AuthTokens) => {
    saveStoredSession(nextTokens);
    setTokens(nextTokens);
  }, []);

  const verificationRefreshInFlightRef = useRef<Promise<void> | null>(null);
  const sessionEndedRef = useRef(false);

  useEffect(() => {
    if (tokens) {
      sessionEndedRef.current = false;
    }
  }, [tokens]);

  const handleSessionEnded = useCallback(() => {
    if (sessionEndedRef.current) {
      return;
    }
    sessionEndedRef.current = true;
    saveStoredSession(null);
    resetWorkspace();
    setTokens(null);
    setMe(null);
    setIdleWarningSecondsLeft(null);
    setMode("SIGN_IN");
    setPassword("");
    setTotpCode("");
    setAuthNotice(null);
    setAuthError("Your session ended. Please sign in again.");
  }, [resetWorkspace]);

  const handleVerificationInactive = useCallback(async () => {
    if (!runtimeConfig?.apiUrl || !tokens) {
      return;
    }
    if (verificationRefreshInFlightRef.current) {
      return verificationRefreshInFlightRef.current;
    }
    const run = (async () => {
      try {
        const res = await authorizedFetch(
          `${runtimeConfig.apiUrl}/me`,
          {
            method: "GET",
            headers: { Accept: "application/json" },
            cache: "no-store",
          },
          {
            cognitoConfig,
            tokens,
            onTokensRefreshed: handleTokensRefreshed,
            onSessionExpired: handleSessionEnded,
          }
        );
        if (res.status === 401 || res.status === 403) {
          handleSessionEnded();
          return;
        }
        if (!res.ok) {
          return;
        }
        const refreshedMe = (await res.json()) as MePayload;
        setMe(refreshedMe);
      } catch {
        // Stay signed in on 5xx or network errors
      }
    })();
    verificationRefreshInFlightRef.current = run;
    try {
      await run;
    } finally {
      verificationRefreshInFlightRef.current = null;
    }
  }, [
    cognitoConfig,
    handleSessionEnded,
    handleTokensRefreshed,
    runtimeConfig?.apiUrl,
    tokens,
  ]);

  const sessionContext: CognitoSessionContext = useMemo(
    () => ({
      cognitoConfig,
      tokens,
      onTokensRefreshed: handleTokensRefreshed,
      onSessionExpired: handleSessionEnded,
      onVerificationInactive: handleVerificationInactive,
    }),
    [
      cognitoConfig,
      tokens,
      handleTokensRefreshed,
      handleSessionEnded,
      handleVerificationInactive,
    ]
  );

  const fetchMeProfile = useCallback(
    async (
      apiUrl: string,
      sessionTokens: AuthTokens,
      cognitoOverride?: CognitoAuthConfig | null
    ) => {
      setProfileLoading(true);
      try {
        const resolvedCognito =
          cognitoOverride !== undefined ? cognitoOverride : cognitoConfig;
        const res = await authorizedFetch(
          `${apiUrl}/me`,
          {
            method: "GET",
            headers: { Accept: "application/json" },
            cache: "no-store",
          },
          {
            cognitoConfig: resolvedCognito,
            tokens: sessionTokens,
            onTokensRefreshed: handleTokensRefreshed,
            onSessionExpired: handleSessionEnded,
          }
        );

        if (res.status === 401) {
          handleSessionEnded();
          return;
        }
        if (!res.ok) {
          throw new Error("Could not load your profile. Please try again.");
        }
        const payload = (await res.json()) as MePayload;
        setMe(payload);
        if (payload.profile.verification_status === "VERIFIED") {
          initForDoctor(payload.sub);
          try {
            const hist = await listChatHistory(apiUrl, {
              cognitoConfig: resolvedCognito,
              tokens: sessionTokens,
              onTokensRefreshed: handleTokensRefreshed,
              onSessionExpired: handleSessionEnded,
              onVerificationInactive: async () => {
                try {
                  const meRetry = await authorizedFetch(
                    `${apiUrl}/me`,
                    {
                      method: "GET",
                      headers: { Accept: "application/json" },
                      cache: "no-store",
                    },
                    {
                      cognitoConfig: resolvedCognito,
                      tokens: sessionTokens,
                      onTokensRefreshed: handleTokensRefreshed,
                      onSessionExpired: handleSessionEnded,
                    }
                  );
                  if (meRetry.status === 401 || meRetry.status === 403) {
                    handleSessionEnded();
                    return;
                  }
                  if (!meRetry.ok) {
                    return;
                  }
                  setMe((await meRetry.json()) as MePayload);
                } catch {
                  // Stay signed in on 5xx or network errors
                }
              },
            });
            if (hist.conversations.length > 0 || hist.next_token) {
              setConversationsFromHistory(hist.conversations, hist.next_token);
            }
          } catch {
            // Non-blocking: sidebar retains fresh draft conversation if history unavailable
          }
        }
        if (payload.profile.full_name) {
          setRegFullName(payload.profile.full_name);
        }
      } catch (err) {
        setAuthError(
          err instanceof ClinicalApiError
            ? err.message
            : "Could not load your profile. Please try again."
        );
      } finally {
        setProfileLoading(false);
      }
    },
    [
      cognitoConfig,
      handleSessionEnded,
      handleTokensRefreshed,
      initForDoctor,
      setConversationsFromHistory,
    ]
  );

  const fetchMeProfileRef = useRef(fetchMeProfile);
  fetchMeProfileRef.current = fetchMeProfile;

  // Purge any legacy browser-stored chat history on page load (DPDP compliance)
  useEffect(() => {
    purgeLegacyChatLocalStorage();
  }, []);

  // Initialize runtime config and stored session (run once on mount)
  useEffect(() => {
    let active = true;
    void (async () => {
      const cfg = await loadRuntimeConfig();
      if (!active) {
        return;
      }
      setRuntimeConfig(cfg);
      const existing = loadStoredSession();
      if (existing) {
        setTokens(existing);
        const initCognito = cfg.cognitoClientId
          ? { region: cfg.awsRegion, clientId: cfg.cognitoClientId }
          : null;
        await fetchMeProfileRef.current(cfg.apiUrl, existing, initCognito);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleSignOut = useCallback(async () => {
    await signOutDoctor(cognitoConfig, tokens?.accessToken);
    resetWorkspace();
    setTokens(null);
    setMe(null);
    setIdleWarningSecondsLeft(null);
    setMode("SIGN_IN");
    setPassword("");
    setTotpCode("");
    setAuthNotice("You have signed out cleanly.");
  }, [cognitoConfig, tokens?.accessToken, resetWorkspace]);

  // 15-minute idle session timeout enforcement (Blueprint 10.1)
  useEffect(() => {
    if (!tokens) {
      setIdleWarningSecondsLeft(null);
      return;
    }

    lastActivityMsRef.current = Date.now();

    const markActive = () => {
      lastActivityMsRef.current = Date.now();
      if (idleWarningShownRef.current) {
        idleWarningShownRef.current = false;
        setIdleWarningSecondsLeft(null);
      }
    };

    const events = ["mousedown", "keydown", "scroll", "touchstart"] as const;
    events.forEach((evt) =>
      window.addEventListener(evt, markActive, { passive: true })
    );

    const interval = window.setInterval(() => {
      const elapsed = Date.now() - lastActivityMsRef.current;
      if (elapsed >= idleTimeoutMs) {
        void handleSignOut();
      } else if (elapsed >= idleWarningMs) {
        const remainingSec = Math.max(
          1,
          Math.ceil((idleTimeoutMs - elapsed) / 1000)
        );
        setIdleWarningSecondsLeft(remainingSec);
      } else if (idleWarningShownRef.current) {
        idleWarningShownRef.current = false;
        setIdleWarningSecondsLeft(null);
      }
    }, 1000);

    return () => {
      events.forEach((evt) => window.removeEventListener(evt, markActive));
      window.clearInterval(interval);
    };
  }, [tokens, idleWarningMs, idleTimeoutMs, handleSignOut]);

  const completeAuthenticatedSession = async (nextTokens: AuthTokens) => {
    sessionEndedRef.current = false;
    saveStoredSession(nextTokens);
    setTokens(nextTokens);
    lastActivityMsRef.current = Date.now();
    setAuthError(null);
    setAuthNotice(null);
    if (runtimeConfig) {
      await fetchMeProfile(runtimeConfig.apiUrl, nextTokens);
    }
  };

  const enterMfaSetup = async (setup: {
    session: string;
    secretCode: string;
    otpauthUri: string;
  }) => {
    setChallengeSession(setup.session);
    setMfaSecret(setup.secretCode);
    setTotpCode("");
    setCopiedSecret(false);
    try {
      const dataUrl = await QRCode.toDataURL(setup.otpauthUri, {
        width: 192,
        margin: 1,
      });
      setMfaQrDataUrl(dataUrl);
    } catch {
      setMfaQrDataUrl("");
    }
    setMode("MFA_SETUP");
  };

  const handleSignInSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthNotice(null);

    if (!cognitoConfig) {
      setAuthError(
        "Cognito configuration not found. Ensure /config.json or NEXT_PUBLIC_COGNITO_CLIENT_ID is set."
      );
      return;
    }

    setAuthBusy(true);
    try {
      const result = await signInDoctor(cognitoConfig, { email, password });
      if (result.kind === "AUTHENTICATED") {
        await completeAuthenticatedSession(result.tokens);
      } else if (result.kind === "MFA_SETUP") {
        await enterMfaSetup(result);
      } else if (result.kind === "SOFTWARE_TOKEN_MFA") {
        setChallengeSession(result.session);
        setTotpCode("");
        setMode("MFA_CHALLENGE");
      } else if (result.kind === "NEW_PASSWORD_REQUIRED") {
        setChallengeSession(result.session);
        setNewPassword("");
        setMode("NEW_PASSWORD");
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Sign-in failed");
    } finally {
      setAuthBusy(false);
    }
  };

  const handleSignUpSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthNotice(null);

    if (!cognitoConfig) {
      setAuthError("Cognito configuration not found.");
      return;
    }
    if (fullName.trim().length < 2) {
      setAuthError("Please enter your full name.");
      return;
    }
    const pwdIssue = validatePasswordStrength(password);
    if (pwdIssue) {
      setAuthError(pwdIssue);
      return;
    }

    setAuthBusy(true);
    try {
      const res = await signUpDoctor(cognitoConfig, {
        email,
        password,
        fullName,
      });
      if (res.userConfirmed) {
        setAuthNotice("Account created. Please sign in to set up mandatory TOTP MFA.");
        setMode("SIGN_IN");
      } else {
        setAuthNotice(
          "Verification code sent to your email. Enter the code below to confirm your account."
        );
        setMode("CONFIRM_EMAIL");
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Sign-up failed");
    } finally {
      setAuthBusy(false);
    }
  };

  const handleConfirmEmailSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cognitoConfig) return;
    setAuthError(null);
    setAuthBusy(true);
    try {
      await confirmDoctorSignUp(cognitoConfig, { email, code: confirmCode });
      setAuthNotice("Email verified. Sign in to complete mandatory TOTP MFA setup.");
      setMode("SIGN_IN");
    } catch (err) {
      setAuthError(
        err instanceof Error ? err.message : "Email verification failed"
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleResendCode = async () => {
    if (!cognitoConfig) return;
    setAuthError(null);
    setAuthBusy(true);
    try {
      await resendDoctorConfirmationCode(cognitoConfig, email);
      setAuthNotice("A fresh verification code has been sent to your email.");
    } catch (err) {
      setAuthError(
        err instanceof Error ? err.message : "Unable to resend verification code"
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleMfaSetupSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cognitoConfig) return;
    setAuthError(null);
    setAuthBusy(true);
    try {
      const nextTokens = await completeTotpMfaSetup(cognitoConfig, {
        email,
        session: challengeSession,
        totpCode,
      });
      await completeAuthenticatedSession(nextTokens);
    } catch (err) {
      setAuthError(
        err instanceof Error ? err.message : "TOTP MFA setup verification failed"
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleMfaChallengeSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cognitoConfig) return;
    setAuthError(null);
    setAuthBusy(true);
    try {
      const nextTokens = await completeTotpMfaChallenge(cognitoConfig, {
        email,
        session: challengeSession,
        totpCode,
      });
      await completeAuthenticatedSession(nextTokens);
    } catch (err) {
      setAuthError(
        err instanceof Error ? err.message : "Invalid 6-digit authenticator code"
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleNewPasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cognitoConfig) return;
    setAuthError(null);
    const pwdIssue = validatePasswordStrength(newPassword);
    if (pwdIssue) {
      setAuthError(pwdIssue);
      return;
    }
    setAuthBusy(true);
    try {
      const res = await completeNewPasswordChallenge(cognitoConfig, {
        email,
        session: challengeSession,
        newPassword,
      });
      if (res.kind === "AUTHENTICATED") {
        await completeAuthenticatedSession(res.tokens);
      } else if (res.kind === "MFA_SETUP") {
        await enterMfaSetup(res);
      }
    } catch (err) {
      setAuthError(
        err instanceof Error ? err.message : "Password update failed"
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleCopySecret = async () => {
    try {
      await navigator.clipboard.writeText(mfaSecret);
      setCopiedSecret(true);
    } catch {
      setCopiedSecret(false);
    }
  };

  const handleSubmitVerification = async (e: React.FormEvent) => {
    e.preventDefault();
    setVerifyError(null);
    setVerifyNotice(null);

    if (regFullName.trim().length < 2) {
      setVerifyError("Full name must be at least 2 characters.");
      return;
    }
    const regIssue = validateNmcRegistrationNo(nmcRegNo);
    if (regIssue) {
      setVerifyError(regIssue);
      return;
    }
    if (!runtimeConfig || !tokens) {
      setVerifyError("Active session required before submitting credentials.");
      return;
    }

    setVerifyBusy(true);
    try {
      const res = await authorizedFetch(
        `${runtimeConfig.apiUrl}/me/verification`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          body: JSON.stringify({
            full_name: regFullName.trim(),
            nmc_registration_no: nmcRegNo.trim(),
            state_medical_council: stateCouncil,
            specialty,
          }),
        },
        sessionContext
      );

      if (!res.ok) {
        throw new Error("Submission failed. Please try again.");
      }

      const updatedProfile = (await res.json()) as DoctorProfile;
      setMe((prev) =>
        prev
          ? { ...prev, profile: updatedProfile }
          : {
              sub: updatedProfile.sub,
              email: updatedProfile.email,
              groups: [],
              profile: updatedProfile,
            }
      );
      setVerifyNotice(
        "Credentials submitted for review. Clinical tools unlock once a ClinicalReviewer verifies your registration."
      );
    } catch (err) {
      setVerifyError(
        err instanceof ClinicalApiError
          ? err.message
          : "Submission failed. Please try again."
      );
    } finally {
      setVerifyBusy(false);
    }
  };

  const verificationStatus = me?.profile.verification_status ?? null;
  const isClinicalReviewer = Boolean(me?.groups.includes("PlatformAdmin"));

  const handleSelectModule = (
    mod: ClinicalModule,
    options?: { drugSafety?: boolean }
  ) => {
    setActiveModule(mod);
    setDrugSafetyMode(Boolean(options?.drugSafety));
  };

  const handleSelectConversation = useCallback(
    async (convId: string) => {
      selectConversation(convId);
      const conv = useClinicalStore
        .getState()
        .conversations.find((c) => c.id === convId);
      if (
        !conv ||
        conv.messagesLoaded ||
        (conv.turnCount ?? 0) === 0 ||
        !runtimeConfig ||
        !tokens
      ) {
        return;
      }
      try {
        const detail = await getChatHistoryDetail(
          runtimeConfig.apiUrl,
          sessionContext,
          convId
        );
        setConversationDetail(detail);
      } catch {
        // Leave selected conversation in place if fetch fails cleanly
      }
    },
    [runtimeConfig, selectConversation, sessionContext, setConversationDetail, tokens]
  );

  const handleDeleteConversation = useCallback(
    async (convId: string) => {
      setHistoryError(null);
      if (!runtimeConfig || !tokens) {
        removeConversation(convId);
        return;
      }
      try {
        await deleteChatHistoryConversation(
          runtimeConfig.apiUrl,
          sessionContext,
          convId
        );
        removeConversation(convId);
      } catch {
        setHistoryError(
          "Could not delete. Your history was NOT deleted. Please try again."
        );
      }
    },
    [removeConversation, runtimeConfig, sessionContext, tokens]
  );

  const handleDeleteAllHistory = useCallback(async () => {
    setHistoryError(null);
    if (!runtimeConfig || !tokens) {
      clearAllConversations();
      return;
    }
    try {
      await deleteAllChatHistory(runtimeConfig.apiUrl, sessionContext);
      clearAllConversations();
    } catch {
      setHistoryError(
        "Could not delete. Your history was NOT deleted. Please try again."
      );
    }
  }, [clearAllConversations, runtimeConfig, sessionContext, tokens]);

  const handleLoadOlderHistory = useCallback(async () => {
    if (!runtimeConfig || !tokens || !historyNextToken || historyLoadingMore) {
      return;
    }
    setHistoryError(null);
    setHistoryLoadingMore(true);
    try {
      const page = await listChatHistory(
        runtimeConfig.apiUrl,
        sessionContext,
        50,
        historyNextToken
      );
      setConversationsFromHistory(page.conversations, page.next_token, {
        append: true,
      });
    } catch {
      setHistoryError("Could not load older conversations. Please try again.");
    } finally {
      setHistoryLoadingMore(false);
    }
  }, [
    historyLoadingMore,
    historyNextToken,
    runtimeConfig,
    sessionContext,
    setConversationsFromHistory,
    tokens,
  ]);

  return (
    <WorkspaceShell
      isAuthenticated={Boolean(tokens)}
      doctorEmail={me?.email ?? (tokens ? email : null)}
      verificationStatus={verificationStatus}
      isClinicalReviewer={isClinicalReviewer}
      patientContextEnabled={Boolean(runtimeConfig?.patientContextEnabled)}
      activeModule={activeModule}
      drugSafetyMode={drugSafetyMode}
      onSelectModule={handleSelectModule}
      onSelectConversation={(cid) => void handleSelectConversation(cid)}
      onDeleteConversation={(cid) => void handleDeleteConversation(cid)}
      onDeleteAllHistory={() => void handleDeleteAllHistory()}
      onLoadOlderHistory={() => void handleLoadOlderHistory()}
      hasMoreHistory={Boolean(historyNextToken)}
      historyLoadingMore={historyLoadingMore}
      historyError={historyError}
      onSignOut={() => void handleSignOut()}
      idleWarningSecondsLeft={idleWarningSecondsLeft}
      onExtendSession={() => {
        lastActivityMsRef.current = Date.now();
        idleWarningShownRef.current = false;
        setIdleWarningSecondsLeft(null);
      }}
    >
      {!tokens ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <KeyRound className="size-5 text-primary" aria-hidden="true" />
                <CardTitle>Doctor Sign-In &amp; Registration</CardTitle>
              </div>
              <div className="flex items-center gap-2">
                <Button
                  variant={mode === "SIGN_IN" ? "default" : "outline"}
                  size="sm"
                  onClick={() => {
                    setAuthError(null);
                    setMode("SIGN_IN");
                  }}
                >
                  Sign In
                </Button>
                <Button
                  variant={mode === "SIGN_UP" ? "default" : "outline"}
                  size="sm"
                  onClick={() => {
                    setAuthError(null);
                    setMode("SIGN_UP");
                  }}
                >
                  <UserPlus aria-hidden="true" />
                  <span>Register</span>
                </Button>
              </div>
            </div>
            <CardDescription>
              Mandatory TOTP MFA and NMC / State Medical Council credential
              verification are required before clinical tools unlock.
            </CardDescription>
          </CardHeader>

          <CardContent>
            {authError ? (
              <Alert variant="destructive">
                <AlertTitle>Authentication Error</AlertTitle>
                <AlertDescription>{authError}</AlertDescription>
              </Alert>
            ) : null}

            {authNotice ? (
              <Alert variant="success">
                <AlertTitle>Update</AlertTitle>
                <AlertDescription>{authNotice}</AlertDescription>
              </Alert>
            ) : null}

            {mode === "SIGN_IN" ? (
              <form onSubmit={handleSignInSubmit} className="flex flex-col gap-4">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="signin-email">Work / Medical Email</Label>
                  <Input
                    id="signin-email"
                    type="email"
                    autoComplete="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="dr.name@hospital.in"
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="signin-password">Password</Label>
                  <Input
                    id="signin-password"
                    type="password"
                    autoComplete="current-password"
                    required
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                </div>
                <Button type="submit" disabled={authBusy}>
                  {authBusy ? "Signing In..." : "Sign In to DocPedia"}
                </Button>
              </form>
            ) : null}

            {mode === "SIGN_UP" ? (
              <form onSubmit={handleSignUpSubmit} className="flex flex-col gap-4">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="signup-fullname">Full Name (as on NMC/SMC)</Label>
                  <Input
                    id="signup-fullname"
                    type="text"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Dr. Meera Krishnan"
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="signup-email">Email Address</Label>
                  <Input
                    id="signup-email"
                    type="email"
                    autoComplete="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="dr.meera@hospital.in"
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="signup-password">
                    Password (12+ chars, upper, lower, number, symbol)
                  </Label>
                  <Input
                    id="signup-password"
                    type="password"
                    autoComplete="new-password"
                    required
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                </div>
                <Button type="submit" disabled={authBusy}>
                  {authBusy ? "Creating Account..." : "Create Doctor Account"}
                </Button>
              </form>
            ) : null}

            {mode === "CONFIRM_EMAIL" ? (
              <form
                onSubmit={handleConfirmEmailSubmit}
                className="flex flex-col gap-4"
              >
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="confirm-code">
                    Email Verification Code (sent to {email})
                  </Label>
                  <Input
                    id="confirm-code"
                    type="text"
                    inputMode="numeric"
                    required
                    value={confirmCode}
                    onChange={(e) => setConfirmCode(e.target.value)}
                    placeholder="123456"
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button type="submit" disabled={authBusy}>
                    {authBusy ? "Confirming..." : "Confirm Email"}
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    disabled={authBusy}
                    onClick={() => void handleResendCode()}
                  >
                    Resend Code
                  </Button>
                </div>
              </form>
            ) : null}

            {mode === "MFA_SETUP" ? (
              <form
                onSubmit={handleMfaSetupSubmit}
                className="flex flex-col gap-4"
              >
                <Alert variant="advisory">
                  <ShieldCheck aria-hidden="true" />
                  <AlertTitle>Mandatory TOTP MFA Setup</AlertTitle>
                  <AlertDescription>
                    Scan this QR code with Google Authenticator, Microsoft
                    Authenticator, or 1Password, then enter the 6-digit code.
                  </AlertDescription>
                </Alert>

                {mfaQrDataUrl ? (
                  <div className="flex justify-center rounded-lg border border-border bg-white p-4">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={mfaQrDataUrl}
                      alt="TOTP Authenticator QR code"
                      width={192}
                      height={192}
                    />
                  </div>
                ) : null}

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="mfa-secret-key">Manual Authenticator Secret</Label>
                  <div className="flex items-center gap-2">
                    <Input
                      id="mfa-secret-key"
                      readOnly
                      value={mfaSecret}
                      className="font-mono text-xs"
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => void handleCopySecret()}
                      aria-label="Copy authenticator secret key"
                    >
                      <Copy aria-hidden="true" />
                      <span>{copiedSecret ? "Copied" : "Copy"}</span>
                    </Button>
                  </div>
                </div>

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="mfa-setup-code">
                    6-Digit Authenticator Code
                  </Label>
                  <Input
                    id="mfa-setup-code"
                    type="text"
                    inputMode="numeric"
                    maxLength={6}
                    required
                    value={totpCode}
                    onChange={(e) => setTotpCode(e.target.value)}
                    placeholder="000000"
                  />
                </div>

                <Button type="submit" disabled={authBusy}>
                  {authBusy ? "Verifying MFA..." : "Activate TOTP MFA & Sign In"}
                </Button>
              </form>
            ) : null}

            {mode === "MFA_CHALLENGE" ? (
              <form
                onSubmit={handleMfaChallengeSubmit}
                className="flex flex-col gap-4"
              >
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="mfa-challenge-code">
                    Authenticator Code (TOTP) for {email}
                  </Label>
                  <Input
                    id="mfa-challenge-code"
                    type="text"
                    inputMode="numeric"
                    maxLength={6}
                    required
                    value={totpCode}
                    onChange={(e) => setTotpCode(e.target.value)}
                    placeholder="123456"
                  />
                </div>
                <Button type="submit" disabled={authBusy}>
                  {authBusy ? "Verifying..." : "Verify & Sign In"}
                </Button>
              </form>
            ) : null}

            {mode === "NEW_PASSWORD" ? (
              <form
                onSubmit={handleNewPasswordSubmit}
                className="flex flex-col gap-4"
              >
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="new-password-input">
                    Set Permanent Password (12+ chars)
                  </Label>
                  <Input
                    id="new-password-input"
                    type="password"
                    autoComplete="new-password"
                    required
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                  />
                </div>
                <Button type="submit" disabled={authBusy}>
                  {authBusy ? "Updating..." : "Update Password"}
                </Button>
              </form>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {tokens && profileLoading && !me ? (
        <Card>
          <CardContent>
            <p className="text-sm text-muted-foreground">
              Loading doctor verification status...
            </p>
          </CardContent>
        </Card>
      ) : null}

      {tokens && me && me.profile.verification_status !== "VERIFIED" ? (
        <section aria-labelledby="credential-gate-heading">
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Lock className="size-5 text-primary" aria-hidden="true" />
                  <CardTitle id="credential-gate-heading">
                    Doctor Credential Verification Gate (SR-11)
                  </CardTitle>
                </div>
                <Badge
                  variant={
                    me.profile.verification_status === "PENDING"
                      ? "warning"
                      : me.profile.verification_status === "REJECTED"
                        ? "destructive"
                        : "secondary"
                  }
                >
                  Status: {me.profile.verification_status}
                </Badge>
              </div>
              <CardDescription>
                Clinical Q&amp;A, Drug Safety, and Medical Calculators remain locked
                until your NMC or State Medical Council registration is verified.
              </CardDescription>
            </CardHeader>

            <CardContent>
              {me.profile.verification_status === "PENDING" ? (
                <Alert variant="advisory">
                  <AlertTitle>Verification Under Clinical Review</AlertTitle>
                  <AlertDescription>
                    Submitted registration{" "}
                    <span className="font-mono font-semibold">
                      {me.profile.nmc_registration_no}
                    </span>{" "}
                    ({me.profile.state_medical_council}). You may update your
                    submission below if any details changed.
                  </AlertDescription>
                </Alert>
              ) : null}

              {me.profile.verification_status === "REJECTED" ? (
                <Alert variant="destructive">
                  <AlertTitle>Verification Requires Correction</AlertTitle>
                  <AlertDescription>
                    {me.profile.decision_reason ??
                      "Please check your registration details and resubmit."}
                  </AlertDescription>
                </Alert>
              ) : null}

              {verifyError ? (
                <Alert variant="destructive">
                  <AlertTitle>Validation Error</AlertTitle>
                  <AlertDescription>{verifyError}</AlertDescription>
                </Alert>
              ) : null}

              {verifyNotice ? (
                <Alert variant="success">
                  <AlertTitle>Submitted</AlertTitle>
                  <AlertDescription>{verifyNotice}</AlertDescription>
                </Alert>
              ) : null}

              <form
                onSubmit={handleSubmitVerification}
                className="flex flex-col gap-4"
              >
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="verify-fullname">
                    Doctor Full Name (as registered)
                  </Label>
                  <Input
                    id="verify-fullname"
                    type="text"
                    required
                    value={regFullName}
                    onChange={(e) => setRegFullName(e.target.value)}
                    placeholder="Dr. Arjun Nair"
                  />
                </div>

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="verify-nmc-number">
                    NMC / State Medical Council Registration Number
                  </Label>
                  <Input
                    id="verify-nmc-number"
                    type="text"
                    required
                    value={nmcRegNo}
                    onChange={(e) => setNmcRegNo(e.target.value)}
                    placeholder="KMC/2020/12345"
                    aria-invalid={Boolean(verifyError)}
                  />
                </div>

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="verify-council">State Medical Council</Label>
                  <select
                    id="verify-council"
                    value={stateCouncil}
                    onChange={(e) => setStateCouncil(e.target.value)}
                    className="h-9 w-full rounded-md border border-border bg-background px-3 py-1 text-sm text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                  >
                    {STATE_MEDICAL_COUNCILS.map((council) => (
                      <option key={council} value={council}>
                        {council}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="verify-specialty">Primary Specialty</Label>
                  <select
                    id="verify-specialty"
                    value={specialty}
                    onChange={(e) => setSpecialty(e.target.value)}
                    className="h-9 w-full rounded-md border border-border bg-background px-3 py-1 text-sm text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                  >
                    {MEDICAL_SPECIALTIES.map((spec) => (
                      <option key={spec} value={spec}>
                        {spec}
                      </option>
                    ))}
                  </select>
                </div>

                <Button type="submit" disabled={verifyBusy}>
                  {verifyBusy
                    ? "Submitting Credentials..."
                    : "Submit NMC / SMC Credentials"}
                </Button>
              </form>
            </CardContent>
          </Card>
        </section>
      ) : null}

      {tokens && me && me.profile.verification_status === "VERIFIED" ? (
        <>
          <section aria-labelledby="verified-doctor-banner">
            <Alert variant="success">
              <CheckCircle2 aria-hidden="true" />
              <AlertTitle id="verified-doctor-banner">
                Verified Medical Professional Access Active
              </AlertTitle>
              <AlertDescription>
                <p>
                  Registered under{" "}
                  <span className="font-mono font-semibold">
                    {me.profile.nmc_registration_no}
                  </span>{" "}
                  ({me.profile.state_medical_council}) · Specialty:{" "}
                  <strong>{me.profile.specialty}</strong>.
                  {me.profile.annual_reverify_due ? (
                    <span className="ml-2 text-xs">
                      Re-verify due: {me.profile.annual_reverify_due.slice(0, 10)}
                    </span>
                  ) : null}
                </p>
              </AlertDescription>
            </Alert>
          </section>

          {activeModule === "chat" && runtimeConfig ? (
            <ClinicalChat
              apiUrl={runtimeConfig.apiUrl}
              auth={sessionContext}
              drugSafetyMode={drugSafetyMode}
              patientContextEnabled={Boolean(runtimeConfig.patientContextEnabled)}
              onSignOut={() => void handleSignOut()}
            />
          ) : null}

          {activeModule === "calculators" && runtimeConfig ? (
            <CalculatorsPanel
              apiUrl={runtimeConfig.apiUrl}
              auth={sessionContext}
            />
          ) : null}

          {activeModule === "reviewer" && isClinicalReviewer && runtimeConfig ? (
            <ReviewerQueue
              apiUrl={runtimeConfig.apiUrl}
              auth={sessionContext}
              onDecisionApplied={() =>
                fetchMeProfile(runtimeConfig.apiUrl, tokens)
              }
            />
          ) : null}

          {activeModule === "status" ? (
            <ClinicalStatus apiBaseUrl={runtimeConfig?.apiUrl} />
          ) : null}
        </>
      ) : null}

      {tokens &&
      isClinicalReviewer &&
      runtimeConfig &&
      me?.profile.verification_status !== "VERIFIED" ? (
        <ReviewerQueue
          apiUrl={runtimeConfig.apiUrl}
          auth={sessionContext}
          onDecisionApplied={() =>
            fetchMeProfile(runtimeConfig.apiUrl, tokens)
          }
        />
      ) : null}

      {me?.profile.verification_status !== "VERIFIED" ? (
        <ClinicalStatus apiBaseUrl={runtimeConfig?.apiUrl} />
      ) : null}
    </WorkspaceShell>
  );
}
