"use client";

import {
  Calculator,
  CheckCircle2,
  Clock,
  Languages,
  Lock,
  LogOut,
  MessageSquarePlus,
  Pill,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
  UserCheck,
} from "lucide-react";

import { EvidenceDrawer } from "@/components/evidence-drawer";
import { PatientContextBar } from "@/components/patient-context-bar";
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
import { useClinicalStore } from "@/lib/clinical-store";
import {
  CLINICAL_SPECIALTIES,
  type ClinicalModule,
  type ClinicalSpecialty,
} from "@/lib/clinical-types";

export type VerificationStatus =
  | "UNVERIFIED"
  | "PENDING"
  | "VERIFIED"
  | "REJECTED";

interface WorkspaceShellProps {
  children: React.ReactNode;
  doctorEmail?: string | null;
  verificationStatus?: VerificationStatus | null;
  isAuthenticated?: boolean;
  isClinicalReviewer?: boolean;
  activeModule?: ClinicalModule;
  drugSafetyMode?: boolean;
  onSelectModule?: (mod: ClinicalModule, options?: { drugSafety?: boolean }) => void;
  onSignOut?: () => void;
  idleWarningSecondsLeft?: number | null;
  onExtendSession?: () => void;
}

const STARTER_SOURCES = [
  { name: "openFDA", scope: "Drug labels & safety" },
  { name: "DailyMed", scope: "Structured SPL labels" },
  { name: "ICMR PDFs", scope: "India clinical guidelines" },
  { name: "WHO IRIS", scope: "Global guidelines" },
];

function statusBadgeMeta(status: VerificationStatus) {
  switch (status) {
    case "VERIFIED":
      return {
        label: "Verified Doctor",
        variant: "success" as const,
        Icon: CheckCircle2,
      };
    case "PENDING":
      return {
        label: "Verification Pending",
        variant: "warning" as const,
        Icon: Clock,
      };
    case "REJECTED":
      return {
        label: "Verification Rejected",
        variant: "destructive" as const,
        Icon: ShieldAlert,
      };
    default:
      return {
        label: "Unverified Account",
        variant: "secondary" as const,
        Icon: ShieldAlert,
      };
  }
}

export function WorkspaceShell({
  children,
  doctorEmail,
  verificationStatus,
  isAuthenticated = false,
  isClinicalReviewer = false,
  activeModule = "chat",
  drugSafetyMode = false,
  onSelectModule,
  onSignOut,
  idleWarningSecondsLeft = null,
  onExtendSession,
}: WorkspaceShellProps) {
  const isVerifiedDoctor = verificationStatus === "VERIFIED";
  const badgeMeta = verificationStatus
    ? statusBadgeMeta(verificationStatus)
    : null;

  const specialty = useClinicalStore((s) => s.specialty);
  const setSpecialty = useClinicalStore((s) => s.setSpecialty);
  const conversations = useClinicalStore((s) => s.conversations);
  const activeConversationId = useClinicalStore((s) => s.activeConversationId);
  const createConversation = useClinicalStore((s) => s.createConversation);
  const selectConversation = useClinicalStore((s) => s.selectConversation);

  const clinicalModules: Array<{
    id: ClinicalModule;
    label: string;
    icon: typeof Stethoscope;
    drugSafety?: boolean;
  }> = [
    { id: "chat", label: "Clinical Q&A", icon: Stethoscope, drugSafety: false },
    { id: "chat", label: "Drug Safety", icon: Pill, drugSafety: true },
    { id: "calculators", label: "Calculators", icon: Calculator },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-md focus:bg-primary focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-primary-foreground focus:outline-none"
      >
        Skip to main clinical workspace
      </a>

      <header className="border-b border-border bg-card">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex size-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <Stethoscope className="size-5" aria-hidden="true" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-tight text-foreground">
                  DocPedia
                </span>
                <Badge variant="secondary">Phase 1 · Clinical Workspace</Badge>
              </div>
              <p className="text-xs text-muted-foreground">
                Doctor-Only Clinical Decision Support Workspace
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isAuthenticated && isVerifiedDoctor ? <PatientContextBar /> : null}

            <Badge variant="outline">
              <Languages aria-hidden="true" />
              <span>Language: English (MVP)</span>
            </Badge>

            {isAuthenticated && doctorEmail ? (
              <>
                <Badge variant="outline">
                  <UserCheck aria-hidden="true" />
                  <span>{doctorEmail}</span>
                </Badge>
                {badgeMeta ? (
                  <Badge variant={badgeMeta.variant}>
                    <badgeMeta.Icon aria-hidden="true" />
                    <span>{badgeMeta.label}</span>
                  </Badge>
                ) : null}
                {onSignOut ? (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={onSignOut}
                    aria-label="Sign out of DocPedia"
                  >
                    <LogOut aria-hidden="true" />
                    <span>Sign Out</span>
                  </Button>
                ) : null}
              </>
            ) : (
              <Badge variant="warning">Advisory Only · Sign-In Required</Badge>
            )}
          </div>
        </div>
      </header>

      {idleWarningSecondsLeft !== null && isAuthenticated ? (
        <div className="mx-auto mt-4 w-full max-w-7xl px-4 sm:px-6">
          <Alert variant="advisory">
            <Clock aria-hidden="true" />
            <AlertTitle>Session Timeout Warning (15-Minute Idle Policy)</AlertTitle>
            <AlertDescription className="flex w-full flex-wrap items-center justify-between gap-3">
              <span>
                Your clinical session will expire in{" "}
                <strong>{Math.max(1, Math.ceil(idleWarningSecondsLeft / 60))}</strong>{" "}
                minute(s) due to inactivity.
              </span>
              <div className="flex items-center gap-2">
                {onExtendSession ? (
                  <Button size="sm" onClick={onExtendSession}>
                    Stay Signed In
                  </Button>
                ) : null}
                {onSignOut ? (
                  <Button variant="outline" size="sm" onClick={onSignOut}>
                    Sign Out Now
                  </Button>
                ) : null}
              </div>
            </AlertDescription>
          </Alert>
        </div>
      ) : null}

      <div className="mx-auto grid w-full max-w-7xl flex-1 grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        <nav
          aria-label="Workspace navigation"
          className="flex flex-col gap-4 lg:col-span-3"
        >
          <Card className="p-4">
            <CardHeader>
              <CardTitle className="text-sm">Workspace Modules</CardTitle>
              <CardDescription className="text-xs">
                {isVerifiedDoctor
                  ? "Verified clinician access enabled"
                  : "Clinical tools locked until NMC/SMC verification (SR-11)"}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="flex flex-col gap-1.5">
                {clinicalModules.map((mod) => {
                  const Icon = mod.icon;
                  const isActive =
                    isVerifiedDoctor &&
                    activeModule === mod.id &&
                    (mod.id !== "chat" || Boolean(mod.drugSafety) === drugSafetyMode);

                  return (
                    <li key={mod.label}>
                      {isVerifiedDoctor ? (
                        <button
                          type="button"
                          onClick={() =>
                            onSelectModule?.(mod.id, { drugSafety: mod.drugSafety })
                          }
                          aria-current={isActive ? "page" : undefined}
                          className={`flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none ${
                            isActive
                              ? "border-primary bg-primary text-primary-foreground"
                              : "border-border bg-card text-foreground hover:bg-accent"
                          }`}
                        >
                          <span className="flex items-center gap-2.5">
                            <Icon
                              className={`size-4 ${isActive ? "text-primary-foreground" : "text-primary"}`}
                              aria-hidden="true"
                            />
                            <span>{mod.label}</span>
                          </span>
                          <Badge variant={isActive ? "secondary" : "success"}>
                            {isActive ? "Active" : "Unlocked"}
                          </Badge>
                        </button>
                      ) : (
                        <button
                          type="button"
                          disabled
                          aria-disabled="true"
                          className="flex w-full cursor-not-allowed items-center justify-between gap-2 rounded-md px-3 py-2 text-left text-sm text-muted-foreground opacity-70"
                        >
                          <span className="flex items-center gap-2.5">
                            <Icon className="size-4" aria-hidden="true" />
                            <span>{mod.label}</span>
                          </span>
                          <span className="inline-flex items-center gap-1 text-xs">
                            <Lock className="size-3" aria-hidden="true" />
                            <span>Locked</span>
                          </span>
                        </button>
                      )}
                    </li>
                  );
                })}

                {isAuthenticated && isClinicalReviewer ? (
                  <li>
                    <button
                      type="button"
                      onClick={() => onSelectModule?.("reviewer")}
                      aria-current={activeModule === "reviewer" ? "page" : undefined}
                      className={`flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none ${
                        activeModule === "reviewer"
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-border bg-card text-foreground hover:bg-accent"
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <UserCheck className="size-4" aria-hidden="true" />
                        <span>Reviewer Queue</span>
                      </span>
                      <Badge variant="warning">Admin</Badge>
                    </button>
                  </li>
                ) : null}

                <li>
                  <button
                    type="button"
                    onClick={() => onSelectModule?.("status")}
                    aria-current={
                      !isVerifiedDoctor || activeModule === "status"
                        ? "page"
                        : undefined
                    }
                    className={`flex w-full items-center gap-2.5 rounded-md border px-3 py-2 text-left text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none ${
                      !isVerifiedDoctor || activeModule === "status"
                        ? "border-primary bg-primary text-primary-foreground"
                        : "border-border bg-card text-foreground hover:bg-accent"
                    }`}
                  >
                    <ShieldCheck className="size-4" aria-hidden="true" />
                    <span>Clinical Status &amp; Auth</span>
                  </button>
                </li>
              </ul>
            </CardContent>
          </Card>

          {isAuthenticated && isVerifiedDoctor ? (
            <Card className="p-4">
              <CardHeader>
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="text-sm">Consultations</CardTitle>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      createConversation();
                      onSelectModule?.("chat", { drugSafety: false });
                    }}
                  >
                    <MessageSquarePlus className="size-3.5" aria-hidden="true" />
                    <span>New Chat</span>
                  </Button>
                </div>
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                <div className="flex flex-col gap-1">
                  <label
                    htmlFor="workspace-specialty-select"
                    className="text-xs font-medium text-muted-foreground"
                  >
                    Clinical Specialty Mode
                  </label>
                  <select
                    id="workspace-specialty-select"
                    value={specialty}
                    onChange={(e) =>
                      setSpecialty(e.target.value as ClinicalSpecialty)
                    }
                    className="h-8 w-full rounded-md border border-border bg-background px-2 text-xs text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                  >
                    {CLINICAL_SPECIALTIES.map((spec) => (
                      <option key={spec} value={spec}>
                        {spec}
                      </option>
                    ))}
                  </select>
                </div>

                <ul
                  className="flex max-h-56 flex-col gap-1 overflow-y-auto"
                  aria-label="Conversation history"
                >
                  {conversations.map((conv) => {
                    const selected = conv.id === activeConversationId;
                    return (
                      <li key={conv.id}>
                        <button
                          type="button"
                          onClick={() => {
                            selectConversation(conv.id);
                            onSelectModule?.("chat", { drugSafety: false });
                          }}
                          aria-current={selected ? "true" : undefined}
                          className={`flex w-full flex-col rounded-md border px-2.5 py-2 text-left text-xs transition-colors ${
                            selected
                              ? "border-primary bg-primary/10 font-semibold text-foreground"
                              : "border-transparent bg-muted/40 text-foreground hover:bg-accent"
                          }`}
                        >
                          <span className="truncate">{conv.title}</span>
                          <span className="mt-0.5 text-[10px] text-muted-foreground">
                            {conv.specialty} · {conv.messages.length} msgs
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </CardContent>
            </Card>
          ) : null}

          <Card className="p-4">
            <CardHeader>
              <CardTitle className="text-sm">Starter Knowledge Corpus</CardTitle>
            </CardHeader>
            <CardContent>
              <ul className="flex flex-col gap-2 text-xs">
                {STARTER_SOURCES.map((source) => (
                  <li
                    key={source.name}
                    className="flex items-center justify-between gap-2 rounded-md border border-border bg-muted/40 px-2.5 py-1.5"
                  >
                    <span className="font-medium text-foreground">
                      {source.name}
                    </span>
                    <span className="text-muted-foreground">{source.scope}</span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        </nav>

        <main
          id="main-content"
          tabIndex={-1}
          className="flex flex-col gap-6 focus:outline-none lg:col-span-6"
        >
          <div className="flex flex-col gap-1">
            <h1 className="text-2xl font-bold tracking-tight text-foreground">
              {isVerifiedDoctor
                ? "DocPedia Clinical Workspace"
                : "Clinical Workspace & Doctor Verification"}
            </h1>
            <p className="text-sm text-muted-foreground">
              Doctor-only clinical decision support secured with mandatory TOTP MFA,
              15-minute idle sessions, and NMC / State Medical Council credential
              verification (SR-11).
            </p>
          </div>
          {children}
        </main>

        <aside
          aria-label="Evidence and safety guardrails"
          className="flex flex-col gap-4 lg:col-span-3"
        >
          <EvidenceDrawer />
        </aside>
      </div>
    </div>
  );
}
