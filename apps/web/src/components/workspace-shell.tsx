import {
  BookOpen,
  Calculator,
  CheckCircle2,
  CheckSquare,
  Clock,
  FileCheck2,
  Languages,
  Lock,
  LogOut,
  Pill,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
  UserCheck,
} from "lucide-react";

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
  onSignOut,
  idleWarningSecondsLeft = null,
  onExtendSession,
}: WorkspaceShellProps) {
  const isVerifiedDoctor = verificationStatus === "VERIFIED";
  const badgeMeta = verificationStatus
    ? statusBadgeMeta(verificationStatus)
    : null;

  const clinicalModules = [
    { label: "Clinical Q&A", icon: Stethoscope },
    { label: "Drug Safety", icon: Pill },
    { label: "Calculators", icon: Calculator },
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
                <Badge variant="secondary">Phase 1 · Auth &amp; Gate</Badge>
              </div>
              <p className="text-xs text-muted-foreground">
                Doctor-Only Clinical Decision Support Workspace
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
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
                <li>
                  <a
                    href="#main-content"
                    aria-current="page"
                    className="flex items-center gap-2.5 rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:outline-none"
                  >
                    <ShieldCheck className="size-4" aria-hidden="true" />
                    <span>Clinical Status &amp; Auth</span>
                  </a>
                </li>
                {clinicalModules.map((mod) => {
                  const Icon = mod.icon;
                  return (
                    <li key={mod.label}>
                      {isVerifiedDoctor ? (
                        <button
                          type="button"
                          className="flex w-full items-center justify-between gap-2 rounded-md border border-border bg-card px-3 py-2 text-left text-sm font-medium text-foreground transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                        >
                          <span className="flex items-center gap-2.5">
                            <Icon className="size-4 text-primary" aria-hidden="true" />
                            <span>{mod.label}</span>
                          </span>
                          <Badge variant="success">Unlocked</Badge>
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
              </ul>
            </CardContent>
          </Card>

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
              Clinical Workspace &amp; Doctor Verification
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
          <Card className="p-4">
            <CardHeader>
              <div className="flex items-center gap-2">
                <BookOpen className="size-4 text-primary" aria-hidden="true" />
                <CardTitle className="text-sm">
                  Safety &amp; Grounding Gates
                </CardTitle>
              </div>
              <CardDescription className="text-xs">
                Mandatory guardrails enforced by architecture
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="flex flex-col gap-2.5 text-xs text-foreground">
                <li className="flex items-start gap-2">
                  <ShieldCheck
                    className="mt-0.5 size-3.5 shrink-0 text-primary"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>SR-11 Scope Guard:</strong> Licensed medical
                    professionals verified via NMC / State Medical Council only.
                  </span>
                </li>
                <li className="flex items-start gap-2">
                  <CheckSquare
                    className="mt-0.5 size-3.5 shrink-0 text-primary"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>SR-2 / SR-3:</strong> No source = no clinical claim;
                    every citation is verifiable.
                  </span>
                </li>
                <li className="flex items-start gap-2">
                  <FileCheck2
                    className="mt-0.5 size-3.5 shrink-0 text-primary"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>FR-36:</strong> Deterministic Python calculators only;
                    LLMs never perform arithmetic.
                  </span>
                </li>
              </ul>
            </CardContent>
          </Card>
        </aside>
      </div>
    </div>
  );
}
