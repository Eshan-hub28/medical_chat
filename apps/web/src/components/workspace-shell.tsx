import {
  BookOpen,
  Calculator,
  CheckSquare,
  FileCheck2,
  Languages,
  Pill,
  ShieldCheck,
  Stethoscope,
  UserCheck,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

interface WorkspaceShellProps {
  children: React.ReactNode;
}

const NAV_ITEMS = [
  { label: "Clinical Status", icon: ShieldCheck, active: true },
  { label: "Clinical Q&A (Phase 1)", icon: Stethoscope, active: false },
  { label: "Drug Safety (Phase 1)", icon: Pill, active: false },
  { label: "Calculators (Phase 1)", icon: Calculator, active: false },
];

const STARTER_SOURCES = [
  { name: "openFDA", scope: "Drug labels & safety" },
  { name: "DailyMed", scope: "Structured SPL labels" },
  { name: "ICMR PDFs", scope: "India clinical guidelines" },
  { name: "WHO IRIS", scope: "Global guidelines" },
];

export function WorkspaceShell({ children }: WorkspaceShellProps) {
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
                <Badge variant="secondary">Phase 0 Foundation</Badge>
              </div>
              <p className="text-xs text-muted-foreground">
                Doctor-Only Clinical Decision Support Workspace
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="outline">
              <UserCheck aria-hidden="true" />
              <span>Patient Context: None Selected</span>
            </Badge>
            <Badge variant="outline">
              <Languages aria-hidden="true" />
              <span>Language: English (MVP)</span>
            </Badge>
            <Badge variant="warning">Advisory Only · Clinician Verified</Badge>
          </div>
        </div>
      </header>

      <div className="mx-auto grid w-full max-w-7xl flex-1 grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        <nav
          aria-label="Workspace navigation"
          className="flex flex-col gap-4 lg:col-span-3"
        >
          <Card className="p-4">
            <CardHeader>
              <CardTitle className="text-sm">Workspace Modules</CardTitle>
              <CardDescription className="text-xs">
                Priority specialties: General Medicine, Pediatrics, Diabetology &amp;
                Cardiology
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="flex flex-col gap-1.5">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <li key={item.label}>
                      {item.active ? (
                        <a
                          href="#main-content"
                          aria-current="page"
                          className="flex items-center gap-2.5 rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:outline-none"
                        >
                          <Icon className="size-4" aria-hidden="true" />
                          <span>{item.label}</span>
                        </a>
                      ) : (
                        <span
                          aria-disabled="true"
                          className="flex items-center gap-2.5 rounded-md px-3 py-2 text-sm text-muted-foreground opacity-75"
                        >
                          <Icon className="size-4" aria-hidden="true" />
                          <span>{item.label}</span>
                        </span>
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
              Clinical Workspace Status
            </h1>
            <p className="text-sm text-muted-foreground">
              Verify backend connectivity, India data-residency configuration, and
              clinical governance safeguards before enabling Phase 1 clinical Q&amp;A.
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
                <li className="flex items-start gap-2">
                  <ShieldCheck
                    className="mt-0.5 size-3.5 shrink-0 text-primary"
                    aria-hidden="true"
                  />
                  <span>
                    <strong>India Residency:</strong> Amazon Bedrock inference
                    confined to <code className="font-mono">ap-south-1</code>.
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
