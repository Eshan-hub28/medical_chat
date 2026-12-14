"use client";

import {
  AlertTriangle,
  BookOpen,
  CheckSquare,
  ExternalLink,
  FileCheck2,
  ShieldCheck,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { useClinicalStore } from "@/lib/clinical-store";

function tierVariant(tier: number) {
  if (tier <= 2) return "success" as const;
  if (tier <= 4) return "secondary" as const;
  return "outline" as const;
}

export function EvidenceDrawer() {
  const activeCitations = useClinicalStore((s) => s.activeCitations);
  const selectedCitationId = useClinicalStore((s) => s.selectedCitationId);
  const activeCitationMessageId = useClinicalStore((s) => s.activeCitationMessageId);
  const activeCitationQuestion = useClinicalStore((s) => s.activeCitationQuestion);
  const selectCitation = useClinicalStore((s) => s.selectCitation);

  const truncatedQuestion =
    activeCitationQuestion && activeCitationQuestion.length > 60
      ? `${activeCitationQuestion.slice(0, 60)}…`
      : activeCitationQuestion;
  const headerSubtitle =
    activeCitationMessageId && truncatedQuestion
      ? `Citations for: ${truncatedQuestion}`
      : "Click any inline [chunk_id] citation pill to inspect the exact source passage.";

  return (
    <div className="flex flex-col gap-4">
      <Card className="p-4">
        <CardHeader>
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookOpen className="size-4 text-primary" aria-hidden="true" />
              <CardTitle className="text-sm">Evidence Drawer</CardTitle>
            </div>
            {activeCitations.length > 0 ? (
              <Badge variant="secondary">{activeCitations.length} sources</Badge>
            ) : null}
          </div>
          <CardDescription className="text-xs">{headerSubtitle}</CardDescription>
        </CardHeader>
        <CardContent>
          {activeCitations.length === 0 ? (
            <p className="rounded-md border border-dashed border-border bg-muted/30 p-3 text-xs text-muted-foreground">
              {activeCitationMessageId !== null
                ? "This answer has no citations."
                : "No citations loaded yet. Ask a clinical question or select a conversation with cited passages to inspect guideline metadata and freshness status."}
            </p>
          ) : (
            <ul className="flex flex-col gap-3" aria-label="Retrieved evidence passages">
              {activeCitations.map((citation) => {
                const isSelected = selectedCitationId === citation.chunk_id;
                return (
                  <li key={citation.chunk_id}>
                    <article
                      data-testid={`evidence-card-${citation.chunk_id}`}
                      aria-current={isSelected ? "true" : undefined}
                      className={`rounded-lg border p-3 text-xs transition-all ${
                        isSelected
                          ? "border-primary bg-primary/5 ring-2 ring-primary/30"
                          : "border-border bg-card hover:border-primary/40"
                      }`}
                    >
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => selectCitation(citation.chunk_id)}
                          className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-primary hover:bg-primary/20 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                        >
                          [{citation.chunk_id}]
                        </button>
                        <Badge variant={tierVariant(citation.evidence_tier)}>
                          Tier {citation.evidence_tier}
                        </Badge>
                        <Badge variant="outline">{citation.source_org}</Badge>
                        {citation.year ? (
                          <Badge variant="secondary">{citation.year}</Badge>
                        ) : null}
                      </div>

                      {citation.needs_freshness_review ? (
                        <div className="mt-2">
                          <Badge variant="warning">
                            <AlertTriangle aria-hidden="true" />
                            <span>
                              Freshness Review Needed
                              {citation.year ? ` (${citation.year})` : ""}
                            </span>
                          </Badge>
                        </div>
                      ) : null}

                      <h3 className="mt-2 font-semibold text-foreground">{citation.title}</h3>
                      {citation.parent_section ? (
                        <p className="mt-0.5 text-[11px] font-medium text-muted-foreground">
                          Section: {citation.parent_section}
                        </p>
                      ) : null}

                      <p
                        className={`mt-2 leading-relaxed text-foreground ${
                          isSelected ? "" : "line-clamp-4"
                        }`}
                      >
                        {citation.text || "passage text not stored"}
                      </p>

                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-2 text-[11px] text-muted-foreground">
                        <span>
                          Licence:{" "}
                          <strong className="text-foreground">
                            {citation.license?.trim() || "not yet cleared"}
                          </strong>
                        </span>
                        {citation.source_url ? (
                          <a
                            href={citation.source_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 font-medium text-primary underline-offset-2 hover:underline"
                          >
                            <span>Source URL</span>
                            <ExternalLink className="size-3" aria-hidden="true" />
                          </a>
                        ) : null}
                      </div>
                    </article>
                  </li>
                );
              })}
            </ul>
          )}
        </CardContent>
      </Card>

      <Card className="p-4">
        <CardHeader>
          <div className="flex items-center gap-2">
            <ShieldCheck className="size-4 text-primary" aria-hidden="true" />
            <CardTitle className="text-sm">Safety &amp; Grounding Gates</CardTitle>
          </div>
          <CardDescription className="text-xs">
            Mandatory guardrails enforced by architecture
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ul className="flex flex-col gap-2.5 text-xs text-foreground">
            <li className="flex items-start gap-2">
              <ShieldCheck className="mt-0.5 size-3.5 shrink-0 text-primary" aria-hidden="true" />
              <span>
                <strong>SR-11 Scope Guard:</strong> Licensed medical professionals verified via
                NMC / State Medical Council only.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckSquare className="mt-0.5 size-3.5 shrink-0 text-primary" aria-hidden="true" />
              <span>
                <strong>SR-2 / SR-3:</strong> No source = no clinical claim; every citation is
                verifiable.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <FileCheck2 className="mt-0.5 size-3.5 shrink-0 text-primary" aria-hidden="true" />
              <span>
                <strong>FR-36:</strong> Deterministic Python calculators only; LLMs never perform
                arithmetic.
              </span>
            </li>
          </ul>
        </CardContent>
      </Card>
    </div>
  );
}
