"use client";

import { memo, useMemo, useState } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  Check,
  Copy,
  LogOut,
  Printer,
  RefreshCw,
  Send,
  ShieldAlert,
  ThumbsDown,
  ThumbsUp,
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
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  type ApiAuth,
  ClinicalApiError,
  mapClinicalError,
  streamClinicalChat,
} from "@/lib/clinical-api";
import { useClinicalStore } from "@/lib/clinical-store";
import type {
  ChatMessage,
  CitationMetadata,
  FeedbackReason,
  HonestyFlag,
  HonestyFlagType,
} from "@/lib/clinical-types";

interface ClinicalChatProps {
  apiUrl: string;
  auth: ApiAuth;
  drugSafetyMode?: boolean;
  patientContextEnabled?: boolean;
  onSignOut?: () => void;
}

const QUICK_PROMPTS = [
  "Metformin renal dosing thresholds and contraindications by eGFR",
  "Atorvastatin interaction with clarithromycin",
  "Amlodipine dosing in hepatic impairment",
];

function resolveCitationTarget(
  rawId: string,
  citations?: CitationMetadata[]
): CitationMetadata | undefined {
  if (!citations || citations.length === 0) return undefined;
  return citations.find(
    (c) =>
      c.chunk_id === rawId ||
      (rawId.startsWith("chunk_") && c.chunk_id === rawId.slice(6))
  );
}

function linkifyCitations(
  text: string,
  citations?: CitationMetadata[],
  isStreaming = false
): string {
  const knownIds = new Set((citations ?? []).map((c) => c.chunk_id));
  return text.replace(
    /\[([A-Za-z0-9_.:-]+(?:\s*[,;]\s*[A-Za-z0-9_.:-]+)*)\](?!\()/g,
    (full, inner: string) => {
      const parts = inner
        .split(/\s*[,;]\s*/)
        .map((p) => p.trim())
        .filter(Boolean);
      const links: string[] = [];
      for (const rawId of parts) {
        const normalized =
          rawId.startsWith("chunk_") && knownIds.has(rawId.slice(6))
            ? rawId.slice(6)
            : rawId;
        const isValid =
          knownIds.size > 0
            ? knownIds.has(normalized)
            : isStreaming && /^[A-Za-z0-9_.:-]{2,64}$/.test(normalized);
        if (!isValid) {
          return full;
        }
        links.push(`[${normalized}](#cite-${encodeURIComponent(normalized)})`);
      }
      return links.join(" ");
    }
  );
}

const REMOVED_LABELS = new Set([
  "[Removed: numeric statement without a cited source]",
  "[Removed: dose statement without a cited source]",
  "[Removed: statement without a cited source]",
  "[Removed: statement not supported by its cited source]",
]);

function childrenToText(children: React.ReactNode): string {
  if (typeof children === "string" || typeof children === "number") {
    return String(children);
  }
  if (Array.isArray(children)) {
    return children.map(childrenToText).join("");
  }
  return "";
}

const REMOVED_NOTICE_PATTERN =
  /(\[Removed: (?:(?:numeric|dose) )?statement (?:without a|not supported by its) cited source\])(?!\()/g;

function clinicalUrlTransform(url: string): string {
  return url.startsWith("#cite-") || url === "#removed-uncited"
    ? url
    : defaultUrlTransform(url);
}

function formatClinicalMarkdown(
  text: string,
  citations?: CitationMetadata[],
  isStreaming = false
): string {
  return linkifyCitations(text, citations, isStreaming).replace(
    REMOVED_NOTICE_PATTERN,
    (_full, label: string) => `[${label}](#removed-uncited)`
  );
}

type MarkdownComponents = NonNullable<
  React.ComponentProps<typeof Markdown>["components"]
>;

const AnswerMarkdown = memo(function AnswerMarkdown({
  msg,
  pairedQuestion,
}: {
  msg: ChatMessage;
  pairedQuestion?: string;
}) {
  const selectCitation = useClinicalStore((s) => s.selectCitation);

  const markdownComponents = useMemo<MarkdownComponents>(
    () => ({
      table: ({ children }) => (
        <div className="my-2 overflow-x-auto">
          <table className="w-full border-collapse border border-border text-left text-xs">
            {children}
          </table>
        </div>
      ),
      th: ({ children }) => (
        <th className="border border-border bg-muted/50 px-2 py-1 font-semibold">
          {children}
        </th>
      ),
      td: ({ children }) => (
        <td className="border border-border px-2 py-1 align-top">{children}</td>
      ),
      a: ({ href, children }) => {
        if (href === "#removed-uncited") {
          const label = childrenToText(children);
          if (!REMOVED_LABELS.has(label)) {
            return <>{children}</>;
          }
          return (
            <span
              data-testid="uncited-removed-badge"
              className="mx-0.5 inline-flex items-center rounded border border-amber-400 bg-amber-100 px-1.5 py-0.5 text-xs font-medium text-amber-950"
            >
              {children}
            </span>
          );
        }
        if (href?.startsWith("#cite-")) {
          const rawId = decodeURIComponent(href.slice(6));
          const matched = resolveCitationTarget(rawId, msg.citations);
          const targetId = matched?.chunk_id ?? rawId;
          return (
            <button
              type="button"
              onClick={() =>
                selectCitation(targetId, msg.citations, msg.id, pairedQuestion)
              }
              aria-label={`Inspect citation ${targetId}`}
              className="mx-0.5 inline-flex items-center rounded border border-primary/40 bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-primary hover:bg-primary/20 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              {matched
                ? `[${matched.source_org}: ${matched.chunk_id}]`
                : `[${children}]`}
            </button>
          );
        }
        return (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary underline"
          >
            {children}
          </a>
        );
      },
    }),
    [msg.id, msg.citations, pairedQuestion, selectCitation]
  );

  const formattedMarkdown = useMemo(
    () =>
      formatClinicalMarkdown(
        msg.content,
        msg.citations,
        Boolean(msg.isStreaming)
      ),
    [msg.content, msg.citations, msg.isStreaming]
  );

  return (
    <Markdown
      remarkPlugins={[remarkGfm]}
      urlTransform={clinicalUrlTransform}
      components={markdownComponents}
    >
      {formattedMarkdown}
    </Markdown>
  );
});
function honestyBadgeLabel(flagType: HonestyFlagType): string {
  switch (flagType) {
    case "unsupported_claim":
      return "Unsupported Claim Flag";
    case "evidence_conflict":
      return "Evidence Conflict";
    case "guideline_origin_mismatch":
      return "Guideline Origin Mismatch";
    case "uncited_dose_removed":
      return "Uncited numbers removed";
    case "uncited_statement_removed":
      return "Uncited statements removed";
    case "claim_unsupported_removed":
      return "Unsupported statements removed";
  }
}

interface GroupedHonestyFlag {
  flagType: HonestyFlagType;
  count: number;
  items: HonestyFlag[];
}

function groupHonestyFlags(flags: HonestyFlag[]): {
  groups: GroupedHonestyFlag[];
  dedupedItems: HonestyFlag[];
} {
  const byType = new Map<HonestyFlagType, HonestyFlag[]>();
  const seenKey = new Set<string>();
  const dedupedItems: HonestyFlag[] = [];

  for (const flag of flags) {
    const key = `${flag.flag_type}::${(flag.sentence || flag.reason).trim()}`;
    if (!seenKey.has(key)) {
      seenKey.add(key);
      dedupedItems.push(flag);
      const list = byType.get(flag.flag_type) ?? [];
      list.push(flag);
      byType.set(flag.flag_type, list);
    }
  }

  const groups: GroupedHonestyFlag[] = [];
  for (const [flagType, items] of byType.entries()) {
    groups.push({ flagType, count: items.length, items });
  }
  return { groups, dedupedItems };
}

export function ClinicalChat({
  apiUrl,
  auth,
  drugSafetyMode = false,
  patientContextEnabled = false,
  onSignOut,
}: ClinicalChatProps) {
  const [input, setInput] = useState(
    drugSafetyMode ? "/drug Check renal dosing & contraindications for " : ""
  );
  const [busy, setBusy] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [downvoteTargetId, setDownvoteTargetId] = useState<string | null>(null);

  const specialty = useClinicalStore((s) => s.specialty);
  const patientContext = useClinicalStore((s) => s.patientContext);
  const conversations = useClinicalStore((s) => s.conversations);
  const activeConversationId = useClinicalStore((s) => s.activeConversationId);
  const createConversation = useClinicalStore((s) => s.createConversation);
  const appendMessage = useClinicalStore((s) => s.appendMessage);
  const updateMessage = useClinicalStore((s) => s.updateMessage);
  const focusAnswerCitations = useClinicalStore((s) => s.focusAnswerCitations);
  const truncateAfterMessage = useClinicalStore((s) => s.truncateAfterMessage);
  const setMessageFeedback = useClinicalStore((s) => s.setMessageFeedback);

  const activeConversation = activeConversationId
    ? conversations.find((c) => c.id === activeConversationId)
    : undefined;

  const sendPrompt = async (
    queryText: string,
    convId: string,
    historyOverride?: Array<{ role: "user" | "assistant"; content: string }>
  ) => {
    const trimmed = queryText.trim();
    if (!trimmed || busy) return;

    setBusy(true);

    const priorHistory =
      historyOverride ??
      (activeConversation?.messages ?? [])
        .filter(
          (m) =>
            !m.isStreaming &&
            !m.failed &&
            !m.isError &&
            m.content.trim().length > 0 &&
            !m.content.startsWith("Error: ")
        )
        .map((m) => ({
          role: m.role,
          content: m.content.trim(),
        }));

    const userMsg: ChatMessage = {
      id: `msg_u_${Date.now()}`,
      role: "user",
      content: trimmed,
      createdAt: new Date().toISOString(),
    };
    const assistantMsgId = `msg_a_${Date.now() + 1}`;
    const placeholderAssistant: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      createdAt: new Date().toISOString(),
      citations: [],
      honestyFlags: [],
      isStreaming: true,
    };

    appendMessage(convId, userMsg);
    appendMessage(convId, placeholderAssistant);

    let streamedCitations: CitationMetadata[] = [];

    try {
      await streamClinicalChat({
        apiUrl,
        auth,
        query: trimmed,
        specialty,
        convId,
        sessionHistory: priorHistory,
        patientContext,
        patientContextEnabled,
        callbacks: {
          onWaking: (waking) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              wakingElapsedSeconds: waking.elapsed_s,
            }));
          },
          onRedFlag: (alert) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              redFlag: alert,
            }));
          },
          onToken: (token) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              wakingElapsedSeconds: null,
              content: prev.content + token,
            }));
          },
          onReplaceText: (text) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              wakingElapsedSeconds: null,
              content: text,
              truncated: false,
            }));
          },
          onCitations: (citations) => {
            streamedCitations = citations;
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              citations,
            }));
          },
          onHonestyFlags: (honestyFlags) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              honestyFlags,
            }));
          },
          onDone: (meta) => {
            if (Array.isArray(meta.cited_chunk_ids)) {
              const citedSet = new Set(meta.cited_chunk_ids);
              streamedCitations = streamedCitations.filter((c) =>
                citedSet.has(c.chunk_id)
              );
            }
            const finalCitations = streamedCitations;
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              citations: Array.isArray(meta.cited_chunk_ids)
                ? prev.citations?.filter((c) =>
                    new Set(meta.cited_chunk_ids).has(c.chunk_id)
                  )
                : prev.citations,
              isStreaming: false,
              wakingElapsedSeconds: null,
              indexVersion: meta.index_version,
              fallbackUsed: meta.fallback_used,
              truncated: Boolean(meta.truncated),
            }));
            focusAnswerCitations(convId, assistantMsgId, trimmed, finalCitations);
          },
        },
      });
      updateMessage(convId, assistantMsgId, (prev) => ({
        ...prev,
        isStreaming: false,
      }));
      focusAnswerCitations(convId, assistantMsgId, trimmed, streamedCitations);
    } catch (err) {
      const message =
        err instanceof ClinicalApiError
          ? err.message
          : mapClinicalError(null).message;
      const retryable = err instanceof ClinicalApiError ? err.retryable : false;
      const requiresSignOut =
        err instanceof ClinicalApiError && err.errorCode === "group_missing";
      updateMessage(convId, userMsg.id, (prev) => ({
        ...prev,
        failed: true,
      }));
      updateMessage(convId, assistantMsgId, (prev) => ({
        ...prev,
        isStreaming: false,
        wakingElapsedSeconds: null,
        isError: true,
        failed: true,
        retryable,
        requiresSignOut,
        content: message,
      }));
    } finally {
      setBusy(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || busy) return;
    const convId = activeConversation?.id ?? createConversation();
    setInput("");
    await sendPrompt(trimmed, convId);
  };

  const handleRegenerate = async (assistantMessage: ChatMessage) => {
    if (!activeConversation || busy) return;
    const msgs = activeConversation.messages;
    const idx = msgs.findIndex((m) => m.id === assistantMessage.id);
    if (idx <= 0) return;
    const prevUser = msgs[idx - 1];
    if (prevUser?.role !== "user") return;
    const prior = msgs
      .slice(0, idx - 1)
      .filter(
        (m) =>
          !m.isStreaming &&
          !m.failed &&
          !m.isError &&
          m.content.trim().length > 0 &&
          !m.content.startsWith("Error: ")
      )
      .map((m) => ({ role: m.role, content: m.content.trim() }));
    truncateAfterMessage(activeConversation.id, prevUser.id);
    await sendPrompt(prevUser.content, activeConversation.id, prior);
  };

  const handleCopy = async (msg: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(msg.content);
      setCopiedId(msg.id);
      setTimeout(() => setCopiedId((cur) => (cur === msg.id ? null : cur)), 1500);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  };

  const handlePrint = () => {
    if (typeof window !== "undefined" && typeof window.print === "function") {
      window.print();
    }
  };

  const handleFeedback = (
    msgId: string,
    rating: "up" | "down",
    reason: FeedbackReason
  ) => {
    if (!activeConversation) return;
    setMessageFeedback(activeConversation.id, msgId, { rating, reason });
    setDownvoteTargetId(null);
  };

  return (
    <section aria-labelledby="clinical-qa-heading" className="flex flex-col gap-4">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle id="clinical-qa-heading">
                {drugSafetyMode
                  ? "Drug Safety & Dosing Reference"
                  : "Clinical Q&A Reference"}
              </CardTitle>
              <CardDescription>
                Specialty: <strong>{specialty}</strong> · Bottom-Line-First cited answers
              </CardDescription>
            </div>
            <Badge variant="outline">Grounded RAG · Stream Ready</Badge>
          </div>
        </CardHeader>

        <CardContent className="flex flex-col gap-4">
          {activeConversation?.loadedFromHistory && patientContextEnabled ? (
            <p className="rounded-md border border-border bg-muted/40 px-3 py-1.5 text-xs text-muted-foreground">
              Patient context is not saved in history.
            </p>
          ) : null}

          {!activeConversation || activeConversation.messages.length === 0 ? (
            <div className="rounded-lg border border-dashed border-border bg-muted/25 p-4">
              <p className="text-xs font-medium text-foreground">
                Starter clinical reference prompts (click to populate):
              </p>
              <div className="mt-2 flex flex-wrap gap-2">
                {QUICK_PROMPTS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => setInput(q)}
                    className="rounded-md border border-border bg-card px-2.5 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <div
            className="flex flex-col gap-4"
            aria-live="polite"
            aria-label="Clinical conversation messages"
          >
            {activeConversation?.messages.map((msg, msgIdx) =>
              msg.role === "user" ? (
                <div
                  key={msg.id}
                  className="ml-auto max-w-[90%] rounded-lg border border-primary/20 bg-primary/10 px-4 py-2.5 text-sm text-foreground"
                >
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-primary">
                    Clinician Query
                  </p>
                  <p className="mt-1 whitespace-pre-wrap">{msg.content}</p>
                </div>
              ) : msg.isError ? (
                <article
                  key={msg.id}
                  aria-label="Clinical request error"
                  className="flex flex-col gap-3 rounded-lg border border-destructive/40 bg-destructive/5 p-4 text-sm text-destructive"
                >
                  <p>{msg.content}</p>
                  {msg.requiresSignOut && onSignOut ? (
                    <div>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={onSignOut}
                      >
                        <LogOut className="size-3.5" aria-hidden="true" />
                        <span>Sign out</span>
                      </Button>
                    </div>
                  ) : msg.retryable ? (
                    <div>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={busy}
                        onClick={() => void handleRegenerate(msg)}
                      >
                        <RefreshCw className="size-3.5" aria-hidden="true" />
                        <span>Try again</span>
                      </Button>
                    </div>
                  ) : null}
                </article>
              ) : (
                <article
                  key={msg.id}
                  className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4 shadow-xs"
                >
                  {msg.redFlag?.detected && msg.redFlag.banner ? (
                    <Alert variant="destructive">
                      <ShieldAlert aria-hidden="true" />
                      <AlertTitle>Urgent Red-Flag Alert (SR-5)</AlertTitle>
                      <AlertDescription>{msg.redFlag.banner}</AlertDescription>
                    </Alert>
                  ) : null}

                  <div className="prose prose-sm max-w-none text-sm leading-relaxed text-foreground">
                    {msg.content ? (
                      <AnswerMarkdown
                        msg={msg}
                        pairedQuestion={
                          msgIdx > 0 &&
                          activeConversation?.messages[msgIdx - 1]?.role === "user"
                            ? activeConversation.messages[msgIdx - 1].content
                            : undefined
                        }
                      />
                    ) : msg.isStreaming && msg.wakingElapsedSeconds != null ? (
                      <p className="text-xs font-medium text-amber-800">
                        Knowledge base is waking up... ({msg.wakingElapsedSeconds}s)
                      </p>
                    ) : (
                      <p className="text-xs text-muted-foreground">
                        Retrieving cited evidence and streaming clinical response...
                      </p>
                    )}
                  </div>

                  {msg.truncated ? (
                    <p
                      role="status"
                      className="rounded-md border border-amber-300 bg-amber-50 px-2.5 py-1.5 text-xs font-medium text-amber-900"
                    >
                      Answer interrupted — partial response shown. Please retry for a
                      complete response.
                    </p>
                  ) : null}

                  {msg.honestyFlags && msg.honestyFlags.length > 0 ? (() => {
                    const { groups, dedupedItems } = groupHonestyFlags(
                      msg.honestyFlags
                    );
                    const hasSentenceDetails =
                      !msg.loadedFromHistory &&
                      dedupedItems.some((flag) => Boolean(flag.sentence));
                    return (
                      <div
                        className="flex flex-col gap-2 rounded-md border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950"
                        aria-label="Clinical honesty flags"
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          <AlertTriangle
                            className="size-3.5 text-amber-800"
                            aria-hidden="true"
                          />
                          <span className="font-semibold">
                            Honesty &amp; Grounding Checks ({groups.length}):
                          </span>
                          {groups.map((grp) => (
                            <Badge key={grp.flagType} variant="warning">
                              {honestyBadgeLabel(grp.flagType)}
                              {grp.count > 1 ? ` (${grp.count})` : ""}
                            </Badge>
                          ))}
                        </div>
                        {msg.loadedFromHistory ? (
                          <p className="text-xs text-amber-900">
                            Statement details are not kept in history.
                          </p>
                        ) : (
                          <details className="text-xs">
                            <summary className="cursor-pointer font-medium text-amber-900 select-none">
                              Review flagged statement{dedupedItems.length > 1 ? "s" : ""} (
                              {hasSentenceDetails ? dedupedItems.length : groups.length})
                            </summary>
                            <ul className="mt-2 list-disc space-y-1 pl-4">
                              {dedupedItems.map((flag, i) => (
                                <li key={`${flag.flag_type}-${i}`}>
                                  <span className="font-medium">
                                    {honestyBadgeLabel(flag.flag_type)}:
                                  </span>{" "}
                                  {flag.sentence
                                    ? `"${flag.sentence}" — ${flag.reason}`
                                    : flag.reason}
                                </li>
                              ))}
                            </ul>
                          </details>
                        )}
                      </div>
                    );
                  })() : null}

                  <p className="border-t border-border/70 pt-2 text-[11px] text-muted-foreground">
                    <strong>Advisory Only (SR-6):</strong> Cited clinical reference for verified
                    physicians. Confirm dosing, renal/hepatic function, and institutional protocol
                    before prescribing.
                    {msg.indexVersion ? ` · Index: ${msg.indexVersion}` : ""}
                  </p>

                  {!msg.isStreaming ? (
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() => handleCopy(msg)}
                        >
                          {copiedId === msg.id ? (
                            <Check className="size-3.5" aria-hidden="true" />
                          ) : (
                            <Copy className="size-3.5" aria-hidden="true" />
                          )}
                          <span>{copiedId === msg.id ? "Copied" : "Copy"}</span>
                        </Button>

                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={handlePrint}
                        >
                          <Printer className="size-3.5" aria-hidden="true" />
                          <span>Print / Export</span>
                        </Button>

                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          disabled={busy}
                          onClick={() => handleRegenerate(msg)}
                        >
                          <RefreshCw className="size-3.5" aria-hidden="true" />
                          <span>Regenerate</span>
                        </Button>
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <Button
                          type="button"
                          variant={msg.feedback?.rating === "up" ? "default" : "outline"}
                          size="sm"
                          aria-label="Thumbs up helpful"
                          aria-pressed={msg.feedback?.rating === "up"}
                          onClick={() => handleFeedback(msg.id, "up", "helpful")}
                        >
                          <ThumbsUp className="size-3.5" aria-hidden="true" />
                          <span>Helpful</span>
                        </Button>
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          className={
                            msg.feedback?.rating === "down"
                              ? "border-red-400 bg-red-50 text-red-900 hover:bg-red-100"
                              : undefined
                          }
                          aria-label="Thumbs down report issue"
                          aria-pressed={msg.feedback?.rating === "down"}
                          onClick={() =>
                            setDownvoteTargetId((cur) => (cur === msg.id ? null : msg.id))
                          }
                        >
                          <ThumbsDown className="size-3.5" aria-hidden="true" />
                          <span>
                            {msg.feedback?.rating === "down"
                              ? `Reported (${msg.feedback.reason})`
                              : "Flag"}
                          </span>
                        </Button>
                      </div>
                    </div>
                  ) : null}

                  {downvoteTargetId === msg.id ? (
                    <div
                      role="group"
                      aria-label="Select feedback reason"
                      className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-muted/40 p-2 text-xs"
                    >
                      <span className="font-medium text-foreground">Feedback reason:</span>
                      {(["helpful", "incorrect", "unsafe"] as FeedbackReason[]).map(
                        (reason) => (
                          <Button
                            key={reason}
                            type="button"
                            size="sm"
                            variant="outline"
                            className={
                              reason === "unsafe"
                                ? "border-red-400 text-red-900 hover:bg-red-50"
                                : undefined
                            }
                            onClick={() => handleFeedback(msg.id, "down", reason)}
                          >
                            {reason}
                          </Button>
                        )
                      )}
                    </div>
                  ) : null}
                </article>
              )
            )}
          </div>

          <form onSubmit={handleSubmit} className="flex flex-col gap-2">
            <Label htmlFor="clinical-chat-input">
              Clinical Question (slash hints: /drug, /calc, /guideline)
            </Label>
            <div className="flex gap-2">
              <Input
                id="clinical-chat-input"
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a clinical question or check guideline / drug dosing..."
                disabled={busy}
              />
              <Button type="submit" disabled={busy || !input.trim()}>
                <Send className="size-4" aria-hidden="true" />
                <span>{busy ? "Streaming..." : "Ask"}</span>
              </Button>
            </div>
            <p className="text-[11px] text-muted-foreground">
              Do not enter patient names or identifiers. Chats are kept for 90 days.
            </p>
          </form>
        </CardContent>
      </Card>
    </section>
  );
}
