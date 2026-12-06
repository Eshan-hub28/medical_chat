"use client";

import { useState } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import {
  AlertTriangle,
  Check,
  Copy,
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
import { streamClinicalChat } from "@/lib/clinical-api";
import { useClinicalStore } from "@/lib/clinical-store";
import type {
  ChatMessage,
  FeedbackReason,
  HonestyFlagType,
} from "@/lib/clinical-types";

interface ClinicalChatProps {
  apiUrl: string;
  idToken: string;
  drugSafetyMode?: boolean;
}

const QUICK_PROMPTS = [
  "First-line antihypertensive therapy in T2DM with albuminuria per ICMR vs KDIGO",
  "Metformin renal dosing thresholds and contraindications by eGFR",
  "Acute upper GI bleeding initial stabilization and risk stratification",
];

function linkifyCitations(text: string): string {
  return text.replace(
    /\[([A-Za-z0-9_.:-]{2,64})\](?!\()/g,
    (_full, cid: string) => `[${cid}](#cite-${encodeURIComponent(cid)})`
  );
}

function honestyBadgeLabel(flagType: HonestyFlagType): string {
  switch (flagType) {
    case "unsupported_claim":
      return "Unsupported Claim Flag";
    case "evidence_conflict":
      return "Evidence Conflict";
    case "guideline_origin_mismatch":
      return "Guideline Origin Mismatch";
  }
}

export function ClinicalChat({
  apiUrl,
  idToken,
  drugSafetyMode = false,
}: ClinicalChatProps) {
  const [input, setInput] = useState(
    drugSafetyMode ? "/drug Check renal dosing & contraindications for " : ""
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [downvoteTargetId, setDownvoteTargetId] = useState<string | null>(null);

  const specialty = useClinicalStore((s) => s.specialty);
  const patientContext = useClinicalStore((s) => s.patientContext);
  const conversations = useClinicalStore((s) => s.conversations);
  const activeConversationId = useClinicalStore((s) => s.activeConversationId);
  const createConversation = useClinicalStore((s) => s.createConversation);
  const appendMessage = useClinicalStore((s) => s.appendMessage);
  const updateMessage = useClinicalStore((s) => s.updateMessage);
  const truncateAfterMessage = useClinicalStore((s) => s.truncateAfterMessage);
  const setMessageFeedback = useClinicalStore((s) => s.setMessageFeedback);
  const selectCitation = useClinicalStore((s) => s.selectCitation);

  const activeConversation =
    conversations.find((c) => c.id === activeConversationId) ?? conversations[0];

  const sendPrompt = async (
    queryText: string,
    convId: string,
    historyOverride?: Array<{ role: "user" | "assistant"; content: string }>
  ) => {
    const trimmed = queryText.trim();
    if (!trimmed || busy) return;

    setError(null);
    setBusy(true);

    const priorHistory =
      historyOverride ??
      (activeConversation?.messages ?? []).map((m) => ({
        role: m.role,
        content: m.content,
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

    try {
      await streamClinicalChat({
        apiUrl,
        idToken,
        query: trimmed,
        specialty,
        sessionHistory: priorHistory,
        patientContext,
        callbacks: {
          onRedFlag: (alert) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              redFlag: alert,
            }));
          },
          onToken: (token) => {
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              content: prev.content + token,
            }));
          },
          onCitations: (citations) => {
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
            updateMessage(convId, assistantMsgId, (prev) => ({
              ...prev,
              isStreaming: false,
              indexVersion: meta.index_version,
              fallbackUsed: meta.fallback_used,
            }));
          },
        },
      });
      updateMessage(convId, assistantMsgId, (prev) => ({
        ...prev,
        isStreaming: false,
      }));
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to complete clinical query";
      setError(message);
      updateMessage(convId, assistantMsgId, (prev) => ({
        ...prev,
        isStreaming: false,
        content: prev.content || `Error: ${message}`,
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
      .map((m) => ({ role: m.role, content: m.content }));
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
            {activeConversation?.messages.map((msg) =>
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
                      <Markdown
                        urlTransform={(url) =>
                          url.startsWith("#cite-") ? url : defaultUrlTransform(url)
                        }
                        components={{
                          a: ({ href, children }) => {
                            if (href?.startsWith("#cite-")) {
                              const chunkId = decodeURIComponent(href.slice(6));
                              const matched = msg.citations?.find(
                                (c) => c.chunk_id === chunkId
                              );
                              return (
                                <button
                                  type="button"
                                  onClick={() => selectCitation(chunkId, msg.citations)}
                                  aria-label={`Inspect citation ${chunkId}`}
                                  className="mx-0.5 inline-flex items-center rounded border border-primary/40 bg-primary/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-primary hover:bg-primary/20 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                                >
                                  {matched ? `[${matched.source_org}: ${chunkId}]` : `[${children}]`}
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
                        }}
                      >
                        {linkifyCitations(msg.content)}
                      </Markdown>
                    ) : (
                      <p className="text-xs text-muted-foreground">
                        Retrieving cited evidence and streaming clinical response...
                      </p>
                    )}
                  </div>

                  {msg.honestyFlags && msg.honestyFlags.length > 0 ? (
                    <div
                      className="flex flex-col gap-2 rounded-md border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950"
                      aria-label="Clinical honesty flags"
                    >
                      <div className="flex flex-wrap items-center gap-1.5">
                        <AlertTriangle className="size-3.5 text-amber-800" aria-hidden="true" />
                        <span className="font-semibold">Honesty &amp; Grounding Checks:</span>
                        {msg.honestyFlags.map((flag, i) => (
                          <Badge key={`${flag.flag_type}-${i}`} variant="warning">
                            {honestyBadgeLabel(flag.flag_type)}
                          </Badge>
                        ))}
                      </div>
                      <ul className="list-disc space-y-1 pl-4">
                        {msg.honestyFlags.map((flag, i) => (
                          <li key={`reason-${i}`}>{flag.reason}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}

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

          {error ? (
            <Alert variant="destructive">
              <AlertTitle>Clinical Request Failed</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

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
          </form>
        </CardContent>
      </Card>
    </section>
  );
}
