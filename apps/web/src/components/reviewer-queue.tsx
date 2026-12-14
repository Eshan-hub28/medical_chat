"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { CheckCircle2, RefreshCw, ShieldAlert, UserCheck } from "lucide-react";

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
  fetchDoctorQueue,
  submitDoctorDecision,
} from "@/lib/clinical-api";
import type { ReviewerDoctorProfile } from "@/lib/clinical-types";

interface ReviewerQueueProps {
  apiUrl: string;
  auth: ApiAuth;
  onDecisionApplied?: () => Promise<void> | void;
}

export function ReviewerQueue({
  apiUrl,
  auth,
  onDecisionApplied,
}: ReviewerQueueProps) {
  const [filterStatus, setFilterStatus] = useState<"PENDING" | "ALL">("PENDING");
  const [profiles, setProfiles] = useState<ReviewerDoctorProfile[]>([]);
  const [reasons, setReasons] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [busySub, setBusySub] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const authRef = useRef(auth);
  authRef.current = auth;

  const loadQueue = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await fetchDoctorQueue(
        apiUrl,
        authRef.current,
        filterStatus === "PENDING" ? "PENDING" : undefined
      );
      setProfiles(items);
    } catch (err) {
      setError(
        err instanceof ClinicalApiError
          ? err.message
          : "Could not load the request."
      );
    } finally {
      setLoading(false);
    }
  }, [apiUrl, filterStatus]);

  useEffect(() => {
    void loadQueue();
  }, [loadQueue]);

  const handleDecision = async (
    targetSub: string,
    decision: "VERIFIED" | "REJECTED"
  ) => {
    setError(null);
    setNotice(null);
    const note = reasons[targetSub]?.trim() ?? "";
    if (decision === "REJECTED" && !note) {
      setError("Enter a rejection reason before rejecting a doctor verification request.");
      return;
    }

    setBusySub(targetSub);
    try {
      const updated = await submitDoctorDecision(
        apiUrl,
        authRef.current,
        targetSub,
        decision,
        note || (decision === "VERIFIED" ? "Verified against NMC/SMC register" : undefined)
      );
      setNotice(
        `${updated.full_name || updated.email} marked as ${updated.verification_status}.`
      );
      await loadQueue();
      await onDecisionApplied?.();
    } catch (err) {
      setError(
        err instanceof ClinicalApiError
          ? err.message
          : "Could not update the request."
      );
    } finally {
      setBusySub(null);
    }
  };

  return (
    <section aria-labelledby="reviewer-queue-heading" className="flex flex-col gap-4">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <UserCheck className="size-5 text-primary" aria-hidden="true" />
              <CardTitle id="reviewer-queue-heading">Clinical Reviewer Queue</CardTitle>
            </div>
            <div className="flex items-center gap-2">
              <Button
                type="button"
                size="sm"
                variant={filterStatus === "PENDING" ? "default" : "outline"}
                onClick={() => setFilterStatus("PENDING")}
              >
                Pending Only
              </Button>
              <Button
                type="button"
                size="sm"
                variant={filterStatus === "ALL" ? "default" : "outline"}
                onClick={() => setFilterStatus("ALL")}
              >
                All Doctors
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => void loadQueue()}
                aria-label="Refresh reviewer queue"
              >
                <RefreshCw className="size-3.5" aria-hidden="true" />
              </Button>
            </div>
          </div>
          <CardDescription>
            Review NMC / State Medical Council registrations (audit-logged).
          </CardDescription>
        </CardHeader>

        <CardContent className="flex flex-col gap-3">
          {error ? (
            <Alert variant="destructive">
              <AlertTitle>Reviewer Action Error</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

          {notice ? (
            <Alert variant="success">
              <AlertTitle>Decision Recorded</AlertTitle>
              <AlertDescription>{notice}</AlertDescription>
            </Alert>
          ) : null}

          {loading ? (
            <p className="text-sm text-muted-foreground">Loading verification queue...</p>
          ) : profiles.length === 0 ? (
            <p className="rounded-md border border-dashed border-border p-4 text-sm text-muted-foreground">
              No doctor registrations matching this filter.
            </p>
          ) : (
            <ul className="flex flex-col gap-3" aria-label="Doctor verification requests">
              {profiles.map((doc) => (
                <li
                  key={doc.sub}
                  className="rounded-lg border border-border bg-muted/20 p-4 text-sm"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <p className="font-semibold text-foreground">
                        {doc.full_name || doc.email}
                      </p>
                      <p className="text-xs text-muted-foreground">
                        {doc.email} · ID: <span className="font-mono">{doc.sub}</span>
                      </p>
                    </div>
                    <Badge
                      variant={
                        doc.verification_status === "VERIFIED"
                          ? "success"
                          : doc.verification_status === "REJECTED"
                            ? "destructive"
                            : "warning"
                      }
                    >
                      {doc.verification_status}
                    </Badge>
                  </div>

                  <dl className="mt-2 grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
                    <div>
                      <dt className="text-muted-foreground">NMC / SMC Reg No.</dt>
                      <dd className="font-mono font-medium text-foreground">
                        {doc.nmc_registration_no ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted-foreground">State Council</dt>
                      <dd className="font-medium text-foreground">
                        {doc.state_medical_council ?? "—"}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted-foreground">Specialty</dt>
                      <dd className="font-medium text-foreground">
                        {doc.specialty ?? "—"}
                      </dd>
                    </div>
                  </dl>

                  <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-end">
                    <div className="flex-1">
                      <Label htmlFor={`review-note-${doc.sub}`} className="text-xs">
                        Review Note / Rejection Reason
                      </Label>
                      <Input
                        id={`review-note-${doc.sub}`}
                        type="text"
                        placeholder="Verified against NMC register (required if rejecting)"
                        value={reasons[doc.sub] ?? ""}
                        onChange={(e) =>
                          setReasons((prev) => ({
                            ...prev,
                            [doc.sub]: e.target.value,
                          }))
                        }
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <Button
                        type="button"
                        size="sm"
                        disabled={busySub === doc.sub}
                        onClick={() => void handleDecision(doc.sub, "VERIFIED")}
                      >
                        <CheckCircle2 className="size-3.5" aria-hidden="true" />
                        <span>Approve (Verify)</span>
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        className="border-red-400 text-red-900 hover:bg-red-50"
                        disabled={busySub === doc.sub}
                        onClick={() => void handleDecision(doc.sub, "REJECTED")}
                      >
                        <ShieldAlert className="size-3.5" aria-hidden="true" />
                        <span>Reject</span>
                      </Button>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </section>
  );
}
