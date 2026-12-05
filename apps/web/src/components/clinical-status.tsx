"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
  ServerCrash,
  ShieldAlert,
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

export interface HealthPayload {
  status: string;
  service: string;
  version: string;
  environment: string;
  aws_region: string;
  models: {
    fast_model: string;
    answer_model: string;
    embedding_model: string;
  };
  advisory_only: boolean;
  disclaimer: string;
}

interface RuntimeConfigPayload {
  apiUrl?: string;
}

const DEFAULT_API_BASE_URL = "http://localhost:8000";

function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

async function resolveApiBaseUrl(explicitBaseUrl?: string): Promise<string> {
  if (explicitBaseUrl && explicitBaseUrl.trim().length > 0) {
    return normalizeBaseUrl(explicitBaseUrl);
  }

  const envApiUrl = process.env.NEXT_PUBLIC_API_URL;
  if (envApiUrl && envApiUrl.trim().length > 0) {
    return normalizeBaseUrl(envApiUrl);
  }

  try {
    const configResponse = await fetch("/config.json", {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });

    if (configResponse.ok) {
      const configData = (await configResponse.json()) as RuntimeConfigPayload;
      if (
        typeof configData?.apiUrl === "string" &&
        configData.apiUrl.trim().length > 0
      ) {
        return normalizeBaseUrl(configData.apiUrl);
      }
    }
  } catch {
    // /config.json is optional locally; fall back to default local API URL.
  }

  return DEFAULT_API_BASE_URL;
}

export const CLINICAL_DISCLAIMER_TEXT =
  "Advisory Only (SR-6): DocPedia is a clinical decision-support and reference assistant " +
  "for licensed medical professionals. All outputs are advisory only and do not replace " +
  "clinical judgment. The treating physician remains solely responsible for diagnosis, " +
  "prescribing, and patient management.";

interface ClinicalStatusProps {
  apiBaseUrl?: string;
}

export function ClinicalStatus({ apiBaseUrl }: ClinicalStatusProps) {
  const [resolvedBaseUrl, setResolvedBaseUrl] = useState<string>(() => {
    const initial =
      apiBaseUrl ?? process.env.NEXT_PUBLIC_API_URL ?? DEFAULT_API_BASE_URL;
    return normalizeBaseUrl(initial);
  });
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  const checkHealth = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const targetBaseUrl = await resolveApiBaseUrl(apiBaseUrl);
      setResolvedBaseUrl(targetBaseUrl);

      const response = await fetch(`${targetBaseUrl}/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });

      if (!response.ok) {
        throw new Error(`API returned HTTP ${response.status}`);
      }

      const data = (await response.json()) as HealthPayload;
      setHealth(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Unable to reach DocPedia API";
      setHealth(null);
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="sr6-disclaimer-heading">
        <Alert variant="advisory">
          <ShieldAlert aria-hidden="true" />
          <AlertTitle id="sr6-disclaimer-heading">
            Clinical Decision-Support Disclaimer (SR-6)
          </AlertTitle>
          <AlertDescription>
            <p>{CLINICAL_DISCLAIMER_TEXT}</p>
            <p className="text-xs font-medium text-amber-900">
              Scope guard (SR-11): Verified licensed medical professionals only. Not
              for direct patient self-diagnosis.
            </p>
          </AlertDescription>
        </Alert>
      </section>

      <section aria-labelledby="system-health-heading">
        <Card>
          <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-4">
            <div className="flex flex-col gap-1">
              <div className="flex items-center gap-2">
                <Activity className="size-5 text-primary" aria-hidden="true" />
                <CardTitle id="system-health-heading">
                  Clinical Platform Health &amp; Model Residency
                </CardTitle>
              </div>
              <CardDescription>
                Live connection check to{" "}
                <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs text-foreground">
                  GET {resolvedBaseUrl}/health
                </code>
              </CardDescription>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void checkHealth()}
              disabled={isLoading}
              aria-label="Refresh backend health status"
            >
              <RefreshCw
                className={isLoading ? "animate-spin" : ""}
                aria-hidden="true"
              />
              <span>{isLoading ? "Checking..." : "Refresh Health"}</span>
            </Button>
          </CardHeader>

          <CardContent>
            <div aria-live="polite" className="flex flex-col gap-4">
              {isLoading && !health && !error ? (
                <p className="text-sm text-muted-foreground">
                  Checking backend service status...
                </p>
              ) : null}

              {error ? (
                <Alert variant="destructive">
                  <ServerCrash aria-hidden="true" />
                  <AlertTitle>Backend API Unreachable</AlertTitle>
                  <AlertDescription>
                    <p>
                      Could not retrieve health status from{" "}
                      <span className="font-mono">{resolvedBaseUrl}/health</span>:{" "}
                      {error}.
                    </p>
                    <p className="text-xs">
                      Start the FastAPI backend on port 8000 or verify{" "}
                      <code className="font-mono">NEXT_PUBLIC_API_URL</code> or{" "}
                      <code className="font-mono">/config.json</code>.
                    </p>
                  </AlertDescription>
                </Alert>
              ) : null}

              {health ? (
                <div className="flex flex-col gap-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant="success">
                      <CheckCircle2 aria-hidden="true" />
                      <span>Status: {health.status.toUpperCase()}</span>
                    </Badge>
                    <Badge variant="secondary">
                      Environment: {health.environment}
                    </Badge>
                    <Badge variant="outline">
                      AWS Region: {health.aws_region}
                    </Badge>
                    <Badge variant="outline">
                      Service: {health.service} v{health.version}
                    </Badge>
                    {health.advisory_only ? (
                      <Badge variant="warning">
                        <AlertTriangle aria-hidden="true" />
                        <span>Advisory Only</span>
                      </Badge>
                    ) : null}
                  </div>

                  <dl className="grid gap-3 rounded-lg border border-border bg-muted/40 p-4 sm:grid-cols-3">
                    <div className="flex flex-col gap-1">
                      <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                        Fast Routing Model
                      </dt>
                      <dd className="break-all font-mono text-xs text-foreground">
                        {health.models.fast_model}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1">
                      <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                        Clinical Answer Model
                      </dt>
                      <dd className="break-all font-mono text-xs text-foreground">
                        {health.models.answer_model}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-1">
                      <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                        Embedding Model
                      </dt>
                      <dd className="break-all font-mono text-xs text-foreground">
                        {health.models.embedding_model}
                      </dd>
                    </div>
                  </dl>

                  <p className="text-xs text-muted-foreground">
                    API Disclaimer: {health.disclaimer}
                  </p>
                </div>
              ) : null}
            </div>
          </CardContent>
        </Card>
      </section>
    </div>
  );
}
