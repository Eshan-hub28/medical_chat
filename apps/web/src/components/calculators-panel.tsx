"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Calculator, Clock } from "lucide-react";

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
  executeCalculator,
  fetchCalculators,
  mapClinicalError,
} from "@/lib/clinical-api";
import type {
  CalculatorInfo,
  CalculatorOutput,
  JsonSchemaProperty,
} from "@/lib/clinical-types";

interface CalculatorsPanelProps {
  apiUrl: string;
  auth: ApiAuth;
}

function resolveFieldType(prop: JsonSchemaProperty): "number" | "boolean" | "enum" | "text" {
  if (prop.enum && prop.enum.length > 0) return "enum";
  if (prop.type === "boolean") return "boolean";
  if (prop.type === "number" || prop.type === "integer") return "number";
  if (prop.anyOf?.some((a) => a.type === "number" || a.type === "integer")) {
    return "number";
  }
  return "text";
}

function buildInitialValues(calc: CalculatorInfo): Record<string, string | boolean> {
  const props = calc.input_schema.properties ?? {};
  const init: Record<string, string | boolean> = {};
  for (const [key, prop] of Object.entries(props)) {
    if (prop.type === "boolean") {
      init[key] = Boolean(prop.default ?? false);
    } else if (prop.enum && prop.enum.length > 0) {
      init[key] = prop.enum[0];
    } else {
      init[key] = "";
    }
  }
  return init;
}

export function CalculatorsPanel({ apiUrl, auth }: CalculatorsPanelProps) {
  const [calculators, setCalculators] = useState<CalculatorInfo[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [formValues, setFormValues] = useState<Record<string, string | boolean>>({});
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [output, setOutput] = useState<CalculatorOutput | null>(null);

  const authRef = useRef(auth);
  authRef.current = auth;

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchCalculators(apiUrl, authRef.current)
      .then((items) => {
        if (!active) return;
        setCalculators(items);
        if (items.length > 0) {
          setSelectedId(items[0].calculator_id);
          setFormValues(buildInitialValues(items[0]));
        }
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof ClinicalApiError
            ? err.message
            : mapClinicalError(null).message
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [apiUrl]);

  const selectedCalc = useMemo(
    () => calculators.find((c) => c.calculator_id === selectedId) ?? null,
    [calculators, selectedId]
  );

  const handleSelectCalc = (calc: CalculatorInfo) => {
    setSelectedId(calc.calculator_id);
    setFormValues(buildInitialValues(calc));
    setOutput(null);
    setError(null);
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedCalc) return;
    setError(null);
    setRunning(true);

    const props = selectedCalc.input_schema.properties ?? {};
    const payload: Record<string, unknown> = {};
    for (const [key, prop] of Object.entries(props)) {
      const ftype = resolveFieldType(prop);
      const raw = formValues[key];
      if (ftype === "boolean") {
        payload[key] = Boolean(raw);
      } else if (ftype === "number") {
        const trimmed = String(raw ?? "").trim();
        if (trimmed !== "") {
          payload[key] = Number(trimmed);
        }
      } else {
        const trimmed = String(raw ?? "").trim();
        if (trimmed !== "") {
          payload[key] = trimmed;
        }
      }
    }

    try {
      const res = await executeCalculator(
        apiUrl,
        authRef.current,
        selectedCalc.calculator_id,
        payload
      );
      setOutput(res);
    } catch (err) {
      setError(
        err instanceof ClinicalApiError
          ? err.message
          : mapClinicalError(null).message
      );
    } finally {
      setRunning(false);
    }
  };

  return (
    <section aria-labelledby="calculators-heading" className="flex flex-col gap-4">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Calculator className="size-5 text-primary" aria-hidden="true" />
              <CardTitle id="calculators-heading">
                Deterministic Clinical Calculators (FR-36)
              </CardTitle>
            </div>
            <Badge variant="secondary">{calculators.length} Layer 3 Tools</Badge>
          </div>
          <CardDescription>
            Pure Python validated formulas with exact substituted working. LLMs never perform
            arithmetic.
          </CardDescription>
        </CardHeader>

        <CardContent className="flex flex-col gap-4">
          {loading ? (
            <p className="text-sm text-muted-foreground">Loading calculators...</p>
          ) : null}

          {!loading && calculators.length > 0 ? (
            <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Calculator list">
              {calculators.map((calc) => {
                const active = calc.calculator_id === selectedId;
                return (
                  <Button
                    key={calc.calculator_id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    size="sm"
                    variant={active ? "default" : "outline"}
                    onClick={() => handleSelectCalc(calc)}
                  >
                    {calc.name}
                  </Button>
                );
              })}
            </div>
          ) : null}

          {selectedCalc ? (
            <form
              onSubmit={handleRun}
              className="flex flex-col gap-4 rounded-lg border border-border bg-muted/20 p-4"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-base font-semibold text-foreground">
                    {selectedCalc.name}
                  </h3>
                  <Badge variant="outline">{selectedCalc.category}</Badge>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {selectedCalc.description}
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {Object.entries(selectedCalc.input_schema.properties ?? {}).map(
                  ([key, prop]) => {
                    const ftype = resolveFieldType(prop);
                    const isRequired = selectedCalc.required_fields.includes(key);
                    const fieldId = `calc-${selectedCalc.calculator_id}-${key}`;
                    const labelText = prop.description ?? prop.title ?? key;

                    if (ftype === "boolean") {
                      return (
                        <div key={key} className="flex items-center gap-2 pt-2">
                          <input
                            id={fieldId}
                            type="checkbox"
                            checked={Boolean(formValues[key])}
                            onChange={(e) =>
                              setFormValues((prev) => ({
                                ...prev,
                                [key]: e.target.checked,
                              }))
                            }
                            className="size-4 rounded border-border accent-primary"
                          />
                          <Label htmlFor={fieldId}>{labelText}</Label>
                        </div>
                      );
                    }

                    if (ftype === "enum") {
                      return (
                        <div key={key} className="flex flex-col gap-1">
                          <Label htmlFor={fieldId}>{labelText}</Label>
                          <select
                            id={fieldId}
                            value={String(formValues[key] ?? "")}
                            onChange={(e) =>
                              setFormValues((prev) => ({
                                ...prev,
                                [key]: e.target.value,
                              }))
                            }
                            className="h-9 w-full rounded-md border border-border bg-background px-3 py-1 text-sm text-foreground"
                          >
                            {(prop.enum ?? []).map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        </div>
                      );
                    }

                    return (
                      <div key={key} className="flex flex-col gap-1">
                        <Label htmlFor={fieldId}>{labelText}</Label>
                        <Input
                          id={fieldId}
                          type={ftype === "number" ? "number" : "text"}
                          step={prop.type === "integer" ? "1" : "any"}
                          required={isRequired}
                          value={String(formValues[key] ?? "")}
                          onChange={(e) =>
                            setFormValues((prev) => ({
                              ...prev,
                              [key]: e.target.value,
                            }))
                          }
                        />
                      </div>
                    );
                  }
                )}
              </div>

              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-muted-foreground">
                  Ref: {selectedCalc.published_reference}
                </span>
                <Button type="submit" disabled={running}>
                  {running ? "Calculating..." : `Calculate ${selectedCalc.calculator_id.toUpperCase()}`}
                </Button>
              </div>
            </form>
          ) : null}

          {error ? (
            <Alert variant="destructive">
              <AlertTitle>Calculator Error</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

          {output ? (
            <Card className="border-emerald-300 bg-emerald-50/50">
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <CardTitle className="text-base">
                    Result: {output.result_value} {output.unit}
                  </CardTitle>
                  <Badge variant="warning">
                    <Clock aria-hidden="true" />
                    <span>Pending Clinician Sign-off</span>
                  </Badge>
                </div>
                <CardDescription className="text-foreground">
                  {output.interpretation}
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-2 text-xs">
                <div className="rounded border border-border bg-background p-2.5 font-mono text-foreground">
                  {output.formula_working}
                </div>
                <p className="text-muted-foreground">
                  <strong>Reference:</strong> {output.published_reference}
                </p>
                <p className="text-muted-foreground">{output.disclaimer}</p>
              </CardContent>
            </Card>
          ) : null}
        </CardContent>
      </Card>
    </section>
  );
}
