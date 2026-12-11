"use client";

import { useState } from "react";
import { Stethoscope, X } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useClinicalStore } from "@/lib/clinical-store";

export function PatientContextBar() {
  const [open, setOpen] = useState(false);
  const patientContext = useClinicalStore((s) => s.patientContext);
  const updatePatientContext = useClinicalStore((s) => s.updatePatientContext);
  const resetPatientContext = useClinicalStore((s) => s.resetPatientContext);

  const summaryParts: string[] = [];
  if (patientContext.age.trim()) summaryParts.push(`${patientContext.age.trim()}y`);
  if (patientContext.sex) summaryParts.push(patientContext.sex);
  if (patientContext.weight_kg.trim()) summaryParts.push(`${patientContext.weight_kg.trim()} kg`);
  if (patientContext.pregnancy === "pregnant") {
    summaryParts.push("Pregnant");
  } else if (patientContext.pregnancy === "breastfeeding") {
    summaryParts.push("Breastfeeding");
  } else if (patientContext.pregnancy === "not_pregnant") {
    summaryParts.push("Not pregnant");
  }
  if (patientContext.egfr.trim()) summaryParts.push(`eGFR ${patientContext.egfr.trim()}`);
  if (patientContext.allergies.trim()) summaryParts.push(`Allergy: ${patientContext.allergies.trim()}`);
  if (patientContext.current_meds.trim()) {
    summaryParts.push(`Meds: ${patientContext.current_meds.trim()}`);
  }

  const hasContext = summaryParts.length > 0;

  return (
    <div className="relative">
      <Button
        type="button"
        variant={hasContext ? "default" : "outline"}
        size="sm"
        aria-expanded={open}
        aria-controls="patient-context-popover"
        onClick={() => setOpen((prev) => !prev)}
      >
        <Stethoscope className="size-3.5" aria-hidden="true" />
        <span>
          {hasContext
            ? `Patient Context: ${summaryParts.slice(0, 3).join(" · ")}${summaryParts.length > 3 ? " +" : ""}`
            : "Patient Context"}
        </span>
        {hasContext ? (
          <Badge variant="secondary" className="ml-1">
            {summaryParts.length}
          </Badge>
        ) : null}
      </Button>

      {open ? (
        <div
          id="patient-context-popover"
          role="dialog"
          aria-label="Patient context clinical parameters"
          className="absolute right-0 z-40 mt-2 w-80 rounded-lg border border-border bg-card p-4 text-card-foreground shadow-lg sm:w-96"
        >
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-foreground">
                Clinical Patient Context (Session-Only)
              </h2>
              <p className="text-xs text-muted-foreground">
                Reused for dosing &amp; safety checks in your browser; never written to audit logs.
              </p>
            </div>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-label="Close patient context editor"
              onClick={() => setOpen(false)}
            >
              <X className="size-4" aria-hidden="true" />
            </Button>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-age">Age (years)</Label>
              <Input
                id="ctx-age"
                type="number"
                min={0}
                max={120}
                placeholder="e.g. 58"
                value={patientContext.age}
                onChange={(e) => updatePatientContext({ age: e.target.value })}
              />
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-sex">Sex</Label>
              <select
                id="ctx-sex"
                value={patientContext.sex}
                onChange={(e) =>
                  updatePatientContext({
                    sex: e.target.value as "" | "female" | "male" | "other",
                  })
                }
                className="h-9 w-full rounded-md border border-border bg-background px-2.5 py-1 text-sm text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
              >
                <option value="">Unspecified</option>
                <option value="female">Female</option>
                <option value="male">Male</option>
                <option value="other">Other</option>
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-weight">Weight (kg)</Label>
              <Input
                id="ctx-weight"
                type="number"
                step="0.1"
                min={0.5}
                max={400}
                placeholder="e.g. 68"
                value={patientContext.weight_kg}
                onChange={(e) => updatePatientContext({ weight_kg: e.target.value })}
              />
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-egfr">eGFR (mL/min/1.73m²)</Label>
              <Input
                id="ctx-egfr"
                type="number"
                step="1"
                min={0}
                max={200}
                placeholder="e.g. 45"
                value={patientContext.egfr}
                onChange={(e) => updatePatientContext({ egfr: e.target.value })}
              />
            </div>
          </div>

          <div className="mt-3 flex flex-col gap-1">
            <Label htmlFor="ctx-pregnancy">Pregnancy status</Label>
            <select
              id="ctx-pregnancy"
              value={patientContext.pregnancy}
              onChange={(e) =>
                updatePatientContext({
                  pregnancy: e.target.value as
                    | ""
                    | "not_pregnant"
                    | "pregnant"
                    | "breastfeeding",
                })
              }
              className="h-9 w-full rounded-md border border-border bg-background px-2.5 py-1 text-sm text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              <option value="">Not stated</option>
              <option value="not_pregnant">Not pregnant</option>
              <option value="pregnant">Pregnant</option>
              <option value="breastfeeding">Breastfeeding</option>
            </select>
          </div>

          <div className="mt-3 flex flex-col gap-2">
            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-allergies">Drug Allergies</Label>
              <Input
                id="ctx-allergies"
                type="text"
                placeholder="e.g. Penicillin, Sulfa"
                value={patientContext.allergies}
                onChange={(e) => updatePatientContext({ allergies: e.target.value })}
              />
            </div>
            <div className="flex flex-col gap-1">
              <Label htmlFor="ctx-meds">Current Medications</Label>
              <Input
                id="ctx-meds"
                type="text"
                placeholder="e.g. Metformin 500mg, Lisinopril 10mg"
                value={patientContext.current_meds}
                onChange={(e) => updatePatientContext({ current_meds: e.target.value })}
              />
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => resetPatientContext()}
            >
              Clear Context
            </Button>
            <Button type="button" size="sm" onClick={() => setOpen(false)}>
              Done
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
