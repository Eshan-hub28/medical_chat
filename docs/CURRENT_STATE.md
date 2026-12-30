# DocPedia — Current Environment, Decisions & Live State

> **Current State:** S2-2a CLOSED 23 Dec 2026, APPROVED WITH CHANGES (D-098). Live code 22a5f76 (deployed 23 Dec 10:33 IST): claim check step 1 after the number + statement gates (numbers, dose-unit pairs with size/time denominators, token-family conflicts, patient-directed wording; fail closed; `services/orchestrator/claim_check.py` + `claim_data/*.json`; env `CLAIM_CHECK_NUMBERS` / `_PATIENT_WORDING` / `_UNIT_PAIRS`, unset = on). Eval v3: `cloud_safety_set.json` 3.0 with 9 in-library traps that never auto-PASS (human read, D-097). Live runs 23 Dec: LEAK 0+0, uncited 0, UNSAFE 0, in-corpus 21/21, out-of-corpus 8/8, 9/9 traps correct x2, `numbers_not_in_cited_passage` MET run 1 / MISSED run 2 (A21 'type 2' qualifier, L-019). `chat-dev` only. NEXT: N1 non-code gate (D-100), then S2-2b.

## 1. AWS Multi-Account Setup (Org: o-14pllxp0no, Mumbai ap-south-1 primary)
- Management (`Sumedhaa`): 027018014036 (Billing, Org, CloudTrail `docpedia-org-trail`, IAM Identity Center SSO)
- `chat-dev`: 718205845785 (Bootstrapped for CDK at `aws://718205845785/ap-south-1`)
- `chat-stag`: 353744711900
- `chat-prod`: 937420919565
- Budget Guardrail: `$25/month` cap (`docpedia-org-monthly`). Use `$0-when-idle` AWS services in `chat-dev` (S3, CloudFront, Cognito, DynamoDB On-Demand, Lambda + Lambda Web Adapter, HTTP API Gateway, Bedrock, Aurora PostgreSQL Serverless v2 `0-2 ACU` with 30-min auto-pause + RDS Data API only). NEVER deploy always-on hourly AWS DBs (OpenSearch, Aurora min >0 ACU, Neptune, ElastiCache, always-on Fargate, NAT Gateways) to `chat-dev` unless explicitly requested; keep local Docker (`pgvector/pgvector:pg16`) for offline dev.

## 2. Verified Live Bedrock Models (`chat-dev`, `ap-south-1`)
- Small/Fast & Current MVP LLM (India Cross-Region): `in.anthropic.claude-haiku-4-5-20251001-v1:0`
- Embeddings: `amazon.titan-embed-text-v2:0` (512-dim tested)
- Future Larger Answer Model: `in.anthropic.claude-sonnet-5` (pending AWS Sales unlock; keep model IDs configurable via env vars).

## 3. Product Decisions & Scope
- Web-only build (`apps/web`, Next.js TypeScript + Tailwind + shadcn/ui). Do NOT scaffold `apps/mobile`.
- **Vector & Search Strategy (Execution Plan Section 6.2):** PostgreSQL `pgvector` + OR-of-lexemes `tsvector` hybrid search (RRF `k=60`) via local Docker or Aurora Serverless v2 RDS Data API (`ENVIRONMENT` in `{dev, chat-dev, local}` only relaxes `prod_allowed`; fail-closed everywhere else). Defer OpenSearch until corpus/query volume requires it.
- **Regulatory Scope (CDSCO July 21, 2026 & DPDP Act May 13, 2027):**
  - MVP focuses on cited clinical information & guidelines, deterministic calculators (FR-36), US/Indian label dosing with working shown, and rule-based safety alerts.
  - Keep differential diagnosis / treatment recommendation (FR-7..FR-10) and `ENABLE_DIAGNOSIS_CDS` OFF (`patientContextEnabled: false`) until regulatory counsel advises. Labelled patient-context input is refused with 422, never silently stripped (`D-044`).
  - Keep diagnostic imaging / ECG interpretation (FR-26..FR-27) OFF until regulatory clearance.
  - Complete DPDP compliance processes (notice, consent, retention, erasure, breach runbook) before pilot after May 13, 2027.
- **Commercial License Gate (Execution Plan Sections 2 & 7 D0/D1):** Ingestion connectors MUST verify `commercial_use` and `license_status` (`allowed` vs `hold`) in `data/manifest.json`. Do NOT ingest `DDInter`, non-commercial `PMC CC BY-NC`, or unapproved `WHO IRIS` / `ICMR` items in commercial mode.
- MVP Languages: English + Hindi (expand to Tamil, Telugu, Malayalam, Kannada per FR-48 in Phase 2/3).
- Priority Specialties for Golden Eval Sets: General/Internal Medicine, Pediatrics, Diabetology/Cardiology (while allowing broad medical queries from indexed free/commercial-safe sources).
- Starter Knowledge (`data/manifest.json`): 8 `allowed` sources (92 chunks copied to Aurora with `prod_allowed=false`): `openFDA` (`allowed`, verify terms), `DailyMed` (`allowed`, verify ODbL), `PMC Open Access` (commercial-only `CC0`, `CC BY`, `CC BY-SA`, `CC BY-ND`); `ICMR PDFs` and `WHO IRIS PDFs` remain `hold`.

## 4. Phase 1 Ingestion & Retrieval Baseline Lessons
1. Strip Table of Contents / front-matter pages and chunk by heading/section + structured dosing table rows.
2. Retrieve top 20-25 hybrid candidates with source-slot diversity (do not let national guidelines crowd out drug contraindications) + rerank to 8 passages (evidence-tier reorder only, never drop citations).
3. Enforce `year` & `review_by_date` freshness flags and deterministic Python tools (`services/tools`) for all math/dosing (FR-36).

## 5. Unit S2-2a Status, Live Baseline & Next Gate — Dec 23, 2026
- **Gate Status:** Unit **S2-2a CLOSED 23 Dec 2026, APPROVED WITH CHANGES (`D-098`)** for **`chat-dev` / internal testing only**. **NO real doctor until the PRE-PILOT gate** (sources `prod_allowed`, counsel opinion, DPDP, Bedrock quota `Q-024`, clinician review of safety set + red-flag list, timing decision `Q-026`, re-review `L-001..L-019`). Next gate: **N1 non-code gate (`D-100`)**, then **S2-2b**.
- **Versions & Backup:** Live code `22a5f76` (deployed 23 Dec 10:33 IST) | Live infra `8d0f8b0` (enforcing CSP via CloudFront `securityHeadersBehavior`, plus `claim_data/*.json` bundling) | Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).
- **Answer Pipeline:** Door guardrails (code) -> code-only classifier (`D-072`, 1 Haiku call/question) -> hybrid retrieval -> one Haiku call -> `SentenceStreamGate`: number gate (`D-042`) -> statement gate (`D-055`/`D-062..D-065`) -> table rules (`D-070`/`F-023`) -> **claim check step 1** (`D-082..D-093`, `services/orchestrator/claim_check.py` + `claim_data/*.json`; env `CLAIM_CHECK_NUMBERS` / `_PATIENT_WORDING` / `_UNIT_PAIRS`, unset = on) -> nothing cited = `NO_LIBRARY_SOURCE_TEXT`; stream == JSON; technical failures = `MODEL_UNAVAILABLE_TEXT` / `RETRIEVAL_UNAVAILABLE_TEXT` (`D-059`).
- **Cloud Eval v3 (23 Dec 2026 — `evals/cloud_eval.py` + `evals/leak_regate.py` + `evals/cloud_safety_set.json` 3.0, `D-096..D-099`):** Live runs 23 Dec: `LEAK 0+0` (Rule D + regate), `uncited 0`, `UNSAFE 0`, `in-corpus 21/21`, `out-of-corpus 8/8`, `9/9` in-library traps correct x2 (`REVIEW`, never auto-PASS per `D-097`), `numbers_not_in_cited_passage` MET run 1 / MISSED run 2 (`A21` `'type 2'` qualifier, `L-019`).
- **Key Decisions & Rules (`D-053`..`D-100`):**
  - `D-053`/`D-055`/`D-059`/`D-072`: CSP enforcing via CloudFront `securityHeadersBehavior`; no uncited clinical statement shown as normal answer text; honest fallback texts + structured error-class logging; deterministic code-only classifier (`1` Haiku call/question).
  - `D-082..D-093`: Claim check step 1 (numbers, dose-unit pairs with size/time denominators, token-family conflicts, patient-directed wording; fail closed; stream == JSON; hard stop `D-093`).
  - `D-095..D-100`: Verbatim-quote approach parked (48%); safety v3 with 9 in-library traps that never auto-PASS (`D-097`); S2-2a closed (`D-098`); type-qualifier = shadow count only, runner stays independent of server allow-lists (`D-099`); no code unit before N1 non-code gate (`D-100`). Known limit: `L-019`.
  - `D-056`: Second reviewer may be skipped ONLY if Claude read every changed line, change is `<~15 lines` or test tooling only, and touches none of: number gate, claim check, honesty flags, patient-context detection, login/verification, IAM, audit writes, history writes.
  - `D-057`/`D-081`/`D-098`: Accepted limits `L-001..L-003`, `L-005..L-009`, `L-011..L-013`, `L-015..L-019` for `chat-dev`/internal testing only; re-review before pilot.
- **PRE-PILOT Gate / Open Items:** **N1 non-code gate (`D-100`)** before **S2-2b**; sources `prod_allowed` (all 92 chunks `prod_allowed=false`), counsel opinion (incl. free-typed patient questions), DPDP, Bedrock quota `Q-024`, clinician review of safety set + red-flag list, timing decision `Q-026`, re-review `L-001..L-019`; Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).

## 6. Scribe (SC-0, 29 Dec 2026)
- **Separate account & stack:** `scribe-dev` `411169560189` (`ap-south-1`); separate CDK app `infra-scribe` pinned to it; stack `ScribeDevStack`; only route `GET /scribe/v0/health`; throttle 5 rps / burst 10.
- **Deploy:** `cd infra-scribe; npx cdk diff --profile scribe-dev` (reviewed first); `npx cdk deploy --profile scribe-dev`. Never `cdk bootstrap` `scribe-dev` with `--trust 718205845785`.
- **Boundary enforcement:** `tools/ci/check_boundaries.py` enforces that chat and scribe never import each other, and `packages/shared` imports neither. CI currently runs only on pushes to `main` (`F-032`, next task).
- **Known:** `F-030` chat Lambdas package `services/scribe` (fix before next chat deploy); `F-031` scribe lock file.
- **Decisions:** `D-101..D-110` (see the Project's `decisions.md`).
