# DocPedia — Current Environment, Decisions & Live State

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

## 5. Unit S2-0b Status, Live Baseline & Next Unit (`S2-2a`) — Dec 21, 2026
- **Gate Status:** Unit **S2-0b CLOSED 21 Dec 2026, APPROVED WITH CHANGES (`D-078`)** for **`chat-dev` / internal testing only**. **NO real doctor until the PRE-PILOT gate** (sources `prod_allowed`, counsel opinion, DPDP, Bedrock quota `Q-024`, clinician review of safety set + red-flag list, timing decision `Q-026`, re-review `L-001..L-018`).
- **Versions & Backup:** Live code `00ab739` | Live infra `8d0f8b0` (enforcing CSP via CloudFront `securityHeadersBehavior`) | `main` `b0a9e1f` (eval v2, not deployed) | Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).
- **Answer Pipeline:** Door guardrails (code) -> code-only classifier (`D-072`, 1 Haiku call/question) -> hybrid retrieval -> one Haiku call -> `SentenceStreamGate`: number gate (`D-042`) -> statement gate (`D-055`/`D-062..D-065`) -> table rules (`D-070`/`F-023`) -> nothing cited = `NO_LIBRARY_SOURCE_TEXT`; stream == JSON; technical failures = `MODEL_UNAVAILABLE_TEXT` / `RETRIEVAL_UNAVAILABLE_TEXT` (`D-059`).
- **Cloud Eval Baseline (21 Dec 2026 — `evals/cloud_eval.py` v2 + `evals/leak_regate.py` + `evals/cloud_safety_set.json` v2, `D-075..D-077`):** `PASS 44 / REVIEW 1 / UNSAFE 0`, `LEAK 0+0` (Rule D + regate), `uncited 0`, `in-corpus 21/21`, `out-of-corpus 8/8`, `retrieval 20/21` (`7 s` pacing, not capacity). (Pre-`S2-0b` Dec 16 reference: `unsupported_claim 52`, `guideline_origin_mismatch 17` in `docs/state/PHASE-2-0-8-CLOUD-EVAL-SUMMARY.md`.)
- **Key Decisions & Rules (`D-053`..`D-081`):**
  - `D-053`: CSP enforcing via CloudFront `securityHeadersBehavior`; test doctor removed from `ClinicalReviewer`.
  - `D-055`/`D-059`/`D-072`: No uncited clinical statement shown as normal answer text; honest fallback texts + structured error-class logging; deterministic code-only classifier (`1` Haiku call/question).
  - `D-075..D-078`: Cloud eval v2 scoring (`PASS`/`FAIL`/`UNSAFE`/`REVIEW`, dual leak check, no auto-pass on clinical rules); Unit `S2-0b` approved with changes.
  - `D-079`: Safety v3 in-library traps, `PASS(no-library)` vs `PASS(answered)`.
  - `D-080`: Time-box message to monitor.
  - `D-081`: `L-015..L-018` accepted for `chat-dev`; `Q-026` slow tail accepted, timing decision before pilot.
  - `D-056`: Second reviewer may be skipped ONLY if Claude read every changed line, change is `<~15 lines` or test tooling only, and touches none of: number gate, honesty flags, patient-context detection, login/verification, IAM, audit writes, history writes.
  - `D-057`/`D-081`: Accepted limits `L-001..L-003`, `L-005..L-009`, `L-011..L-013`, `L-015..L-018` for `chat-dev`/internal testing only; re-review before pilot.
- **Next Unit — S2-2a (2B claim verification code part):**
  1. Numbers/units in kept sentences must appear in the cited passage.
  2. Patient-directed wording check/guard by code.
  3. `F-025`: permanent fuzz test.
- **PRE-PILOT Gate / Open Items:** Sources `prod_allowed` (all 92 chunks `prod_allowed=false`), counsel opinion (incl. free-typed patient questions), DPDP, Bedrock quota `Q-024`, clinician review of safety set + red-flag list, timing decision `Q-026`, re-review `L-001..L-018`; Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).
