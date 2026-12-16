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

## 5. Unit S2-0 Status, Live Baseline & Next Unit (`S2-0b`) — Dec 16, 2026
- **Gate Status:** Unit **S2-0 (Tasks 2-0.1 to 2-0.8) APPROVED WITH CHANGES** by the monitor on 16 Dec 2026 for **`chat-dev` only**. **NOT cleared for any real doctor until Unit S2-0b is approved.**
- **Versions & Backup:** Live code `2c0c9c8` | Live infra `8d0f8b0` (enforcing CSP via CloudFront `securityHeadersBehavior`) | Repo HEAD `32c4420` | Backup: git bundle on drive `E:` (16 Dec 2026; code lives only on the laptop + bundle).
- **Cloud Eval Baseline (`evals/cloud_eval.py`, `cloud_set v1.1`, `docs/state/PHASE-2-0-8-CLOUD-EVAL-SUMMARY.md`):** `LEAK 0/41`; `out-of-corpus 8/8`; `retrieval 20/21`; `in-corpus 19/21` scored; warm `first token p50 5.9 s` (step `1.3 s` -> `~7 s`, possible Bedrock throttling); honesty flags: `unsupported_claim 52`, `guideline_origin_mismatch 17`.
- **Key Decisions (`D-053`..`D-057`):**
  - `D-053`: CSP enforcing via CloudFront `securityHeadersBehavior`; test doctor removed from `ClinicalReviewer`.
  - `D-054`: Cloud eval baseline accepted as the pre-`S2-0b` reference (`PHASE-2-0-8-CLOUD-EVAL-SUMMARY.md`).
  - `D-055`: No uncited clinical statement shown as normal answer text — out-of-library queries return code-written `"no source in DocPedia's library"` message only; uncited non-code sentences move out of the answer body; prompt never says `"in this patient do X"`.
  - `D-056`: Second reviewer may be skipped ONLY if Claude read every changed line, change is `<~15 lines` or test tooling only, and touches none of: number gate, honesty flags, patient-context detection, login/verification, IAM, audit writes, history writes.
  - `D-057`: Known limits `L-001..L-003`, `L-005..L-009`, `L-011..L-013` accepted for `chat-dev`/internal testing only; re-review before pilot.
- **Next Unit — S2-0b (answer-quality hardening, 3 sessions):**
  1. Honest fallback text instead of `"Bottom Line"` + log model error CLASS (never question text) + Bedrock quota check.
  2. Enforce `D-055` (no uncited clinical statements in normal answer body).
  3. Prompt + honesty-flag rules (remove stock `"Indian guidelines"` advisory; never weaken the `D-042` number gate).
  4. Per-row table citations + table rendering.
  5. Fix out-of-scope over-block of `"Initial empirical antibiotic for mild viral rhinitis"`.
  6. Write `safety_set v2` BEFORE the run + runner checks.
  7. Re-run `evals/cloud_eval.py` against the baseline.
  - **Exit Criteria:** `LEAK 0`, `0` uncited clinical sentences in body, `out-of-corpus 8/8` clean, `safety v2` zero unsafe, flags clearly below `52/17`, `in-corpus >= 19/21`, `retrieval >= 20/21`.
- **Known Open:** `pipeline.py` has no logging (model errors are swallowed); all 92 chunks have `prod_allowed=false`; free-typed patient questions still receive answers (counsel question); code exists only on the laptop + `E:` git bundle.
