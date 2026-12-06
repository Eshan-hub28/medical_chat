# DocPedia — Current Environment, Decisions & Live State

## 1. AWS Multi-Account Setup (Org: o-14pllxp0no, Mumbai ap-south-1 primary)
- Management (`Sumedhaa`): 027018014036 (Billing, Org, CloudTrail `docpedia-org-trail`, IAM Identity Center SSO)
- `chat-dev`: 718205845785 (Bootstrapped for CDK at `aws://718205845785/ap-south-1`)
- `chat-stag`: 353744711900
- `chat-prod`: 937420919565
- Budget Guardrail: `$25/month` cap (`docpedia-org-monthly`). NEVER deploy hourly idle AWS DBs (OpenSearch, Aurora >0 ACU, Neptune, ElastiCache, always-on Fargate, NAT Gateways) to `chat-dev` unless explicitly requested. Use local Docker Compose (`pgvector/pgvector:pg16`) during Phase 1 dev and `$0-when-idle` AWS services (S3, CloudFront, Cognito, DynamoDB On-Demand, Lambda, HTTP API Gateway, Bedrock) for `chat-dev`.

## 2. Verified Live Bedrock Models (`chat-dev`, `ap-south-1`)
- Small/Fast & Current MVP LLM (India Cross-Region): `in.anthropic.claude-haiku-4-5-20251001-v1:0`
- Embeddings: `amazon.titan-embed-text-v2:0` (512-dim tested)
- Future Larger Answer Model: `in.anthropic.claude-sonnet-5` (pending AWS Sales unlock; keep model IDs configurable via env vars).

## 3. Product Decisions & December 5 Execution Plan Updates
- Web-only build (`apps/web`, Next.js TypeScript + Tailwind + shadcn/ui). Do NOT scaffold `apps/mobile`.
- **Phase 1 Vector & Search Strategy (Execution Plan Section 6.2):** Use PostgreSQL `pgvector` + `tsvector` hybrid search FIRST (locally via Docker Compose `pgvector/pgvector:pg16`, targeting Aurora PostgreSQL later). Defer OpenSearch until corpus/query volume requires it.
- **Regulatory Scope (CDSCO July 21, 2026 & DPDP Act May 13, 2027):**
  - MVP focuses on cited clinical information & guidelines, deterministic calculators (FR-36), US/Indian label dosing with working shown, and rule-based safety alerts.
  - Keep differential diagnosis / treatment recommendation (FR-7..FR-10) behind a feature flag until regulatory counsel advises.
  - Keep diagnostic imaging / ECG interpretation (FR-26..FR-27) OFF until regulatory clearance.
  - Complete DPDP compliance processes (notice, consent, retention, erasure, breach runbook) before pilot after May 13, 2027.
- **Commercial License Gate (Execution Plan Sections 2 & 7 D0/D1):** Ingestion connectors MUST verify `commercial_use` and `license_status` (`allowed` vs `hold`) in `data/manifest.json`. Do NOT ingest `DDInter`, non-commercial `PMC CC BY-NC`, or unapproved `WHO IRIS` / `ICMR` items in commercial mode.
- MVP Languages: English + Hindi (expand to Tamil, Telugu, Malayalam, Kannada per FR-48 in Phase 2/3).
- Priority Specialties for Golden Eval Sets: General/Internal Medicine, Pediatrics, Diabetology/Cardiology (while allowing broad medical queries from indexed free/commercial-safe sources).
- Starter Knowledge (`data/manifest.json`): `openFDA` (`allowed`, verify terms), `DailyMed` (`allowed`, verify ODbL), `PMC Open Access` (commercial-only `CC0`, `CC BY`, `CC BY-SA`, `CC BY-ND`), `ICMR PDFs` (`hold`), `WHO IRIS PDFs` (`hold`).

## 4. Lessons from Pre-Build Prototype (`evals/throwaway_prototype.py`) That MUST Be Fixed
1. Strip Table of Contents / front-matter pages and chunk by heading/section + structured dosing table rows.
2. Retrieve top 20-25 hybrid candidates with source-slot diversity (do not let national guidelines crowd out drug contraindications) + rerank to 5-8 passages (evidence-tier reorder only, never drop citations).
3. Enforce `year` & `review_by_date` freshness flags (e.g., flag 2018 ICMR diabetes guideline for update verification) and deterministic Python tools (`services/tools`) for all math/dosing (FR-36).
