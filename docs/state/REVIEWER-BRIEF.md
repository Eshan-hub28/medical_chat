# DocPedia - Reviewer Brief (copy of the planning notes, for AI tools working in this repo)

Last updated: 2026-12-09. Source of truth is the planning chat; this file is a summary. If it disagrees with the code, report the difference - do not "fix" either silently.

## What DocPedia is
Doctor-only clinical REFERENCE and prescribing-safety assistant for verified doctors in India. AWS ap-south-1 (Mumbai), India-only AI inference (Bedrock India profile). Information/reference tool, NOT a diagnosis tool.

## Non-negotiable rules
1. Never handle secrets, AWS keys or real patient data. No secrets in code, templates or logs.
2. Medical maths, doses and interaction severity come from tested code or cited sources - NEVER from the AI model's memory.
3. Every clinical claim needs a citation to a source chunk (SR-2: no source = no claim).
4. Diagnosis features stay OFF (ENABLE_DIAGNOSIS_CDS=false) until a lawyer's written opinion.
5. Nothing enters the production index without a commercial-use licence tag (prod_allowed).
6. IAM least privilege, no wildcard resources. Jest tests pin every IAM statement.
7. Do not deploy or change AWS. The human deploys after a reviewed `cdk diff`.
8. The human uses Windows PowerShell: give PowerShell or Python commands with the folder named.

## Architecture now (live in chat-dev, account 718205845785)
- DocPediaDevStack: CloudFront + private S3 site (runtime /config.json), Cognito user pool (email, TOTP MFA required, 15-min ID tokens), HTTP API + JWT authorizer, ApiHandlerFunction (Python 3.12, FastAPI via Mangum, 512 MB, 30 s), DynamoDB doctor-profiles + auth-audit.
- DocPediaDataStack: Aurora PostgreSQL Serverless v2 16.13 + pgvector 0.8.1, Data API only (no network path), auto-pause to 0 ACU after 30 min (first query after pause ~15-20 s -> API returns 503 knowledge_base_waking + Retry-After 20). Managed policy DocPediaDataApiAccess.
- Retrieval: services/orchestrator/retrieval (one shared SQL: pgvector cosine + OR-of-lexemes full text, Reciprocal Rank Fusion k=60; licence gate in SQL, off only when ENVIRONMENT in {dev, chat-dev, local}).
- Models: answers/routing in.anthropic.claude-haiku-4-5-20251001-v1:0; embeddings amazon.titan-embed-text-v2:0 (512 dims).

## Access control (Task 2-0.4, done and live-tested)
- FastAPI verifies the Cognito ID token itself (RS256 + JWKS, iss, aud = app client, exp, token_use == "id"). No auth bypass of any kind.
- /clinical/* (router-level dependency require_verified_doctor): Cognito group VerifiedDoctor AND DoctorProfiles verification_status == VERIFIED (ConsistentRead). 403 {"error":"not_verified","status":...} / {"error":"group_missing"}; DynamoDB error -> 503 profile_unavailable. The DB check makes a revoke immediate.
- /admin/* (router-level require_platform_admin): group PlatformAdmin. ClinicalReviewer cannot approve doctors.
- Decisions VERIFIED | REJECTED | REVOKE with conditional writes; revoke removes the group and globally signs the user out.
- Audit items: codes and IDs only (no names, emails, registration numbers, free text, question text).

## Key decisions (short)
- D-007 chat streaming via Lambda Function URL (response streaming, Lambda Web Adapter) behind CloudFront /api/chat.
- D-008 chat history server-side (DynamoDB, 90-day TTL), not browser localStorage.
- D-013 evidence tier is only a tie-breaker in ranking.
- D-022 schema changes only through numbered migrations in db/migrations.
- D-024 retrieval design above. D-027 access design above. D-028 frontend reads the API URL from /config.json at runtime.

## Open problems that a reviewer should watch for
- HIGH SAFETY: a live answer stated a metformin dose WITHOUT a citation (model memory). Uncited numeric dose/strength text must never reach the doctor. Do not make this worse; flag any path that shows model text without the grounding/honesty checks.
- Retrieval relevance is weak (other drugs' chunks cited).
- Honesty flags fire with empty text; "cited chunk ids" lists retrieved, not used, chunks.
- Source cards say "Licence: Verified Corpus" although all chunks are prod_allowed=false.
- Frontend: 503 waking shown as an error; stale "Verified" after revoke; no sign-in form after global sign-out (stale tokens in storage).
- scripts/dev/admin_verify.py must not accept --password or --totp-secret.

## How the review loop works
Antigravity builds. The planning chat writes the task prompt and decides. The Claude extension in the editor is a SECOND REVIEWER: when asked, it reads the code and answers the planning chat's questions with file paths and line numbers. It does not change code unless the human asks it to.
