# DocPedia - Reviewer Brief (copy of the planning notes, for AI tools working in this repo)

Last updated: 2026-12-15 10:30 IST (after Task 2-0.7b-1, before 2-0.7b-2). Source of truth is the planning chat; this file is a summary. If it disagrees with the code, report the difference - do not "fix" either silently.

## What DocPedia is
Doctor-only clinical REFERENCE and prescribing-safety assistant for verified doctors in India. AWS ap-south-1 (Mumbai), India-only AI inference (Bedrock India profile). Information/reference tool, NOT a diagnosis or decision-support tool (wording on screens and in the server disclaimer says "clinical reference tool").

## Non-negotiable rules
1. Never handle secrets, AWS keys or real patient data. No secrets in code, templates or logs. Exemption (D-046): the LOCAL Docker Postgres password may come from POSTGRES_PASSWORD / .env (dev-only, never an AWS secret).
2. Medical maths, doses and interaction severity come from tested code or cited sources - NEVER from the AI model's memory.
3. Every clinical claim needs a citation to a source chunk (no source = no claim). The citation list shown to the doctor contains ONLY passages the answer cited (D-050).
4. Diagnosis / case-specific features stay OFF (ENABLE_DIAGNOSIS_CDS; only the exact string "true" turns it on) until a lawyer's written opinion. Patient details are refused, never silently stripped (D-044).
5. Nothing enters the production index without a commercial-use licence tag (prod_allowed). All 92 chunks are prod_allowed=false today.
6. IAM least privilege, no wildcard actions or resources in our policies. Jest tests pin every IAM statement. An aspect in infra-stack.ts fails synth on "*".
7. Do not deploy or change AWS. The human deploys after a reviewed `cdk diff`. Code deploys and infra deploys are separate (D-045).
8. The human uses Windows PowerShell: give PowerShell or Python commands with the folder named. `cdk diff` takes no `--all`; `cdk deploy --all` is valid.
9. DynamoDB: every expression uses #name placeholders or Key()/Attr(); every store has moto tests (D-040).

## Architecture now (live in chat-dev, account 718205845785; live code = commit 2c0c9c8, Dec 15)
- DocPediaDevStack: CloudFront + private S3 site (runtime /config.json, patientContextEnabled false; SpaRewriteFunction on the default behaviour only; no distribution-wide error pages; no response headers policy yet), Cognito user pool (email, TOTP MFA required, 15-min ID tokens, client ID 5u8pnqc4ffiiub9eod6i41hg61 MUST NEVER CHANGE - D-031), HTTP API + JWT authorizer, ApiHandlerFunction (Python 3.12, FastAPI via Mangum; /me, /admin, /clinical incl. calculators and JSON chat fallback, /history), DynamoDB doctor-profiles, auth-audit, chat-history.
- Streaming chat: CloudFront /api/chat/* -> ChatStreamFunction (Lambda Web Adapter layer v30, Function URL AWS_IAM + RESPONSE_STREAM) through Origin Access Control. Origin request policy forwards ONLY Content-Type, Accept, X-DocPedia-Id-Token - never list x-amz-* headers. Own role ChatStreamRole. No reserved concurrency (account limit 10).
- DocPediaDataStack: Aurora PostgreSQL Serverless v2 16.13 + pgvector 0.8.1, Data API only, isolated VPC, auto-pause 30 min. Managed policy DocPediaDataApiAccess. The VPC's restrictDefaultSecurityGroup custom-resource Lambda uses AWSLambdaBasicExecutionRole (accepted exception D-021).
- Retrieval: pgvector cosine + OR-of-lexemes full text, RRF k=60; licence gate in SQL, off only when ENVIRONMENT in {dev, chat-dev, local}.
- Models: answers/routing in.anthropic.claude-haiku-4-5-20251001-v1:0; embeddings amazon.titan-embed-text-v2:0 (512 dims).

## Access control
- FastAPI verifies the Cognito ID token itself (RS256 + JWKS, iss, aud, exp, token_use == "id"). No bypass. API Lambda reads Authorization: Bearer; stream app reads ONLY X-DocPedia-Id-Token.
- /clinical/*, POST /api/chat/stream, GET /history*: group VerifiedDoctor AND DoctorProfiles VERIFIED (ConsistentRead). DELETE /history*: any signed-in owner (DPDP erasure). /admin/*: PlatformAdmin.
- Browser: tokens in sessionStorage (per tab). Sign-out only on NotAuthorizedException, a 401 after a successful refresh, or no refresh token; network/5xx keep the session and show Try again (D-048). The server is the safety boundary for verification.

## Safety gates (code, not model)
- Fail-closed numeric gate (D-041/D-042, honesty_flags.py): any line/sentence with a number (digits, number words, Unicode numerics, after normalisation) not covered by a valid [chunk_id] BEFORE it is replaced by "[Removed: numeric statement without a cited source]" (flag code uncited_dose_removed; UI badge "Uncited numbers removed" only for the two exact removal sentences). Same code on stream and JSON paths.
- Patient context (D-044/D-046): any labelled patient-context marker in the query or a user history turn -> 422 patient_context_in_query (friendly UI text, no retry), audited CLINICAL_REQUEST_REFUSED; word boundaries (inpatient/outpatient/PTH allowed). Empty user turn -> 422 invalid_history. Non-empty patient_context field -> 422 patient_context_disabled.
- 422 bodies never echo input.

## Audit and history
- Audit rows: codes and IDs only (no names, emails, registration numbers, question text). Conditional PutItem (new rows only). Events: CLINICAL_QUERY, CLINICAL_REQUEST_REFUSED, CLINICAL_STREAM_ABORTED, VERIFICATION_*, HISTORY_DELETED.
- Meaning (D-050, verified in AWS docs): Lambda response streaming keeps running when the browser disconnects. CLINICAL_QUERY = "the server finished, gated and recorded a complete answer" (not "the doctor saw it"); CLINICAL_STREAM_ABORTED = "the server did not finish" (model_error / timeout; client_disconnect only outside AWS).
- Chat history (D-038/D-039): one item per turn; gated answer text only; citation METADATA only (cited passages only since D-050; old rows filtered by the browser); no patient context; 90-day TTL.

## Next task: 2-0.7b-2 (infra only, D-045)
I7 Cognito client disableOAuth: true (in place, client ID unchanged). I6 explicit Deny of UpdateItem/DeleteItem/BatchWriteItem on the audit table ARN in both roles; NO resource policy with Principal "*". I5 deletion protection + PITR + RETAIN on doctor-profiles and auth-audit. I4 response headers policy (HSTS 2y includeSubDomains no preload, nosniff, X-Frame-Options DENY, Referrer-Policy strict-origin-when-cross-origin; CSP as Report-Only first; Compress false on /api/chat/*). I2 30-day log retention incl. the VPC custom-resource Lambda via LoggingConfig. I3 SAM build image pinned by linux/amd64 digest + exact == lock files + longer pip timeout/retries.

## Open problems a reviewer should watch for
- Gap 52 (before pilot): if /me fails on page load the doctor sees the shell with no message and no Retry; several login tests weak (F-017, L-012).
- Gap 56 / 9 / 14: retrieval returns off-topic passages; metformin document is a combination label; honesty flags noisy (2-0.8).
- Known limit (Task 2B): a valid citation is not checked against the passage text.
- Accepted limits L-008, L-011, L-012 (see planning notes).
- CDK unit tests and synth cannot catch AWS service-side validation; check service constraints for new resource types (D-037, D-040, gap 33).
- scripts/dev/admin_verify.py must not accept --password or --totp-secret.

## How the review loop works
Antigravity builds. The planning chat writes the task prompt and decides. The Claude extension in the editor is a SECOND REVIEWER (see CLAUDE.md): read-only, answers the planning chat's questions with file paths and line numbers, ends with a verdict table. It does not change code; fixes go back to Antigravity. Any change a builder makes beyond the prompt gets a targeted re-check (D-048). After each accepted part the human commits locally (named paths, never .env*).
