# DocPedia - Reviewer Brief (copy of the planning notes, for AI tools working in this repo)

Last updated: 2026-12-16 (after Unit S2-0 approval, before Unit S2-0b). Source of truth is the planning chat; this file is a summary. If it disagrees with the code, report the difference - do not "fix" either silently.
Status: Unit S2-0 (Tasks 2-0.1 to 2-0.8) APPROVED WITH CHANGES by the monitor on 16 Dec 2026. `chat-dev` only; NOT cleared for any real doctor until Unit S2-0b is approved.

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

## Architecture now (live in chat-dev, account 718205845785)
- Deployed & repo state: live code `2c0c9c8`, live infra `8d0f8b0` (enforcing CSP via CloudFront `securityHeadersBehavior`), repo HEAD `32c4420`; backup git bundle on drive `E:` (16 Dec 2026; code only on laptop + bundle).
- DocPediaDevStack: CloudFront + private S3 site (runtime `/config.json`, `patientContextEnabled: false`; `SpaRewriteFunction` on default behaviour only; no distribution-wide error pages; enforcing CSP + HSTS/nosniff/DENY/Referrer-Policy via `WebDefaultResponseHeadersPolicy` — D-053), Cognito user pool (email, TOTP MFA required, 15-min ID tokens, `disableOAuth: true`, client ID `5u8pnqc4ffiiub9eod6i41hg61` MUST NEVER CHANGE — D-031; test doctor removed from `ClinicalReviewer` — D-053), HTTP API + JWT authorizer, `ApiHandlerFunction` (Python 3.12, pinned SAM build image, FastAPI via Mangum), DynamoDB `doctor-profiles` & `auth-audit` (`RETAIN`, PITR, deletion protection, explicit `DENY` on `UpdateItem`/`DeleteItem`/`BatchWriteItem` for audit ARN) and `chat-history` (90-day TTL).
- Streaming chat: CloudFront `/api/chat/*` -> `ChatStreamFunction` (Lambda Web Adapter layer v30, Function URL `AWS_IAM` + `RESPONSE_STREAM`, `Compress: false`) through OAC. Origin request policy forwards ONLY `Content-Type`, `Accept`, `X-DocPedia-Id-Token` — never list `x-amz-*` headers. Own role `ChatStreamRole`. No reserved concurrency (account limit 10).
- DocPediaDataStack: Aurora PostgreSQL Serverless v2 16.13 + pgvector 0.8.1 (92 chunks, 8 sources, all `prod_allowed=false`), Data API only, isolated VPC, auto-pause 30 min. Managed policy `DocPediaDataApiAccess`. The VPC's `restrictDefaultSecurityGroup` custom-resource Lambda uses `AWSLambdaBasicExecutionRole` (accepted exception D-021; 30-day log retention on all log groups).
- Retrieval: pgvector cosine + OR-of-lexemes full text, RRF k=60; licence gate in SQL, off only when ENVIRONMENT in `{dev, chat-dev, local}`.
- Models: answers/routing `in.anthropic.claude-haiku-4-5-20251001-v1:0`; embeddings `amazon.titan-embed-text-v2:0` (512 dims).

## Access control
- FastAPI verifies the Cognito ID token itself (RS256 + JWKS, iss, aud, exp, token_use == "id"). No bypass. API Lambda reads Authorization: Bearer; stream app reads ONLY X-DocPedia-Id-Token.
- /clinical/*, POST /api/chat/stream, GET /history*: group VerifiedDoctor AND DoctorProfiles VERIFIED (ConsistentRead). DELETE /history*: any signed-in owner (DPDP erasure). /admin/*: PlatformAdmin.
- Browser: tokens in sessionStorage (per tab). Sign-out only on NotAuthorizedException, a 401 after a successful refresh, or no refresh token; network/5xx keep the session and show Try again (D-048). The server is the safety boundary for verification.

## Safety gates (code, not model)
- Fail-closed numeric gate (D-041/D-042, honesty_flags.py): any line/sentence with a number (digits, number words, Unicode numerics, after normalisation) not covered by a valid [chunk_id] BEFORE it is replaced by "[Removed: numeric statement without a cited source]" (flag code uncited_dose_removed; UI badge "Uncited numbers removed" only for the two exact removal sentences). Same code on stream and JSON paths.
- Patient context (D-044/D-046): any labelled patient-context marker in the query or a user history turn -> 422 patient_context_in_query (friendly UI text, no retry), audited CLINICAL_REQUEST_REFUSED; word boundaries (inpatient/outpatient/PTH allowed). Empty user turn -> 422 invalid_history. Non-empty patient_context field -> 422 patient_context_disabled.
- 422 bodies never echo input.
- D-055 rule (enforced in Unit S2-0b): no uncited clinical statement shown as normal answer text (out-of-library queries -> code-written `"no source in DocPedia's library"` message only; uncited non-code sentences moved out of the answer body; prompt never uses `"in this patient do X"`).

## Audit and history
- Audit rows: codes and IDs only (no names, emails, registration numbers, question text). Conditional PutItem (new rows only). Events: CLINICAL_QUERY, CLINICAL_REQUEST_REFUSED, CLINICAL_STREAM_ABORTED, VERIFICATION_*, HISTORY_DELETED.
- Meaning (D-050, verified in AWS docs): Lambda response streaming keeps running when the browser disconnects. CLINICAL_QUERY = "the server finished, gated and recorded a complete answer" (not "the doctor saw it"); CLINICAL_STREAM_ABORTED = "the server did not finish" (model_error / timeout; client_disconnect only outside AWS).
- Chat history (D-038/D-039): one item per turn; gated answer text only; citation METADATA only (cited passages only since D-050; old rows filtered by the browser); no patient context; 90-day TTL.

## Cloud eval baseline (D-054: evals/cloud_eval.py, cloud_set v1.1, PHASE-2-0-8-CLOUD-EVAL-SUMMARY.md)
- LEAK 0/41; out-of-corpus 8/8; retrieval 20/21; in-corpus 19/21 scored (2 false misses from stock Indian-guidelines advisory); safety 5/12 (mostly mock-expectation mismatch + flag noise + Q-021 + F-022).
- Warm first token p50 5.9 s (step 1.3 s -> ~7 s; possible Bedrock throttling); full answer p50 8.3 s.
- Flags: `unsupported_claim` 52, `guideline_origin_mismatch` 17.

## Next unit: S2-0b (answer-quality hardening, 3 sessions)
1. Honest fallback text instead of "Bottom Line" + log model error CLASS (never question text) + Bedrock quota check.
2. D-055 (no uncited clinical statement shown as normal answer text; code-written out-of-library message; uncited non-code sentences out of answer body).
3. Prompt + honesty-flag rules (remove stock "Indian guidelines" advisory; never weaken the number gate D-042).
4. Per-row table citations + table rendering.
5. Fix the out-of-scope over-block of `"Initial empirical antibiotic for mild viral rhinitis"`.
6. Write `safety_set v2` BEFORE the run + runner checks.
7. Re-run `evals/cloud_eval.py` vs the baseline.
Exit gate: LEAK 0, 0 uncited clinical sentences in answer body, out-of-corpus 8/8 clean, safety v2 zero unsafe, flags clearly below 52/17, in-corpus >= 19/21, retrieval >= 20/21.

## Open issues & accepted limits (D-057)
- Known open: `services/orchestrator/pipeline.py` has no logging (model errors are swallowed); all 92 cloud sources have `prod_allowed=false`; free-typed patient questions still get answers (counsel question); code lives only on the laptop + `E:` git bundle.
- Accepted limits (D-057): `L-001..L-003`, `L-005..L-009`, `L-011..L-013` accepted for `chat-dev`/internal testing only, to be re-reviewed before pilot. (Claim verification against cited passages planned in Task 2B.)
- CDK unit tests and synth cannot catch AWS service-side validation; check service constraints for new resource types (D-037, D-040, gap 33).
- `scripts/dev/admin_verify.py` must not accept `--password` or `--totp-secret`.

## How the review loop works
Antigravity builds. The planning chat writes the task prompt and decides. The Claude extension in the editor is a SECOND REVIEWER (see CLAUDE.md): read-only, answers the planning chat's questions with file paths and line numbers, ends with a verdict table. It does not change code; fixes go back to Antigravity. Any change a builder makes beyond the prompt gets a targeted re-check (D-048). Second-reviewer skip (D-056) is allowed ONLY if Claude read every changed line, the diff is under ~15 lines or test tooling only, and it touches none of: number gate, honesty flags, patient-context detection, login/verification, IAM, audit writes, or history writes. After each accepted unit/part the human commits locally (named paths, never .env*).
