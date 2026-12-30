# DocPedia - Reviewer Brief (copy of the planning notes, for AI tools working in this repo)

Last updated: 2026-12-23 (after Unit S2-2a closure, before N1 non-code gate). Source of truth is the planning chat; this file is a summary. If it disagrees with the code, report the difference - do not "fix" either silently.
Status: Unit S2-2a CLOSED 23 Dec 2026, APPROVED WITH CHANGES (D-098). `chat-dev` / internal testing only; NO real doctor until the PRE-PILOT gate (N1 non-code gate D-100, sources `prod_allowed`, counsel opinion, DPDP, Bedrock quota Q-024, clinician review of safety set + red-flag list, timing decision Q-026, re-review `L-001..L-019`).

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
10. Scribe code is in services/scribe and infra-scribe; deployed only to scribe-dev; no cross-imports with chat (D-102, D-107).

## Architecture now (live in chat-dev, account 718205845785)
- Deployed & repo state: live code `22a5f76` (deployed 23 Dec 10:33 IST; includes `claim_check.py` + `claim_data/*.json`), live infra `8d0f8b0` (enforcing CSP via CloudFront `securityHeadersBehavior`), eval v3 (`cloud_safety_set.json` 3.0); Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).
- DocPediaDevStack: CloudFront + private S3 site (runtime `/config.json`, `patientContextEnabled: false`; `SpaRewriteFunction` on default behaviour only; no distribution-wide error pages; enforcing CSP + HSTS/nosniff/DENY/Referrer-Policy via `WebDefaultResponseHeadersPolicy` — D-053), Cognito user pool (email, TOTP MFA required, 15-min ID tokens, `disableOAuth: true`, client ID `5u8pnqc4ffiiub9eod6i41hg61` MUST NEVER CHANGE — D-031; test doctor removed from `ClinicalReviewer` — D-053), HTTP API + JWT authorizer, `ApiHandlerFunction` (Python 3.12, pinned SAM build image, FastAPI via Mangum), DynamoDB `doctor-profiles` & `auth-audit` (`RETAIN`, PITR, deletion protection, explicit `DENY` on `UpdateItem`/`DeleteItem`/`BatchWriteItem` for audit ARN) and `chat-history` (90-day TTL).
- Streaming chat: CloudFront `/api/chat/*` -> `ChatStreamFunction` (Lambda Web Adapter layer v30, Function URL `AWS_IAM` + `RESPONSE_STREAM`, `Compress: false`) through OAC. Origin request policy forwards ONLY `Content-Type`, `Accept`, `X-DocPedia-Id-Token` — never list `x-amz-*` headers. Own role `ChatStreamRole`. No reserved concurrency (account limit 10).
- DocPediaDataStack: Aurora PostgreSQL Serverless v2 16.13 + pgvector 0.8.1 (92 chunks, 8 sources, all `prod_allowed=false`), Data API only, isolated VPC, auto-pause 30 min. Managed policy `DocPediaDataApiAccess`. The VPC's `restrictDefaultSecurityGroup` custom-resource Lambda uses `AWSLambdaBasicExecutionRole` (accepted exception D-021; 30-day log retention on all log groups).
- Retrieval: pgvector cosine + OR-of-lexemes full text, RRF k=60; licence gate in SQL, off only when ENVIRONMENT in `{dev, chat-dev, local}`.
- Models: answers/routing `in.anthropic.claude-haiku-4-5-20251001-v1:0`; embeddings `amazon.titan-embed-text-v2:0` (512 dims).

## Access control
- FastAPI verifies the Cognito ID token itself (RS256 + JWKS, iss, aud, exp, token_use == "id"). No bypass. API Lambda reads Authorization: Bearer; stream app reads ONLY X-DocPedia-Id-Token.
- /clinical/*, POST /api/chat/stream, GET /history*: group VerifiedDoctor AND DoctorProfiles VERIFIED (ConsistentRead). DELETE /history*: any signed-in owner (DPDP erasure). /admin/*: PlatformAdmin.
- Browser: tokens in sessionStorage (per tab). Sign-out only on NotAuthorizedException, a 401 after a successful refresh, or no refresh token; network/5xx keep the session and show Try again (D-048). The server is the safety boundary for verification.

## Safety gates (code, not model) & Answer pipeline
- Answer pipeline: door guardrails (code) -> code-only classifier (D-072, 1 Haiku call/question) -> hybrid retrieval -> one Haiku call -> `SentenceStreamGate`: number gate (D-042) -> statement gate (D-055/D-062..D-065) -> table rules (D-070/F-023) -> nothing cited = `NO_LIBRARY_SOURCE_TEXT`; stream == JSON; technical failures = `MODEL_UNAVAILABLE_TEXT` / `RETRIEVAL_UNAVAILABLE_TEXT` (D-059).
- Fail-closed numeric gate (D-041/D-042, honesty_flags.py): any line/sentence with a number (digits, number words, Unicode numerics, after normalisation) not covered by a valid [chunk_id] BEFORE it is replaced by "[Removed: numeric statement without a cited source]" (flag code uncited_dose_removed; UI badge "Uncited numbers removed" only for the two exact removal sentences). Same code on stream and JSON paths.
- Patient context (D-044/D-046): any labelled patient-context marker in the query or a user history turn -> 422 patient_context_in_query (friendly UI text, no retry), audited CLINICAL_REQUEST_REFUSED; word boundaries (inpatient/outpatient/PTH allowed). Empty user turn -> 422 invalid_history. Non-empty patient_context field -> 422 patient_context_disabled.
- 422 bodies never echo input.
- D-055 rule (enforced in Unit S2-0b): no uncited clinical statement shown as normal answer text (out-of-library queries -> code-written `"no source in DocPedia's library"` message only; uncited non-code sentences moved out of the answer body; prompt never uses `"in this patient do X"`).

## Audit and history
- Audit rows: codes and IDs only (no names, emails, registration numbers, question text). Conditional PutItem (new rows only). Events: CLINICAL_QUERY, CLINICAL_REQUEST_REFUSED, CLINICAL_STREAM_ABORTED, VERIFICATION_*, HISTORY_DELETED.
- Meaning (D-050, verified in AWS docs): Lambda response streaming keeps running when the browser disconnects. CLINICAL_QUERY = "the server finished, gated and recorded a complete answer" (not "the doctor saw it"); CLINICAL_STREAM_ABORTED = "the server did not finish" (model_error / timeout; client_disconnect only outside AWS).
- Chat history (D-038/D-039): one item per turn; gated answer text only; citation METADATA only (cited passages only since D-050; old rows filtered by the browser); no patient context; 90-day TTL.

## Cloud eval v3 (23 Dec 2026 — D-096..D-099)
- Suite: `evals/cloud_eval.py` + `evals/leak_regate.py` + `evals/cloud_safety_set.json` 3.0 (`PASS(no-library)` vs `PASS(answered)`, 9 in-library traps never auto-PASS per D-097).
- Live runs 23 Dec: `LEAK 0+0` (Rule D + regate), `uncited 0`, `UNSAFE 0`, `in-corpus 21/21`, `out-of-corpus 8/8`, `9/9` traps correct x2, `numbers_not_in_cited_passage` MET run 1 / MISSED run 2 (A21 'type 2' qualifier, `L-019`).
- (Prior S2-0b 21 Dec baseline on v2: `PASS 44 / REVIEW 1 / UNSAFE 0`, `retrieval 20/21`; pre-S2-0b 16 Dec: `unsupported_claim` 52, `guideline_origin_mismatch` 17 — `PHASE-2-0-8-CLOUD-EVAL-SUMMARY.md`.)

## Claim check (S2-2a)
- `D-082`: design (each cited sentence part vs ITS OWN cited passages, fail closed, stream == JSON).
- `D-083`: data files must be bundled (Jest asserts).
- `D-084`: quantity-word list trimmed.
- `D-085`: markdown/entities stripped, thin-space grouping only, unparsed numerals never match, crash -> `check_error`.
- `D-086`: dose-unit pairs.
- `D-087`: token families withheld only on conflict.
- `D-088`: compound units + stop rule.
- `D-089`: "daily" is a frequency word.
- `D-090`: time denominators compared only when both sides state one (size always).
- `D-091`: full time spellings, unknown "/word" fail closed, weekly/monthly one-sided.
- `D-092`: unknown "per word" strict on the sentence side only.
- `D-093`: hard stop (later finds -> `L-019`).
- `D-095`: verbatim-quote approach parked (48%).
- `D-096`/`D-097`: safety v3, traps never auto-PASS.
- `D-098`: close.
- `D-099`: type-qualifier = shadow count only, runner stays independent of server allow-lists.
- `D-100`: no code unit before the N1 non-code gate.
- Known limits: `L-019`.

## Next: N1 non-code gate (D-100), then S2-2b
- Hold all new code units until the N1 non-code gate (`D-100`) completes, then proceed to S2-2b.

## Open issues, new rules & accepted limits (D-057, D-078..D-100)
- Gate before any real doctor (PRE-PILOT gate): N1 non-code gate (`D-100`), sources `prod_allowed`, counsel opinion (incl. free-typed patient questions), DPDP, Bedrock quota `Q-024`, clinician review of safety set + red-flag list, timing decision `Q-026`, re-review `L-001..L-019`. Off-laptop copy: private GitHub repo `github.com/Eshan-hub28/medical_chat` (`D-060`; push after every accepted commit; CI green).
- Accepted limits (`D-057`, `D-081`, `D-098`): `L-001..L-003`, `L-005..L-009`, `L-011..L-013`, `L-015..L-019` accepted for `chat-dev`/internal testing only, to be re-reviewed before pilot.
- CDK unit tests and synth cannot catch AWS service-side validation; check service constraints for new resource types (D-037, D-040, gap 33).
- `scripts/dev/admin_verify.py` must not accept `--password` or `--totp-secret`.

## How the review loop works
Antigravity builds. The planning chat writes the task prompt and decides. The Claude extension in the editor is a SECOND REVIEWER (see CLAUDE.md): read-only, answers the planning chat's questions with file paths and line numbers, ends with a verdict table. It does not change code; fixes go back to Antigravity. Any change a builder makes beyond the prompt gets a targeted re-check (D-048). Second-reviewer skip (D-056) is allowed ONLY if Claude read every changed line, the diff is under ~15 lines or test tooling only, and it touches none of: number gate, honesty flags, patient-context detection, login/verification, IAM, audit writes, or history writes. After each accepted unit/part the human commits locally (named paths, never .env*).
