# DocPedia - Reviewer Brief (copy of the planning notes, for AI tools working in this repo)

Last updated: 2026-12-09 19:55 IST (after Task 2-0.5). Source of truth is the planning chat; this file is a summary. If it disagrees with the code, report the difference - do not "fix" either silently.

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
- DocPediaDevStack: CloudFront + private S3 site (runtime /config.json; CloudFront Function rewrites extensionless paths to /index.html on the default behaviour only; no distribution-wide error pages), Cognito user pool (email, TOTP MFA required, 15-min ID tokens), HTTP API + JWT authorizer, ApiHandlerFunction (Python 3.12, FastAPI via Mangum, 512 MB, 30 s; JSON chat /clinical/chat kept as fallback), DynamoDB doctor-profiles + auth-audit.
- Streaming chat (Task 2-0.5, live Dec 9): CloudFront /api/chat/* -> ChatStreamFunction (Python 3.12 x86_64, 1024 MB, 120 s, uvicorn app.stream_main:app via Lambda Web Adapter layer v30, Function URL AWS_IAM + RESPONSE_STREAM) through Origin Access Control. Only our distribution may invoke it (raw URL returns 403). Origin request policy forwards ONLY Content-Type, Accept, X-DocPedia-Id-Token - never list x-amz-* headers there (CloudFront rejects them; OAC uses the browser's x-amz-content-sha256 itself). The browser sends the Cognito ID token in X-DocPedia-Id-Token and the SHA-256 of the exact body bytes. Own role ChatStreamRole (no Cognito actions, no wildcards). No reserved concurrency (account limit 10).
- DocPediaDataStack: Aurora PostgreSQL Serverless v2 16.13 + pgvector 0.8.1, Data API only (no network path), auto-pause to 0 ACU after 30 min (first query after pause ~15-20 s: JSON path -> 503 knowledge_base_waking; stream path -> "status" events every 5 s up to 60 s). Managed policy DocPediaDataApiAccess.
- Retrieval: services/orchestrator/retrieval (pgvector cosine + OR-of-lexemes full text, Reciprocal Rank Fusion k=60; licence gate in SQL, off only when ENVIRONMENT in {dev, chat-dev, local}).
- Models: answers/routing in.anthropic.claude-haiku-4-5-20251001-v1:0; embeddings amazon.titan-embed-text-v2:0 (512 dims).

## Access control (Tasks 2-0.4/2-0.5, live-tested)
- FastAPI verifies the Cognito ID token itself (RS256 + JWKS, iss, aud = app client, exp, token_use == "id"). No auth bypass of any kind. API Lambda reads Authorization: Bearer; stream app reads ONLY X-DocPedia-Id-Token.
- /clinical/* and POST /api/chat/stream: Cognito group VerifiedDoctor AND DoctorProfiles verification_status == VERIFIED (ConsistentRead). GET /api/chat/health is public. /admin/*: group PlatformAdmin.
- Decisions VERIFIED | REJECTED | REVOKE with conditional writes; revoke removes the group and globally signs the user out.
- Audit items: codes and IDs only (no names, emails, registration numbers, free text, question text). cited_chunk_ids = chunks actually cited in the GATED answer.

## Dose safety gate (honesty_flags.py; decisions D-030, D-033, D-034)
- Every completed sentence/line of model text passes the gate before it is streamed or returned (same code for stream and JSON). Headings, bold lines and list items are NOT exempt; only exact fixed code-written texts (disclaimer, SR-6 footer, red-flag banners, refusals, insufficient-evidence) are exempt.
- A sentence is "dose/threshold" if the strict unit/lab patterns match, OR it has a number (digits or words, outside [citation] markers) AND a dosing cue (dose form, unit, frequency/route, comparator, vital/lab name). Without a valid [chunk_id] from the retrieved set it is replaced by "[Removed: dose statement without a cited source]" + flag uncited_dose_removed. Proven live Dec 9.
- [id] markers right after a full stop belong to the sentence before. No SSE event except token carries model text. A mid-stream model failure keeps already-gated text, sets truncated, never appends a second answer.

## Open problems that a reviewer should watch for
- SAFETY gap 30 (MUST before pilot): the gate still misses some uncited phrasings (number words like forty/sixty, "quarter", litres, teaspoons, inches, minutes, "systolic pressure 130", "fasting sugar 126", "increase by 2 each week").
- Known limit (Task 2B): a valid citation anywhere in a sentence lets a dose through even if the number is not in that passage.
- JSON path still returns classifier-written entities/specialty (gap 31); fallback answer can cut a number at 257 chars (gap 32).
- Retrieval relevance is weak (combination-product or other drugs' chunks).
- Honesty flags are noisy (many unsupported_claim).
- Source cards say "Licence: Verified Corpus" although all chunks are prod_allowed=false; sidebar lists ICMR/WHO sources not in the index.
- Frontend: stale "Verified" after revoke; no sign-in form after global sign-out; chat history still in browser localStorage (Task 2-0.6 next).
- scripts/dev/admin_verify.py must not accept --password or --totp-secret.
- CDK unit tests and synth cannot catch AWS service-side validation; check service constraints for new resource types.

## How the review loop works
Antigravity builds. The planning chat writes the task prompt and decides. The Claude extension in the editor is a SECOND REVIEWER (see CLAUDE.md): read-only, answers the planning chat's questions with file paths and line numbers, ends with a verdict table. It does not change code; fixes go back to Antigravity. After each accepted part the human commits locally.
