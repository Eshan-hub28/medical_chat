# DocPedia Scribe (`services/scribe`)

Empty SC-0 skeleton for the separate DocPedia Scribe workstream (deploys only to AWS account `411169560189`, `scribe-dev`, `ap-south-1`).

## Isolation Rule
- **Never import chat code** (`app`, `orchestrator`, `tools`, `ingestion`).
- Code needed by both chat and scribe belongs in `packages/shared` (`docpedia_shared`) after review.
