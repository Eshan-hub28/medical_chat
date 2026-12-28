# DocPedia Scribe Infrastructure (`infra-scribe`)

Standalone CDK app for the DocPedia Scribe workstream (`scribe-dev` account `411169560189`, `ap-south-1`), completely isolated from `infra/` (`chat-dev`).

## Deploy Commands (ONLY from `infra-scribe/`)
```powershell
cd infra-scribe
npx cdk diff --profile scribe-dev
npx cdk deploy --profile scribe-dev
```

- **Never** run `--all` from `infra/`.
- `cdk bootstrap` for `411169560189` (`ap-south-1`) happens later, only after the AWS budget guardrail exists.
