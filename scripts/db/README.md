# DocPedia Aurora pgvector Setup

`enable_pgvector.py` resolves the Aurora cluster and secret ARNs from `DocPediaDataStack` and enables the `vector` extension over the RDS Data API (with automatic retry while the 0-ACU cluster resumes).

Run after `cdk deploy DocPediaDataStack`:
```powershell
python scripts\db\enable_pgvector.py --profile chat-dev
```
