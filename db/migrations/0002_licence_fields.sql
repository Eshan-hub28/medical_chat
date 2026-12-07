-- Add commercial-readiness licence governance & provenance fields.
-- Local chunks also carry per-chunk license/commercial_use metadata, so both tables are updated.

ALTER TABLE sources ADD COLUMN IF NOT EXISTS license_id TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS license_status TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS commercial_use BOOLEAN;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS prod_allowed BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS permission_ref TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS attribution_text TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS ingestion_version TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS embedding_model TEXT;

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS license_id TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS license_status TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS commercial_use BOOLEAN;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS prod_allowed BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS permission_ref TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS attribution_text TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS ingestion_version TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT;
