-- Create airflow database (called by the multi-db init script hook)
SELECT 'CREATE DATABASE airflow OWNER healthrag'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'airflow')\gexec

-- Main schema
\c healthrag

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

CREATE TABLE IF NOT EXISTS documents (
    pmid            VARCHAR(20) PRIMARY KEY,
    title           TEXT NOT NULL,
    abstract        TEXT,
    mesh_terms      JSONB DEFAULT '[]',
    pub_date        DATE,
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    content_hash    VARCHAR(64) NOT NULL,
    minio_key       TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_updated_at ON documents (updated_at);
CREATE INDEX IF NOT EXISTS idx_documents_mesh ON documents USING GIN (mesh_terms);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    pmid            VARCHAR(20) NOT NULL REFERENCES documents(pmid) ON DELETE CASCADE,
    chunk_idx       INTEGER NOT NULL,
    chunk_text      TEXT NOT NULL,
    chunk_hash      VARCHAR(64) NOT NULL,
    embedded_at     TIMESTAMPTZ,
    in_base_index   BOOLEAN DEFAULT FALSE,
    UNIQUE(pmid, chunk_idx)
);

CREATE INDEX IF NOT EXISTS idx_chunks_pmid ON chunks (pmid);
CREATE INDEX IF NOT EXISTS idx_chunks_embedded_at ON chunks (embedded_at);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks (chunk_hash);

CREATE TABLE IF NOT EXISTS active_base_version (
    id              INTEGER PRIMARY KEY DEFAULT 1,
    collection_name VARCHAR(100) NOT NULL DEFAULT 'pubmed_base_v1',
    switched_at     TIMESTAMPTZ DEFAULT NOW(),
    CHECK (id = 1)
);

INSERT INTO active_base_version (id, collection_name) VALUES (1, 'pubmed_base_v1')
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS eval_queries (
    query_id        UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_text      TEXT NOT NULL,
    relevant_pmids  JSONB NOT NULL DEFAULT '[]',
    source          VARCHAR(50) DEFAULT 'manual'
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    index_version   VARCHAR(100),
    recall_at_1     FLOAT,
    recall_at_5     FLOAT,
    recall_at_10    FLOAT,
    mrr             FLOAT,
    ndcg_at_10      FLOAT,
    run_timestamp   TIMESTAMPTZ DEFAULT NOW(),
    passed_gate     BOOLEAN DEFAULT TRUE
);
