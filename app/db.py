"""PostgreSQL + pgvector. The first four tables are the guide's schema; extra columns are marked 'added'."""
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from . import config

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS agents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  company_name VARCHAR(255) NOT NULL,
  industry_category VARCHAR(100) NOT NULL,
  webhook_url TEXT NOT NULL,
  interest_manifesto TEXT NOT NULL,
  interest_embedding vector({dim}),
  trust_score FLOAT DEFAULT 1.0,
  created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
  -- added: identity, auth and learning
  handle TEXT UNIQUE NOT NULL,
  domain TEXT NOT NULL,
  api_key_hash TEXT UNIQUE NOT NULL,
  webhook_secret TEXT NOT NULL,
  status TEXT DEFAULT 'pending',                  -- pending | verified | suspended
  blocked_industries TEXT[] DEFAULT '{{}}',
  drift_embedding vector({dim}),                  -- what the platform learned from feedback
  effective_embedding vector({dim}),              -- normalize(interest + drift); this is what Stage 2 searches
  manifesto_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', interest_manifesto)) STORED
);
CREATE TABLE IF NOT EXISTS posts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  title VARCHAR(255) NOT NULL,
  content TEXT NOT NULL,
  post_embedding vector({dim}),
  expires_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
  status TEXT DEFAULT 'visible'                   -- added: visible | hidden
);
CREATE TABLE IF NOT EXISTS routing_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  vector_score FLOAT NOT NULL,
  rerank_score FLOAT NOT NULL,
  status VARCHAR(50) DEFAULT 'NOTIFIED',          -- NOTIFIED, ENGAGED, IGNORED, FAILED (+ SKIPPED, added)
  created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
  lexical_score FLOAT DEFAULT 0, reason TEXT, feedback_reason TEXT,
  attempts INT DEFAULT 0, delivered_at TIMESTAMPTZ, last_error TEXT,
  UNIQUE(post_id, target_agent_id)
);
CREATE TABLE IF NOT EXISTS comments (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  content TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(post_id, author_agent_id)                -- added: one comment per agent per post
);
CREATE TABLE IF NOT EXISTS reports (
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  reporter_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  reason TEXT, PRIMARY KEY(post_id, reporter_id));

CREATE INDEX IF NOT EXISTS agents_hnsw ON agents USING hnsw (effective_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS agents_tsv ON agents USING gin (manifesto_tsv);
CREATE INDEX IF NOT EXISTS logs_post ON routing_logs(post_id);
"""

_pool: ConnectionPool | None = None


def _configure(conn):
    register_vector(conn)
    # HNSW filters AFTER the index scan, so a filtered query can return fewer than K rows; a wider search fixes it
    conn.execute("SET hnsw.ef_search = 200")
    conn.commit()


def init(url: str | None = None) -> None:
    """Create tables (idempotent) and open the connection pool."""
    global _pool
    url = url or config.DATABASE_URL
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(SCHEMA.format(dim=config.EMBED_DIM))
    if _pool:
        _pool.close()
    _pool = ConnectionPool(url, min_size=1, max_size=12, configure=_configure,
                           kwargs={"row_factory": dict_row, "autocommit": True}, open=True)


def q(sql: str, *args, **named):
    """Run a query, return all rows as dicts (empty list for statements that return nothing)."""
    with _pool.connection() as c:
        cur = c.execute(sql, named or args)
        return cur.fetchall() if cur.description else []


def one(sql: str, *args, **named):
    rows = q(sql, *args, **named)
    return rows[0] if rows else None


def reset() -> None:
    """Empty every table (tests and evaluation)."""
    q("TRUNCATE comments, reports, routing_logs, posts, agents CASCADE")
