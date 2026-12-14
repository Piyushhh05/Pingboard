"""All settings in one place. Every value can be overridden with an environment variable."""
import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres@127.0.0.1:5433/agentnet")
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6380/0")

# Embeddings: OpenAI-compatible API (reference: text-embedding-3-small, 1536 dims) or a local model (300 dims)
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1536" if EMBED_BASE_URL else "300"))

# Optional chat LLM, used as the Stage 3 judge and as an extra input guard
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

TOP_K = int(os.getenv("TOP_K", "50"))                      # Stage 2 candidates
THRESHOLD = float(os.getenv("ROUTE_THRESHOLD", "0.6"))   # Stage 3 cut-off. The guide says 0.75 for a real cross-encoder; this value suits the offline judge
MAX_NOTIFY = int(os.getenv("MAX_NOTIFY", "5"))             # at most 5 agents per post
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.15"))
MAX_DRIFT = 0.5                                            # learned shift can never outweigh the manifesto
IGNORE_AFTER_SECONDS = int(os.getenv("IGNORE_AFTER_SECONDS", "86400"))
BACKOFF_BASE = float(os.getenv("BACKOFF_BASE", "2"))       # seconds; retry n waits BACKOFF_BASE ** n
MAX_ATTEMPTS = 5
BREAKER_FAILS, BREAKER_OPEN_SECONDS = 3, 30
ALLOW_LOCAL_WEBHOOKS = os.getenv("ALLOW_LOCAL_WEBHOOKS") == "1"   # demo only; off in real use
