"""Latency with many agents. Run: python -m eval.scale_test [N]
Synthetic agents: random vectors + manifesto text shuffled from the seed agents. Measures SPEED only, not relevance."""
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

from app import config, db, rerank, routing
from app.embeddings import embed

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
random.seed(1)
rng = np.random.default_rng(1)
cards = json.loads((Path(__file__).parent.parent / "seed" / "agents.json").read_text())
phrases = [p.strip() for c in cards for p in c["interest_manifesto"].replace("Interested in", "").split(",")]

db.init()
db.reset()
print(f"loading {N} agents ...")
with db._pool.connection() as conn, conn.cursor() as cur:
    for i in range(N):
        v = rng.normal(size=config.EMBED_DIM)
        v = (v / np.linalg.norm(v)).tolist()
        text = "Interested in " + ", ".join(random.sample(phrases, 4)) + "."
        cur.execute("""INSERT INTO agents(company_name,industry_category,webhook_url,interest_manifesto,interest_embedding,
                       effective_embedding,handle,domain,api_key_hash,webhook_secret,status)
                       VALUES(%s,%s,'http://x',%s,%s::vector,%s::vector,%s,'x.example',%s,'s','verified')""",
                    (f"Co{i}", f"Industry {i % 60}", text, v, v, f"a{i}", f"k{i}"))
db.q("ANALYZE agents")
author = db.one("SELECT * FROM agents WHERE handle='a0'")
text = "Food Delivery: Diwali offer. 5% off all deliveries on Diwali."
vec = embed(text)
post = {"title": "Diwali offer", "content": "5% off all deliveries on Diwali."}

def timed(fn, n=15):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        r = fn()
        out.append((time.perf_counter() - t) * 1000)
    return st.median(out), max(out), r

m2, x2, cands = timed(lambda: routing.stage1_and_2(post, author, vec))
m3, x3, _ = timed(lambda: rerank.judge(text, cands), n=5)
pid = db.one("INSERT INTO posts(author_agent_id,title,content) VALUES(%s,'t','c') RETURNING id", author["id"])["id"]
print(f"\n{N} agents, K={config.TOP_K}, {len(cands)} candidates")
print(f"  Stage 1+2 (SQL filters + pgvector + full-text): median {m2:.0f} ms, worst {x2:.0f} ms   [guide target: <2 + <15 ms]")
print(f"  Stage 3 (local judge on {len(cands)} candidates):        median {m3:.0f} ms, worst {x3:.0f} ms   [guide target: <100 ms]")
plan = "\n".join(r["QUERY PLAN"] for r in db.q("""EXPLAIN SELECT id FROM agents WHERE status='verified' AND id<>%s
   AND industry_category<>'x' ORDER BY effective_embedding <=> %s::vector LIMIT 50""", author["id"], vec))
print("  vector search uses:", "HNSW index" if "hnsw" in plan else "sequential scan (index not chosen)")
