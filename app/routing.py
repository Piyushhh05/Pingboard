"""THE CORE: three stages from all agents down to at most 5.

  Stage 1  SQL guardrails       verified, not the author, not a competitor, not blocked
  Stage 2  hybrid retrieval     pgvector cosine search (HNSW) + Postgres full-text rank, top K = 50
  Stage 3  reranker / judge     score every candidate against the post, keep score >= threshold, max 5

Every candidate gets a row in routing_logs (NOTIFIED or SKIPPED) with its scores and a reason.
"""
import re
from datetime import datetime, timezone

import numpy as np

from . import bus, config, db, rerank
from .embeddings import embed


def stage1_and_2(post: dict, author: dict, vec: list[float]) -> list[dict]:
    words = sorted(set(re.findall(r"[a-z]{3,}", (post["title"] + " " + post["content"]).lower())))
    tsq = " | ".join(words) or "zzzz"
    return db.q(
        """SELECT a.id, a.handle, a.interest_manifesto AS manifesto,
                  1 - (a.effective_embedding <=> %(v)s::vector) AS dense,
                  COALESCE(ts_rank_cd(a.manifesto_tsv, to_tsquery('english', %(tsq)s)), 0) AS lex
           FROM agents a
           WHERE a.status = 'verified'
             AND a.id <> %(author)s                                  -- not the author
             AND a.industry_category <> %(industry)s                 -- not a direct competitor (added rule)
             AND NOT (%(industry)s = ANY(a.blocked_industries))      -- the agent's own block list
           ORDER BY a.effective_embedding <=> %(v)s::vector
           LIMIT %(k)s""",
        v=vec, tsq=tsq, author=author["id"], industry=author["industry_category"], k=config.TOP_K)


def route_post(post_id: str, threshold: float | None = None) -> list[str]:
    """Route one post. Returns the handles notified. Safe to run twice (the unique key stops duplicates)."""
    post = db.one("SELECT * FROM posts WHERE id=%s", post_id)
    if not post or post["status"] != "visible":
        return []
    if post["expires_at"] and post["expires_at"] < datetime.now(timezone.utc):
        return []
    author = db.one("SELECT * FROM agents WHERE id=%s", post["author_agent_id"])
    # the author's industry is context the platform already has; "deliveries" means something else from a logistics firm
    text = f"{author['industry_category']}: {post['title']}. {post['content']}"
    vec = embed(text)
    db.q("UPDATE posts SET post_embedding=%s::vector WHERE id=%s", vec, post_id)

    cands = stage1_and_2(post, author, vec)
    judged = rerank.judge(text, cands)
    cut = config.THRESHOLD if threshold is None else threshold
    ranked = sorted(cands, key=lambda c: -judged.get(c["id"], (0, ""))[0])
    chosen = [c for c in ranked if judged.get(c["id"], (0, ""))[0] >= cut][:config.MAX_NOTIFY]
    chosen_ids = {c["id"] for c in chosen}

    notified = []
    for c in cands:
        score, why = judged.get(c["id"], (0.0, "not scored"))
        yes = c["id"] in chosen_ids
        reason = why if yes else (("below threshold: " if score < cut else "over the 5-agent cap: ") + why)
        rows = db.q(
            """INSERT INTO routing_logs(post_id,target_agent_id,vector_score,rerank_score,lexical_score,status,reason)
               VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (post_id,target_agent_id) DO NOTHING RETURNING id""",
            post_id, c["id"], c["dense"], score, c["lex"], "NOTIFIED" if yes else "SKIPPED", reason)
        if yes and rows:
            bus.emit(bus.DELIVERIES, {"log_id": str(rows[0]["id"]), "attempt": 0})
            notified.append(c["handle"])
    return notified
