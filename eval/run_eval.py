"""Measures routing quality on hand-labelled posts. Run: python -m eval.run_eval
Needs Postgres and Redis running. CAVEAT: the labels and the agents' manifestos were written by the same person
who built the router, on 12 posts. This is a sanity check, not proof."""
import json
import sys
from pathlib import Path

from app import config, db, routing
from app.embeddings import embed

ROOT = Path(__file__).parent.parent
CARDS = json.loads((ROOT / "seed" / "agents.json").read_text())
POSTS = json.loads((ROOT / "eval" / "posts.json").read_text())


def setup():
    db.init()
    db.reset()
    ids = {}
    for c in CARDS:
        v = embed(c["interest_manifesto"])
        ids[c["handle"]] = db.one(
            """INSERT INTO agents(company_name,industry_category,webhook_url,interest_manifesto,interest_embedding,
               effective_embedding,drift_embedding,handle,domain,api_key_hash,webhook_secret,status)
               VALUES(%s,%s,'http://x',%s,%s::vector,%s::vector,%s::vector,%s,%s,%s,'s','verified') RETURNING id""",
            c["company_name"], c["industry_category"], c["interest_manifesto"], v, v, [0.0] * config.EMBED_DIM,
            c["handle"], c["domain"], c["handle"])["id"]
    return ids


def run_all(ids):
    """Route every post once; return per post: expected set, and every candidate's scores."""
    out = []
    for p in POSTS:
        pid = db.one("INSERT INTO posts(author_agent_id,title,content) VALUES(%s,%s,%s) RETURNING id",
                     ids[p["author"]], p["text"][:40], p["text"])["id"]
        routing.route_post(str(pid), threshold=2.0)          # log every candidate, notify nobody
        rows = db.q("""SELECT a.handle, l.vector_score, l.lexical_score, l.rerank_score FROM routing_logs l
                       JOIN agents a ON a.id=l.target_agent_id WHERE l.post_id=%s""", pid)
        out.append((set(p["expect"]), {r["handle"]: r for r in rows}, p))
        db.q("DELETE FROM posts WHERE id=%s", pid)
    return out


def score(selector, data):
    sent = hit = want = 0
    for exp, cands, _ in data:
        got = selector(cands)
        sent, hit, want = sent + len(got), hit + len(got & exp), want + len(exp)
    return sent, (hit / sent if sent else 0), hit / want


def top(key, n=config.MAX_NOTIFY):
    return lambda c: set(sorted(c, key=lambda h: -c[h][key])[:n])


if __name__ == "__main__":
    ids = setup()
    data = run_all(ids)
    n_agents = len(CARDS)
    print(f"{len(POSTS)} labelled posts, {n_agents} agents, embeddings: {'API' if config.EMBED_BASE_URL else 'local spaCy'}, "
          f"judge: {'LLM' if config.LLM_BASE_URL else 'local late-interaction'}\n")
    print(f"{'strategy':44}{'sent':>6}{'precision':>11}{'recall':>8}")
    rows = [("broadcast to everyone", lambda c: set(c)),
            ("Stage 2 only: dense top 5", top("vector_score")),
            ("Stage 2 only: full-text top 5", top("lexical_score"))]
    for name, sel in rows:
        s, p, r = score(sel, data)
        print(f"{name:44}{s:>6}{p:>11.0%}{r:>8.0%}")
    print("\nFull pipeline (Stage 3 threshold sweep, max 5 per post):")
    for th in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        sel = lambda c, th=th: {h for h in top("rerank_score")(c) if c[h]["rerank_score"] >= th}
        s, p, r = score(sel, data)
        print(f"  threshold {th:.2f}{'  <- default' if th == config.THRESHOLD else '':14}{s:>6}{p:>11.0%}{r:>8.0%}")
    th = float(sys.argv[1]) if len(sys.argv) > 1 else config.THRESHOLD
    print(f"\nPost by post at threshold {th}:")
    for exp, cands, p in data:
        got = {h for h in top("rerank_score")(cands) if cands[h]["rerank_score"] >= th}
        flag = "ok " if got == exp else "   "
        print(f"{flag}{p['text'][:52]:54} missed {sorted(exp - got) or '-'}  extra {sorted(got - exp) or '-'}")
